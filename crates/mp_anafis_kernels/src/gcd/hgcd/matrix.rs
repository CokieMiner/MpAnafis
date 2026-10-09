//! Half-GCD transition-matrix state and its exact reduction application.

#![expect(
    unsafe_code,
    reason = "matrix partitions bound source prefixes and materialized product sizes; write guards initialize outputs before exposure"
)]

use core::{
    cmp::{max, min},
    mem::swap,
    ptr::{copy_nonoverlapping, write_bytes},
    slice::from_raw_parts_mut,
};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::DivScratch,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch};

/// A non-negative 2x2 Euclidean transition matrix.
///
/// If `M` is this matrix and `(a, b)` is the reduced pair, the input pair is
/// `M * (a, b)`. Euclidean quotient matrices have determinant `-1`, so the
/// sign of the accumulated determinant is tracked separately.
#[derive(Debug)]
#[non_exhaustive]
pub struct HgcdMatrix {
    /// Top-left matrix entry.
    pub m00: ScratchBuffer,
    /// Top-right matrix entry.
    pub m01: ScratchBuffer,
    /// Bottom-left matrix entry.
    pub m10: ScratchBuffer,
    /// Bottom-right matrix entry.
    pub m11: ScratchBuffer,
    /// `true` when `det(M) == +1`, `false` when `det(M) == -1`.
    pub positive_det: bool,
}

impl Default for HgcdMatrix {
    fn default() -> Self {
        let mut matrix = Self::empty();
        matrix.reset();
        matrix
    }
}

impl HgcdMatrix {
    /// Constructs a zero-allocation placeholder matrix for write-before-read
    /// scratch targets (`next_matrix`, `block_matrix`).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            m00: ScratchBuffer::new(),
            m01: ScratchBuffer::new(),
            m10: ScratchBuffer::new(),
            m11: ScratchBuffer::new(),
            positive_det: true,
        }
    }

    /// Resets the matrix to the 2x2 identity, retaining allocated capacity.
    pub fn reset(&mut self) {
        self.m00.set_limb(1);
        self.m01.clear();
        self.m10.clear();
        self.m11.set_limb(1);
        self.positive_det = true;
    }

    /// Ensures each entry holds at least `capacity` limbs of pooled scratch
    /// storage, discarding prior contents when growing.
    pub fn ensure_capacity(&mut self, capacity: usize) {
        for entry in [&mut self.m00, &mut self.m01, &mut self.m10, &mut self.m11] {
            if entry.capacity() < capacity {
                entry.reset_with_capacity(capacity);
            }
        }
    }

    /// Exchanges the current reduced pair while preserving `input = M * pair`.
    pub const fn swap_columns(&mut self) {
        swap(&mut self.m00, &mut self.m01);
        swap(&mut self.m10, &mut self.m11);
        self.positive_det = !self.positive_det;
    }

    /// Reconstructs the reduced pair into `next_u`/`next_v` from borrowed sources.
    ///
    /// This implements Möller's `mpn_hgcd_matrix_adjust` algorithm:
    /// `(u', v') = (high_u', high_v') * B^p + M^-1 * (u_low, v_low)`, with the
    /// multiplication strictly on `p` limbs instead of full operand length.
    /// The caller moves the outputs into place on success. Since the inputs
    /// are only borrowed, the recursive driver never copies the input pair
    /// and only clones when the child makes no progress or the
    /// reconstruction is rejected.
    /// The partition `p` is at most the larger source's limb count.
    #[expect(
        clippy::too_many_arguments,
        reason = "borrowed vector adjustment carries partition point, high parts, four scratch buffers, and division scratch pool."
    )]
    pub fn adjust_vector_into<D: GcdDispatch>(
        &self,
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        p: usize,
        high_u: &[Limb],
        high_v: &[Limb],
        next_u: &mut ScratchBuffer,
        next_v: &mut ScratchBuffer,
        product_a: &mut ScratchBuffer,
        product_b: &mut ScratchBuffer,
        sum_a: &mut ScratchBuffer,
        sum_b: &mut ScratchBuffer,
        scratch: &mut DivScratch,
    ) -> bool {
        let u_len = u_limbs.len();
        let v_len = v_limbs.len();
        debug_assert!(
            p <= max(u_len, v_len),
            "HGCD partition exceeds the source pair"
        );
        // Trim trailing zero limbs from the low windows so sparse operands
        // shrink or skip the four low matrix-vector products.
        // SAFETY: min(p, u_len) <= u_len and min(p, v_len) <= v_len; normalized_len <= slice len.
        let (u_low, v_low) = unsafe {
            let u_raw = u_limbs.get_unchecked(..min(p, u_len));
            let v_raw = v_limbs.get_unchecked(..min(p, v_len));
            (
                u_raw.get_unchecked(..Addition::normalized_len(u_raw)),
                v_raw.get_unchecked(..Addition::normalized_len(v_raw)),
            )
        };

        // Compute t0 = m11 * u_low, t1 = m10 * u_low into product_a, product_b
        Gcd::assign_product_pair::<D>(product_a, product_b, &self.m11, &self.m10, u_low, scratch);
        // Compute s0 = m01 * v_low, s1 = m00 * v_low into sum_a, sum_b
        Gcd::assign_product_pair::<D>(sum_a, sum_b, &self.m01, &self.m00, v_low, scratch);

        let (add_u, sub_u) = if self.positive_det {
            (product_a.as_slice(), sum_a.as_slice())
        } else {
            (sum_a.as_slice(), product_a.as_slice())
        };
        if !assemble_adjusted_component(next_u, p, high_u, add_u, sub_u) {
            return false;
        }

        let (add_v, sub_v) = if self.positive_det {
            (sum_b.as_slice(), product_b.as_slice())
        } else {
            (product_b.as_slice(), sum_b.as_slice())
        };
        assemble_adjusted_component(next_v, p, high_v, add_v, sub_v)
    }

    /// Tests the identity transition before matrix products are required.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.positive_det
            && self.m00.as_slice() == [1]
            && self.m01.is_empty()
            && self.m10.is_empty()
            && self.m11.as_slice() == [1]
    }
}

fn assemble_adjusted_component(
    dst: &mut ScratchBuffer,
    p: usize,
    high: &[Limb],
    add_limbs: &[Limb],
    sub_limbs: &[Limb],
) -> bool {
    let upper_add_len = add_limbs.len().saturating_sub(p);
    let high_len = high.len();
    let max_high = max(high_len, upper_add_len);

    // SAFETY: adjust_vector_into receives p bounded by a materialized source
    // length. Each high/add slice also occupies at most isize::MAX bytes, with
    // at least two bytes per limb. Thus p+max_high+2 <= isize::MAX+2 < usize::MAX.
    let mut alloc_len = unsafe { p.unchecked_add(max_high).unchecked_add(2) };
    if alloc_len <= sub_limbs.len() {
        // SAFETY: the materialized Limb slice occupies at most isize::MAX
        // bytes, with at least two bytes per limb; one guard fits usize.
        alloc_len = unsafe { sub_limbs.len().unchecked_add(1) };
    }

    let dst_ptr = dst.prepare_write(alloc_len).as_mut_ptr().cast::<Limb>();

    // SAFETY: prepare_write reserves alloc_len aligned writable limbs, disjoint
    // from the initialized sources. The bounded sizing establishes
    // p + max(high_len, upper_add_len) + 2 <= alloc_len and sub_len < alloc_len;
    // the copies and zero fills initialize every limb before reads or commit_len.
    unsafe {
        let low_copy = min(p, add_limbs.len());
        if low_copy > 0 {
            copy_nonoverlapping(add_limbs.as_ptr(), dst_ptr, low_copy);
        }
        if p > low_copy {
            write_bytes(dst_ptr.add(low_copy), 0, p.unchecked_sub(low_copy));
        }

        if high_len > 0 {
            copy_nonoverlapping(high.as_ptr(), dst_ptr.add(p), high_len);
        }
        let after_high = p.unchecked_add(high_len);
        if alloc_len > after_high {
            write_bytes(
                dst_ptr.add(after_high),
                0,
                alloc_len.unchecked_sub(after_high),
            );
        }

        let dst_slice = from_raw_parts_mut(dst_ptr, alloc_len);

        if upper_add_len > 0 {
            let dst_upper = dst_slice.get_unchecked_mut(p..p.unchecked_add(upper_add_len));
            let add_upper = add_limbs.get_unchecked(p..);
            let carry = Addition::add_slice_in_place(dst_upper, add_upper);
            let dst_carry = dst_slice.get_unchecked_mut(p.unchecked_add(upper_add_len)..);
            let overflow = Addition::propagate_carry(dst_carry, carry);
            debug_assert_eq!(overflow, 0, "alloc_len guarantees space for carry");
        }

        if !sub_limbs.is_empty() {
            let sub_len = sub_limbs.len();
            let dst_sub = dst_slice.get_unchecked_mut(..sub_len);
            let borrow = Addition::sub_slice_in_place(dst_sub, sub_limbs);
            let dst_borrow = dst_slice.get_unchecked_mut(sub_len..);
            let underflow = Addition::propagate_borrow(dst_borrow, borrow);
            if underflow != 0 {
                return false;
            }
        }

        dst.commit_len(alloc_len);
    }
    dst.normalize();
    true
}
