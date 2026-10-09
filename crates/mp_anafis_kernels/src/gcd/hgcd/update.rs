//! Exact sparse transitions and scalar matrix composition for HGCD leaves.

#![expect(
    unsafe_code,
    reason = "scalar matrix products validate disjoint source and destination spans and initialize all carry guards before commit"
)]

use core::{
    cmp::max,
    mem::swap,
    ptr::{copy_nonoverlapping, write_bytes},
};

use core_anafis::Limb;

use crate::{
    add::Addition,
    arch::ArchKernels,
    div::DivScratch,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch, HgcdMatrix};

impl HgcdMatrix {
    /// Right-multiplies by the matrix represented by one Lehmer batch.
    ///
    /// The inverse action uses `[[v1, v0], [u1, u0]]`, with determinant
    /// positive exactly when `even` is true. Distinct output owners preserve
    /// all four input entries until their linear combinations are complete.
    pub fn update_small(
        &mut self,
        next: &mut Self,
        u0: Limb,
        v0: Limb,
        u1: Limb,
        v1: Limb,
        even: bool,
    ) {
        if self.is_identity() {
            next.m00.set_limb(v1);
            next.m01.set_limb(v0);
            next.m10.set_limb(u1);
            next.m11.set_limb(u0);
            next.positive_det = even;
            swap(self, next);
            return;
        }

        Gcd::assign_linear_combinations(
            &mut next.m00,
            &mut next.m01,
            &self.m00,
            &self.m01,
            v1,
            u1,
            v0,
            u0,
        );
        Gcd::assign_linear_combinations(
            &mut next.m10,
            &mut next.m11,
            &self.m10,
            &self.m11,
            v1,
            u1,
            v0,
            u0,
        );
        next.positive_det = self.positive_det == even;
        swap(self, next);
    }

    /// Records `u = q*v+r` using `M * [[q, 1], [1, 0]]`.
    ///
    /// The first column requires two products and two sums. The second column
    /// takes ownership of the original first column after its last read, so
    /// it needs no limb copies. The quotient must be positive.
    pub fn update_quotient<D: GcdDispatch>(
        &mut self,
        next: &mut Self,
        quotient: &[Limb],
        scratch: &mut DivScratch,
    ) {
        debug_assert!(!quotient.is_empty(), "Euclidean quotient must be nonzero");

        if let [q] = quotient {
            self.update_quotient_scalar(next, *q);
            return;
        }

        if self.is_identity() {
            next.m00.copy_from_limbs(quotient);
            next.m01.set_limb(1);
            next.m10.set_limb(1);
            next.m11.clear();
            next.positive_det = false;
            swap(self, next);
            return;
        }

        Gcd::assign_product_pair::<D>(
            &mut next.m00,
            &mut next.m10,
            &self.m00,
            &self.m10,
            quotient,
            scratch,
        );
        Addition::add_assign_limbs(&mut next.m00, &self.m01);
        swap(&mut next.m01, &mut self.m00);

        Addition::add_assign_limbs(&mut next.m10, &self.m11);
        swap(&mut next.m11, &mut self.m10);
        next.positive_det = !self.positive_det;
        swap(self, next);
    }

    /// Records `u = q*v+r` using `M * [[q, 1], [1, 0]]` where `q` fits in a single limb.
    pub fn update_quotient_scalar(&mut self, next: &mut Self, q: Limb) {
        debug_assert!(q != 0, "Euclidean quotient must be nonzero");

        // M * [[1, 1], [1, 0]] factors as M * [[1, 1], [0, 1]] (subtraction)
        // followed by a column exchange, including the determinant-sign change.
        // Unit quotients avoid the generic scaled products below.
        if q == 1 {
            Addition::add_assign_limbs(&mut self.m01, &self.m00);
            Addition::add_assign_limbs(&mut self.m11, &self.m10);
            self.swap_columns();
            return;
        }

        if self.is_identity() {
            next.m00.set_limb(q);
            next.m01.set_limb(1);
            next.m10.set_limb(1);
            next.m11.clear();
            next.positive_det = false;
            swap(self, next);
            return;
        }

        assign_scaled_add(&mut next.m00, &self.m00, q, &self.m01);
        swap(&mut next.m01, &mut self.m00);

        assign_scaled_add(&mut next.m10, &self.m10, q, &self.m11);
        swap(&mut next.m11, &mut self.m10);
        next.positive_det = !self.positive_det;
        swap(self, next);
    }
}

impl Gcd {
    /// Accumulates `dst += rhs * scalar` directly in place on `dst` using the
    /// architecture `add_mul` kernel without copying `dst` through a temporary.
    pub fn add_scaled_assign_limbs(dst: &mut ScratchBuffer, rhs: &[Limb], scalar: Limb) {
        if scalar == 0 || rhs.is_empty() {
            return;
        }
        if scalar == 1 {
            Addition::add_assign_limbs(dst, rhs);
            return;
        }
        if dst.is_empty() {
            assign_scaled(dst, rhs, scalar);
            return;
        }
        let rhs_len = rhs.len();
        // SAFETY: materialized Limb slices occupy <= isize::MAX bytes with >= 2
        // bytes per limb, so max_len + 1 fits usize on every target.
        let out_len = unsafe { max(dst.len(), rhs_len).unchecked_add(1) };
        dst.resize(out_len, 0);
        // SAFETY: `dst` now holds `out_len > rhs_len` initialized limbs disjoint
        // from `rhs`; `add_mul_limbs_unchecked` updates `0..rhs_len` in place.
        let carry = unsafe {
            ArchKernels::add_mul_limbs_unchecked(dst.as_mut_ptr(), rhs.as_ptr(), rhs_len, scalar)
        };
        if carry != 0 {
            // SAFETY: `rhs_len < out_len` leaves at least one guard limb.
            let tail = unsafe { dst.get_unchecked_mut(rhs_len..) };
            // SAFETY: the slice is nonempty because `out_len > rhs_len`.
            let (first, rest) = unsafe { tail.split_first_mut().unwrap_unchecked() };
            let (first_sum, overflow) = first.overflowing_add(carry);
            *first = first_sum;
            if overflow {
                let tail_overflow = Addition::propagate_carry(rest, 1);
                debug_assert_eq!(
                    tail_overflow, 0,
                    "guard limb contains scaled addition carry"
                );
            }
        }
        dst.normalize();
    }
}

fn assign_scaled_add(out: &mut ScratchBuffer, major: &[Limb], scalar: Limb, minor: &[Limb]) {
    if scalar == 0 || major.is_empty() {
        out.copy_from_limbs(minor);
        return;
    }
    if minor.is_empty() {
        assign_scaled(out, major, scalar);
        return;
    }
    let major_len = major.len();
    let minor_len = minor.len();
    let max_len = max(major_len, minor_len);
    // SAFETY: max_len is at most isize::MAX / size_of::<Limb>(); adding one guard limb fits usize.
    let out_len = unsafe { max_len.unchecked_add(1) };
    let dst_ptr = out.prepare_write(out_len).as_mut_ptr().cast::<Limb>();
    // SAFETY: prepare_write reserves out_len aligned limbs disjoint from both
    // initialized inputs; minor_len, major_len <= max_len < out_len. The copy
    // and zero fill initialize the entire span before the accumulation reads it.
    unsafe {
        copy_nonoverlapping(minor.as_ptr(), dst_ptr, minor_len);
        if minor_len < out_len {
            write_bytes(dst_ptr.add(minor_len), 0, out_len.unchecked_sub(minor_len));
        }
        let carry =
            ArchKernels::add_mul_limbs_unchecked(dst_ptr, major.as_ptr(), major_len, scalar);
        let rem = out_len.unchecked_sub(major_len);
        if rem > 0 && carry != 0 {
            let (first_sum, overflow) = (*dst_ptr.add(major_len)).overflowing_add(carry);
            *dst_ptr.add(major_len) = first_sum;
            if overflow && rem > 1 {
                let tail_overflow = ArchKernels::propagate_carry_unchecked(
                    dst_ptr.add(major_len.unchecked_add(1)),
                    rem.unchecked_sub(1),
                    1,
                );
                debug_assert_eq!(tail_overflow, 0, "alloc_len guarantees space for carry");
            }
        }
        out.commit_len(out_len);
    }
    out.normalize();
}

fn assign_scaled(out: &mut impl LimbSink, src: &[Limb], scalar: Limb) {
    if src.is_empty() || scalar == 0 {
        out.clear();
        return;
    }
    if scalar == 1 {
        out.copy_from_limbs(src);
        return;
    }
    let src_len = src.len();
    // SAFETY: a valid source slice occupies at most isize::MAX bytes, so its
    // limb count is strictly below usize::MAX and one guard cannot overflow.
    let out_len = unsafe { src_len.unchecked_add(1) };
    let dst_ptr = out.prepare_write(out_len).as_mut_ptr().cast::<Limb>();
    // SAFETY: out_len == src_len + 1; prepare_write owns aligned storage
    // disjoint from src. The loop initializes 0..src_len and the final write
    // initializes the carry guard before commit_len exposes the span.
    unsafe {
        let mut carry: Limb = 0;
        for (i, &value) in src.iter().enumerate() {
            let (low, next_carry) = value.carrying_mul(scalar, carry);
            *dst_ptr.add(i) = low;
            carry = next_carry;
        }
        *dst_ptr.add(src_len) = carry;
        out.commit_len(out_len);
    }
    out.normalize();
}
