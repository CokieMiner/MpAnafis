//! HGCD matrix products with shared operands and seven-product composition.
//!
//! The dense path uses eight input combinations and seven reconstruction
//! additions. Four retained temporaries hold the combinations and products;
//! neither input matrix is copied or modified before the final exchange.
//! The limb base is `B = 2^Limb::BITS`.
//!
//! Reference: M. Bodrato, "A Strassen-like Matrix Multiplication Suited for
//! Squaring and Higher Power Computation", ISSAC 2010, pp. 273-280.

#![expect(
    unsafe_code,
    reason = "disjoint write guards reserve complete sum, difference, and product spans before kernels initialize them"
)]

use core::{cmp::Ordering, mem::swap};

use core_anafis::Limb;
#[cfg(not(target_pointer_width = "16"))]
use core_anafis::{Budgeted, Executor};

#[cfg(not(target_pointer_width = "16"))]
use crate::mul::{Ssa, TransformChoice};
use crate::{
    add::Addition,
    arch::ArchKernels,
    div::DivScratch,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch, HgcdMatrix};

impl HgcdMatrix {
    /// Right-multiplies by `rhs`, preserving both inputs until `next` is complete.
    /// Dense entries at the configured minimum use seven products; smaller
    /// entries retain paired products and zero-entry shortcuts.
    /// The four temporaries are disjoint reusable magnitude owners.
    pub fn multiply_right<D: GcdDispatch>(
        &mut self,
        rhs: &Self,
        next: &mut Self,
        temporaries: [&mut ScratchBuffer; 4],
        scratch: &mut DivScratch,
    ) {
        if rhs.is_identity() {
            return;
        }
        let dense = 'admission: {
            let mut left_maximum = 0;
            let mut right_maximum = 0;
            for (left_entry, right_entry) in [
                (&self.m00, &rhs.m00),
                (&self.m01, &rhs.m01),
                (&self.m10, &rhs.m10),
                (&self.m11, &rhs.m11),
            ] {
                let left_width = left_entry.len();
                if left_width < D::HGCD_MATRIX_STRASSEN_THRESHOLD {
                    break 'admission false;
                }
                let right_width = right_entry.len();
                if right_width < D::HGCD_MATRIX_STRASSEN_THRESHOLD {
                    break 'admission false;
                }
                left_maximum = left_maximum.max(left_width);
                right_maximum = right_maximum.max(right_width);
            }
            // Each combination is below 2*B^n. Reservations use at most
            // left_maximum+right_maximum+2 limbs, including both guards.
            // Preserve the ordinary path when that temporary cannot fit a
            // Rust allocation, even if the final matrix entries could fit.
            if left_maximum
                .checked_add(right_maximum)
                .and_then(|width| width.checked_add(2))
                .and_then(|width| width.checked_mul(size_of::<Limb>()))
                .is_none_or(|bytes| bytes > isize::MAX.unsigned_abs())
            {
                break 'admission false;
            }
            // Transform products keep the paired path, which can share
            // one operand's forward transform between two outputs.
            !D::mul_is_transform(left_maximum, right_maximum)
        };
        if dense {
            seven_product::<D>(self, rhs, next, temporaries, scratch);
        } else {
            let [product_a, product_b, _, _] = temporaries;
            Gcd::assign_product_pair::<D>(
                &mut next.m00,
                &mut next.m10,
                &self.m00,
                &self.m10,
                &rhs.m00,
                scratch,
            );
            Gcd::assign_product_pair::<D>(
                product_a, product_b, &self.m01, &self.m11, &rhs.m10, scratch,
            );
            Addition::add_assign_limbs(&mut next.m00, product_a);
            Addition::add_assign_limbs(&mut next.m10, product_b);
            Gcd::assign_product_pair::<D>(
                &mut next.m01,
                &mut next.m11,
                &self.m00,
                &self.m10,
                &rhs.m01,
                scratch,
            );
            Gcd::assign_product_pair::<D>(
                product_a, product_b, &self.m01, &self.m11, &rhs.m11, scratch,
            );
            Addition::add_assign_limbs(&mut next.m01, product_a);
            Addition::add_assign_limbs(&mut next.m11, product_b);
        }
        next.positive_det = self.positive_det == rhs.positive_det;
        swap(self, next);
    }
}

/// Computes the seven bilinear products while retaining signed magnitudes.
/// With `N=left_width+right_width`, all intermediates are below 16*B^N
/// in magnitude. Since B>=2^16, one result guard limb suffices.
fn seven_product<D: GcdDispatch>(
    left: &HgcdMatrix,
    right: &HgcdMatrix,
    next: &mut HgcdMatrix,
    temporaries: [&mut ScratchBuffer; 4],
    scratch: &mut DivScratch,
) {
    let HgcdMatrix {
        m00: a00,
        m01: a01,
        m10: a10,
        m11: a11,
        ..
    } = left;
    let HgcdMatrix {
        m00: b00,
        m01: b01,
        m10: b10,
        m11: b11,
        ..
    } = right;
    let HgcdMatrix {
        m00: c00,
        m01: c01,
        m10: c10,
        m11: c11,
        ..
    } = next;
    let [s0, t0, u0, u1] = temporaries;

    // S2=a11-a10, S3=a01+S2, S4=S3-a00; T2=b11-b10.
    let s2_negative = assign_signed_sum(c11, a11, false, a10, true);
    let s3_negative = assign_signed_sum(c01, a01, false, c11, s2_negative);
    let s4_negative = assign_signed_sum(s0, c01, s3_negative, a00, true);
    let t2_negative = assign_signed_sum(t0, b11, false, b10, true);

    // P5=a01*b10 and P0=a00*b00 give the complete first output.
    Gcd::assign_product::<D>(u0, a01, b10, scratch);
    Gcd::assign_product::<D>(u1, a00, b00, scratch);
    swap(c00, u1);
    Addition::add_assign_limbs(c00, u0);

    // P2=S2*T2; T3=b01+T2; T=P3+P5 with P3=S3*T3.
    Gcd::assign_product::<D>(c10, c11, t0, scratch);
    let p2_negative = s2_negative ^ t2_negative;
    let t3_negative = assign_signed_sum(u1, b01, false, t0, t2_negative);
    swap(t0, u1);
    Gcd::assign_product::<D>(c11, c01, t0, scratch);
    let combined_negative = assign_signed_sum(u1, c11, s3_negative ^ t3_negative, u0, false);
    swap(c11, u1);

    // U=T-P2 and P4=S4*b01 give C01=U-P4=a00*b01+a01*b11.
    let correction_negative = assign_signed_sum(u0, c11, combined_negative, c10, !p2_negative);
    Gcd::assign_product::<D>(c01, s0, b01, scratch);
    let c01_negative = assign_signed_sum(u1, u0, correction_negative, c01, !s4_negative);
    debug_assert!(!c01_negative, "matrix product entry is nonnegative");
    swap(c01, u1);

    // P6=a10*T4, T4=T3-b00; P1=(a01+a11)*(b01+b11).
    let t4_negative = assign_signed_sum(u1, t0, t3_negative, b00, true);
    swap(t0, u1);
    Gcd::assign_product::<D>(s0, a10, t0, scratch);
    let _ = assign_signed_sum(u1, a01, false, a11, false);
    let _ = assign_signed_sum(t0, b01, false, b11, false);
    Gcd::assign_product::<D>(c10, u1, t0, scratch);

    // C11=P1-U and C10=P1-T-P6 are the remaining nonnegative entries.
    // The exchange retains T in u1 until the final subtraction consumes it.
    let c11_negative = assign_signed_sum(u1, c10, false, u0, !correction_negative);
    debug_assert!(!c11_negative, "matrix product entry is nonnegative");
    swap(c11, u1);
    let difference_negative = assign_signed_sum(u0, c10, false, u1, !combined_negative);
    let c10_negative = assign_signed_sum(c10, u0, difference_negative, s0, !t4_negative);
    debug_assert!(!c10_negative, "matrix product entry is nonnegative");
}

impl Gcd {
    /// Writes two products sharing `low`, fusing the forward SSA transform of
    /// `low` when both products select SSA with compatible geometry and
    /// avoiding zero-fill on non-SSA paths.
    pub fn assign_product_pair<D: GcdDispatch>(
        out_a: &mut ScratchBuffer,
        out_b: &mut ScratchBuffer,
        m_a: &[Limb],
        m_b: &[Limb],
        low: &[Limb],
        scratch: &mut DivScratch,
    ) {
        let low_len = Addition::normalized_len(low);
        if low_len == 0 || (m_a.is_empty() && m_b.is_empty()) {
            out_a.clear();
            out_b.clear();
            return;
        }
        // SAFETY: `low_len <= low.len()`.
        let active_low = unsafe { low.get_unchecked(..low_len) };
        if m_a.is_empty() || m_b.is_empty() {
            let (zeroed, live, entry) = if m_a.is_empty() {
                (out_a, out_b, m_b)
            } else {
                (out_b, out_a, m_a)
            };
            zeroed.clear();
            Self::assign_product::<D>(live, entry, active_low, scratch);
            return;
        }

        #[cfg(not(target_pointer_width = "16"))]
        {
            let a_len = m_a.len();
            let b_len = m_b.len();
            if a_len >= D::KARATSUBA_THRESHOLD
                && b_len >= D::KARATSUBA_THRESHOLD
                && low_len >= D::KARATSUBA_THRESHOLD
                && D::mul_uses_ssa(a_len, low_len)
                && D::mul_uses_ssa(b_len, low_len)
            {
                let mut fused_ok = false;
                Budgeted::resolve(|executor| {
                    if let Some(needed) = Ssa::mul_two_by_one_scratch_len_for_parallelism::<D>(
                        a_len,
                        b_len,
                        low_len,
                        executor.budget().get(),
                    ) && needed > 0
                    {
                        // SAFETY: each Limb slice spans <= isize::MAX bytes, so summed limb counts fit usize.
                        let (prod_len_a, prod_len_b) =
                            unsafe { (a_len.unchecked_add(low_len), b_len.unchecked_add(low_len)) };
                        let dst_a = out_a.prepare_zeroed(prod_len_a);
                        let dst_b = out_b.prepare_zeroed(prod_len_b);
                        let work = scratch.mul_scratch.prepare(needed);
                        fused_ok = Ssa::try_mul_two_by_one_with_executor::<D, _>(
                            dst_a,
                            dst_b,
                            m_a,
                            m_b,
                            active_low,
                            TransformChoice::PLANNED,
                            work,
                            executor,
                        );
                    }
                });
                if fused_ok {
                    out_a.normalize();
                    out_b.normalize();
                    return;
                }
            }
        }

        Self::assign_product::<D>(out_a, m_a, active_low, scratch);
        Self::assign_product::<D>(out_b, m_b, active_low, scratch);
    }

    /// Initializes the normalized product `left * right` directly in retained
    /// scratch storage without zero-filling output memory.
    pub fn assign_product<D: GcdDispatch>(
        out: &mut ScratchBuffer,
        left: &[Limb],
        right: &[Limb],
        scratch: &mut DivScratch,
    ) {
        if left.is_empty() || right.is_empty() {
            out.clear();
            return;
        }
        // SAFETY: both materialized Limb slices occupy at most isize::MAX bytes,
        // with at least two bytes per limb; their limb-count sum fits usize.
        let width = unsafe { left.len().unchecked_add(right.len()) };
        let dst = out.prepare_write(width);
        // SAFETY: both nonempty sources are initialized and disjoint from the
        // exclusive output slice. It reserves their complete product width, which
        // the multiplication kernel initializes before commit_len exposes it.
        unsafe {
            let _ =
                D::mul_nonempty_distinct_into_uninit(left, right, dst, &mut scratch.mul_scratch);
            out.commit_len(width);
        }
        out.normalize();
    }
}

/// Writes a signed sum's magnitude and returns its canonical negative flag.
/// A sign flag on a zero input does not change its mathematical value.
fn assign_signed_sum(
    out: &mut ScratchBuffer,
    left: &[Limb],
    left_negative: bool,
    right: &[Limb],
    right_negative: bool,
) -> bool {
    if left_negative == right_negative {
        assign_magnitudes::<false>(out, left, right);
        return left_negative && !out.is_empty();
    }
    match Addition::cmp_limbs(left, right) {
        Ordering::Less => {
            assign_magnitudes::<true>(out, right, left);
            right_negative
        }
        Ordering::Equal => {
            out.clear();
            false
        }
        Ordering::Greater => {
            assign_magnitudes::<true>(out, left, right);
            left_negative
        }
    }
}

/// Initializes an unsigned sum or a nonnegative difference in one limb pass.
/// Subtraction callers supply left>=right; addition may exchange its sources.
fn assign_magnitudes<const SUBTRACT: bool>(out: &mut ScratchBuffer, left: &[Limb], right: &[Limb]) {
    if left.is_empty() {
        out.copy_from_limbs(right);
        return;
    }
    if right.is_empty() {
        out.copy_from_limbs(left);
        return;
    }
    let (longer, shorter) = if !SUBTRACT && right.len() > left.len() {
        (right, left)
    } else {
        (left, right)
    };
    let width = longer.len();
    let common = shorter.len();
    let capacity = if SUBTRACT {
        width
    } else {
        // SAFETY: a materialized Limb slice occupies at most isize::MAX bytes,
        // with at least two bytes per limb; one additional guard fits usize.
        unsafe { width.unchecked_add(1) }
    };
    let dst = out.prepare_write(capacity).as_mut_ptr().cast::<Limb>();
    // SAFETY: both inputs are initialized, nonempty Limb slices; their pointers
    // and the prepared output are Limb-aligned and disjoint. Source ordering gives
    // common <= width; the common kernel and tail copy initialize 0..width, and
    // addition writes its carry guard before commit_len exposes the span.
    unsafe {
        let tail = width.unchecked_sub(common);
        if SUBTRACT {
            let borrow =
                ArchKernels::sub_limbs_3_unchecked(dst, longer.as_ptr(), shorter.as_ptr(), common);
            let tail_borrow = Addition::copy_tail_with_borrow(
                dst.add(common),
                longer.as_ptr().add(common),
                tail,
                borrow,
            );
            debug_assert_eq!(
                tail_borrow, 0,
                "ordered magnitude subtraction is nonnegative"
            );
        } else {
            let carry =
                ArchKernels::add_limbs_3_unchecked(dst, longer.as_ptr(), shorter.as_ptr(), common);
            let tail_carry = Addition::copy_tail_with_carry(
                dst.add(common),
                longer.as_ptr().add(common),
                tail,
                carry,
            );
            *dst.add(width) = tail_carry;
        }
        out.commit_len(capacity);
    }
    out.normalize();
}
