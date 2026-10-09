//! Half-precision reciprocal division with an exact middle product.
//!
//! Let a=D/B^n in [1/2,1), b=U/B^(n+q)<a, t=q+1 and
//! m=ceil(t/2)+1. A lower reciprocal W of B^m/a gives
//! Z=floor(floor(b*B^m)*W/B^m), with 0<=b*B^m/a-Z<4.
//!
//! Round a*B^t upward to A with error at most one and set F=floor(b*B^t).
//! The residual R=F-floor(A*Z/B^m) is nonnegative: A*W<=B^(t+m)+W,
//! so A*Z<H*B^t+B^m for H=floor(b*B^m). Thus
//! floor(A*Z/B^m)<=H*B^(t-m)<=F. Moreover R<4a*B^(t-m)+1.
//! Only k=t-m+1 middle limbs are needed to reconstruct R modulo B^k.
//!
//! Refinement S=Z*B^(t-m)+floor(R*W/B^m) has error in (-6,2).
//! Subtracting two gives a lower scaled quotient L with
//! 0<=B*U/D-L<8. Its low digit certifies the integer quotient unless
//! adding seven could carry; an ambiguous quotient needs at most one increment.
//!
//! Reference: A. H. Karp and P. Markstein, "High-Precision Division and
//! Square Root", ACM TOMS 23(4), 561–589, 1997. DOI: 10.1145/279232.279237.

#![expect(
    unsafe_code,
    reason = "normalized quotient widths bound middle-product intervals, initialized scratch prefixes and disjoint raw output spans"
)]

use core::{
    cmp::Ordering,
    num::NonZeroUsize,
    ptr::{copy, copy_nonoverlapping, write_bytes},
    slice::from_raw_parts_mut,
};

use core_anafis::Limb;

use crate::{
    add::Addition,
    arch::ArchKernels,
    mul::{HighProduct, LowProduct},
    scratch::LimbSink,
};

use super::{DivDispatch, DivScratch, Division};

/// Positive precisions satisfying `t=q+1`, `m=ceil(t/2)+1`, and `k=t-m+1`.
#[derive(Clone, Copy, Debug)]
struct KarpPrecision {
    working: NonZeroUsize,
    half: NonZeroUsize,
    middle: NonZeroUsize,
}

/// A zero integer quotient or a lower quotient carrying its low certification digit.
#[derive(Clone, Copy, Debug)]
enum RefinedQuotient {
    Zero,
    Guarded {
        low: Limb,
        quotient_start: NonZeroUsize,
    },
}

impl Division {
    /// Divides one normalized block and writes its exact remainder.
    ///
    /// # Safety
    /// The divisor has n normalized initialized limbs. The dividend has n+q
    /// initialized limbs, with 5<=q<=n and U<D*B^q. Inputs and scratch have
    /// disjoint owners. With quotient output, `quo` supplies q aligned writable
    /// limbs disjoint from all inputs and scratch; otherwise it is unused.
    /// The exact residue replaces the low n dividend limbs. With
    /// `WRITE_QUOTIENT=false`, no quotient pointer is read or written.
    pub unsafe fn karp_markstein<D: DivDispatch, const WRITE_QUOTIENT: bool>(
        num: &mut [Limb],
        den: &[Limb],
        quo: *mut Limb,
        scratch: &mut DivScratch,
    ) {
        let n = den.len();
        // SAFETY: n+q is a materialized span with 5<=q<=n. Thus q+2<=n+q
        // bounds t+1 and both smaller precisions on all pointer widths. The
        // precisions satisfy 0<k<m<n and 2m>=t+2.
        let (q, precision) = unsafe {
            let q = num.len().unchecked_sub(n);
            let working = q.unchecked_add(1);
            let half = working.div_ceil(2).unchecked_add(1);
            let middle = working.unchecked_sub(half).unchecked_add(1);
            (
                q,
                KarpPrecision {
                    working: NonZeroUsize::new_unchecked(working),
                    half: NonZeroUsize::new_unchecked(half),
                    middle: NonZeroUsize::new_unchecked(middle),
                },
            )
        };
        debug_assert!(q >= 5 && q <= n, "Karp quotient width must lie in 5..=n");
        let m = precision.half.get();
        let (reciprocal, has_guard) = Self::newton_block_reciprocal::<D, false>(den, m, scratch);
        debug_assert!(has_guard, "m<n supplies a reciprocal guard");
        // SAFETY: m<n makes the builder retain one low guard before its m+1
        // initialized reciprocal digits. The high dividend prefix has m digits;
        // H*W<B^(2m) proves the quotient estimator's zero high guard.
        let inverse = unsafe {
            let inverse = reciprocal.as_slice().get_unchecked(1..);
            let high = num.get_unchecked(num.len().unchecked_sub(m)..);
            let _ = Self::newton_quotient_estimate::<D>(high, inverse, scratch);
            inverse
        };
        // SAFETY: the normalized block and derived positive widths establish
        // the middle interval. The estimator retains Z and its zero guard;
        // middle_residual preserves Z and constructs the bounded nonnegative R.
        let estimate = unsafe {
            middle_residual::<D>(num, den, precision, scratch);
            refine_estimate::<D>(precision, inverse, scratch)
        };
        scratch.dummy_rem = reciprocal;
        let RefinedQuotient::Guarded {
            low: guard,
            quotient_start,
        } = estimate
        else {
            if WRITE_QUOTIENT {
                // SAFETY: S<2 and its error bound prove U/D<8/B<1. The caller
                // supplies exactly q writable output digits disjoint from num.
                unsafe {
                    write_bytes(quo, 0, q);
                }
            }
            return;
        };
        let estimate_start = quotient_start.get();
        let remainder = Self::newton_remainder::<D, false>(num, den, estimate_start, scratch);
        if guard > Limb::MAX - 7 && !remainder.is_empty() {
            // SAFETY: a nonempty residue has at least n initialized limbs.
            // Cyclic zero is the only shorter encoding; any extra high digit
            // is at most one because U-Q0*D<2D.
            let (digits, higher) = unsafe { remainder.split_at_mut_unchecked(n) };
            let upper = higher.first().copied().unwrap_or(0);
            if upper != 0 || Addition::cmp_limbs(digits, den) != Ordering::Less {
                if WRITE_QUOTIENT {
                    // SAFETY: the certificate locates q initialized quotient
                    // digits followed by their zero high output guard.
                    let quotient = unsafe { scratch.v_padded.get_unchecked_mut(estimate_start..) };
                    let carry = Addition::propagate_carry(quotient, 1);
                    debug_assert_eq!(carry, 0, "the corrected quotient fits q digits");
                }
                let borrow = Addition::sub_slice_in_place(digits, den);
                debug_assert_eq!(upper, borrow, "one correction leaves no high residue");
                debug_assert!(
                    Addition::cmp_limbs(digits, den) == Ordering::Less,
                    "the guard bounds the quotient deficit by one"
                );
            }
        }
        if WRITE_QUOTIENT {
            // SAFETY: the initialized suffix after the low guard contains q
            // exact quotient digits followed by its zero high guard. The caller
            // reserves q aligned disjoint output digits, all initialized here.
            unsafe {
                copy_nonoverlapping(scratch.v_padded.as_ptr().add(estimate_start), quo, q);
            }
        }
    }
}

/// Forms `F-floor(A*Z/B^m)` through its k-limb middle interval.
///
/// # Safety
/// The driver supplies its n+q normalized block and matching precisions.
/// `v_padded` retains m coarse digits Z and a zero high guard. All operand
/// and workspace owners are disjoint. Its reciprocal satisfies the lower bound.
unsafe fn middle_residual<D: DivDispatch>(
    num: &[Limb],
    den: &[Limb],
    precision: KarpPrecision,
    scratch: &mut DivScratch,
) {
    let n = den.len();
    let t = precision.working.get();
    let m = precision.half.get();
    let k = precision.middle.get();
    // SAFETY: t+1<=q+2<=n+q bounds this working width by the input span.
    let prefix_width = unsafe { t.unchecked_add(1) };
    scratch.newton_r_cur.reset_with_capacity(prefix_width);
    // SAFETY: reservation supplies t+1 aligned writable limbs disjoint from D.
    // The rounded or padded divisor and its carry initialize the full span.
    unsafe {
        let pointer = scratch.newton_r_cur.as_mut_ptr();
        if t <= n {
            copy_nonoverlapping(den.as_ptr().add(n.unchecked_sub(t)), pointer, t);
            let digits = from_raw_parts_mut(pointer, t);
            let carry = Addition::propagate_carry(digits, 1);
            pointer.add(t).write(carry);
        } else {
            // t=q+1 and q<=n force t=n+1: A=D*B needs one low zero.
            pointer.write(0);
            copy_nonoverlapping(den.as_ptr(), pointer.add(1), n);
            pointer.add(t).write(0);
        }
        scratch.newton_r_cur.set_len(prefix_width);
    }
    // SAFETY: the estimator initialized m coarse digits and a zero high guard.
    // A has t+1=m+k initialized digits, so both factor partitions exist.
    let (coarse, low_factor, high_factor) = unsafe {
        let end = scratch.v_padded.len().unchecked_sub(1);
        let coarse = scratch.v_padded.get_unchecked(end.unchecked_sub(m)..end);
        let (low, high) = scratch.newton_r_cur.split_at_unchecked(m);
        (coarse, low, high)
    };
    let high = HighProduct::mul::<D>(
        low_factor,
        coarse,
        m,
        &mut scratch.newton_p_buf,
        &mut scratch.newton_c_buf,
        &mut scratch.mul_scratch,
    );
    scratch.newton_c_buf.reset_with_capacity(k);
    // SAFETY: the high factor has k digits, coarse has m>k, and the output
    // reservation supplies k disjoint spare digits. The low-product kernel
    // initializes all of them before set_len exposes the middle interval.
    unsafe {
        LowProduct::mul::<D>(
            scratch
                .newton_c_buf
                .spare_capacity_mut()
                .get_unchecked_mut(..k),
            high_factor,
            coarse.get_unchecked(..k),
            k,
            &mut scratch.mul_scratch,
        );
        scratch.newton_c_buf.set_len(k);
    }
    // SAFETY: k<m and the high product has exactly m retained digits.
    let high_prefix = unsafe { high.get_unchecked(..k) };
    let _ = Addition::add_slice_in_place(&mut scratch.newton_c_buf, high_prefix);
    // A is consumed. R is nonnegative and below B^k, so subtraction modulo
    // B^k recovers it exactly; no omitted high product digit is needed.
    // SAFETY: the consumed A allocation has t+1>=k writable digits. The
    // dividend has the initialized k-digit F prefix after n-1. All three
    // owners are disjoint; the middle product has k initialized digits.
    unsafe {
        let _ = ArchKernels::sub_limbs_3_unchecked(
            scratch.newton_r_cur.as_mut_ptr(),
            num.as_ptr().add(n.unchecked_sub(1)),
            scratch.newton_c_buf.as_ptr(),
            k,
        );
    }
    // SAFETY: the rounded divisor initialized t+1>=k digits. Subtraction
    // rewrites its first k digits; the discarded suffix contains plain limbs.
    unsafe {
        scratch.newton_r_cur.set_len(k);
    }
    scratch.newton_r_cur.normalize();
}

/// Refines the coarse quotient and assembles its guarded lower result in place.
///
/// # Safety
/// The driver supplies matching precisions and the m+1-digit lower reciprocal.
/// `v_padded` retains Z and its zero guard, while `newton_r_cur` contains the
/// canonical R from `middle_residual`. Its bound is R<4a*B^(t-m)+1.
unsafe fn refine_estimate<D: DivDispatch>(
    precision: KarpPrecision,
    inverse: &[Limb],
    scratch: &mut DivScratch,
) -> RefinedQuotient {
    let m = precision.half.get();
    let correction_start = if scratch.newton_r_cur.is_empty() {
        scratch.newton_p_buf.clear();
        0
    } else {
        // W=B^m+W0 gives C=R+floor(R*W0/B^m). A shortened R can add one
        // carry digit; the high-product writer reserves a slot for it.
        // SAFETY: the reciprocal retains m low digits before its leading one.
        let low = unsafe { inverse.get_unchecked(..m) };
        let product = HighProduct::mul::<D>(
            &scratch.newton_r_cur,
            low,
            m,
            &mut scratch.newton_p_buf,
            &mut scratch.newton_c_buf,
            &mut scratch.mul_scratch,
        );
        let width = product.len();
        let carry = Addition::add_slice_in_place(product, &scratch.newton_r_cur);
        let initialized = scratch.newton_p_buf.len();
        // SAFETY: the writer reserves one slot after the initialized suffix.
        // Its carry is binary; appending it completes C before publication.
        unsafe {
            scratch
                .newton_p_buf
                .as_mut_ptr()
                .add(initialized)
                .write(carry);
            scratch.newton_p_buf.set_len(initialized.unchecked_add(1));
            initialized.unchecked_sub(width)
        }
    };
    // SAFETY: the correction is exact, Z remains in v_padded, and the
    // inherited precision relationships bound the shifted sum and its guard.
    unsafe { assemble_estimate(precision, correction_start, scratch) }
}

/// Reuses coarse-product headroom to assemble and bias the scaled quotient.
///
/// # Safety
/// The matching precision locates m coarse digits Z and a zero high guard in
/// `v_padded`. The initialized correction suffix after `correction_start` is C,
/// bounded by 4*B^(t-m)+2, and has at most one additional zero carry digit.
unsafe fn assemble_estimate(
    precision: KarpPrecision,
    correction_start: usize,
    scratch: &mut DivScratch,
) -> RefinedQuotient {
    let m = precision.half.get();
    let t = precision.working.get();
    // SAFETY: t>m and k=t-m+1 bound the low zero prefix by t. The estimator
    // still holds m coarse digits and their high guard. All widths fit num.
    let (offset, result_width, coarse_start) = unsafe {
        (
            t.unchecked_sub(m),
            t.unchecked_add(1),
            scratch.v_padded.len().unchecked_sub(m.unchecked_add(1)),
        )
    };
    let origin = if coarse_start >= offset {
        // Recursive high products retain enough low workspace before Z.
        // Keeping that location avoids shifting the complete coarse value.
        // SAFETY: the comparison bounds subtraction by the initialized prefix.
        unsafe { coarse_start.unchecked_sub(offset) }
    } else {
        let additional = result_width.saturating_sub(scratch.v_padded.len());
        scratch.v_padded.reserve(additional);
        // SAFETY: reservation preserves m coarse digits and supplies their
        // final t-digit shifted span. copy permits overlap within the owner.
        unsafe {
            let pointer = scratch.v_padded.as_mut_ptr();
            copy(pointer.add(coarse_start), pointer.add(offset), m);
        }
        0
    };
    // SAFETY: the correction high product initialized its retained suffix and
    // optional carry; an empty R leaves an empty initialized correction.
    let correction = unsafe { scratch.newton_p_buf.get_unchecked(correction_start..) };
    let copied = correction.len().min(offset);
    let upper = correction.get(offset).copied().unwrap_or(0);
    // C<4*B^offset+2 has at most one digit above the copied low prefix.
    // SAFETY: Z remains at origin+offset and its allocation supplies t+1
    // writable digits after origin. The disjoint correction copy, absent low
    // zeros and high zero initialize the complementary spans exactly once.
    unsafe {
        let pointer = scratch.v_padded.as_mut_ptr().add(origin);
        copy_nonoverlapping(correction.as_ptr(), pointer, copied);
        write_bytes(pointer.add(copied), 0, offset.unchecked_sub(copied));
        pointer.add(t).write(0);
        scratch.v_padded.set_len(origin.unchecked_add(result_width));
    }
    // SAFETY: offset<t, so the initialized coarse low digit and its suffix exist.
    let (low, higher) = unsafe {
        scratch
            .v_padded
            .get_unchecked_mut(origin.unchecked_add(offset)..)
            .split_first_mut()
            .unwrap_unchecked()
    };
    let (sum, carry) = low.overflowing_add(upper);
    *low = sum;
    let escaped = Addition::propagate_carry(higher, Limb::from(carry));
    debug_assert_eq!(escaped, 0, "S<B^t+2 fits its high guard");
    // Bias by two scaled units. A borrow from the full span proves S<2,
    // hence U/D<8/B<1. No remainder reconstruction is needed for that state.
    // SAFETY: result_width=t+1>1 supplies the initialized low digit and tail.
    let (first, tail) = unsafe {
        scratch
            .v_padded
            .get_unchecked_mut(origin..)
            .split_first_mut()
            .unwrap_unchecked()
    };
    let (biased, borrow) = first.overflowing_sub(2);
    *first = biased;
    if Addition::propagate_borrow(tail, Limb::from(borrow)) != 0 {
        return RefinedQuotient::Zero;
    }
    debug_assert_eq!(
        scratch.v_padded.last(),
        Some(&0),
        "the lower scaled quotient fits t digits"
    );
    // SAFETY: origin is an in-allocation offset before t+1 working digits.
    // Its positive successor starts the q-digit quotient after the low guard.
    let quotient_start = unsafe { NonZeroUsize::new_unchecked(origin.unchecked_add(1)) };
    RefinedQuotient::Guarded {
        low: biased,
        quotient_start,
    }
}
