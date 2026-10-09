//! Fermat residue classification, normalization, and fused limb arithmetic.

#![expect(
    unsafe_code,
    reason = "Admitted positive aligned rings and complete initialized coefficients bound data and guard access and exact carry corrections"
)]

use core::num::NonZeroUsize;

use core_anafis::{LIMB_BITS, Limb};

use super::SsaCarry;

/// A canonical Fermat residue's relation to the two multiplicative special
/// cases that every product path short-circuits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residue {
    /// The additive identity: every data limb and the guard limb are zero.
    Zero,
    /// The residue `-1 == 2^n`: every data limb is zero and the guard is one.
    NegOne,
    /// Anything else, including a non-canonical guard above one.
    Ordinary,
}

/// Namespace for arithmetic in the Fermat ring `Z/(2^mod_bits + 1)`.
///
/// The whole `ring` folder contributes to this one namespace: [`arith`](self)
/// supplies the slot widths and the add/subtract/negate/normalize family,
/// [`scale`](super::scale) fixed-exponent doubling/halving and half-ring
/// factors, [`shift`](super::shift) in-place multiplications by powers of two,
/// and [`shift_from`](super::shift_from) their out-of-place form.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SsaRing;

impl SsaRing {
    /// Classifies a canonical residue with a single pass over its data limbs.
    ///
    /// Zero and `-1` have zero data and differ only in their guard.
    ///
    /// # Safety
    /// `ml` is the positive data width of the admitted ring; `coeff.len() > ml`.
    #[expect(
        clippy::inline_always,
        reason = "single-pass classification on the hot pointwise path"
    )]
    #[inline(always)]
    pub unsafe fn classify_residue(coeff: &[Limb], ml: usize) -> Residue {
        // Either special residue requires every data limb to be zero.
        // SAFETY: caller guarantees coeff.len() > ml >= 1.
        if unsafe { *coeff.get_unchecked(0) } != 0 {
            return Residue::Ordinary;
        }
        // SAFETY: ml < coeff.len() as guaranteed by the caller.
        let guard = unsafe { *coeff.get_unchecked(ml) };
        if guard > 1 {
            return Residue::Ordinary;
        }
        // SAFETY: caller guarantees coeff.len() > ml, so 1..ml is in range.
        let data_zero = unsafe { coeff.get_unchecked(1..ml) }
            .iter()
            .all(|l| *l == 0);
        if !data_zero {
            return Residue::Ordinary;
        }
        if guard == 0 {
            Residue::Zero
        } else {
            Residue::NegOne
        }
    }

    /// Replaces `sum` and `difference` with `(sum + source, sum - source)` modulo
    /// `2^n + 1` in one fused data-limb pass.
    ///
    /// Inputs and outputs are semi-normalized: the guard limb is at most one, but
    /// a guard of one may accompany nonzero data limbs. Writing a slot as
    /// `low + guard * 2^n`, its ring value is `low - guard`; the post-kernel
    /// corrections below reduce the signed guard coefficient to `{0, 1}` without
    /// scanning or fully canonicalizing the data limbs.
    ///
    /// # Safety
    /// - The ring is positive and limb-aligned; both input guards are at most one.
    /// - Both slices and `source` cover at least `coeff_limbs(mod_bits)` limbs.
    /// - `sum` and `difference` have disjoint active spans.
    /// - `source` is disjoint from `sum` and is either disjoint from `difference`
    ///   or points to the exact same span.
    pub unsafe fn add_sub(
        sum: &mut [Limb],
        difference: *mut [Limb],
        source: *const Limb,
        mod_bits: usize,
        add_sub_kernel: unsafe fn(*mut Limb, *mut Limb, *const Limb, usize) -> (Limb, Limb),
    ) {
        let ml = Self::mod_limbs(mod_bits);
        // SAFETY: mod_bits/LIMB_BITS+1 <= usize::MAX/LIMB_BITS+1 fits usize.
        let cl = unsafe { ml.unchecked_add(1) };
        // SAFETY: ml < cl and the caller provides the complete coefficient spans.
        let sum_guard = unsafe { *sum.get_unchecked(ml) };
        // SAFETY: source covers cl limbs, so its guard is readable before the
        // permitted exact difference/source alias is overwritten by the kernel.
        let source_guard = unsafe { *source.add(ml) };
        debug_assert!(sum_guard <= 1, "a semi-normalized sum guard is at most one");
        debug_assert!(
            source_guard <= 1,
            "a semi-normalized source guard is at most one"
        );

        // SAFETY: the caller guarantees the ml-limb data spans and permitted exact
        // difference/source alias. Architecture selection remains in arch/.
        let (carry, borrow) =
            unsafe { add_sub_kernel(sum.as_mut_ptr(), difference.cast::<Limb>(), source, ml) };
        debug_assert!(
            carry <= 1 && borrow <= 1,
            "limb kernels return one-bit flags"
        );

        // SAFETY: sum covers cl limbs; guards and carry are bits (sum <= 3).
        unsafe {
            reduce_sum_guard(sum, ml, cl, sum_guard, source_guard, carry);
        }

        // SAFETY: after add_sub_kernel finishes, `source` is never accessed again.
        // Converting raw slice pointer `difference` to `&mut [Limb]` exclusively
        // borrows the buffer for post-kernel guard reduction.
        let difference = unsafe { &mut *difference };
        // SAFETY: difference covers cl limbs; guards and borrow are bits.
        unsafe {
            reduce_diff_guard(difference, ml, cl, sum_guard, source_guard, borrow);
        }

        debug_assert!(
            // SAFETY: both guard indices are within their caller-provided spans.
            unsafe { *sum.get_unchecked(ml) } <= 1,
            "semi-normalized Fermat sum guard is at most one"
        );
        debug_assert!(
            // SAFETY: the same coefficient-width proof applies to difference.
            unsafe { *difference.get_unchecked(ml) } <= 1,
            "semi-normalized Fermat difference guard is at most one"
        );
    }

    /// Computes `dst = -dst mod (2^n + 1)` in-place.
    ///
    /// For `B = 2^n`, data value `L`, and guard `g`, the ring value is
    /// `L - g`. Complementing the data and adding `g + 2` forms
    /// `T = B + 1 + g - L`, which is congruent to its negation. The carry
    /// dependency ends at the first nonzero upper input limb; all remaining
    /// limbs require only independent complements.
    ///
    /// # Safety
    /// `mod_bits` is positive and limb-aligned. `dst` contains at least
    /// `coeff_limbs(mod_bits)` limbs and is semi-normalized (guard at most one).
    pub unsafe fn negate(dst: &mut [Limb], mod_bits: usize) {
        let ml = Self::mod_limbs(mod_bits);
        // SAFETY: 0 < ml < dst.len(); the split exclusively partitions the
        // initialized data from the guard and any unused destination suffix.
        let (data, high) = unsafe { dst.split_at_mut_unchecked(ml) };
        // SAFETY: the positive ring width gives at least one data limb.
        let (first, tail) = unsafe { data.split_first_mut().unwrap_unchecked() };
        // SAFETY: the complete coefficient includes high[0], its guard.
        let guard = unsafe { high.get_unchecked_mut(0) };
        debug_assert!(*guard <= 1, "a semi-normalized Fermat guard is at most one");
        // SAFETY: the semi-normalized guard is <=1, so guard+2<=3.
        let adjustment = unsafe { guard.unchecked_add(2) };
        let (low, mut carry) = (!*first).overflowing_add(adjustment);

        let mut remaining = tail.iter_mut();
        if carry {
            for limb in remaining.by_ref() {
                let (sum, escaped) = (!*limb).overflowing_add(1);
                *limb = sum;
                carry = escaped;
                if !carry {
                    break;
                }
            }
        }
        for limb in remaining {
            *limb = !*limb;
        }
        // 2 <= T <= B+2, so an escaped carry leaves data in {0,1,2}.
        // Zero data denotes B; otherwise subtract B+1 from this small value.
        let carry_digit = Limb::from(carry);
        let correction = carry_digit & Limb::from(low != 0);
        // SAFETY: correction is zero or one; a value of one requires low>0.
        *first = unsafe { low.unchecked_sub(correction) };
        *guard = carry_digit ^ correction;
    }

    /// Canonicalizes `dst` in `[0, 2^n]` and returns whether it represents `-1`.
    ///
    /// Reduces modulo `2^n + 1` if the value has overflowed or underflowed.
    ///
    /// # Safety
    /// `mod_bits` is positive and limb-aligned; `dst.len() >= coeff_limbs(mod_bits)`.
    pub unsafe fn normalize(dst: &mut [Limb], mod_bits: usize) -> bool {
        let ml = Self::mod_limbs(mod_bits);
        // Writing the coefficient as guard*2^n + low and using 2^n = -1 shows
        // that its residue is exactly low - guard. Since guard is one limb and low
        // is nonnegative, one modulus correction is sufficient after underflow.
        // SAFETY: ml < coeff_limbs(mod_bits) <= dst.len().
        let guard = unsafe { *dst.get_unchecked(ml) };
        if guard == 0 {
            return false;
        }
        // SAFETY: ml < coeff_limbs(mod_bits) <= dst.len().
        unsafe {
            *dst.get_unchecked_mut(ml) = 0;
        }
        // SAFETY: mod_bits is a positive multiple of LIMB_BITS, so ml is nonzero.
        let escaped =
            SsaCarry::sub_limb_in_place(unsafe { dst.get_unchecked_mut(..ml) }, guard) != 0;
        if escaped {
            // low - guard was negative. The wrapped subtraction already supplied
            // 2^n; add the remaining +1 from the modulus. Only a full carry is
            // represented by the guard value 2^n = -1.
            // SAFETY: caller guarantees dst has cl > ml limbs.
            return unsafe { SsaCarry::correct_wrapped_shift_difference(dst, ml) };
        }
        false
    }

    /// Computes `dst = dst + source` modulo `2^n + 1`, in place.
    ///
    /// # Safety
    /// Both disjoint slices contain a complete semi-normalized coefficient
    /// for the positive, limb-aligned ring width, with guards at most one.
    pub unsafe fn add_in_place(dst: &mut [Limb], source: &[Limb], mod_bits: usize) {
        let ml = Self::mod_limbs(mod_bits);
        // SAFETY: ml <= usize::MAX / LIMB_BITS, so adding the guard fits.
        let cl = unsafe { ml.unchecked_add(1) };
        // SAFETY: both complete coefficients include the guard at ml and at
        // least one data limb; the disjoint data spans have identical widths.
        let (left_guard, right_guard, carry) = unsafe {
            (
                *dst.get_unchecked(ml),
                *source.get_unchecked(ml),
                SsaCarry::add_full_in_place(
                    dst.get_unchecked_mut(..ml),
                    source.get_unchecked(..ml),
                ),
            )
        };
        debug_assert!(
            left_guard <= 1 && right_guard <= 1,
            "semi-normalized addition guards are at most one"
        );
        // SAFETY: dst covers cl limbs; guards and carry are bits.
        unsafe {
            reduce_sum_guard(dst, ml, cl, left_guard, right_guard, carry);
        }
    }

    /// Computes `dst = dst - source` modulo `2^n + 1`, in place.
    ///
    /// # Safety
    /// - Both slices cover at least `coeff_limbs(mod_bits)` limbs.
    /// - `source` is disjoint from `dst`.
    pub unsafe fn sub_in_place(dst: &mut [Limb], source: &[Limb], mod_bits: usize) {
        let ml = Self::mod_limbs(mod_bits);
        // SAFETY: ml <= usize::MAX / LIMB_BITS, so adding the guard fits.
        let cl = unsafe { ml.unchecked_add(1) };
        // SAFETY: both complete coefficients include the guard at ml and ml data limbs.
        let (dst_guard, source_guard, borrow) = unsafe {
            (
                *dst.get_unchecked(ml),
                *source.get_unchecked(ml),
                SsaCarry::sub_full_in_place(
                    dst.get_unchecked_mut(..ml),
                    source.get_unchecked(..ml),
                ),
            )
        };
        debug_assert!(
            dst_guard <= 1 && source_guard <= 1,
            "semi-normalized guards are at most one"
        );
        // SAFETY: dst covers cl limbs; guards and borrow are bits.
        unsafe {
            reduce_diff_guard(dst, ml, cl, dst_guard, source_guard, borrow);
        }
    }

    /// Number of data limbs in a Fermat ring element, excluding the guard limb.
    #[expect(
        clippy::inline_always,
        reason = "single-instruction division constant folded on every call site"
    )]
    #[inline(always)]
    pub const fn mod_limbs(mod_bits: usize) -> usize {
        mod_bits.div_euclid(LIMB_BITS)
    }

    /// Total slot width for a ring element: [`Self::mod_limbs`] plus the guard limb
    /// accommodating `2^n`, which needs `n + 1` significant bits.
    #[expect(
        clippy::inline_always,
        reason = "constant-folded slot width used on every coefficient access"
    )]
    #[inline(always)]
    pub const fn coeff_limbs(mod_bits: usize) -> NonZeroUsize {
        // SAFETY: LIMB_BITS>=16 bounds the quotient by usize::MAX/16;
        // adding its guard cannot overflow and makes the slot positive on
        // every pointer width, including a zero-data sizing request.
        unsafe { NonZeroUsize::new_unchecked(mod_bits.div_euclid(LIMB_BITS).unchecked_add(1)) }
    }

    /// Computes `dst = 0 - src mod B^N` directly without pre-zeroing `dst`.
    ///
    /// Returns `true` iff subtraction borrowed (i.e. `src` has a nonzero limb).
    #[inline]
    pub fn neg_slice_into(dst: &mut [Limb], src: &[Limb]) -> bool {
        debug_assert_eq!(
            dst.len(),
            src.len(),
            "negation spans must cover the same limb count"
        );
        let mut digits = dst.iter_mut().zip(src);
        let mut borrowed = false;
        for (destination, &source) in digits.by_ref() {
            *destination = source.wrapping_neg();
            if source != 0 {
                borrowed = true;
                break;
            }
        }
        for (destination, &source) in digits {
            *destination = !source;
        }
        borrowed
    }

    /// Computes `limbs = 0 - limbs mod B^N` in place.
    ///
    /// Returns `true` iff subtraction borrowed (i.e. `limbs` had a nonzero limb).
    #[inline]
    pub fn neg_slice_in_place(limbs: &mut [Limb]) -> bool {
        let mut digits = limbs.iter_mut();
        let mut borrowed = false;
        for limb in digits.by_ref() {
            let value = *limb;
            if value != 0 {
                *limb = value.wrapping_neg();
                borrowed = true;
                break;
            }
        }
        for limb in digits {
            *limb = !*limb;
        }
        borrowed
    }

    /// Reduces a shift amount modulo the ring's full period `2 * mod_bits`.
    #[inline]
    pub fn reduce_mod_period(x: usize, period: NonZeroUsize) -> usize {
        if period.is_power_of_two() {
            // SAFETY: NonZeroUsize carries the positive period from construction.
            x & unsafe { period.get().unchecked_sub(1) }
        } else {
            x % period
        }
    }
}

/// Reduces a semi-normalized Fermat sum guard `c = g_a + g_b + carry in 0..=3`
/// to `{0, 1}` by subtracting `max(c - 1, 0) * (2^n + 1)`.
///
/// # Safety
/// `dst` covers `cl = ml + 1 >= 2` limbs; `g_a`, `g_b`, and `carry` are bits.
#[expect(
    clippy::inline_always,
    reason = "shared guard adjustment inlines identically into add_sub and add_in_place"
)]
#[inline(always)]
unsafe fn reduce_sum_guard(
    dst: &mut [Limb],
    ml: usize,
    cl: usize,
    left_guard: Limb,
    right_guard: Limb,
    carry: Limb,
) {
    // SAFETY: input guards and data carry are bits, so their sum is <= 3.
    let combined = unsafe { left_guard.unchecked_add(right_guard).unchecked_add(carry) };
    let adjustment = combined.saturating_sub(1);
    // SAFETY: ml < cl <= dst.len() and ml >= 1.
    unsafe {
        *dst.get_unchecked_mut(ml) = Limb::from(combined != 0);
        let (low, borrow) = (*dst.get_unchecked(0)).overflowing_sub(adjustment);
        *dst.get_unchecked_mut(0) = low;
        if borrow {
            let _ = SsaCarry::propagate_borrow(dst.get_unchecked_mut(1..cl));
        }
    }
}

/// Reduces a semi-normalized Fermat difference guard `c = g_a - g_b - borrow`
/// in `{-2, -1, 0, 1}` to `{0, 1}` by adding `max(-c, 0) * (2^n + 1)`.
///
/// # Safety
/// `dst` covers `cl = ml + 1 >= 2` limbs; `g_a`, `g_b`, and `borrow` are bits.
#[expect(
    clippy::inline_always,
    reason = "shared guard adjustment inlines identically into add_sub and sub_in_place"
)]
#[inline(always)]
unsafe fn reduce_diff_guard(
    dst: &mut [Limb],
    ml: usize,
    cl: usize,
    dst_guard: Limb,
    source_guard: Limb,
    borrow: Limb,
) {
    let coefficient = dst_guard.wrapping_sub(source_guard).wrapping_sub(borrow);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "The native-width two's-complement coefficient is -2, -1, 0, or 1; its arithmetic sign shift reinterprets exactly as a zero or all-ones limb mask on 16/32/64 bits"
    )]
    let negative_mask = ((coefficient as isize) >> (Limb::BITS - 1)) as Limb;
    let adjustment = coefficient.wrapping_neg() & negative_mask;
    // SAFETY: ml < cl <= dst.len() and ml >= 1.
    unsafe {
        *dst.get_unchecked_mut(ml) = coefficient.wrapping_add(adjustment);
        let (low, carry) = (*dst.get_unchecked(0)).overflowing_add(adjustment);
        *dst.get_unchecked_mut(0) = low;
        if carry {
            let _ = SsaCarry::propagate_carry(dst.get_unchecked_mut(1..cl));
        }
    }
}
