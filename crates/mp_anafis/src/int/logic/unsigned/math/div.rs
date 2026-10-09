//! Division, remainder, and divisibility operations on [`InternalMpUint`].
//!
//! All multi-limb division tiers delegate to `mp_anafis_kernels::Division` via
//! [`MpDispatch`] and write directly into [`InternalMpUint`] through `LimbSink`.

#![expect(
    unsafe_code,
    reason = "Canonical scalar operands prove positive divisors, exact differences, and sub-limb shifts"
)]

use core::{
    cmp::Ordering,
    mem::replace,
    num::NonZeroUsize,
    ops::{Div, Rem},
};

use core_anafis::Limb;
use mp_anafis_kernels::{
    ArchKernels, DivScratch, Division, DivisionAttempt, QuotientAndRemainder, QuotientOnly,
    RemainderOnly,
};

use super::{InternalMpUint, MpDispatch};

impl InternalMpUint {
    /// Computes `ceil(self / rhs)` for a caller-validated nonzero divisor.
    #[inline]
    #[must_use]
    pub fn div_ceil(&self, rhs: &Self) -> Self {
        debug_assert!(
            !rhs.is_zero(),
            "internal ceiling division requires a nonzero divisor"
        );
        let (mut quotient, remainder) = self.div_rem(rhs);
        if !remainder.is_zero() {
            quotient.increment();
        }
        quotient
    }

    /// Computes quotient and remainder of `self / rhs` for nonzero `rhs`.
    #[must_use]
    pub fn div_rem(&self, rhs: &Self) -> (Self, Self) {
        debug_assert!(
            !rhs.is_zero(),
            "internal division requires a nonzero divisor"
        );
        let u_limbs = self.limbs();
        let v_limbs = rhs.limbs();
        if u_limbs.len() < v_limbs.len() {
            return (Self::zero(), self.clone());
        }
        if let [divisor] = v_limbs {
            if let [value] = u_limbs {
                if value < divisor {
                    return (Self::zero(), Self::from_limb(*value));
                }
                // SAFETY: `value >= divisor` makes the difference exact.
                let difference = unsafe { value.unchecked_sub(*divisor) };
                if difference < *divisor {
                    return (Self::one(), Self::from_limb(difference));
                }
                // SAFETY: a canonical scalar divisor is positive.
                let mask = unsafe { divisor.unchecked_sub(1) };
                if divisor & mask == 0 {
                    // SAFETY: a positive power of two has `trailing_zeros() < Limb::BITS`,
                    // and `difference >= divisor` proves `value >= 2 * divisor`.
                    let quotient = unsafe {
                        NonZeroUsize::new_unchecked(value.unchecked_shr(divisor.trailing_zeros()))
                    };
                    return (
                        Self::from_limb(quotient.get()),
                        Self::from_limb(*value & mask),
                    );
                }
                // SAFETY: positive divisor with zero high limb guarantees one-limb quotient.
                let (quotient, remainder) =
                    unsafe { ArchKernels::divrem_1_unchecked(*value, 0, *divisor) };
                return (Self::from_limb(quotient), Self::from_limb(remainder));
            }
            let mut quotient = Self::zero();
            let remainder =
                Division::div_rem_1::<MpDispatch, true>(u_limbs, *divisor, &mut quotient);
            return (quotient, Self::from_limb(remainder));
        }

        div_rem_multi_limb(u_limbs, v_limbs)
    }

    /// Computes only the quotient of `self / rhs` for nonzero `rhs`.
    #[must_use]
    pub fn div(&self, rhs: &Self) -> Self {
        debug_assert!(
            !rhs.is_zero(),
            "internal division requires a nonzero divisor"
        );
        let u_limbs = self.limbs();
        let v_limbs = rhs.limbs();
        if let [divisor] = v_limbs {
            if *divisor == 1 {
                return self.clone();
            }
            if u_limbs.len() <= 1 {
                let value = u_limbs.first().copied().unwrap_or(0);
                // SAFETY: a canonical scalar divisor is positive.
                let positive_divisor = unsafe { NonZeroUsize::new_unchecked(*divisor) };
                return Self::div_scalar(value, positive_divisor);
            }
            let mut quotient = Self::zero();
            let _ = Division::div_rem_1::<MpDispatch, true>(u_limbs, *divisor, &mut quotient);
            return quotient;
        }
        let mut quotient = Self::zero();
        if Division::truncated_quotient::<MpDispatch, false>(u_limbs, v_limbs, &mut quotient) {
            return quotient;
        }
        Division::div_unscratched::<MpDispatch>(u_limbs, v_limbs, &mut quotient);
        quotient
    }

    /// Computes only the remainder of `self % rhs` for nonzero `rhs`.
    #[must_use]
    pub fn rem(&self, rhs: &Self) -> Self {
        debug_assert!(
            !rhs.is_zero(),
            "internal division requires a nonzero divisor"
        );
        let u_limbs = self.limbs();
        let v_limbs = rhs.limbs();
        if let [divisor] = v_limbs {
            if *divisor == 1 {
                return Self::zero();
            }
            if u_limbs.len() <= 1 {
                let value = u_limbs.first().copied().unwrap_or(0);
                if value < *divisor {
                    return Self::from_limb(value);
                }
                // SAFETY: `value >= divisor` makes the difference exact.
                let difference = unsafe { value.unchecked_sub(*divisor) };
                if difference < *divisor {
                    return Self::from_limb(difference);
                }
                // SAFETY: a canonical scalar divisor is positive.
                let positive_divisor = unsafe { NonZeroUsize::new_unchecked(*divisor) };
                return Self::from_limb(Rem::rem(value, positive_divisor));
            }
            let mut unused_quotient = Self::zero();
            let remainder =
                Division::div_rem_1::<MpDispatch, false>(u_limbs, *divisor, &mut unused_quotient);
            return Self::from_limb(remainder);
        }
        let mut remainder = Self::zero();
        Division::rem_unscratched::<MpDispatch>(u_limbs, v_limbs, &mut remainder);
        remainder
    }

    /// Replaces `self` with the quotient of `self / rhs` for nonzero `rhs`.
    pub fn div_assign(&mut self, rhs: &Self) {
        debug_assert!(
            !rhs.is_zero(),
            "internal division requires a nonzero divisor"
        );
        if rhs.is_one() {
            return;
        }
        match (*self).cmp(rhs) {
            Ordering::Less => {
                self.clear();
                return;
            }
            Ordering::Equal => {
                self.set_limb(1);
                return;
            }
            Ordering::Greater => {}
        }
        let v_limbs = rhs.limbs();
        if let [divisor] = v_limbs {
            let _ = Division::div_rem_1_assign::<MpDispatch>(self, *divisor);
            return;
        }
        let source = replace(self, Self::zero());
        if Division::truncated_quotient::<MpDispatch, false>(source.limbs(), v_limbs, self) {
            return;
        }
        let mut rem = Self::zero();
        if Division::try_algorithm_d_unscratched::<QuotientOnly, MpDispatch, false>(
            source.limbs(),
            v_limbs,
            self,
            &mut rem,
        ) == DivisionAttempt::Complete
        {
            return;
        }
        let mut scratch = DivScratch::default();
        Division::div_into::<MpDispatch, false, false>(source.limbs(), v_limbs, self, &mut scratch);
    }

    /// Replaces `self` with the remainder of `self % rhs` for nonzero `rhs`.
    pub fn rem_assign(&mut self, rhs: &Self) {
        debug_assert!(
            !rhs.is_zero(),
            "internal division requires a nonzero divisor"
        );
        if rhs.is_one() {
            self.clear();
            return;
        }
        match (*self).cmp(rhs) {
            Ordering::Less => return,
            Ordering::Equal => {
                self.clear();
                return;
            }
            Ordering::Greater => {}
        }
        let v_limbs = rhs.limbs();
        let mut dummy_quot = Self::zero();
        if let [divisor] = v_limbs {
            let rem =
                Division::div_rem_1::<MpDispatch, false>(self.limbs(), *divisor, &mut dummy_quot);
            self.set_limb(rem);
            return;
        }
        let source = replace(self, Self::zero());
        if Division::power_of_two::<RemainderOnly>(source.limbs(), v_limbs, &mut dummy_quot, self) {
            return;
        }
        if Division::try_algorithm_d_unscratched::<RemainderOnly, MpDispatch, false>(
            source.limbs(),
            v_limbs,
            &mut dummy_quot,
            self,
        ) == DivisionAttempt::Complete
        {
            return;
        }
        let mut scratch = DivScratch::default();
        Division::rem_into::<MpDispatch>(source.limbs(), v_limbs, self, &mut scratch);
    }

    /// Returns whether `rhs` divides `self` without remainder.
    ///
    /// Follows the integer divisibility convention: only zero is divisible by zero.
    #[must_use]
    pub fn is_divisible_by(&self, rhs: &Self) -> bool {
        Division::is_divisible_by::<MpDispatch>(self.limbs(), rhs.limbs())
    }

    /// Computes a native-limb quotient with a positive divisor.
    #[inline]
    #[must_use]
    pub fn div_scalar(numerator: usize, divisor: NonZeroUsize) -> Self {
        if numerator >> 1 < divisor.get() {
            return Self::from_limb(usize::from(numerator >= divisor.get()));
        }
        Self::from_limb(Div::div(numerator, divisor))
    }
}

/// Multi-limb quotient and remainder path kept out of line from scalar division.
#[inline(never)]
fn div_rem_multi_limb(u_limbs: &[Limb], v_limbs: &[Limb]) -> (InternalMpUint, InternalMpUint) {
    let mut quotient = InternalMpUint::zero();
    let mut remainder = InternalMpUint::zero();
    if Division::power_of_two::<QuotientAndRemainder>(
        u_limbs,
        v_limbs,
        &mut quotient,
        &mut remainder,
    ) {
        return (quotient, remainder);
    }
    if u_limbs.len() == v_limbs.len()
        && Division::small_quotient_div_rem(u_limbs, v_limbs, &mut quotient, &mut remainder)
    {
        return (quotient, remainder);
    }
    if Division::try_algorithm_d_unscratched::<QuotientAndRemainder, MpDispatch, false>(
        u_limbs,
        v_limbs,
        &mut quotient,
        &mut remainder,
    ) == DivisionAttempt::Complete
    {
        return (quotient, remainder);
    }
    let mut scratch = DivScratch::default();
    Division::div_rem_into::<MpDispatch>(
        u_limbs,
        v_limbs,
        &mut quotient,
        &mut remainder,
        &mut scratch,
    );
    (quotient, remainder)
}
