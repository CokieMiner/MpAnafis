//! Integer powers and exact product limb bounds.
//!
//! Reference: D. E. Knuth, *The Art of Computer Programming*, Volume 2,
//! 3rd edition, Addison-Wesley, 1997, Section 4.6.3 (evaluation of powers).

#![expect(
    unsafe_code,
    reason = "Positive exponent widths prove exact bit-index decrements"
)]

use core::mem::swap;

use core_anafis::LIMB_BITS;
use mp_anafis_kernels::MulScratch;

use super::InternalMpUint;

impl InternalMpUint {
    /// Computes `self^exp`.
    #[must_use]
    pub fn pow(&self, exp: u32) -> Self {
        if exp == 0 {
            return Self::one();
        }
        if exp == 1 || self.is_zero() || self.is_one() {
            return self.clone();
        }
        self.pow_nontrivial(exp)
    }

    /// Computes `self^exp` after the caller establishes `self > 1` and `exp > 1`.
    ///
    /// Public precision policies handle zero, unit bases, and degree zero or one
    /// before entering this shared arithmetic driver.
    #[must_use]
    pub fn pow_nontrivial(&self, exp: u32) -> Self {
        debug_assert!(exp > 1, "nontrivial exponent exceeds one");
        debug_assert!(
            !self.is_zero() && !self.is_one(),
            "nontrivial base exceeds one"
        );
        if exp == 2 {
            return self.square();
        }
        if self.is_power_of_two()
            && let Some(shift) = usize::try_from(exp)
                .ok()
                .and_then(|degree| self.trailing_zeros().checked_mul(degree))
        {
            // (2^k)^exp = 2^(k*exp). A representable bit offset constructs the
            // exact result with one allocation and no multiplication scratch.
            return Self::power_of_two(shift);
        }

        // SAFETY: exp > 1 gives leading_zeros <= 30 and a width in 2..=32.
        let exp_bits = unsafe { 32_u32.unchecked_sub(exp.leading_zeros()) };
        // base < 2^k implies base^exp < 2^(k*exp). An unrepresentable limb
        // bound leaves allocation to incremental growth.
        let expected_limbs = limb_bound(self.significant_bits(), exp).unwrap_or_default();
        let mut result = Self::with_capacity(expected_limbs);
        result.clone_from(self);

        let mut temp = Self::with_capacity(expected_limbs);
        let mut scratch = MulScratch::default();

        // SAFETY: exp > 1 gives exp_bits >= 2; the leading bit is consumed above.
        let remaining = unsafe { exp_bits.unchecked_sub(1) };
        for i in (0..remaining).rev() {
            temp.assign_square_with_scratch(&result, &mut scratch);
            swap(&mut result, &mut temp);

            if (exp >> i) & 1 == 1 {
                temp.assign_product_with_scratch(&result, self, &mut scratch);
                swap(&mut result, &mut temp);
            }
        }
        result
    }
}

/// Returns an upper bound on the limb width of `base^exp`.
///
/// Quotient/remainder decomposition avoids forming the possibly overflowing
/// bit count. An unrepresentable bound leaves allocation to incremental growth.
pub fn limb_bound(significant_bits: usize, exp: u32) -> Option<usize> {
    if significant_bits == 0 || exp == 0 {
        return Some(0);
    }
    let exp_usize = usize::try_from(exp).ok()?;
    let full_limbs = significant_bits.div_euclid(LIMB_BITS);
    let partial_bits = significant_bits.rem_euclid(LIMB_BITS);
    let exponent_limbs = exp_usize.div_euclid(LIMB_BITS);
    let exponent_bits = exp_usize.rem_euclid(LIMB_BITS);
    let whole = full_limbs.checked_mul(exp_usize)?;
    let partial_whole = partial_bits.checked_mul(exponent_limbs)?;
    let partial_product = partial_bits.checked_mul(exponent_bits)?;
    let partial = partial_whole.checked_add(partial_product.div_ceil(LIMB_BITS))?;
    whole.checked_add(partial)
}
