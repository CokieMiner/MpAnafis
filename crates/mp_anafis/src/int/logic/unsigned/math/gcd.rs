//! GCD, LCM, coprimality, extended Euclid, modular inversion, and Jacobi
//! symbol operations on [`InternalMpUint`].

use mp_anafis_kernels::{DivScratch, Division, Gcd};

use super::{InternalMpUint, MpDispatch};

/// Extended-GCD result with absolute Bézout magnitudes and opposing signs.
///
/// `a * x_magnitude - b * y_magnitude = gcd` when `x_is_positive`, and
/// `b * y_magnitude - a * x_magnitude = gcd` otherwise.
#[derive(Debug)]
pub struct BezoutResult {
    pub gcd: InternalMpUint,
    pub x_magnitude: InternalMpUint,
    pub y_magnitude: InternalMpUint,
    pub x_is_positive: bool,
}

impl InternalMpUint {
    /// Computes the greatest common divisor (`gcd(0, 0) = 0`).
    #[must_use]
    pub fn gcd(&self, other: &Self) -> Self {
        let mut out = Self::zero();
        Gcd::gcd_into::<MpDispatch>(self.limbs(), other.limbs(), &mut out);
        out
    }

    /// Returns `true` when `gcd(self, other) == 1`.
    #[must_use]
    pub fn is_coprime(&self, other: &Self) -> bool {
        Gcd::is_coprime::<MpDispatch>(self.limbs(), other.limbs())
    }

    /// Computes the least common multiple.
    #[must_use]
    pub fn lcm(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        if self.is_one() {
            return other.clone();
        }
        if other.is_one() {
            return self.clone();
        }
        let g = self.gcd(other);
        if g.is_one() {
            return self.mul(other);
        }
        if g == *self {
            return other.clone();
        }
        if g == *other {
            return self.clone();
        }
        let (shorter, longer) = if self.limbs().len() <= other.limbs().len() {
            (self, other)
        } else {
            (other, self)
        };
        let mut quotient = Self::zero();
        Division::div_exact_into::<MpDispatch>(
            shorter.limbs(),
            g.limbs(),
            &mut quotient,
            &mut DivScratch::default(),
        );
        quotient.mul(longer)
    }

    /// Computes both `(gcd, lcm)` in one pass.
    #[must_use]
    pub fn gcd_lcm(&self, other: &Self) -> (Self, Self) {
        if self.is_zero() {
            return (other.clone(), Self::zero());
        }
        if other.is_zero() {
            return (self.clone(), Self::zero());
        }
        if self.is_one() {
            return (Self::one(), other.clone());
        }
        if other.is_one() {
            return (Self::one(), self.clone());
        }
        let g = self.gcd(other);
        if g.is_one() {
            let l = self.mul(other);
            return (g, l);
        }
        if g == *self {
            return (g, other.clone());
        }
        if g == *other {
            return (g, self.clone());
        }
        let (shorter, longer) = if self.limbs().len() <= other.limbs().len() {
            (self, other)
        } else {
            (other, self)
        };
        let mut quotient = Self::zero();
        Division::div_exact_into::<MpDispatch>(
            shorter.limbs(),
            g.limbs(),
            &mut quotient,
            &mut DivScratch::default(),
        );
        (g, quotient.mul(longer))
    }

    /// Computes the modular inverse of `self` modulo nonzero `modulus`, or `None`
    /// when `gcd(self, modulus) != 1`.
    #[must_use]
    pub fn invert(&self, modulus: &Self) -> Option<Self> {
        debug_assert!(
            !modulus.is_zero(),
            "modular inversion requires a non-zero modulus"
        );
        let mut out = Self::zero();
        let mut scratch = DivScratch::default();
        Gcd::mod_inverse_into::<MpDispatch>(self.limbs(), modulus.limbs(), &mut out, &mut scratch)
            .then_some(out)
    }

    /// Computes the extended GCD and Bézout coefficient magnitudes.
    #[must_use]
    pub fn extended_gcd(&self, other: &Self) -> BezoutResult {
        let mut gcd = Self::zero();
        let mut x_magnitude = Self::zero();
        let mut y_magnitude = Self::zero();
        let mut scratch = DivScratch::default();
        let x_is_positive = Gcd::extended_gcd_into::<MpDispatch>(
            self.limbs(),
            other.limbs(),
            &mut gcd,
            &mut x_magnitude,
            &mut y_magnitude,
            &mut scratch,
        );
        BezoutResult {
            gcd,
            x_magnitude,
            y_magnitude,
            x_is_positive,
        }
    }

    /// Computes the Jacobi symbol `(self / other)` for odd `other`.
    #[must_use]
    pub fn jacobi_symbol(&self, other: &Self) -> i8 {
        Gcd::jacobi_symbol::<MpDispatch>(self.limbs(), other.limbs())
    }
}
