//! Modular arithmetic, exponentiation, and reduction on [`InternalMpUint`].

use mp_anafis_kernels::Modular;

use super::{InternalMpUint, MpDispatch};

impl InternalMpUint {
    /// Computes `(self + other) % modulus`.
    #[must_use]
    pub fn add_mod(&self, other: &Self, modulus: &Self) -> Self {
        let mut out = Self::zero();
        self.add_mod_into(other, modulus, &mut out);
        out
    }

    /// Computes `(self + other) % modulus` into `out`.
    #[inline]
    pub fn add_mod_into(&self, other: &Self, modulus: &Self, out: &mut Self) {
        Modular::add_mod_into::<MpDispatch>(self.limbs(), other.limbs(), modulus.limbs(), out);
    }

    /// Computes `(self - other) % modulus` in `[0, modulus)`.
    #[must_use]
    pub fn sub_mod(&self, other: &Self, modulus: &Self) -> Self {
        let mut out = Self::zero();
        self.sub_mod_into(other, modulus, &mut out);
        out
    }

    /// Computes `(self - other) % modulus` into `out` in `[0, modulus)`.
    #[inline]
    pub fn sub_mod_into(&self, other: &Self, modulus: &Self, out: &mut Self) {
        Modular::sub_mod_into::<MpDispatch>(self.limbs(), other.limbs(), modulus.limbs(), out);
    }

    /// Computes `(self * other) % modulus`.
    #[must_use]
    pub fn mul_mod(&self, other: &Self, modulus: &Self) -> Self {
        let mut out = Self::zero();
        Modular::mul_mod_into::<MpDispatch>(self.limbs(), other.limbs(), modulus.limbs(), &mut out);
        out
    }

    /// Computes `self^exp mod modulus`.
    #[must_use]
    pub fn pow_mod(&self, exp: &Self, modulus: &Self) -> Self {
        let mut out = Self::zero();
        Modular::pow_mod_into::<MpDispatch>(self.limbs(), exp.limbs(), modulus.limbs(), &mut out);
        out
    }

    /// Computes Montgomery product `(self * other * R^-1) mod modulus` for odd `modulus`.
    #[must_use]
    pub fn montgomery_mul(&self, other: &Self, modulus: &Self) -> Self {
        let mut out = Self::zero();
        Modular::montgomery_mul_into::<MpDispatch>(
            self.limbs(),
            other.limbs(),
            modulus.limbs(),
            &mut out,
        );
        out
    }

    /// Computes `self % modulus` using Barrett reduction where profitable.
    #[must_use]
    pub fn barrett_reduce(&self, modulus: &Self) -> Self {
        let mut out = Self::zero();
        Modular::barrett_reduce_into::<MpDispatch>(self.limbs(), modulus.limbs(), &mut out);
        out
    }

    /// Replaces a nonzero reduced residue `self` in `(0, modulus)` with `modulus - self`.
    #[inline]
    pub fn negate_reduced_modulo(&mut self, modulus: &Self) {
        Modular::negate_reduced_modulo(self, modulus.limbs());
    }
}
