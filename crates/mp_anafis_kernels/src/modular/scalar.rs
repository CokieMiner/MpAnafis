//! Single-limb Montgomery arithmetic and exponentiation for odd moduli `n > 1`.

#![expect(
    unsafe_code,
    reason = "Odd single-limb moduli greater than one bound hardware divisions, exponent bit indices, and fixed-capacity odd-power tables"
)]

use core::mem::MaybeUninit;

use core_anafis::{LIMB_BITS, Limb};

use crate::{arch::ArchKernels, div::Division, scratch::ScratchBuffer};

use super::{Modular, ModularDispatch, PowerTable};

/// Montgomery arithmetic modulo one odd limb `n > 1`.
///
/// A residue `x` is stored as `x * B mod n`, with `B = 2^LIMB_BITS`. Every
/// operation consumes and returns canonical representatives in `[0, n)`.
/// Construction costs two hardware divisions; each product costs three limb
/// multiplications and no division. Any limb `x` enters the domain as
/// `multiply(x, radix_square)`: `x < B` and `radix_square < n` meet the
/// product bound `x * radix_square < n * B`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LimbMontgomery {
    modulus: Limb,
    inverse: Limb,
    one: Limb,
    radix_square: Limb,
}

impl LimbMontgomery {
    /// Prepares arithmetic modulo an odd limb greater than one.
    #[must_use]
    pub fn new(modulus: Limb) -> Self {
        debug_assert!(
            modulus > 1 && (modulus & 1) != 0,
            "limb Montgomery arithmetic requires an odd modulus above one"
        );
        // SAFETY: n > 1 bounds the high limb of B = (1, 0). The first
        // remainder B mod n is below n and bounds the high limb of B^2 mod n.
        let (one, radix_square) = unsafe {
            let (_, one) = ArchKernels::divrem_1_unchecked(0, 1, modulus);
            let (_, square) = ArchKernels::divrem_1_unchecked(0, one, modulus);
            (one, square)
        };
        Self {
            modulus,
            inverse: Division::modular_inverse_limb(modulus),
            one,
            radix_square,
        }
    }

    /// Returns the odd single-limb modulus `n > 1`.
    #[must_use]
    #[inline]
    pub const fn modulus(&self) -> Limb {
        self.modulus
    }

    /// Returns `n^-1 mod B`.
    #[must_use]
    #[inline]
    pub const fn inverse(&self) -> Limb {
        self.inverse
    }

    /// Returns `B mod n`, the Montgomery encoding of one.
    #[must_use]
    #[inline]
    pub const fn one(&self) -> Limb {
        self.one
    }

    /// Returns `B^2 mod n`, used to encode arbitrary limbs via [`Self::multiply`].
    #[must_use]
    #[inline]
    pub const fn radix_square(&self) -> Limb {
        self.radix_square
    }

    /// Returns `left * right / B mod n` for `left * right < n * B`.
    ///
    /// With `m = low * n^-1 mod B`, the product `m * n` has the same low limb
    /// as `left * right`, so their difference is `(high - floor(m * n / B)) * B`.
    /// Both high parts are below `n`, and one conditional addition restores the
    /// canonical range `[0, n)`.
    #[must_use]
    #[inline]
    pub const fn multiply(&self, left: Limb, right: Limb) -> Limb {
        let (low, high) = ArchKernels::mul_limb_lo_hi(left, right);
        let (_, correction) =
            ArchKernels::mul_limb_lo_hi(low.wrapping_mul(self.inverse), self.modulus);
        let (value, borrow) = high.overflowing_sub(correction);
        if borrow {
            value.wrapping_add(self.modulus)
        } else {
            value
        }
    }

    /// Adds two canonical residues in `[0, n)`.
    #[must_use]
    #[inline]
    pub const fn add(&self, left: Limb, right: Limb) -> Limb {
        let (sum, carry) = left.overflowing_add(right);
        if carry || sum >= self.modulus {
            sum.wrapping_sub(self.modulus)
        } else {
            sum
        }
    }

    /// Subtracts two canonical residues in `[0, n)`.
    #[must_use]
    #[inline]
    pub const fn subtract(&self, left: Limb, right: Limb) -> Limb {
        let (difference, borrow) = left.overflowing_sub(right);
        if borrow {
            difference.wrapping_add(self.modulus)
        } else {
            difference
        }
    }

    /// Computes `base^exp mod modulus` (or `base^exp * B mod modulus` when
    /// `RAW` is `true`) for a positive canonical exponent.
    ///
    /// Odd powers and the accumulator occupy native limbs; every recurrence
    /// multiplies canonical residues, keeping products strictly below
    /// `modulus * B`.
    #[must_use]
    pub fn pow<D: ModularDispatch, const RAW: bool>(&self, base: &[Limb], exp: &[Limb]) -> Limb {
        debug_assert!(
            !exp.is_empty(),
            "the scalar power requires a positive exponent"
        );
        let reduced = match base {
            [] => return 0,
            // A full limb times radix_square < modulus meets REDC's bound directly.
            [value] => *value,
            _ => {
                let mut unused = ScratchBuffer::new();
                Division::div_rem_1::<D, false>(base, self.modulus, &mut unused)
            }
        };
        let encoded = self.multiply(reduced, self.radix_square);
        let Some(bits) = Modular::significant_bits(exp) else {
            let mut value = encoded;
            PowerTable::binary_ladder(exp, |set| {
                value = self.multiply(value, value);
                if set {
                    value = self.multiply(value, encoded);
                }
            });
            return if RAW { value } else { self.multiply(value, 1) };
        };
        let plan = Modular::window_plan::<true>(exp, bits);
        let window = plan.width;
        let table_size = plan.powers;
        let mut powers = [MaybeUninit::<Limb>::uninit(); Modular::ODD_POWER_CAPACITY];
        // SAFETY: the fixed array contains index zero; this initializes its first power.
        unsafe {
            let _ = powers.get_unchecked_mut(0).write(encoded);
        }
        if table_size > 1 {
            let square = self.multiply(encoded, encoded);
            let mut previous = encoded;
            for index in 1..table_size {
                previous = self.multiply(previous, square);
                // SAFETY: index < table_size <= 32 initializes the next odd power.
                unsafe {
                    let _ = powers.get_unchecked_mut(index).write(previous);
                }
            }
        }
        let (initial, consumed) = plan.initial;
        // SAFETY: the leading odd window indexes the initialized table_size prefix.
        let mut value = unsafe { powers.get_unchecked(initial).assume_init() };
        // SAFETY: the leading window consumes 1..=bits initialized exponent bits.
        let mut remaining = unsafe { bits.unchecked_sub(consumed) };
        while remaining != 0 {
            // SAFETY: remaining > 0 and remaining <= bits bound the initialized exponent bit.
            let index = unsafe { remaining.unchecked_sub(1) };
            // SAFETY: the exponent bit index is below its significant width.
            let bit = unsafe { *exp.get_unchecked(index >> LIMB_BITS.trailing_zeros()) }
                >> (index & (LIMB_BITS - 1))
                & 1;
            if bit == 0 {
                value = self.multiply(value, value);
                remaining = index;
            } else {
                let (slot, length) = Modular::window(exp, remaining, window);
                for _ in 0..length {
                    value = self.multiply(value, value);
                }
                // SAFETY: planning bounds every odd digit into the initialized prefix.
                value = self.multiply(value, unsafe { powers.get_unchecked(slot).assume_init() });
                // SAFETY: 1 <= length <= remaining follows from window extraction.
                remaining = unsafe { remaining.unchecked_sub(length) };
            }
        }
        if RAW { value } else { self.multiply(value, 1) }
    }
}
