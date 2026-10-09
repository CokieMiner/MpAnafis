//! Montgomery exponentiation at fixed inline limb widths (`2..=4`).
//!
//! Residues and odd powers retain their padded fixed width throughout the
//! ladder. Product writers initialize exactly `2N` limbs. Reduction cancels
//! one low limb per row and defers each high carry bit to the following row.

#![expect(
    unsafe_code,
    reason = "Fixed-width dispatch proves initialized product spans, table indices, and bounded carry recurrences"
)]

use core::{array::from_fn, mem::MaybeUninit};

use core_anafis::{LIMB_BITS, Limb};

use crate::{
    arch::ArchKernels,
    div::Division,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Modular, ModularDispatch, MontgomeryDomain, PowerTable};

/// Montgomery constants for a compile-time width within inline storage (`2..=4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlineMontgomery<const N: usize> {
    modulus: [Limb; N],
    inverse: Limb,
}

impl<const N: usize> InlineMontgomery<N> {
    /// Computes a positive-exponent power modulo an odd `N`-limb modulus
    /// (`2 <= N <= 4`) and writes the canonical result into `out`.
    ///
    /// When `raw` is `true`, the result remains in Montgomery form (`a^e * R mod M`).
    #[inline(never)]
    pub fn pow<D: ModularDispatch>(
        domain: &MontgomeryDomain,
        base: &[Limb],
        exponent: &[Limb],
        raw: bool,
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            (2..=Modular::INLINE_LIMBS).contains(&N),
            "inline Montgomery width must lie in 2..=4"
        );
        debug_assert_eq!(domain.modulus().len(), N, "fixed modulus width");
        debug_assert!(!exponent.is_empty(), "positive exponent required");
        if base.is_empty() {
            out.clear();
            return;
        }
        let modulus_limbs = domain.modulus();
        let arithmetic = Self {
            // SAFETY: dispatch proves the modulus contains exactly N limbs.
            modulus: from_fn(|i| unsafe { *modulus_limbs.get_unchecked(i) }),
            inverse: domain.m_inv(),
        };
        let mut reduced = ScratchBuffer::new();
        let source = if base.len() > N {
            Division::rem_unscratched::<D>(base, modulus_limbs, &mut reduced);
            reduced.as_slice()
        } else {
            base
        };
        if source.is_empty() {
            out.clear();
            return;
        }
        // Small fixed-width loads (`N <= 4`) unroll to register moves instead of
        // calling `memcpy` on a dynamic 1..=4-limb length.
        let input: [Limb; N] = from_fn(|i| source.get(i).copied().unwrap_or(0));
        let r2_limbs = domain.r2();
        let radix_square: [Limb; N] = from_fn(|i| r2_limbs.get(i).copied().unwrap_or(0));
        let encoded = arithmetic.product::<false>(&input, &radix_square);
        let Some(bits) = Modular::significant_bits(exponent) else {
            let mut value = encoded;
            PowerTable::binary_ladder(exponent, |set| {
                value = arithmetic.product::<true>(&value, &value);
                if set {
                    value = arithmetic.product::<false>(&value, &encoded);
                }
            });
            if !raw {
                value = arithmetic.decode(&value);
            }
            out.copy_from_limbs(&value);
            return;
        };
        let plan = Modular::window_plan::<true>(exponent, bits);
        let window = plan.width;
        let count = plan.powers;
        let mut powers = [MaybeUninit::<[Limb; N]>::uninit(); Modular::ODD_POWER_CAPACITY];
        // SAFETY: the array includes slot zero, initialized by this write.
        unsafe {
            let _ = powers.get_unchecked_mut(0).write(encoded);
        }
        if count > 1 {
            let square = arithmetic.product::<true>(&encoded, &encoded);
            let mut previous = encoded;
            for i in 1..count {
                previous = arithmetic.product::<false>(&previous, &square);
                // SAFETY: i < count <= 32 initializes the next table slot.
                unsafe {
                    let _ = powers.get_unchecked_mut(i).write(previous);
                }
            }
        }
        let (initial, consumed) = plan.initial;
        // SAFETY: the leading odd window addresses the initialized table prefix.
        let mut value = unsafe { powers.get_unchecked(initial).assume_init() };
        // SAFETY: the leading window consumes between one and `bits` bits.
        let mut remaining = unsafe { bits.unchecked_sub(consumed) };
        while remaining != 0 {
            // SAFETY: remaining > 0 and remaining <= bits bound the exponent bit.
            let index = unsafe { remaining.unchecked_sub(1) };
            // SAFETY: index < bits addresses an initialized exponent limb.
            let bit = unsafe { *exponent.get_unchecked(index >> LIMB_BITS.trailing_zeros()) }
                >> (index & (LIMB_BITS - 1))
                & 1;
            if bit == 0 {
                value = arithmetic.product::<true>(&value, &value);
                remaining = index;
            } else {
                let (slot, length) = Modular::window(exponent, remaining, window);
                for _ in 0..length {
                    value = arithmetic.product::<true>(&value, &value);
                }
                // SAFETY: planning bounds every odd digit into the initialized prefix.
                value = arithmetic.product::<false>(&value, unsafe {
                    powers.get_unchecked(slot).assume_init_ref()
                });
                // SAFETY: the window consumes 1..=remaining bits.
                remaining = unsafe { remaining.unchecked_sub(length) };
            }
        }
        if !raw {
            // The encoded residue is below M, hence below M * R; decoding reduces it directly.
            value = arithmetic.decode(&value);
        }
        out.copy_from_limbs(&value);
    }

    /// Returns `a * b / R mod M`, or `a^2 / R mod M` when `SQUARE` is `true`.
    ///
    /// Dispatches to register-resident fixed-width Montgomery kernels (`N in 2..=4`).
    #[inline]
    fn product<const SQUARE: bool>(&self, a: &[Limb; N], b: &[Limb; N]) -> [Limb; N] {
        // SAFETY: `N in 2..=4` is a compile-time constant matching the selected
        // branch, so `&[Limb; N]` and `[Limb; N]` share identical layout with the
        // fixed-width kernel arrays. Callers establish odd `modulus`,
        // `inverse = -modulus[0]^-1 mod B`, and `a * b < modulus * R` (`a^2 < modulus * R`).
        unsafe {
            let mut out = MaybeUninit::<[Limb; N]>::uninit();
            match (N, SQUARE) {
                (2, true) => {
                    let result = ArchKernels::monty_sqr_2_unchecked(
                        &*a.as_ptr().cast::<[Limb; 2]>(),
                        &*self.modulus.as_ptr().cast::<[Limb; 2]>(),
                        self.inverse,
                    );
                    out.as_mut_ptr().cast::<[Limb; 2]>().write(result);
                }
                (2, false) => {
                    let result = ArchKernels::monty_mul_2_unchecked(
                        &*a.as_ptr().cast::<[Limb; 2]>(),
                        &*b.as_ptr().cast::<[Limb; 2]>(),
                        &*self.modulus.as_ptr().cast::<[Limb; 2]>(),
                        self.inverse,
                    );
                    out.as_mut_ptr().cast::<[Limb; 2]>().write(result);
                }
                (3, true) => {
                    let result = ArchKernels::monty_sqr_3_unchecked(
                        &*a.as_ptr().cast::<[Limb; 3]>(),
                        &*self.modulus.as_ptr().cast::<[Limb; 3]>(),
                        self.inverse,
                    );
                    out.as_mut_ptr().cast::<[Limb; 3]>().write(result);
                }
                (3, false) => {
                    let result = ArchKernels::monty_mul_3_unchecked(
                        &*a.as_ptr().cast::<[Limb; 3]>(),
                        &*b.as_ptr().cast::<[Limb; 3]>(),
                        &*self.modulus.as_ptr().cast::<[Limb; 3]>(),
                        self.inverse,
                    );
                    out.as_mut_ptr().cast::<[Limb; 3]>().write(result);
                }
                (_, true) => {
                    let result = ArchKernels::monty_sqr_4_unchecked(
                        &*a.as_ptr().cast::<[Limb; 4]>(),
                        &*self.modulus.as_ptr().cast::<[Limb; 4]>(),
                        self.inverse,
                    );
                    out.as_mut_ptr().cast::<[Limb; 4]>().write(result);
                }
                (_, false) => {
                    let result = ArchKernels::monty_mul_4_unchecked(
                        &*a.as_ptr().cast::<[Limb; 4]>(),
                        &*b.as_ptr().cast::<[Limb; 4]>(),
                        &*self.modulus.as_ptr().cast::<[Limb; 4]>(),
                        self.inverse,
                    );
                    out.as_mut_ptr().cast::<[Limb; 4]>().write(result);
                }
            }
            out.assume_init()
        }
    }

    /// Returns `a / R mod M` for an encoded residue `a < M` without multiplying.
    #[inline]
    fn decode(&self, a: &[Limb; N]) -> [Limb; N] {
        let mut product = [MaybeUninit::<Limb>::uninit(); 2 * Modular::INLINE_LIMBS];
        // SAFETY: `N <= INLINE_LIMBS = 4` bounds `2 * N <= 8`; copying `a` into the
        // low `N` slots and zeroing the upper `N` slots initializes `0..2N`.
        unsafe {
            let digits = product.get_unchecked_mut(..N.unchecked_mul(2));
            let (low, high) = digits.split_at_mut_unchecked(N);
            for (destination, &digit) in low.iter_mut().zip(a) {
                let _ = destination.write(digit);
            }
            high.fill(MaybeUninit::new(0));
        }
        let mut pending = false;
        for row in 0..N {
            // SAFETY: the entering prefix has `2N` initialized limbs, and `row < N`.
            let low = unsafe { product.get_unchecked(row).assume_init() };
            let correction = low.wrapping_mul(self.inverse);
            // The low limb cancels exactly; its sum carries iff `low != 0`.
            // SAFETY: `N >= 2` bounds `modulus[0]`.
            let (_, high) =
                ArchKernels::mul_limb_lo_hi(correction, unsafe { *self.modulus.get_unchecked(0) });
            // SAFETY: `high <= B - 2`, so adding a binary carry fits `Limb`.
            let mut carry = unsafe { high.unchecked_add(Limb::from(low != 0)) };
            for column in 1..N {
                // SAFETY: `row + column < 2N` and `column < N` are in bounds and initialized.
                let (destination, modulus) = unsafe {
                    (
                        product.get_unchecked_mut(row.unchecked_add(column)),
                        *self.modulus.get_unchecked(column),
                    )
                };
                // SAFETY: every slot in `0..2N` was initialized above.
                let old = unsafe { destination.assume_init() };
                let (digit, next_carry) = correction.carrying_mul_add(modulus, old, carry);
                let _ = destination.write(digit);
                carry = next_carry;
            }
            // SAFETY: `row + N < 2N` addresses an initialized upper limb.
            let destination = unsafe { product.get_unchecked_mut(row.unchecked_add(N)) };
            // SAFETY: `0..2N` is initialized; `old + carry + pending < 2B`.
            let (digit, next_pending) =
                unsafe { destination.assume_init() }.carrying_add(carry, pending);
            let _ = destination.write(digit);
            pending = next_pending;
        }
        // SAFETY: `N + i < 2N` for `i < N` addresses the initialized upper half.
        let value: [Limb; N] =
            from_fn(|i| unsafe { product.get_unchecked(N.unchecked_add(i)).assume_init() });
        let mut borrow = false;
        let difference: [Limb; N] = from_fn(|i| {
            // SAFETY: `from_fn` passes `i < N`, bounding both initialized arrays.
            let (digit, modulus) =
                unsafe { (*value.get_unchecked(i), *self.modulus.get_unchecked(i)) };
            let (reduced, next) = digit.borrowing_sub(modulus, borrow);
            borrow = next;
            reduced
        });
        let use_diff = pending == borrow;
        from_fn(|i| {
            // SAFETY: `from_fn` passes `i < N`, bounding both initialized arrays.
            unsafe {
                if use_diff {
                    *difference.get_unchecked(i)
                } else {
                    *value.get_unchecked(i)
                }
            }
        })
    }
}
