//! Top-level slice-based modular arithmetic, reduction, inversion, and
//! exponentiation entry points on [`Modular`].

#![expect(
    unsafe_code,
    reason = "Validated nonzero moduli and ordered widths bound slice prefixes, in-place carry/borrow propagation, and initialized limb writes"
)]

use core::cmp::Ordering;

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::Division,
    mul::MulScratch,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{
    BarrettDomain, BarrettScratch, LimbMontgomery, Modular, ModularDispatch, MontgomeryDomain,
    MontgomeryScratch,
};

impl Modular {
    /// Computes `(a + b) mod modulus` into `out` for canonical inputs and
    /// nonzero canonical `modulus`.
    pub fn add_mod_into<D: ModularDispatch>(
        a: &[Limb],
        b: &[Limb],
        modulus: &[Limb],
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            !modulus.is_empty(),
            "modular addition requires a non-zero modulus"
        );
        Addition::add_limbs_into(a, b, out);
        if Addition::cmp_limbs(out.as_limbs(), modulus) != Ordering::Less {
            // Reduced operands give `sum < 2 * modulus`, so one subtraction suffices.
            Addition::sub_assign_limbs(out, modulus);
            if Addition::cmp_limbs(out.as_limbs(), modulus) != Ordering::Less {
                // Unreduced operands fall back to full remainder reduction.
                let mut rem = ScratchBuffer::new();
                Division::rem_unscratched::<D>(out.as_limbs(), modulus, &mut rem);
                out.copy_from_limbs(&rem);
            }
        }
    }

    /// Computes `(a - b) mod modulus` in `[0, modulus)` into `out` for
    /// canonical inputs and nonzero canonical `modulus`.
    pub fn sub_mod_into<D: ModularDispatch>(
        a: &[Limb],
        b: &[Limb],
        modulus: &[Limb],
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            !modulus.is_empty(),
            "modular subtraction requires a non-zero modulus"
        );
        let negative = Addition::cmp_limbs(a, b) == Ordering::Less;
        let underflowed = if negative {
            Addition::sub_limbs_into(b, a, out)
        } else {
            Addition::sub_limbs_into(a, b, out)
        };
        debug_assert!(!underflowed, "magnitude subtraction is ordered");
        if Addition::cmp_limbs(out.as_limbs(), modulus) != Ordering::Less {
            Addition::sub_assign_limbs(out, modulus);
            if Addition::cmp_limbs(out.as_limbs(), modulus) != Ordering::Less {
                let mut rem = ScratchBuffer::new();
                Division::rem_unscratched::<D>(out.as_limbs(), modulus, &mut rem);
                if negative && !rem.is_empty() {
                    let complement_underflow = Addition::sub_limbs_into(modulus, &rem, out);
                    debug_assert!(!complement_underflow, "remainder is below modulus");
                } else {
                    out.copy_from_limbs(&rem);
                }
                return;
            }
        }
        if negative && !out.as_limbs().is_empty() {
            Self::negate_reduced_modulo(out, modulus);
        }
    }

    /// Computes `(a * b) mod modulus` into `out` for canonical inputs and
    /// nonzero canonical `modulus`.
    pub fn mul_mod_into<D: ModularDispatch>(
        a: &[Limb],
        b: &[Limb],
        modulus: &[Limb],
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            !modulus.is_empty(),
            "modular multiplication requires a non-zero modulus"
        );
        if modulus == [1] || a.is_empty() || b.is_empty() {
            out.clear();
            return;
        }
        let mut product = ScratchBuffer::new();
        let mut mul_scratch = MulScratch::default();
        D::mul_into_sink(a, b, &mut product, &mut mul_scratch);
        Division::rem_unscratched::<D>(&product, modulus, out);
    }

    /// Computes `base^exp mod modulus` into `out` for canonical inputs and
    /// nonzero canonical `modulus`.
    ///
    /// Dispatches:
    /// - trivial exponents (`0`, `1`, `2`) and trivial bases (`0`, `1`) directly;
    /// - power-of-two moduli to [`Self::pow_mod_power_of_two_into`] (pure low products);
    /// - odd moduli below `D::MONTGOMERY_POW_MOD_THRESHOLD` to Montgomery
    ///   (single-limb register, 2..=4-limb inline, CIOS, or subquadratic product REDC);
    /// - composite even moduli `2^k * M_odd` to CRT split + Garner recombination
    ///   when `M_odd` uses Montgomery or `k >= LIMB_BITS` on nontrivial exponents;
    /// - remaining wide moduli to [`BarrettDomain`].
    pub fn pow_mod_into<D: ModularDispatch>(
        base: &[Limb],
        exp: &[Limb],
        modulus: &[Limb],
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            !modulus.is_empty(),
            "modular exponentiation requires a non-zero modulus"
        );
        if modulus == [1] {
            out.clear();
            return;
        }
        if exp.is_empty() {
            out.set_limb(1);
            return;
        }
        if exp == [1] {
            Division::rem_unscratched::<D>(base, modulus, out);
            return;
        }
        if base.is_empty() || base == [1] {
            out.copy_from_limbs(base);
            return;
        }
        if exp == [2] {
            // One squaring + one remainder avoids constructing R^2 or Barrett's reciprocal.
            let mut reduced = ScratchBuffer::new();
            let square_input = if base.len() > modulus.len() {
                Division::rem_unscratched::<D>(base, modulus, &mut reduced);
                reduced.as_slice()
            } else {
                base
            };
            let mut product = ScratchBuffer::new();
            D::sqr_into_sink(square_input, &mut product, &mut MulScratch::default());
            Division::rem_unscratched::<D>(&product, modulus, out);
            return;
        }

        // SAFETY: nonzero modulus has an initialized low limb.
        let low = unsafe { *modulus.get_unchecked(0) };
        if (low & 1) != 0 {
            if modulus.len() == 1 {
                let scalar = LimbMontgomery::new(low);
                out.set_limb(scalar.pow::<D, false>(base, exp));
                return;
            }
            pow_mod_odd_multi_limb::<D>(base, exp, modulus, out);
            return;
        }

        pow_mod_even_modulus::<D>(base, exp, modulus, out);
    }

    /// Performs Montgomery multiplication `(a * b * R^-1) mod modulus` into `out`
    /// for a canonical positive odd `modulus`.
    ///
    /// Operands at least as large as `modulus` are reduced before REDC.
    pub fn montgomery_mul_into<D: ModularDispatch>(
        a: &[Limb],
        b: &[Limb],
        modulus: &[Limb],
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            modulus.first().is_some_and(|&low| (low & 1) != 0)
                && modulus.last().is_some_and(|&high| high != 0),
            "Montgomery multiplication requires a canonical positive odd modulus"
        );
        if a.is_empty() || b.is_empty() || modulus == [1] {
            out.clear();
            return;
        }
        let domain = MontgomeryDomain::new::<D, false>(modulus);
        let mut reduced_a = ScratchBuffer::new();
        let mut reduced_b = ScratchBuffer::new();
        let op_a = if Addition::cmp_limbs(a, modulus) == Ordering::Less {
            a
        } else {
            Division::rem_unscratched::<D>(a, modulus, &mut reduced_a);
            reduced_a.as_slice()
        };
        let op_b = if Addition::cmp_limbs(b, modulus) == Ordering::Less {
            b
        } else {
            Division::rem_unscratched::<D>(b, modulus, &mut reduced_b);
            reduced_b.as_slice()
        };
        domain.mul_into::<D>(op_a, op_b, out, &mut MontgomeryScratch::default());
    }

    /// Performs modular reduction `value % modulus` into `out` using Barrett reduction
    /// when reciprocal setup can be amortized, falling back to direct division
    /// for single-limb quotients or inputs wider than `2 * modulus.len()`.
    pub fn barrett_reduce_into<D: ModularDispatch>(
        value: &[Limb],
        modulus: &[Limb],
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            !modulus.is_empty(),
            "Barrett reduction requires a non-zero modulus"
        );
        if modulus == [1] {
            out.clear();
            return;
        }
        let single_limb_quotient = if value.len() <= modulus.len() {
            true
        } else if value.len().checked_sub(modulus.len()) == Some(1) {
            // SAFETY: `value.len() == modulus.len() + 1 >= 2`, so removing the
            // low limb leaves `modulus.len()` initialized limbs.
            let high = unsafe { value.get_unchecked(1..) };
            Addition::cmp_limbs(high, modulus) == Ordering::Less
        } else {
            false
        };
        if single_limb_quotient || value.len() > modulus.len().saturating_mul(2) {
            Division::rem_unscratched::<D>(value, modulus, out);
            return;
        }
        let domain = BarrettDomain::new::<D>(modulus);
        domain.reduce_into::<D>(
            value,
            out,
            &mut MulScratch::default(),
            &mut BarrettScratch::new(),
        );
    }

    /// Replaces a nonzero reduced residue `0 < value < modulus` with
    /// `modulus - value` in place, retaining `value`'s storage when sufficient.
    pub fn negate_reduced_modulo(value: &mut impl LimbSink, modulus: &[Limb]) {
        let len = value.as_limbs().len();
        let m_len = modulus.len();
        debug_assert!(
            len > 0 && Addition::cmp_limbs(value.as_limbs(), modulus) == Ordering::Less,
            "residue must lie in (0, modulus)"
        );
        if len == m_len {
            let mut borrow = false;
            for (destination, &source) in value.as_limbs_mut().iter_mut().zip(modulus) {
                let (difference, next_borrow) = source.borrowing_sub(*destination, borrow);
                *destination = difference;
                borrow = next_borrow;
            }
            debug_assert!(!borrow, "reduced residue is strictly below modulus");
            value.normalize();
            return;
        }
        // `len < m_len`: copy the shorter `value` into a temporary only when needed,
        // or compute `modulus - value` via `sub_limbs_into`. Because `value` is
        // borrowed mutably, copy its shorter active slice to a scratch buffer first.
        let mut saved = ScratchBuffer::acquire(len);
        saved.copy_from_limbs(value.as_limbs());
        let underflow = Addition::sub_limbs_into(modulus, &saved, value);
        debug_assert!(!underflow, "reduced residue is strictly below modulus");
    }
}

/// Dispatches multi-limb odd-modulus exponentiation between Montgomery and Barrett.
#[inline(never)]
fn pow_mod_odd_multi_limb<D: ModularDispatch>(
    base: &[Limb],
    exp: &[Limb],
    modulus: &[Limb],
    out: &mut impl LimbSink,
) {
    if modulus.len() < D::MONTGOMERY_POW_MOD_THRESHOLD {
        let domain = MontgomeryDomain::new::<D, true>(modulus);
        domain.pow::<D>(base, exp, &mut MontgomeryScratch::default(), false, out);
        return;
    }
    BarrettDomain::new::<D>(modulus).pow::<D>(base, exp, &mut MulScratch::default(), out);
}

/// Dispatches even-modulus exponentiation across power-of-two, CRT, and Barrett paths.
#[inline(never)]
fn pow_mod_even_modulus<D: ModularDispatch>(
    base: &[Limb],
    exp: &[Limb],
    modulus: &[Limb],
    out: &mut impl LimbSink,
) {
    // Decompose `M = 2^(zero_limbs * LIMB_BITS + low_bits) * M_odd`.
    let (zero_limbs, low_bits) = Addition::trailing_zero_parts(modulus);
    // SAFETY: `modulus` is nonempty, so `modulus.len() - 1` exists.
    let top_index = unsafe { modulus.len().unchecked_sub(1) };
    // SAFETY: `top_index < modulus.len()`.
    let top = unsafe { *modulus.get_unchecked(top_index) };
    if zero_limbs == top_index && top.is_power_of_two() {
        Modular::pow_mod_power_of_two_into::<D>(base, exp, zero_limbs, low_bits, out);
        return;
    }

    // Exact odd cofactor width without allocating or shifting before CRT admission.
    // SAFETY: `zero_limbs < modulus.len()` bounds the nonzero tail.
    let tail_len = unsafe { modulus.len().unchecked_sub(zero_limbs) };
    let top_drops = low_bits != 0 && (top >> low_bits) == 0;
    // SAFETY: composite even modulus has `M_odd >= 3`, so `top_drops` implies `tail_len >= 2`.
    let m_odd_len = unsafe { tail_len.unchecked_sub(usize::from(top_drops)) };
    let nontrivial_exp = exp.len() > 1 || exp.first().copied().unwrap_or(0) >= 128;
    if m_odd_len < D::MONTGOMERY_POW_MOD_THRESHOLD || (zero_limbs >= 1 && nontrivial_exp) {
        Modular::pow_mod_even_crt_into::<D>(base, exp, modulus, zero_limbs, low_bits, out);
        return;
    }
    BarrettDomain::new::<D>(modulus).pow::<D>(base, exp, &mut MulScratch::default(), out);
}
