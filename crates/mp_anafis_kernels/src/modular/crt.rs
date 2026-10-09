//! CRT recombination for composite even moduli `M = 2^k * M_odd`.
//!
//! Computes `x1 = base^exp mod M_odd` and `x2 = base^exp mod 2^k` independently,
//! then recombines via Garner's formula:
//! `t = (x2 - x1) * M_odd^-1 mod 2^k`, `x = x1 + t * M_odd < M`.

#![expect(
    unsafe_code,
    reason = "Validated odd cofactors and positive power-of-two shifts bound slice prefixes, Hensel inversions, and exact Garner products"
)]

use core::ptr::{copy_nonoverlapping, write_bytes};

use core_anafis::Limb;

use crate::{
    add::Addition,
    arch::ArchKernels,
    div::Division,
    mul::{LowProduct, MulScratch, Schoolbook},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{
    BarrettDomain, LimbMontgomery, Modular, ModularDispatch, MontgomeryDomain, MontgomeryScratch,
};

impl Modular {
    /// Computes `base^exp mod modulus` via CRT and Garner recombination for a
    /// composite even modulus `modulus = 2^(zero_limbs * LIMB_BITS + low_bits) * M_odd`
    /// with `M_odd >= 3` odd.
    #[expect(
        clippy::too_many_lines,
        reason = "Top-down CRT flow keeps odd-cofactor extraction, odd/power-of-two reductions, and scalar/multi-limb Garner recombination sequential"
    )]
    pub fn pow_mod_even_crt_into<D: ModularDispatch>(
        base: &[Limb],
        exp: &[Limb],
        modulus: &[Limb],
        zero_limbs: usize,
        low_bits: u32,
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            zero_limbs < modulus.len(),
            "nonzero composite even modulus has active limbs"
        );
        debug_assert!(
            (zero_limbs > 0 || low_bits > 0) && low_bits < Limb::BITS,
            "CRT power-of-two factor must be positive"
        );
        // Extract `M_odd = modulus >> (zero_limbs * LIMB_BITS + low_bits)`.
        // When `low_bits == 0`, borrow the high slice directly without copying.
        // SAFETY: `zero_limbs < modulus.len()` bounds the nonzero tail.
        let tail = unsafe { modulus.get_unchecked(zero_limbs..) };
        let mut m_odd_owned = ScratchBuffer::new();
        let m_odd = if low_bits == 0 {
            tail
        } else {
            let slots = m_odd_owned.prepare_write(tail.len());
            // SAFETY: `tail` is nonempty and disjoint from `slots`; `0 < low_bits < Limb::BITS`.
            unsafe {
                let _ = ArchKernels::rshift_into_unchecked(
                    slots.as_mut_ptr().cast::<Limb>(),
                    tail.as_ptr(),
                    tail.len(),
                    low_bits,
                );
                m_odd_owned.commit_len(tail.len());
            }
            m_odd_owned.normalize();
            m_odd_owned.as_slice()
        };
        debug_assert!(
            m_odd.first().is_some_and(|&low| (low & 1) != 0) && m_odd != [1],
            "CRT odd cofactor must be odd and > 1"
        );
        // Step 1: `x1 = base^exp mod m_odd`.
        let mut x1 = ScratchBuffer::acquire(m_odd.len());
        if m_odd.len() == 1 {
            // SAFETY: `m_odd.len() == 1` and `m_odd != [1]` gives odd `m0 > 1`.
            let scalar = LimbMontgomery::new(unsafe { *m_odd.get_unchecked(0) });
            x1.set_limb(scalar.pow::<D, false>(base, exp));
        } else if m_odd.len() < D::MONTGOMERY_POW_MOD_THRESHOLD {
            let domain = MontgomeryDomain::new::<D, true>(m_odd);
            domain.pow::<D>(base, exp, &mut MontgomeryScratch::default(), false, &mut x1);
        } else {
            let domain = BarrettDomain::new::<D>(m_odd);
            domain.pow::<D>(base, exp, &mut MulScratch::default(), &mut x1);
        }

        // Step 2: `x2 = base^exp mod 2^k`.
        // SAFETY: `zero_limbs` came from a materialized slice, so `k_limbs` fits usize.
        let k_limbs = unsafe { zero_limbs.unchecked_add(usize::from(low_bits != 0)) };
        let top_mask = if low_bits == 0 {
            Limb::MAX
        } else {
            // SAFETY: `0 < low_bits < Limb::BITS`.
            Limb::MAX >> unsafe { Limb::BITS.unchecked_sub(low_bits) }
        };
        let mut x2 = ScratchBuffer::acquire(k_limbs);
        Self::pow_mod_power_of_two_into::<D>(base, exp, zero_limbs, low_bits, &mut x2);

        // Step 3: Garner recombination `t = (x2 - x1) * m_odd^-1 mod 2^k`,
        // followed by `out = x1 + t * m_odd < 2^k * m_odd = M`.
        // SAFETY: `m_odd` is nonempty and odd, so limb zero exists.
        let m_odd_low = unsafe { *m_odd.get_unchecked(0) };
        let inv0 = Division::modular_inverse_limb(m_odd_low);

        if k_limbs == 1 {
            let x2_0 = x2.first().copied().unwrap_or(0);
            let x1_0 = x1.first().copied().unwrap_or(0);
            let t0 = x2_0.wrapping_sub(x1_0).wrapping_mul(inv0) & top_mask;
            if t0 == 0 {
                out.copy_from_limbs(&x1);
                return;
            }
            // SAFETY: `m_odd` is materialized, so `m_odd.len() + 1` fits usize.
            let prod_len = unsafe { m_odd.len().unchecked_add(1) };
            let dst = out.prepare_write(prod_len);
            // SAFETY: `dst` reserves `m_odd.len() + 1` writable limbs disjoint from `m_odd`.
            unsafe {
                Schoolbook::mul_limb_unchecked(
                    dst.as_mut_ptr().cast::<Limb>(),
                    m_odd.as_ptr(),
                    m_odd.len(),
                    t0,
                );
                out.commit_len(prod_len);
            }
            out.normalize();
            if !x1.is_empty() {
                // `t0 >= 1` and `x1 < m_odd` prove `t0 * m_odd > x1`, so `out.len() >= x1.len()`.
                let carry = Addition::add_slice_in_place(out.as_limbs_mut(), &x1);
                if carry != 0 {
                    // SAFETY: `out.len() >= m_odd.len() >= x1.len()`.
                    let carry_tail = unsafe { out.as_limbs_mut().get_unchecked_mut(x1.len()..) };
                    if Addition::propagate_carry(carry_tail, 1) != 0 {
                        out.push_limb(1);
                    }
                }
            }
            return;
        }

        // General `k_limbs >= 2`: form `diff = (x2 - x1) mod B^k_limbs`.
        let mut diff = ScratchBuffer::acquire(k_limbs);
        let diff_buf = diff.prepare_write(k_limbs);
        let x2_copy = x2.len().min(k_limbs);
        // SAFETY: `x2_copy <= k_limbs`; copy + optional zero-fill initializes `0..k_limbs`.
        unsafe {
            let ptr = diff_buf.as_mut_ptr().cast::<Limb>();
            copy_nonoverlapping(x2.as_ptr(), ptr, x2_copy);
            if x2_copy < k_limbs {
                write_bytes(ptr.add(x2_copy), 0, k_limbs.unchecked_sub(x2_copy));
            }
            diff.commit_len(k_limbs);
        }
        let x1_sub = x1.len().min(k_limbs);
        if x1_sub > 0 {
            // SAFETY: `x1_sub <= x1.len()` and `x1_sub <= diff.len() == k_limbs`.
            let borrow =
                Addition::sub_slice_in_place(&mut diff, unsafe { x1.get_unchecked(..x1_sub) });
            if borrow != 0 && x1_sub < k_limbs {
                // SAFETY: `x1_sub < k_limbs` bounds the tail; escaping borrow wraps mod `B^k_limbs`.
                let _ = Addition::propagate_borrow(unsafe { diff.get_unchecked_mut(x1_sub..) }, 1);
            }
        }
        // SAFETY: `k_limbs >= 2` bounds `k_limbs - 1`.
        let last_idx = unsafe { k_limbs.unchecked_sub(1) };
        // SAFETY: `last_idx < k_limbs == diff.len()`.
        unsafe {
            *diff.get_unchecked_mut(last_idx) &= top_mask;
        }
        if Addition::normalized_len(&diff) == 0 {
            out.copy_from_limbs(&x1);
            return;
        }

        // Invert `m_odd mod B^k_limbs` via Hensel lifting.
        let mut m_odd_pad = ScratchBuffer::new();
        let m_odd_prefix = if m_odd.len() >= k_limbs {
            // SAFETY: branch establishes `m_odd.len() >= k_limbs`.
            unsafe { m_odd.get_unchecked(..k_limbs) }
        } else {
            let dst = m_odd_pad.prepare_write(k_limbs);
            // SAFETY: `m_odd.len() < k_limbs`; copy + zero-fill initializes `0..k_limbs`.
            unsafe {
                let ptr = dst.as_mut_ptr().cast::<Limb>();
                copy_nonoverlapping(m_odd.as_ptr(), ptr, m_odd.len());
                write_bytes(ptr.add(m_odd.len()), 0, k_limbs.unchecked_sub(m_odd.len()));
                m_odd_pad.commit_len(k_limbs);
            }
            m_odd_pad.as_slice()
        };
        let inverse = MontgomeryDomain::inverse_mod_radix::<D>(m_odd_prefix, inv0);

        // `t = (diff * inverse) mod 2^k`.
        let mut mul_scratch = MulScratch::default();
        let mut t_buf = ScratchBuffer::acquire(k_limbs);
        let t_slots = t_buf.prepare_write(k_limbs);
        LowProduct::mul::<D>(t_slots, &diff, &inverse, k_limbs, &mut mul_scratch);
        // SAFETY: `LowProduct::mul` initialized all `k_limbs` slots.
        unsafe {
            t_buf.commit_len(k_limbs);
            *t_buf.get_unchecked_mut(last_idx) &= top_mask;
        }
        t_buf.normalize();
        if t_buf.is_empty() {
            out.copy_from_limbs(&x1);
            return;
        }

        // `out = x1 + t * m_odd`.
        D::mul_into_sink(&t_buf, m_odd, out, &mut mul_scratch);
        if !x1.is_empty() {
            // `t_buf >= 1` and `x1 < m_odd` prove `t_buf * m_odd > x1`, so `out.len() >= x1.len()`.
            let carry = Addition::add_slice_in_place(out.as_limbs_mut(), &x1);
            if carry != 0 {
                // SAFETY: `out.len() >= m_odd.len() >= x1.len()`.
                let carry_tail = unsafe { out.as_limbs_mut().get_unchecked_mut(x1.len()..) };
                if Addition::propagate_carry(carry_tail, 1) != 0 {
                    out.push_limb(1);
                }
            }
        }
    }
}
