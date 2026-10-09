//! Sliding-window modular exponentiation in [`MontgomeryDomain`].
//!
//! General-width odd powers occupy a single contiguous pooled slab
//! (`table_size * n` limbs) instead of up to 32 independent heap buffers,
//! eliminating per-call allocator churn and keeping the table cache-resident.

#![expect(
    unsafe_code,
    reason = "Positive exponent widths, flat table dimensions, and windows in 1..=6 bound exact decrements, exponent reads, and odd-power table slices"
)]

use core::mem::swap;

use core_anafis::{LIMB_BITS, Limb};

use crate::scratch::{LimbSink, ScratchBuffer};

use super::{
    InlineMontgomery, LimbMontgomery, Modular, ModularDispatch, MontgomeryDomain,
    MontgomeryScratch, PowerTable,
};

impl MontgomeryDomain {
    /// Computes `base^exp mod M` (or `base^exp * R mod M` when `raw` is `true`)
    /// into `out`.
    ///
    /// Construction must request `ENCODE = true`.
    #[expect(
        clippy::too_many_lines,
        reason = "Top-down Montgomery exponentiation keeps fixed-width dispatch, cold wide-exponent fallback, odd-power table fill, and sliding-window scan sequential"
    )]
    pub fn pow<D: ModularDispatch>(
        &self,
        base: &[Limb],
        exp: &[Limb],
        scratch: &mut MontgomeryScratch,
        raw: bool,
        out: &mut impl LimbSink,
    ) {
        let m_limbs = self.modulus.as_slice();
        if m_limbs == [1] {
            out.clear();
            return;
        }
        if exp.is_empty() {
            if raw {
                self.transform_into::<D>(&[1], out, scratch);
            } else {
                out.set_limb(1);
            }
            return;
        }
        if base.is_empty() {
            out.clear();
            return;
        }
        match m_limbs.len() {
            1 => {
                // SAFETY: branch establishes `m_limbs.len() == 1` and `m_limbs != [1]`,
                // so `m0 > 1` is odd.
                let scalar = LimbMontgomery::new(unsafe { *m_limbs.get_unchecked(0) });
                let result = if raw {
                    scalar.pow::<D, true>(base, exp)
                } else {
                    scalar.pow::<D, false>(base, exp)
                };
                out.set_limb(result);
                return;
            }
            2 => {
                InlineMontgomery::<2>::pow::<D>(self, base, exp, raw, out);
                return;
            }
            3 => {
                InlineMontgomery::<3>::pow::<D>(self, base, exp, raw, out);
                return;
            }
            4 => {
                InlineMontgomery::<4>::pow::<D>(self, base, exp, raw, out);
                return;
            }
            _ => {}
        }

        let Some(bits) = Modular::significant_bits(exp) else {
            let n = m_limbs.len();
            let mut encoded = ScratchBuffer::acquire(n);
            self.transform_into::<D>(base, &mut encoded, scratch);
            let mut result = ScratchBuffer::acquire(n);
            result.copy_from_limbs(&encoded);
            let mut next_res = ScratchBuffer::acquire(n);
            PowerTable::binary_ladder(exp, |set| {
                self.square_into::<D>(&result, &mut next_res, scratch);
                swap(&mut result, &mut next_res);
                if set {
                    self.mul_into::<D>(&result, &encoded, &mut next_res, scratch);
                    swap(&mut result, &mut next_res);
                }
            });
            if raw {
                out.copy_from_limbs(&result);
            } else {
                self.reduce_into::<D>(&result, out, scratch);
            }
            return;
        };
        let n = m_limbs.len();
        let mut plan = Modular::window_plan::<false>(exp, bits);
        let mut table = PowerTable::for_plan(&mut plan, n);
        let window = plan.width;
        let table_size = plan.powers;

        let mut result = ScratchBuffer::acquire(n);
        let mut next_res = ScratchBuffer::acquire(n);

        // Slot 0: encoded base `base * R mod M`.
        self.transform_into::<D>(base, &mut next_res, scratch);
        table.write_slot(0, &next_res);

        if table_size > 1 {
            // Reuse `result` temporarily to hold `base^2` while building odd powers.
            self.square_into::<D>(&next_res, &mut result, scratch);
            for i in 1..table_size {
                // SAFETY: `i - 1 < table_size <= 32`; slot `i - 1` was initialized above.
                let previous = unsafe { table.slot(i.unchecked_sub(1)) };
                self.mul_into::<D>(previous, &result, &mut next_res, scratch);
                table.write_slot(i, &next_res);
            }
        }

        let (initial, initial_len) = plan.initial;
        // SAFETY: planning includes `initial < table_size` in the initialized prefix.
        result.copy_from_limbs(unsafe { table.slot(initial) });
        // SAFETY: the leading window consumes `1..=min(window, bits)` bits.
        let mut bit_pos = unsafe { bits.unchecked_sub(initial_len) };
        while bit_pos > 0 {
            // SAFETY: `0 < bit_pos <= bits` bounds the exponent bit within `exp`.
            let bit = unsafe {
                let index = bit_pos.unchecked_sub(1);
                (*exp.get_unchecked(index >> LIMB_BITS.trailing_zeros())
                    >> (index & (LIMB_BITS - 1)))
                    & 1
            };
            if bit == 0 {
                self.square_into::<D>(&result, &mut next_res, scratch);
                swap(&mut result, &mut next_res);
                // SAFETY: loop condition proves `bit_pos > 0`.
                bit_pos = unsafe { bit_pos.unchecked_sub(1) };
            } else {
                let (table_index, consumed) = Modular::window(exp, bit_pos, window);
                for _ in 0..consumed {
                    self.square_into::<D>(&result, &mut next_res, scratch);
                    swap(&mut result, &mut next_res);
                }
                // SAFETY: planning scans these same odd windows and initializes every referenced slot.
                let odd_power = unsafe { table.slot(table_index) };
                self.mul_into::<D>(&result, odd_power, &mut next_res, scratch);
                swap(&mut result, &mut next_res);
                // SAFETY: `1 <= consumed <= bit_pos` follows from window extraction.
                bit_pos = unsafe { bit_pos.unchecked_sub(consumed) };
            }
        }

        if raw {
            out.copy_from_limbs(&result);
        } else {
            // Decoding is REDC(result); write directly into caller's sink.
            self.reduce_into::<D>(&result, out, scratch);
        }
    }
}
