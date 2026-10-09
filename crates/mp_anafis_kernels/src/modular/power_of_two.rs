//! Power-of-two modular exponentiation (`base^exp mod 2^k`).
//!
//! - Even bases with `v_2(base) * exp >= k` collapse immediately to `0`.
//! - Single-limb powers of two (`k <= LIMB_BITS`) execute in a single register
//!   via wrapping multiplication with one final bitmask.
//! - Multi-limb powers of two (`k > LIMB_BITS`) execute modulo `B^w`
//!   (`w = ceil(k / LIMB_BITS)`) using [`LowProduct`] and one final top-limb mask.

#![expect(
    unsafe_code,
    reason = "Power-of-two limb/bit decompositions, positive exponents, and validated flat table dimensions bound unchecked slice accesses and exact shifts"
)]

use core::{
    mem::{MaybeUninit, swap},
    ptr::{copy_nonoverlapping, write_bytes},
};

use core_anafis::{LIMB_BITS, Limb};

use crate::{
    add::Addition,
    mul::{LowProduct, MulScratch},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Modular, ModularDispatch, PowerTable};

impl Modular {
    /// Computes `base^exp mod 2^(zero_limbs * LIMB_BITS + low_bits)` into `out`.
    ///
    /// Requires a positive exponent (`!exp.is_empty()`) and a positive shift
    /// (`zero_limbs > 0 || low_bits > 0`) with `low_bits < Limb::BITS`.
    pub fn pow_mod_power_of_two_into<D: ModularDispatch>(
        base: &[Limb],
        exp: &[Limb],
        zero_limbs: usize,
        low_bits: u32,
        out: &mut impl LimbSink,
    ) {
        debug_assert!(!exp.is_empty(), "positive exponent required");
        debug_assert!(
            (zero_limbs > 0 || low_bits > 0) && low_bits < Limb::BITS,
            "positive canonical power-of-two modulus required"
        );
        if base.is_empty() {
            out.clear();
            return;
        }
        if base == [1] {
            out.set_limb(1);
            return;
        }

        // O(1) zero test for even bases: `base = 2^v * u` has `base^exp == 0 (mod 2^k)`
        // whenever `v * exp >= k`. Widened `u128` bit counts avoid overflow on all widths.
        let (base_zlimbs, base_zbits) = Addition::trailing_zero_parts(base);
        if base_zlimbs > 0 || base_zbits > 0 {
            // SAFETY: widening usize and LIMB_BITS to u128 is infallible on 16/32/64-bit
            // targets, and materialized limb counts keep the product well below `u128::MAX`.
            let (base_tz, mod_tz) = unsafe {
                let bpl = u128::try_from(LIMB_BITS).unwrap_unchecked();
                (
                    u128::try_from(base_zlimbs)
                        .unwrap_unchecked()
                        .unchecked_mul(bpl)
                        .unchecked_add(u128::from(base_zbits)),
                    u128::try_from(zero_limbs)
                        .unwrap_unchecked()
                        .unchecked_mul(bpl)
                        .unchecked_add(u128::from(low_bits)),
                )
            };
            let exp_capped = match exp {
                [low] => {
                    // SAFETY: widening usize to u128 is infallible on 16/32/64-bit targets.
                    unsafe { u128::try_from(*low).unwrap_unchecked() }
                }
                [low, high] => {
                    // SAFETY: widening usize to u128 is infallible; LIMB_BITS <= 64 < 128.
                    unsafe {
                        (u128::try_from(*high).unwrap_unchecked() << LIMB_BITS)
                            | u128::try_from(*low).unwrap_unchecked()
                    }
                }
                _ => u128::MAX,
            };
            if base_tz.saturating_mul(exp_capped) >= mod_tz {
                out.clear();
                return;
            }
        }

        // Single-limb power of two (`k <= LIMB_BITS`): `2^k | B` lets the ladder run
        // purely in native wrapping arithmetic with a single final bitmask.
        if zero_limbs == 0 || (zero_limbs == 1 && low_bits == 0) {
            let mask = if zero_limbs == 1 {
                Limb::MAX
            } else {
                // SAFETY: `0 < low_bits < Limb::BITS` makes the right shift valid.
                Limb::MAX >> unsafe { Limb::BITS.unchecked_sub(low_bits) }
            };
            // SAFETY: non-empty `base` bounds index zero.
            let b0 = unsafe { *base.get_unchecked(0) } & mask;
            out.set_limb(pow_mod_word(b0, exp) & mask);
            return;
        }

        // Multi-limb power of two: `w = ceil(k / LIMB_BITS) >= 2`.
        // SAFETY: `zero_limbs` came from a materialized limb slice (`<= isize::MAX / 2`).
        let width = unsafe { zero_limbs.unchecked_add(usize::from(low_bits != 0)) };
        let top_mask = if low_bits == 0 {
            Limb::MAX
        } else {
            // SAFETY: `0 < low_bits < Limb::BITS`.
            Limb::MAX >> unsafe { Limb::BITS.unchecked_sub(low_bits) }
        };
        pow_mod_radix_power::<D>(base, exp, width, top_mask, out);
    }
}

/// Computes `base^exp mod B` in a single register using sliding windows.
fn pow_mod_word(base: Limb, exp: &[Limb]) -> Limb {
    let Some(bits) = Modular::significant_bits(exp) else {
        let mut value = base;
        PowerTable::binary_ladder(exp, |set| {
            value = value.wrapping_mul(value);
            if set {
                value = value.wrapping_mul(base);
            }
        });
        return value;
    };
    let plan = Modular::window_plan::<true>(exp, bits);
    let window = plan.width;
    let table_size = plan.powers;
    let mut powers = [MaybeUninit::<Limb>::uninit(); Modular::ODD_POWER_CAPACITY];
    // SAFETY: index zero is within `ODD_POWER_CAPACITY`.
    unsafe {
        let _ = powers.get_unchecked_mut(0).write(base);
    }
    if table_size > 1 {
        let square = base.wrapping_mul(base);
        let mut previous = base;
        for index in 1..table_size {
            previous = previous.wrapping_mul(square);
            // SAFETY: `index < table_size <= 32`.
            unsafe {
                let _ = powers.get_unchecked_mut(index).write(previous);
            }
        }
    }
    let (initial, consumed) = plan.initial;
    // SAFETY: `initial < table_size` was initialized above.
    let mut value = unsafe { powers.get_unchecked(initial).assume_init() };
    // SAFETY: `consumed <= bits`.
    let mut remaining = unsafe { bits.unchecked_sub(consumed) };
    while remaining != 0 {
        // SAFETY: `remaining > 0`.
        let index = unsafe { remaining.unchecked_sub(1) };
        // SAFETY: `index < bits` addresses an initialized exponent limb.
        let bit = unsafe { *exp.get_unchecked(index >> LIMB_BITS.trailing_zeros()) }
            >> (index & (LIMB_BITS - 1))
            & 1;
        if bit == 0 {
            value = value.wrapping_mul(value);
            remaining = index;
        } else {
            let (slot, length) = Modular::window(exp, remaining, window);
            for _ in 0..length {
                value = value.wrapping_mul(value);
            }
            // SAFETY: `slot < table_size` was initialized above.
            value = value.wrapping_mul(unsafe { powers.get_unchecked(slot).assume_init() });
            // SAFETY: `length <= remaining`.
            remaining = unsafe { remaining.unchecked_sub(length) };
        }
    }
    value
}

/// Computes `(base^exp mod B^width)` with the top limb masked by `top_mask`.
fn pow_mod_radix_power<D: ModularDispatch>(
    base: &[Limb],
    exp: &[Limb],
    width: usize,
    top_mask: Limb,
    out: &mut impl LimbSink,
) {
    debug_assert!(width >= 2, "multi-limb power-of-two width >= 2");
    let mut mul_scratch = MulScratch::default();
    let mut base_padded = ScratchBuffer::acquire(width);
    copy_padded_prefix(&mut base_padded, base, width);
    let mut result = ScratchBuffer::acquire(width);
    let mut next_res = ScratchBuffer::acquire(width);
    let low_mul = |a: &[Limb], b: &[Limb], dst: &mut ScratchBuffer, scratch: &mut MulScratch| {
        let slots = dst.prepare_write(width);
        LowProduct::mul::<D>(slots, a, b, width, scratch);
        // SAFETY: `LowProduct::mul` initialized all `width` slots.
        unsafe {
            dst.commit_len(width);
        }
    };

    if let Some(bits) = Modular::significant_bits(exp) {
        let mut plan = Modular::window_plan::<false>(exp, bits);
        let mut table = PowerTable::for_plan(&mut plan, width);
        let window = plan.width;
        let table_size = plan.powers;
        table.write_slot(0, &base_padded);
        if table_size > 1 {
            // Reuse `result` temporarily to hold `base^2 mod B^width`.
            low_mul(&base_padded, &base_padded, &mut result, &mut mul_scratch);
            for i in 1..table_size {
                // SAFETY: `i - 1 < table_size <= 32`; slot `i - 1` was initialized above.
                let prev = unsafe { table.slot(i.unchecked_sub(1)) };
                low_mul(prev, &result, &mut next_res, &mut mul_scratch);
                table.write_slot(i, &next_res);
            }
        }

        let (initial, initial_len) = plan.initial;
        // SAFETY: `initial < table_size` was initialized above.
        copy_padded_prefix(&mut result, unsafe { table.slot(initial) }, width);
        // SAFETY: `initial_len <= bits`.
        let mut bit_pos = unsafe { bits.unchecked_sub(initial_len) };
        while bit_pos > 0 {
            // SAFETY: `0 < bit_pos <= bits`.
            let bit = unsafe {
                let index = bit_pos.unchecked_sub(1);
                (*exp.get_unchecked(index >> LIMB_BITS.trailing_zeros())
                    >> (index & (LIMB_BITS - 1)))
                    & 1
            };
            if bit == 0 {
                low_mul(&result, &result, &mut next_res, &mut mul_scratch);
                swap(&mut result, &mut next_res);
                // SAFETY: `bit_pos > 0`.
                bit_pos = unsafe { bit_pos.unchecked_sub(1) };
            } else {
                let (slot, consumed) = Modular::window(exp, bit_pos, window);
                for _ in 0..consumed {
                    low_mul(&result, &result, &mut next_res, &mut mul_scratch);
                    swap(&mut result, &mut next_res);
                }
                // SAFETY: `slot < table_size` was initialized above.
                let odd_power = unsafe { table.slot(slot) };
                low_mul(&result, odd_power, &mut next_res, &mut mul_scratch);
                swap(&mut result, &mut next_res);
                // SAFETY: `consumed <= bit_pos`.
                bit_pos = unsafe { bit_pos.unchecked_sub(consumed) };
            }
        }
    } else {
        copy_padded_prefix(&mut result, &base_padded, width);
        PowerTable::binary_ladder(exp, |set| {
            low_mul(&result, &result, &mut next_res, &mut mul_scratch);
            swap(&mut result, &mut next_res);
            if set {
                low_mul(&result, &base_padded, &mut next_res, &mut mul_scratch);
                swap(&mut result, &mut next_res);
            }
        });
    }

    // SAFETY: `width >= 2` bounds `width - 1 < result.len() == width`.
    unsafe {
        *result.get_unchecked_mut(width.unchecked_sub(1)) &= top_mask;
    }
    out.copy_from_limbs(&result);
}

/// Copies `min(src.len(), width)` limbs into `dst` and zero-pads any remaining tail.
#[inline]
fn copy_padded_prefix(dst: &mut ScratchBuffer, src: &[Limb], width: usize) {
    let copy_len = src.len().min(width);
    let slots = dst.prepare_write(width);
    // SAFETY: `copy_len <= width`; copy + optional zero-fill initializes `0..width`.
    unsafe {
        let ptr = slots.as_mut_ptr().cast::<Limb>();
        copy_nonoverlapping(src.as_ptr(), ptr, copy_len);
        if copy_len < width {
            write_bytes(ptr.add(copy_len), 0, width.unchecked_sub(copy_len));
        }
        dst.commit_len(width);
    }
}
