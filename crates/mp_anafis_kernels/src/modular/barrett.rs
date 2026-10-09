//! Barrett reduction and sliding-window exponentiation for arbitrary nonzero moduli.
//!
//! # References
//!
//! - P. Barrett, "Implementing the Rivest Shamir and Adleman Public Key
//!   Encryption Algorithm on a Standard Digital Signal Processor",
//!   *Advances in Cryptology — CRYPTO '86*, LNCS 263, 311–323, 1987.
//!   DOI: 10.1007/3-540-47721-7_24.

#![expect(
    unsafe_code,
    reason = "Bounded Barrett inputs supply nonempty quotient heads, disjoint product spans, initialized residue writes, and validated flat table slots"
)]

use core::{
    cmp::Ordering,
    mem::swap,
    ptr::{copy_nonoverlapping, write_bytes},
};

use core_anafis::{LIMB_BITS, Limb};

use crate::{
    add::Addition,
    arch::ArchKernels,
    div::Division,
    mul::{HighProduct, LowProduct, MulScratch},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Modular, ModularDispatch, PowerTable};

/// Reusable product storage for Barrett reduction and quotient reconstruction.
#[derive(Debug, Clone, Default)]
pub struct BarrettScratch {
    residue_product: ScratchBuffer,
    cross: ScratchBuffer,
    quotient_product: ScratchBuffer,
    carry_product: ScratchBuffer,
}

impl BarrettScratch {
    /// Creates an empty reusable Barrett scratch container without allocating.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            residue_product: ScratchBuffer::new(),
            cross: ScratchBuffer::new(),
            quotient_product: ScratchBuffer::new(),
            carry_product: ScratchBuffer::new(),
        }
    }
}

/// Barrett reduction domain for modular arithmetic modulo any nonzero `M`.
///
/// Stores the canonical modulus `M` (`k` limbs), the reciprocal
/// `mu = floor(B^(2k) / M)` where `B = 2^LIMB_BITS`, and a `(k + 1)`-limb
/// zero-extended copy of `M` used by bounded correction passes.
#[derive(Clone, Debug)]
pub struct BarrettDomain {
    modulus: ScratchBuffer,
    mu: ScratchBuffer,
    k: usize,
    modulus_pad: ScratchBuffer,
}

impl BarrettDomain {
    /// Creates a Barrett reduction domain for a canonical nonzero modulus.
    #[must_use]
    pub fn new<D: ModularDispatch>(modulus: &[Limb]) -> Self {
        debug_assert!(
            modulus.last().is_some_and(|&top| top != 0),
            "Barrett modulus must be canonical and non-zero"
        );
        let k = modulus.len();
        // SAFETY: materialized Limb slice spans <= isize::MAX bytes (Limb >= 2 bytes),
        // so `k + 1` and `2 * k + 1` fit `usize` on 16-, 32-, and 64-bit targets.
        let padded_len = unsafe { k.unchecked_add(1) };

        let mut mu = ScratchBuffer::new();
        if k == 1 {
            // SAFETY: `k == 1` bounds index zero of the nonzero modulus.
            let m0 = unsafe { *modulus.get_unchecked(0) };
            let _ = Division::div_rem_1::<D, true>(&[0, 0, 1], m0, &mut mu);
        } else {
            // SAFETY: materialized slice bound proves `2 * k` and `2 * k + 1` fit usize.
            let (two_k, b2k_len) = unsafe {
                let two_k = k.unchecked_mul(2);
                (two_k, two_k.unchecked_add(1))
            };
            let mut b2k = ScratchBuffer::new();
            let words = b2k.prepare_zeroed(b2k_len);
            // SAFETY: `two_k < b2k_len` bounds the top limb of `B^(2k)`.
            unsafe {
                *words.get_unchecked_mut(two_k) = 1;
            }
            Division::div_unscratched::<D>(&b2k, modulus, &mut mu);
        }

        let mut owned_modulus = ScratchBuffer::acquire(k);
        owned_modulus.copy_from_limbs(modulus);

        let mut modulus_pad = ScratchBuffer::acquire(padded_len);
        // SAFETY: reservation supplies `k + 1` aligned limbs disjoint from `modulus`.
        // Copy and guard write initialize the complete span before `set_len`.
        unsafe {
            copy_nonoverlapping(modulus.as_ptr(), modulus_pad.as_mut_ptr(), k);
            modulus_pad.as_mut_ptr().add(k).write(0);
            modulus_pad.set_len(padded_len);
        }

        Self {
            modulus: owned_modulus,
            mu,
            k,
            modulus_pad,
        }
    }

    /// Returns the canonical modulus limbs.
    #[must_use]
    #[inline]
    pub fn modulus(&self) -> &[Limb] {
        self.modulus.as_slice()
    }

    /// Returns the precomputed reciprocal `floor(B^(2k) / M)`.
    #[must_use]
    #[inline]
    pub fn mu(&self) -> &[Limb] {
        self.mu.as_slice()
    }

    /// Returns the modulus width `k` in limbs.
    #[must_use]
    #[inline]
    pub const fn limb_len(&self) -> usize {
        self.k
    }

    /// Writes `t mod modulus` into `out`, reusing quotient and low-product storage.
    ///
    /// Inputs below `B^(2k)` use the precomputed reciprocal; wider inputs fall
    /// back to division.
    pub fn reduce_into<D: ModularDispatch>(
        &self,
        t: &[Limb],
        out: &mut impl LimbSink,
        mul_scratch: &mut MulScratch,
        barrett_scratch: &mut BarrettScratch,
    ) {
        if t.len() <= self.k && Addition::cmp_limbs(t, &self.modulus) == Ordering::Less {
            out.copy_from_limbs(t);
            return;
        }
        if t.len() > self.k.saturating_mul(2) {
            Division::rem_unscratched::<D>(t, &self.modulus, out);
            return;
        }

        let _ = self.approximate_remainder::<D>(t, out, mul_scratch, barrett_scratch);

        let residue_len = self.modulus_pad.len();
        // SAFETY: `modulus_pad` holds `residue_len = k + 1` limbs.
        let modulus_pad = unsafe { self.modulus_pad.get_unchecked(..residue_len) };
        // The Barrett error bound guarantees at most two corrections when `t < B^(2k)`.
        for _ in 0..2 {
            // SAFETY: `approximate_remainder` committed `residue_len` limbs to `out`,
            // and in-place subtraction preserves that length; equal lengths let LLVM
            // eliminate the unequal-length branches inside `cmp_limbs`.
            let residue = unsafe { out.as_limbs().get_unchecked(..residue_len) };
            if Addition::cmp_limbs(residue, modulus_pad) == Ordering::Less {
                break;
            }
            // SAFETY: `out` and `modulus_pad` both hold `residue_len = k + 1 >= 2`
            // disjoint initialized limbs.
            let borrow = unsafe {
                ArchKernels::sub_limbs_unchecked(
                    out.as_limbs_mut().as_mut_ptr(),
                    modulus_pad.as_ptr(),
                    residue_len,
                )
            };
            debug_assert_eq!(borrow, 0, "the correction subtracts an ordered modulus");
        }
        out.normalize();
        debug_assert_eq!(
            Addition::cmp_limbs(out.as_limbs(), &self.modulus),
            Ordering::Less,
            "Barrett error exceeded bound"
        );
    }

    /// Divides a caller-proved canonical input in `modulus..B^(2k)`.
    ///
    /// # Safety
    ///
    /// The caller must establish `modulus <= t < B^(2k)`, where `B = 2^LIMB_BITS`.
    pub unsafe fn div_rem_bounded_unchecked<D: ModularDispatch>(
        &self,
        t: &[Limb],
        q_out: &mut impl LimbSink,
        r_out: &mut impl LimbSink,
        mul_scratch: &mut MulScratch,
        barrett_scratch: &mut BarrettScratch,
    ) {
        debug_assert!(
            Addition::cmp_limbs(t, &self.modulus) != Ordering::Less,
            "bounded Barrett input is at least the modulus"
        );
        debug_assert!(
            t.len() <= self.k.saturating_mul(2),
            "bounded Barrett input is below B^(2k)"
        );
        let quotient = self.approximate_remainder::<D>(t, r_out, mul_scratch, barrett_scratch);
        q_out.copy_from_limbs(quotient);

        let residue_len = self.modulus_pad.len();
        // SAFETY: `modulus_pad` holds `residue_len = k + 1` limbs.
        let modulus_pad = unsafe { self.modulus_pad.get_unchecked(..residue_len) };
        // The Barrett error bound guarantees at most two corrections when `t < B^(2k)`.
        for _ in 0..2 {
            // SAFETY: `approximate_remainder` committed `residue_len` limbs to `r_out`.
            let residue = unsafe { r_out.as_limbs().get_unchecked(..residue_len) };
            if Addition::cmp_limbs(residue, modulus_pad) == Ordering::Less {
                break;
            }
            // SAFETY: `r_out` and `modulus_pad` both hold `residue_len = k + 1 >= 2`
            // disjoint initialized limbs.
            let borrow = unsafe {
                ArchKernels::sub_limbs_unchecked(
                    r_out.as_limbs_mut().as_mut_ptr(),
                    modulus_pad.as_ptr(),
                    residue_len,
                )
            };
            debug_assert_eq!(borrow, 0, "the correction subtracts an ordered modulus");
            if Addition::propagate_carry(q_out.as_limbs_mut(), 1) != 0 {
                q_out.push_limb(1);
            }
        }
        r_out.normalize();
        debug_assert_eq!(
            Addition::cmp_limbs(r_out.as_limbs(), &self.modulus),
            Ordering::Less,
            "Barrett error exceeded bound"
        );
    }

    /// Computes `base^exp mod modulus` into `out` via sliding-window exponentiation
    /// with a single contiguous pooled odd-power slab.
    #[expect(
        clippy::too_many_lines,
        reason = "Top-down Barrett exponentiation keeps base reduction, cold wide-exponent fallback, odd-power table fill, and sliding-window scan sequential"
    )]
    pub fn pow<D: ModularDispatch>(
        &self,
        base: &[Limb],
        exp: &[Limb],
        mul_scratch: &mut MulScratch,
        out: &mut impl LimbSink,
    ) {
        if self.modulus.as_slice() == [1] {
            out.clear();
            return;
        }
        if exp.is_empty() {
            out.set_limb(1);
            return;
        }
        if base.is_empty() {
            out.clear();
            return;
        }

        let mut barrett_scratch = BarrettScratch::new();
        let mut temp_prod = ScratchBuffer::new();
        let mut result = ScratchBuffer::acquire(self.k);
        let mut next_res = ScratchBuffer::acquire(self.k);
        if Addition::cmp_limbs(base, &self.modulus) == Ordering::Less {
            next_res.copy_from_limbs(base);
        } else {
            self.reduce_into::<D>(base, &mut next_res, mul_scratch, &mut barrett_scratch);
        }
        if next_res.is_empty() {
            out.clear();
            return;
        }
        let Some(bits) = Modular::significant_bits(exp) else {
            let reduced_base = next_res;
            result.copy_from_limbs(&reduced_base);
            let mut scratch_res = ScratchBuffer::acquire(self.k);
            PowerTable::binary_ladder(exp, |set| {
                D::sqr_into_sink(&result, &mut temp_prod, mul_scratch);
                self.reduce_into::<D>(
                    &temp_prod,
                    &mut scratch_res,
                    mul_scratch,
                    &mut barrett_scratch,
                );
                swap(&mut result, &mut scratch_res);
                if set {
                    D::mul_into_sink(&result, &reduced_base, &mut temp_prod, mul_scratch);
                    self.reduce_into::<D>(
                        &temp_prod,
                        &mut scratch_res,
                        mul_scratch,
                        &mut barrett_scratch,
                    );
                    swap(&mut result, &mut scratch_res);
                }
            });
            out.copy_from_limbs(&result);
            return;
        };

        let mut plan = Modular::window_plan::<false>(exp, bits);
        let mut table = PowerTable::for_plan(&mut plan, self.k);
        let window = plan.width;
        let table_size = plan.powers;
        table.write_slot(0, &next_res);

        if table_size > 1 {
            // Reuse `result` temporarily to hold `base^2 mod M` while filling odd powers.
            D::sqr_into_sink(&next_res, &mut temp_prod, mul_scratch);
            self.reduce_into::<D>(&temp_prod, &mut result, mul_scratch, &mut barrett_scratch);
            for i in 1..table_size {
                // SAFETY: `i - 1 < table_size <= 32`; slot `i - 1` was initialized above.
                let previous = unsafe { table.slot(i.unchecked_sub(1)) };
                D::mul_into_sink(previous, &result, &mut temp_prod, mul_scratch);
                self.reduce_into::<D>(&temp_prod, &mut next_res, mul_scratch, &mut barrett_scratch);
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
                D::sqr_into_sink(&result, &mut temp_prod, mul_scratch);
                self.reduce_into::<D>(&temp_prod, &mut next_res, mul_scratch, &mut barrett_scratch);
                swap(&mut result, &mut next_res);
                // SAFETY: loop condition proves `bit_pos > 0`.
                bit_pos = unsafe { bit_pos.unchecked_sub(1) };
            } else {
                let (table_index, consumed) = Modular::window(exp, bit_pos, window);
                for _ in 0..consumed {
                    D::sqr_into_sink(&result, &mut temp_prod, mul_scratch);
                    self.reduce_into::<D>(
                        &temp_prod,
                        &mut next_res,
                        mul_scratch,
                        &mut barrett_scratch,
                    );
                    swap(&mut result, &mut next_res);
                }
                // SAFETY: planning scans these same odd windows and initializes every slot.
                let odd_power = unsafe { table.slot(table_index) };
                D::mul_into_sink(&result, odd_power, &mut temp_prod, mul_scratch);
                self.reduce_into::<D>(&temp_prod, &mut next_res, mul_scratch, &mut barrett_scratch);
                swap(&mut result, &mut next_res);
                // SAFETY: `1 <= consumed <= bit_pos` follows from window extraction.
                bit_pos = unsafe { bit_pos.unchecked_sub(consumed) };
            }
        }
        out.copy_from_limbs(&result);
    }

    /// Returns a normalized quotient estimate and writes `t - q * M mod B^(k + 1)`
    /// into `out`, with `floor(t / M) - 2 <= q <= floor(t / M)`.
    ///
    /// Entering inputs lie in `[M, B^(2k))`. The integer difference is
    /// nonnegative and below `3 * M < B^(k + 1)`, so its wrapped `(k + 1)`-limb
    /// subtraction equals the exact integer difference.
    fn approximate_remainder<'scratch, D: ModularDispatch>(
        &self,
        t_limbs: &[Limb],
        out: &mut impl LimbSink,
        mul_scratch: &mut MulScratch,
        barrett_scratch: &'scratch mut BarrettScratch,
    ) -> &'scratch [Limb] {
        let residue_len = self.modulus_pad.len();
        debug_assert!(
            t_limbs.len() >= self.k,
            "the entering input is at least the modulus"
        );
        // SAFETY: nonzero modulus proves `k >= 1`; `t >= M` proves `t.len() >= k`.
        let head = unsafe { t_limbs.get_unchecked(self.k.unchecked_sub(1)..) };
        // `mu >= B^k` has at least `k + 1` limbs. Together with the nonempty head,
        // its product has more than `residue_len = k + 1` limbs.
        let mut quotient: &[Limb] = HighProduct::mul::<D>(
            head,
            &self.mu,
            residue_len,
            &mut barrett_scratch.quotient_product,
            &mut barrett_scratch.carry_product,
            mul_scratch,
        );
        while let Some((&0, lower)) = quotient.split_last() {
            quotient = lower;
        }

        let low_len = t_limbs.len().min(residue_len);
        let write = out.prepare_write(residue_len);
        // SAFETY: `prepare_write(residue_len)` reserves `k + 1` aligned limbs
        // disjoint from `t`. Copy + optional zero-fill initialize `0..residue_len`.
        unsafe {
            let dst_ptr = write.as_mut_ptr().cast::<Limb>();
            copy_nonoverlapping(t_limbs.as_ptr(), dst_ptr, low_len);
            if low_len < residue_len {
                write_bytes(dst_ptr.add(low_len), 0, residue_len.unchecked_sub(low_len));
            }
            out.commit_len(residue_len);
        }
        if quotient.is_empty() {
            return quotient;
        }
        // `q <= floor(t / M) < B^(k + 1)` because `t < B^(2k)` and `M >= B^(k - 1)`.
        debug_assert!(
            quotient.len() <= residue_len,
            "Barrett's estimate is below B^(k + 1)"
        );
        barrett_scratch
            .residue_product
            .reset_with_capacity(residue_len);
        // SAFETY: `quotient` has `1..=k + 1` limbs, `modulus` has `k > 0` limbs
        // with a zero guard in `modulus_pad`. All owners are disjoint; both
        // writers initialize all `residue_len` limbs before `set_len`.
        unsafe {
            let product = barrett_scratch
                .residue_product
                .spare_capacity_mut()
                .get_unchecked_mut(..residue_len);
            if quotient.len() == residue_len {
                LowProduct::mul::<D>(
                    product,
                    quotient,
                    &self.modulus_pad,
                    residue_len,
                    mul_scratch,
                );
            } else {
                let _ = LowProduct::mul_with_guard::<D>(
                    &self.modulus,
                    quotient,
                    product,
                    &mut barrett_scratch.carry_product,
                    &mut barrett_scratch.cross,
                    mul_scratch,
                );
            }
            barrett_scratch.residue_product.set_len(residue_len);
        }
        // SAFETY: `out` and `residue_product` both hold `residue_len = k + 1 >= 2`
        // disjoint initialized limbs.
        unsafe {
            let _ = ArchKernels::sub_limbs_unchecked(
                out.as_limbs_mut().as_mut_ptr(),
                barrett_scratch.residue_product.as_ptr(),
                residue_len,
            );
        }
        quotient
    }
}
