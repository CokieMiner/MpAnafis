//! Product-based and scalar Montgomery reduction (REDC).
//!
//! For `R = B^n`, `I = M^-1 mod R`, and `q = t_low * I mod R`, `q * M` and `t`
//! share identical low halves. Thus `(t - q * M) / R = t_high - floor(q * M / R)`
//! lies in `(-M, M)` when `0 <= t < M * R`. One conditional addition of `M`
//! after a borrow restores the canonical range `[0, M)`.

#![expect(
    unsafe_code,
    reason = "Odd-domain construction and materialized modulus widths establish fixed product spans, initialized outputs, and disjoint refinement partitions"
)]

use core::{
    cmp::Ordering,
    ptr::{copy_nonoverlapping, write_bytes},
};

use core_anafis::Limb;

#[cfg(not(target_pointer_width = "16"))]
use crate::mul::Ssa;
use crate::{
    add::Addition,
    arch::ArchKernels,
    mul::{HighProduct, LowProduct, MulScratch},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{ModularDispatch, MontgomeryDomain, MontgomeryScratch};

impl MontgomeryDomain {
    /// Writes `t / R mod M` into `out` for canonical `0 <= t < M * R`, where
    /// `R = B^n` and `n = M.len()`.
    ///
    /// Small domains (`n <= D::MONTGOMERY_CIOS_MAX_LIMBS`) use scalar
    /// cancellation. Wider domains form `q = t_low * M^-1 mod R` via
    /// [`LowProduct`] and reconstruct `floor(q * M / R)` via cyclic
    /// `B^w - 1` wrapping or [`HighProduct`], writing the final residue
    /// directly into `out`.
    pub fn reduce_into<D: ModularDispatch>(
        &self,
        t: &[Limb],
        out: &mut impl LimbSink,
        scratch: &mut MontgomeryScratch,
    ) {
        if t.is_empty() || self.modulus.as_slice() == [1] {
            out.clear();
            return;
        }
        let n = self.modulus.len();
        if self.inverse.is_empty() {
            // SAFETY: materialized modulus spans <= isize::MAX bytes, so `2 * n` fits usize.
            let double_n = unsafe { n.unchecked_mul(2) };
            let copy_len = t.len().min(double_n);
            debug_assert!(
                t.get(double_n).is_none_or(|&guard| guard == 0),
                "bounded Montgomery input t < M * R fits in 2n limbs"
            );
            let buf = scratch.product.prepare_write(double_n);
            // SAFETY: `copy_len <= double_n`; copying `t[..copy_len]` and optional
            // zero-fill of `copy_len..double_n` initializes `0..double_n`.
            unsafe {
                let ptr = buf.as_mut_ptr().cast::<Limb>();
                copy_nonoverlapping(t.as_ptr(), ptr, copy_len);
                if copy_len < double_n {
                    write_bytes(ptr.add(copy_len), 0, double_n.unchecked_sub(copy_len));
                }
                scratch.product.commit_len(double_n);
            }
            self.reduce_scalar_buffer(scratch.product.as_mut_slice(), out);
            return;
        }
        if t.len() < n {
            // Pad short inputs (`t < R`) into `scratch.product` so `carry_product`
            // remains untouched at cyclic widths.
            let buf = scratch.product.prepare_write(n);
            // SAFETY: `t.len() < n`; copy + zero-fill initializes `0..n`.
            unsafe {
                let ptr = buf.as_mut_ptr().cast::<Limb>();
                copy_nonoverlapping(t.as_ptr(), ptr, t.len());
                write_bytes(ptr.add(t.len()), 0, n.unchecked_sub(t.len()));
                scratch.product.commit_len(n);
            }
            self.reduce_product_parts::<D>(
                &scratch.product,
                out,
                &mut scratch.coefficients,
                &mut scratch.high_product,
                &mut scratch.carry_product,
                &mut scratch.multiplication,
            );
            return;
        }
        self.reduce_product_parts::<D>(
            t,
            out,
            &mut scratch.coefficients,
            &mut scratch.high_product,
            &mut scratch.carry_product,
            &mut scratch.multiplication,
        );
    }

    /// Cancels the low `n` digits of an initialized `2n`-limb mutable buffer
    /// representing `0 <= t < M * R` and writes the canonical residue to `out`.
    ///
    /// Processes two low digits per pass (`redc_2`) using `-M^-1 mod B^2` to
    /// halve memory passes over `modulus`, followed by a single-limb tail pass
    /// whenever `n` is odd.
    pub fn reduce_scalar_buffer(&self, limbs: &mut [Limb], out: &mut impl LimbSink) {
        let modulus = self.modulus.as_slice();
        let n = modulus.len();
        // SAFETY: materialized modulus spans <= isize::MAX bytes, so `2 * n` fits usize.
        let double_n = unsafe { n.unchecked_mul(2) };
        debug_assert_eq!(limbs.len(), double_n, "scalar REDC buffer has 2n limbs");
        let mut pending_carry = 0;
        let pairs = n >> 1;
        if pairs != 0 {
            let redc_2 = ArchKernels::selected_monty_redc_2_step_unchecked();
            let [inv0, inv1] = self.m_inv2;
            for pair in 0..pairs {
                // SAFETY: `pair < floor(n / 2)` bounds `index = 2 * pair <= n - 2`,
                // so `index + 1 < n` and `index + n + 2 <= 2n = limbs.len()`.
                let index = unsafe { pair.unchecked_mul(2) };
                // SAFETY: `index + 1 < n < 2n` bounds the initialized low digit pair.
                let (t0, t1) = unsafe {
                    (
                        *limbs.get_unchecked(index),
                        *limbs.get_unchecked(index.unchecked_add(1)),
                    )
                };
                // `q = (t0 + t1 * B) * (-M^-1 mod B^2) mod B^2` cancels both low digits.
                let (q0, q_hi) = ArchKernels::mul_limb_lo_hi(t0, inv0);
                let q1 = q_hi
                    .wrapping_add(t0.wrapping_mul(inv1))
                    .wrapping_add(t1.wrapping_mul(inv0));
                // SAFETY: `n >= 2`, `pending_carry <= 1`, `limbs[index..index + n + 2]`
                // is initialized and disjoint from `modulus[0..n]`.
                pending_carry = unsafe {
                    redc_2(
                        limbs.as_mut_ptr().add(index),
                        modulus.as_ptr(),
                        n,
                        q0,
                        q1,
                        pending_carry,
                    )
                };
            }
        }
        if (n & 1) != 0 {
            // SAFETY: odd `n >= 1` bounds `last = n - 1` and `double_n - 1 = last + n`.
            let last = unsafe { n.unchecked_sub(1) };
            // SAFETY: `last < n < 2n` bounds the remaining low digit.
            let coefficient = unsafe { *limbs.get_unchecked(last) }.wrapping_mul(self.m_inv);
            // SAFETY: `last + n = 2n - 1 < 2n` bounds the n-limb row disjoint from `modulus`.
            let carry = unsafe {
                ArchKernels::add_mul_limbs_unchecked(
                    limbs.as_mut_ptr().add(last),
                    modulus.as_ptr(),
                    n,
                    coefficient,
                )
            };
            // SAFETY: `double_n - 1 < 2n = limbs.len()`.
            let top = unsafe { limbs.get_unchecked_mut(double_n.unchecked_sub(1)) };
            let (sum, product_overflow) = top.overflowing_add(carry);
            let (total, pending_overflow) = sum.overflowing_add(pending_carry);
            *top = total;
            pending_carry = Limb::from(product_overflow || pending_overflow);
        }
        // SAFETY: the initialized 2n-limb buffer has an n-limb high half.
        let high = unsafe { limbs.get_unchecked_mut(n..) };
        if pending_carry != 0 || Addition::cmp_limbs(high, modulus) != Ordering::Less {
            let borrow = Addition::sub_slice_in_place(high, modulus);
            debug_assert_eq!(
                borrow, pending_carry,
                "REDC correction consumes the top carry"
            );
        }
        out.copy_from_limbs(high);
    }

    /// Runs subquadratic product-based REDC on read-only `t` (`n <= t.len() <= 2n`,
    /// `0 <= t < M * R`) using disjoint scratch fields and writes the canonical
    /// residue directly into `out`.
    pub fn reduce_product_parts<D: ModularDispatch>(
        &self,
        t: &[Limb],
        out: &mut impl LimbSink,
        coefficients: &mut ScratchBuffer,
        high_product: &mut ScratchBuffer,
        carry_product: &mut ScratchBuffer,
        multiplication: &mut MulScratch,
    ) {
        let modulus = self.modulus.as_slice();
        let n = modulus.len();
        debug_assert_eq!(self.inverse.len(), n, "the radix inverse spans the modulus");
        debug_assert!(t.len() >= n, "product REDC receives at least n limbs");
        // SAFETY: materialized modulus spans <= isize::MAX bytes, so `2 * n` fits usize.
        let double_n = unsafe { n.unchecked_mul(2) };
        debug_assert!(
            t.get(double_n).is_none_or(|&guard| guard == 0),
            "bounded Montgomery input t < M * R has no high radix guard"
        );
        // SAFETY: callers guarantee `t.len() >= n`.
        let low = unsafe { t.get_unchecked(..n) };
        coefficients.reset_with_capacity(n);
        // SAFETY: reservation provides n writable limbs disjoint from both
        // initialized n-limb factors. LowProduct initializes all n limbs before
        // `set_len` exposes them.
        unsafe {
            LowProduct::mul::<D>(
                coefficients.spare_capacity_mut().get_unchecked_mut(..n),
                low,
                &self.inverse,
                n,
                multiplication,
            );
            coefficients.set_len(n);
        }
        let correction: &mut [Limb] =
            if self.try_cyclic_correction::<D>(low, coefficients, high_product, multiplication) {
                // SAFETY: cyclic correction initialized all `2n` limbs of `high_product`.
                unsafe { high_product.get_unchecked_mut(n..) }
            } else {
                HighProduct::mul::<D>(
                    coefficients,
                    modulus,
                    n,
                    high_product,
                    carry_product,
                    multiplication,
                )
            };
        debug_assert_eq!(correction.len(), n, "the exact high product spans n limbs");
        if t.len() <= n {
            // `t_high == 0`: since `q < R` and `M < R`, `0 <= correction < M`.
            // Zero correction gives residue 0; positive correction borrows once
            // from zero, yielding `M - correction` in one pass.
            if Addition::normalized_len(correction) == 0 {
                out.clear();
                return;
            }
            let dst = out.prepare_write(n);
            // SAFETY: `dst`, `modulus`, and `correction` each cover n disjoint
            // limbs; `correction < M` guarantees zero borrow and initializes 0..n.
            unsafe {
                let borrow = ArchKernels::sub_limbs_3_unchecked(
                    dst.as_mut_ptr().cast::<Limb>(),
                    modulus.as_ptr(),
                    correction.as_ptr(),
                    n,
                );
                debug_assert_eq!(borrow, 0, "floor(q * M / R) < M");
                out.commit_len(n);
            }
            out.normalize();
            return;
        }
        let dst = out.prepare_write(n);
        // SAFETY: `t.len() > n`, `dst` reserves n disjoint writable limbs, and
        // `correction` holds n initialized limbs. Both branches initialize all
        // n output limbs before `commit_len`.
        let borrow = unsafe {
            let dst_ptr = dst.as_mut_ptr().cast::<Limb>();
            if t.len() >= double_n {
                ArchKernels::sub_limbs_3_unchecked(
                    dst_ptr,
                    t.as_ptr().add(n),
                    correction.as_ptr(),
                    n,
                )
            } else {
                let high_len = t.len().unchecked_sub(n);
                copy_nonoverlapping(t.as_ptr().add(n), dst_ptr, high_len);
                write_bytes(dst_ptr.add(high_len), 0, n.unchecked_sub(high_len));
                ArchKernels::sub_limbs_unchecked(dst_ptr, correction.as_ptr(), n)
            }
        };
        // SAFETY: the preceding subtraction initialized all n limbs of `out`.
        unsafe {
            out.commit_len(n);
        }
        if borrow != 0 {
            // Both `t_high` and `correction` are below `M`. A negative difference
            // lies in `(-M, 0)`; its n-limb residue plus `M` overflows `R` once.
            let carry = Addition::add_slice_in_place(out.as_limbs_mut(), modulus);
            debug_assert_eq!(carry, 1, "the correction consumes the wrapped sign");
        }
        out.normalize();
    }

    /// Attempts to reconstruct `floor(q * M / R)` from a cyclic `B^w - 1` product
    /// and its known low half `low`, returning `None` below cyclic admission.
    ///
    /// Write `P = q * M = P0 + H * B^w`, `n <= w < 2n`, `r = 2n - w`, and
    /// `L = P mod B^r`. The cyclic representation is `Y = P0 + H - c * (B^w - 1)`,
    /// `c in {0, 1}`. Since `P <= (R - 1)^2`, `H + c < B^r`. Thus subtracting `L`
    /// from the low `r` digits of `Y` yields `H + c` and borrow `b`. Appending
    /// those digits and subtracting `b * B^r` gives `P + (Y mod B^r) - L`; all
    /// digits above position `r` equal the exact product, so its high `n` digits
    /// match `floor(q * M / R)` exactly because `r <= n`.
    #[cfg_attr(
        target_pointer_width = "16",
        expect(
            clippy::unused_self,
            clippy::extra_unused_type_parameters,
            clippy::missing_const_for_fn,
            reason = "16-bit targets have no SSA cyclic tier and fall directly to HighProduct"
        )
    )]
    fn try_cyclic_correction<D: ModularDispatch>(
        &self,
        low: &[Limb],
        coefficients: &[Limb],
        high_product: &mut ScratchBuffer,
        multiplication: &mut MulScratch,
    ) -> bool {
        #[cfg(not(target_pointer_width = "16"))]
        {
            let n = low.len();
            // SAFETY: low is a materialized limb slice, so `2 * n` fits usize.
            let double_n = unsafe { n.unchecked_mul(2) };
            if Ssa::try_mul_mod_bnm1::<D, false, true>(
                coefficients,
                self.modulus.as_slice(),
                n,
                high_product,
                multiplication,
            ) {
                let width = high_product.len();
                let product = high_product.as_mut_ptr();
                // SAFETY: cyclic admission supplies `width >= n` initialized limbs.
                let cyclic_low = unsafe { high_product.get_unchecked(..n) };
                // SAFETY: cyclic admission gives `n <= width < 2n`, so `0 < tail <= n`;
                // reservation (`RESERVE_FULL_PRODUCT = true`) supplies a disjoint tail
                // covering `[width, 2n)`.
                let borrow = unsafe {
                    let tail = double_n.unchecked_sub(width);
                    ArchKernels::sub_limbs_3_unchecked(
                        product.add(width),
                        cyclic_low.as_ptr(),
                        low.as_ptr(),
                        tail,
                    )
                };
                // SAFETY: cyclic product initialized `[0, width)`, and subtraction
                // initialized `[width, 2n)`.
                unsafe {
                    high_product.set_len(double_n);
                }
                if borrow != 0 {
                    // A borrow means `L + (H + c) >= B^r`, hence `H + c > 0`.
                    // The appended `r` digits contain an absorbing nonzero limb
                    // before position `2n`, proving termination without bounds checks.
                    // SAFETY: `0 < r = 2n - width <= n < 2n`.
                    let mut index = unsafe { double_n.unchecked_sub(width) };
                    loop {
                        // SAFETY: an absorbing nonzero digit exists in `[width, 2n)`.
                        let digit = unsafe { &mut *product.add(index) };
                        let (difference, pending) = digit.overflowing_sub(1);
                        *digit = difference;
                        if !pending {
                            break;
                        }
                        // SAFETY: a zero digit precedes an absorbing one, so `index + 1 < 2n`.
                        index = unsafe { index.unchecked_add(1) };
                    }
                }
                // All `2n` limbs are initialized; the upper `n` limbs equal `floor(q * M / R)`.
                return true;
            }
        }
        #[cfg(target_pointer_width = "16")]
        let _ = (low, coefficients, high_product, multiplication);
        false
    }
}
