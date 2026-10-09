//! Non-transform Fermat ring basecase multiplication, squaring, and reduction.

#![expect(
    unsafe_code,
    reason = "Complete canonical coefficients and sized disjoint product arenas bound scalar specialization and Fermat reduction"
)]

use core_anafis::{Limb, Sequential};

use crate::arch::ArchKernels;

use super::{LimbOutput, MulDispatch, NegacyclicPlan, SsaCarry, SsaRing, TierCeiling};

/// Namespace for pointwise multiplication and basecase product reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SsaPointwise;

impl SsaPointwise {
    /// Multiplies two ordinary Fermat residues with the lower multiplication tower and
    /// reduces the full product using `2^mod_bits = -1`.
    ///
    /// # Safety
    /// - `dst`, `left`, and `right` each have at least `SsaRing::coeff_limbs(mod_bits)` limbs.
    /// - `left` and `right` are canonical, nonzero, and are not the special residue
    ///   `2^mod_bits`.
    /// - `product_scratch` has at least [`Self::fermat_basecase_scratch_len`] limbs.
    pub unsafe fn fermat_basecase_mul_into<D: MulDispatch>(
        dst: &mut [impl LimbOutput],
        left: &[Limb],
        right: &[Limb],
        mod_bits: usize,
        product_scratch: &mut [Limb],
    ) {
        let ml = SsaRing::mod_limbs(mod_bits);
        if ml == 1 {
            // SAFETY: ml == 1, so left and right hold at least 1 limb and dst holds >= 2.
            unsafe {
                let (r0, r1) = Self::mul_1x1(*left.get_unchecked(0), *right.get_unchecked(0));
                *dst.get_unchecked_mut(0) = LimbOutput::from_limb(r0);
                *dst.get_unchecked_mut(1) = LimbOutput::from_limb(r1);
            }
            return;
        }
        // SAFETY: the complete product prefix belongs to the caller's checked
        // basecase arena; independently ml = mod_bits / LIMB_BITS and LIMB_BITS >= 16.
        let product_span = unsafe { ml.unchecked_mul(2) };
        // SAFETY: caller guarantees product_scratch covers the basecase scratch length.
        let (product, tower_scratch) =
            unsafe { product_scratch.split_at_mut_unchecked(product_span) };
        // SAFETY: caller guarantees `left` and `right` cover the complete data span.
        let (left_input, right_input) =
            unsafe { (left.get_unchecked(..ml), right.get_unchecked(..ml)) };
        D::mul_with_executor(
            product,
            left_input,
            right_input,
            tower_scratch,
            TierCeiling::Full,
            &Sequential::new(),
        );
        // SAFETY: multiplication initialized the complete 2*ml-limb product and
        // dst is a disjoint complete coefficient.
        unsafe {
            Self::reduce_full_product(dst, product, ml);
        }
    }

    /// Fixed-width Fermat product that overwrites `left` after the lower
    /// multiplication tier has consumed it.
    ///
    /// # Safety
    /// - `left` and `right` are disjoint complete canonical coefficients.
    /// - `product_scratch` satisfies the same fixed-width contract as
    ///   [`Self::fermat_basecase_mul_into`].
    #[expect(
        clippy::inline_always,
        reason = "the in-place pointwise product must inline through the coefficient loop"
    )]
    #[inline(always)]
    pub unsafe fn fermat_basecase_mul_assign_left<D: MulDispatch>(
        left: &mut [Limb],
        right: &[Limb],
        mod_bits: usize,
        product_scratch: &mut [Limb],
    ) {
        let ml = SsaRing::mod_limbs(mod_bits);
        if ml == 1 {
            // SAFETY: ml == 1, so left and right hold at least 1 limb and left holds >= 2.
            unsafe {
                let (r0, r1) = Self::mul_1x1(*left.get_unchecked(0), *right.get_unchecked(0));
                *left.get_unchecked_mut(0) = r0;
                *left.get_unchecked_mut(1) = r1;
            }
            return;
        }
        // SAFETY: the caller's checked arena reserves the complete 2*ml product.
        let product_span = unsafe { ml.unchecked_mul(2) };
        // SAFETY: caller guarantees the ordinary basecase scratch length.
        let (product, tower_scratch) =
            unsafe { product_scratch.split_at_mut_unchecked(product_span) };
        // The immutable reborrow of `left` ends before reduction overwrites it.
        // SAFETY: `left` and `right` cover ml data limbs; `product` and `tower_scratch`
        // are disjoint from both operands.
        D::mul_with_executor(
            product,
            unsafe { left.get_unchecked(..ml) },
            unsafe { right.get_unchecked(..ml) },
            tower_scratch,
            TierCeiling::Full,
            &Sequential::new(),
        );
        // SAFETY: `product` is initialized and disjoint from `left`.
        unsafe {
            Self::reduce_full_product(left, product, ml);
        }
    }

    /// Fixed-width Fermat square, `dst = value^2 mod (2^mod_bits + 1)`.
    ///
    /// # Safety
    /// The buffer and residue preconditions are those of
    /// [`Self::fermat_basecase_mul_into`], with one operand.
    pub unsafe fn fermat_basecase_sqr_into<D: MulDispatch>(
        dst: &mut [Limb],
        value: &[Limb],
        mod_bits: usize,
        product_scratch: &mut [Limb],
    ) {
        let ml = SsaRing::mod_limbs(mod_bits);
        if ml == 1 {
            // SAFETY: ml == 1, so value holds >= 1 limb and dst holds >= 2 limbs.
            unsafe {
                let scalar = *value.get_unchecked(0);
                let (r0, r1) = Self::mul_1x1(scalar, scalar);
                *dst.get_unchecked_mut(0) = r0;
                *dst.get_unchecked_mut(1) = r1;
            }
            return;
        }
        // SAFETY: the caller's checked arena reserves the complete 2*ml square.
        let product_span = unsafe { ml.unchecked_mul(2) };
        // SAFETY: product_scratch covers the basecase layout.
        let (product, tower_scratch) =
            unsafe { product_scratch.split_at_mut_unchecked(product_span) };
        // SAFETY: caller guarantees `value` contains the complete data span.
        let value_input = unsafe { value.get_unchecked(..ml) };
        D::sqr_with_executor(
            product,
            value_input,
            tower_scratch,
            TierCeiling::Full,
            &Sequential::new(),
        );
        // SAFETY: squaring initialized the 2*ml-limb product, disjoint from dst.
        unsafe {
            Self::reduce_full_product(dst, product, ml);
        }
    }

    /// Fixed-width Fermat square that overwrites its operand in place.
    ///
    /// # Safety
    /// - `val` is a canonical complete coefficient with at least
    ///   `SsaRing::coeff_limbs(mod_bits)` limbs.
    /// - `product_scratch` covers the basecase squaring workspace.
    #[expect(
        clippy::inline_always,
        reason = "the in-place pointwise square must inline through the coefficient loop"
    )]
    #[inline(always)]
    pub unsafe fn fermat_basecase_sqr_assign<D: MulDispatch>(
        val: &mut [Limb],
        mod_bits: usize,
        product_scratch: &mut [Limb],
    ) {
        let ml = SsaRing::mod_limbs(mod_bits);
        if ml == 1 {
            // SAFETY: ml == 1, so val holds at least 2 limbs.
            unsafe {
                let scalar = *val.get_unchecked(0);
                let (r0, r1) = Self::mul_1x1(scalar, scalar);
                *val.get_unchecked_mut(0) = r0;
                *val.get_unchecked_mut(1) = r1;
            }
            return;
        }
        // SAFETY: the caller's checked arena reserves the complete 2*ml square.
        let product_span = unsafe { ml.unchecked_mul(2) };
        // SAFETY: caller guarantees product_scratch covers the basecase layout.
        let (product, tower_scratch) =
            unsafe { product_scratch.split_at_mut_unchecked(product_span) };
        // SAFETY: caller guarantees `val` contains at least cl > ml limbs.
        D::sqr_with_executor(
            product,
            unsafe { val.get_unchecked(..ml) },
            tower_scratch,
            TierCeiling::Full,
            &Sequential::new(),
        );
        // SAFETY: squaring initialized the 2*ml product, disjoint from `val`.
        unsafe {
            Self::reduce_full_product(val, product, ml);
        }
    }

    /// Reduces a fixed-width `2 * ml` product modulo `2^(ml * LIMB_BITS) + 1`.
    ///
    /// # Safety
    /// - `dst` contains at least `ml + 1` writable limbs.
    /// - `product` contains at least `2 * ml` initialized limbs and is disjoint
    ///   from `dst`.
    #[expect(
        clippy::inline_always,
        reason = "shared pointwise reduction must inline after the lower multiplication tier"
    )]
    #[inline(always)]
    pub unsafe fn reduce_full_product(dst: &mut [impl LimbOutput], product: &[Limb], ml: usize) {
        // SAFETY: dst covers ml writable limbs; product covers two disjoint ml-limb
        // halves, and all three pointers are valid for exactly ml elements.
        let borrow = unsafe {
            ArchKernels::sub_limbs_3_unchecked(
                dst.as_mut_ptr().cast(),
                product.as_ptr(),
                product.as_ptr().add(ml),
                ml,
            )
        };
        if borrow != 0 {
            // SAFETY: the low-minus-high subtraction borrowed exactly once and the
            // caller guarantees dst has cl > ml limbs.
            unsafe {
                let _ = SsaCarry::correct_wrapped_shift_difference(dst, ml);
            }
        } else {
            // SAFETY: dst has ml data limbs and a guard; this is the sole guard write.
            unsafe {
                *dst.get_unchecked_mut(ml) = LimbOutput::from_limb(0);
            }
        }
    }

    /// Scratch required for one non-recursive Fermat-ring product or square,
    /// returning `None` on `usize` overflow.
    pub fn fermat_basecase_scratch_len<D: MulDispatch>(mod_bits: usize) -> Option<usize> {
        let ml = SsaRing::mod_limbs(mod_bits);
        if ml == 0 {
            return Some(0);
        }
        let product_len = ml.checked_mul(2)?;
        let mul_scratch = D::mul_scratch_len(ml, ml, TierCeiling::Full, 1)?;
        let sqr_scratch = D::sqr_scratch_len(ml, TierCeiling::Full, 1)?;
        let base_scratch = product_len.checked_add(mul_scratch.max(sqr_scratch))?;
        let negacyclic = NegacyclicPlan::select_factor::<D>(ml)
            .and_then(|factor| NegacyclicPlan::for_factor::<D>(ml, factor));
        Some(negacyclic.map_or(base_scratch, |plan| base_scratch.max(plan.scratch_len)))
    }

    #[inline]
    fn mul_1x1(a: Limb, b: Limb) -> (Limb, Limb) {
        let (lo, hi) = ArchKernels::mul_limb_lo_hi(a, b);
        let (res, borrow) = lo.overflowing_sub(hi);
        // B == -1 modulo B+1. A borrowed difference already includes B;
        // adding its borrow supplies the remaining +1. An escaping carry
        // denotes B canonically and can occur only when that borrow is one.
        let (corrected, carry) = res.overflowing_add(Limb::from(borrow));
        (corrected, Limb::from(carry))
    }
}
