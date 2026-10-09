//! Recursive products and squares modulo `B^n - 1`, with CRT reconstruction.
//!
//! Each recursive level splits `B^(2h) - 1` into `B^h + 1` and `B^h - 1`.
//!
//! # References
//!
//! - Gaudry, P., Kruppa, A., & Zimmermann, P. (2007). A GMP-based Implementation
//!   of Schönhage-Strassen's Large Integer Multiplication Algorithm.
//!   *Proceedings of ISSAC '07*, ACM, 167–174. <https://doi.org/10.1145/1277548.1277572>

#![expect(
    unsafe_code,
    reason = "Halving CRT recursion and sized disjoint arenas bound complete residue writes, folding, and exact CRT reconstruction"
)]

use core_anafis::{Executor, LIMB_BITS, Limb, Sequential};

use crate::arch::ArchKernels;

use super::{LimbOutput, MulDispatch, SsaCarry, SsaTransform, TierCeiling};

/// Namespace for the `B^n - 1` half of the CRT split and its reconstructions.
///
/// The top-level entry points pair one `B^n + 1` transform with one `B^n - 1`
/// product and merge the two residues; this is that second half. Scratch layouts
/// and destination-prefix reconstructions share this namespace.
/// The shared-operand two-by-one recursion lives in [`two_by_one`](super::two_by_one).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SsaCrt;

impl SsaCrt {
    /// Computes `dst = a * b mod (B^n - 1)`, where `n` is the common width of all
    /// three slices.
    ///
    /// Splits `n` in half at every level until it reaches
    /// `D::SSA_BNM1_BASECASE_LIMBS`, so `n` must stay even down to the basecase.
    /// The supplied executor is reused for each independent transform; nested
    /// pointwise products run sequentially so the worker budget is not multiplied.
    ///
    /// # Safety
    /// Operands and destination share width `n`, `n` stays even down to
    /// `D::SSA_BNM1_BASECASE_LIMBS`, and `scratch` covers
    /// [`Self::mul_mod_bnm1_scratch_len_for_parallelism`] for `executor`.
    pub unsafe fn mul_mod_bnm1<D: MulDispatch, E: Executor>(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
        executor: &E,
    ) {
        let n = a.len();
        debug_assert_eq!(n, b.len(), "mul_mod_bnm1 widths must match");
        debug_assert_eq!(n, dst.len(), "mul_mod_bnm1 dst width must match");

        if n <= D::SSA_BNM1_BASECASE_LIMBS {
            // SAFETY: basecase sizing reserves 2n product limbs plus the sequential
            // lower-tower scratch for `(n, n)`.
            let (prod, mul_scratch) = unsafe { scratch.split_at_mut_unchecked(n.unchecked_mul(2)) };
            D::mul_with_executor(
                prod,
                a,
                b,
                mul_scratch,
                TierCeiling::Full,
                &Sequential::new(),
            );
            Self::fold_bnm1_product(dst, prod);
            return;
        }

        debug_assert!(
            n.is_multiple_of(2),
            "recursive mul_mod_bnm1 width must be even"
        );
        let h = n >> 1;
        // SAFETY: the split layout reserves h Mersenne limbs and the larger
        // child arena; h = n / 2 bounds the guarded width h + 1 <= n.
        let (cl, xm, rest2) = unsafe {
            let cl = h.unchecked_add(1);
            let (xm, work) = scratch.split_at_mut_unchecked(h);
            (cl, xm, work)
        };

        // 1. Compute xp = a * b mod (B^h + 1)
        {
            // SAFETY: h >= 1 and dst.len() == 2h, so the Fermat writer initializes
            // the complete h + 1-limb prefix directly in the output.
            let xp = unsafe { dst.get_unchecked_mut(..cl) };
            // SAFETY: layout_len reserves two complete cl-limb operands and
            // this ring's workspace in the reusable tail, disjoint from xp/xm.
            let (left_padded, right_padded, ring_scratch) = unsafe {
                let (left, rest) = rest2.split_at_mut_unchecked(cl);
                let (right, work) = rest.split_at_mut_unchecked(cl);
                (left, right, work)
            };

            Self::stage_padded_difference(left_padded, a);
            Self::stage_padded_difference(right_padded, b);

            // SAFETY: sizing validated h * LIMB_BITS fits usize.
            let modulus_bits = unsafe { h.unchecked_mul(LIMB_BITS) };
            // SAFETY: staging initialized both canonical h + 1-limb residues.
            // xp and the executor-sized ring arena are disjoint planned spans.
            unsafe {
                SsaTransform::fft_mul_mod_slices_with_executor::<D, _>(
                    xp,
                    left_padded,
                    right_padded,
                    modulus_bits,
                    None,
                    false,
                    None,
                    executor,
                    ring_scratch,
                );
            }
        }

        // 2. Compute xm = a * b mod (B^h - 1)
        {
            // SAFETY: the same tail reserves two h-limb residues and the
            // Mersenne child's arena; the Fermat borrows have ended.
            let (left_folded, right_folded, xm_scratch) = unsafe {
                let (left, rest) = rest2.split_at_mut_unchecked(h);
                let (right, work) = rest.split_at_mut_unchecked(h);
                (left, right, work)
            };

            Self::stage_folded_sum(left_folded, a);
            Self::stage_folded_sum(right_folded, b);

            // SAFETY: exact halving partitions preserve all CRT invariants.
            unsafe {
                Self::mul_mod_bnm1::<D, _>(xm, left_folded, right_folded, xm_scratch, executor);
            }
        }

        // SAFETY: the Fermat writer initialized dst[..=h]; xm is the complete
        // h-limb Mersenne residue and dst retains its full 2h-limb width.
        unsafe {
            Self::merge_crt_halves_in_place(dst, xm);
        }
    }

    /// Computes `dst = a * a mod (B^n - 1)`, where `n` is the common width of both
    /// slices.
    ///
    /// Modulo `B^h + 1` the operand reduces to `a_low - a_high`, and modulo
    /// `B^h - 1` to `a_low + a_high`, running one forward transform per level
    /// and dispatching the basecase through `D::sqr_with_executor`.
    ///
    /// # Safety
    /// Operand and destination share width `n`, `n` stays even down to
    /// `D::SSA_BNM1_BASECASE_LIMBS`, and `scratch` covers the squaring layout
    /// for `executor`.
    pub unsafe fn sqr_mod_bnm1<D: MulDispatch, E: Executor>(
        dst: &mut [Limb],
        a: &[Limb],
        scratch: &mut [Limb],
        executor: &E,
    ) {
        let n = a.len();
        debug_assert_eq!(n, dst.len(), "sqr_mod_bnm1 dst width must match");

        if n <= D::SSA_BNM1_BASECASE_LIMBS {
            // SAFETY: basecase sizing reserves 2n product limbs plus sequential
            // lower-tower squaring scratch for `n`.
            let (prod, sqr_scratch) = unsafe { scratch.split_at_mut_unchecked(n.unchecked_mul(2)) };
            D::sqr_with_executor(prod, a, sqr_scratch, TierCeiling::Full, &Sequential::new());
            Self::fold_bnm1_product(dst, prod);
            return;
        }

        debug_assert!(
            n.is_multiple_of(2),
            "recursive sqr_mod_bnm1 width must be even"
        );
        let h = n >> 1;
        // SAFETY: the square layout reserves h Mersenne limbs and the larger
        // child arena; h = n / 2 bounds the guarded width h + 1 <= n.
        let (cl, xm, rest2) = unsafe {
            let cl = h.unchecked_add(1);
            let (xm, work) = scratch.split_at_mut_unchecked(h);
            (cl, xm, work)
        };

        // 1. Compute xp = a^2 mod (B^h + 1) from a_low - a_high.
        {
            // SAFETY: h >= 1 and dst.len() == 2h bound the complete guarded prefix.
            let xp = unsafe { dst.get_unchecked_mut(..cl) };
            // SAFETY: sqr_layout_len reserves this cl-limb operand and ring arena.
            let (padded, ring_scratch) = unsafe { rest2.split_at_mut_unchecked(cl) };

            Self::stage_padded_difference(padded, a);

            // SAFETY: sizing validated h * LIMB_BITS fits usize.
            let modulus_bits = unsafe { h.unchecked_mul(LIMB_BITS) };
            // SAFETY: the operand is one complete guarded coefficient, disjoint from
            // xp, and the ring scratch is sized for this exact modulus width.
            unsafe {
                SsaTransform::fft_sqr_mod_slices_with_executor::<D, _>(
                    xp,
                    padded,
                    modulus_bits,
                    false,
                    None,
                    executor,
                    ring_scratch,
                );
            }
        }

        // 2. Compute xm = a^2 mod (B^h - 1) from a_low + a_high.
        {
            // SAFETY: the dead Fermat tail covers h folded limbs and the child arena.
            let (folded, xm_scratch) = unsafe { rest2.split_at_mut_unchecked(h) };

            Self::stage_folded_sum(folded, a);

            // SAFETY: exact halving partitions preserve all CRT invariants.
            unsafe {
                Self::sqr_mod_bnm1::<D, _>(xm, folded, xm_scratch, executor);
            }
        }

        // SAFETY: the Fermat writer initialized dst[..=h], and xm contains
        // the complete h-limb Mersenne residue for this 2h-limb destination.
        unsafe {
            Self::merge_crt_halves_in_place(dst, xm);
        }
    }

    /// Folds an exact `2n`-limb product into its `B^n - 1` residue.
    pub fn fold_bnm1_product(dst: &mut [impl LimbOutput], prod: &[Limb]) {
        let n = dst.len();
        debug_assert!(n > 0, "a Mersenne ring contains at least one data limb");
        debug_assert_eq!(
            prod.len(),
            // SAFETY: n native limbs occupy at most isize::MAX bytes;
            // doubling n fits usize on every supported pointer width.
            unsafe { n.unchecked_mul(2) },
            "bnm1 folding requires the exact product"
        );
        // SAFETY: the admitted CRT geometry has n > 0; prod holds exactly two
        // initialized n-limb halves and dst is a disjoint writable n-limb span.
        // Each slice supplies native limb alignment. The architecture facade
        // selects a supported kernel, which writes the folded sum in one pass.
        let carry = unsafe {
            ArchKernels::add_limbs_3_unchecked(
                dst.as_mut_ptr().cast(),
                prod.as_ptr(),
                prod.as_ptr().add(n),
                n,
            )
        };
        if carry > 0 {
            // Both halves are <=B^n-1; if their sum carries, its low part
            // is <=B^n-2 and therefore absorbs the end-around +1.
            // SAFETY: the three-operand addition initialized every n-limb
            // destination element before any end-around carry reads it.
            let escaped = SsaCarry::propagate_carry(unsafe { LimbOutput::assume_init_mut(dst) });
            debug_assert!(!escaped, "two product halves absorb the folded carry");
        }
    }
}
