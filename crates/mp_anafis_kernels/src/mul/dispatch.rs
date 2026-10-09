//! Zero-sized multiplication dispatch contract and tier ceilings.
//!
//! Recursive tiers in `mp_anafis_kernels::mul` contain zero empirical crossover
//! thresholds. Callers (`mp_anafis` or `mp-tune`) supply a zero-sized type
//! implementing [`MulDispatch`] so threshold checks fold to compile-time
//! constants while keeping all empirical policy outside `mp_anafis_kernels`.

#![expect(
    unsafe_code,
    reason = "Default nonempty product initialization relies on valid slice byte bounds and caller-reserved output spans"
)]

use core::{mem::MaybeUninit, ptr::eq};

use core_anafis::{Budgeted, Executor, Limb, Sequential};

use crate::scratch::LimbSink;

use super::{LimbOutput, MulScratch, Schoolbook};

/// Highest conventional tier available to a recursive child product.
///
/// Toom evaluators pass a ceiling to guarantee that an invalid root geometry
/// falls to a strictly lower algorithm instead of redispatching to itself.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TierCeiling {
    /// Cap recursion at Karatsuba and schoolbook.
    Karatsuba,
    /// Cap recursion at Toom-3 and below.
    Toom3,
    /// Cap recursion at Toom-4 and below.
    Toom4,
    /// Cap recursion at Toom-6 and below.
    Toom6,
    /// Allow the full multiplication tower (including Toom-8 and transforms).
    Full,
}

/// Zero-sized dispatch policy supplied by callers for recursive multiplication tiers.
pub trait MulDispatch: Copy + 'static {
    /// Minimum smaller-operand width at which Karatsuba beats schoolbook.
    const KARATSUBA_THRESHOLD: usize;
    /// Minimum operand width at which Karatsuba squaring beats schoolbook.
    const SQR_KARATSUBA_THRESHOLD: usize;
    /// Minimum width at which Mulders recursive low product beats schoolbook.
    const LOW_PRODUCT_RECURSIVE_THRESHOLD: usize;
    /// Width at or above which low product falls back to a full product (`0` = disabled).
    const LOW_PRODUCT_FULL_THRESHOLD: usize;
    /// Target larger-to-smaller block ratio for lopsided transform blocks.
    const LOPSIDED_TRANSFORM_BLOCK_RATIO: usize = 4;
    /// Minimum cyclic width at which Mersenne wrapping multiplication (`mod B^n - 1`)
    /// is preferred over a full product (`0` = disabled).
    #[cfg(not(target_pointer_width = "16"))]
    const MUL_MOD_BNM1_THRESHOLD: usize;
    /// Widest inner Fermat ring (in bits) evaluated via the lower multiplication
    /// tower rather than a nested SSA transform.
    #[cfg(not(target_pointer_width = "16"))]
    const SSA_BASE_MODULUS_BITS: usize = 32_768;
    /// Limb width at which the `B^n - 1` CRT recursion stops halving and calls
    /// the lower multiplication tower.
    #[cfg(not(target_pointer_width = "16"))]
    const SSA_BNM1_BASECASE_LIMBS: usize = 128;
    /// Minimum power-of-two CRT half-width (in limbs) where a parallel executor
    /// switches from CRT to a single full-width Fermat ring (`0` = disabled).
    #[cfg(not(target_pointer_width = "16"))]
    const SSA_DIRECT_FERMAT_PARALLEL_THRESHOLD: usize = 1_048_576;
    /// Whether SSA may retain thread-local geometry caches for this dispatch
    /// policy (`true` for production `mp_anafis`; `false` for multi-profile
    /// tuners or tests with varying thresholds).
    const CACHE_SSA_PLANS: bool = true;

    /// Multiplies `a` and `b` into `dst` (`dst.len() >= a.len() + b.len()`)
    /// capped at `ceiling`, using `scratch` and `executor`.
    fn mul_with_executor<E: Executor>(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
        executor: &E,
    );

    /// Scratch limbs required by [`Self::mul_with_executor`] for an executor
    /// advertising `parallelism` lanes, or `None` if the workspace overflows `usize`.
    #[must_use]
    fn mul_scratch_len(
        len_a: usize,
        len_b: usize,
        ceiling: TierCeiling,
        parallelism: usize,
    ) -> Option<usize>;

    /// Squares `a` into `dst` (`dst.len() >= 2 * a.len()`) capped at `ceiling`,
    /// using `scratch` and `executor`.
    ///
    /// Writes the exact `2 * a.len()` square limbs and zeroes any trailing
    /// guard suffix (`dst[2 * a.len()..]`).
    fn sqr_with_executor<E: Executor>(
        dst: &mut [Limb],
        a: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
        executor: &E,
    );

    /// Scratch limbs required by [`Self::sqr_with_executor`] for an executor
    /// advertising `parallelism` lanes, or `None` if the workspace overflows `usize`.
    #[must_use]
    fn sqr_scratch_len(len: usize, ceiling: TierCeiling, parallelism: usize) -> Option<usize>;

    /// Selects the smaller-block split width for Mulders short products
    /// (`FALLBACK_DIVISOR` in `{2, 3}`).
    #[must_use]
    fn mulders_small_len<const FALLBACK_DIVISOR: usize>(len: usize) -> usize;

    /// Whether the full-tower product plan for `(len_a, len_b)` uses a transform tier.
    #[must_use]
    fn mul_is_transform(len_a: usize, len_b: usize) -> bool;

    /// Whether the full-tower product plan for `(len_a, len_b)` reaches the
    /// widest tier (Toom-8 or a transform tier), used by lopsided block sizing.
    #[must_use]
    fn mul_reaches_widest_tier(len_a: usize, len_b: usize) -> bool;

    /// Whether the full-tower square plan for `len` uses a transform tier.
    #[must_use]
    fn sqr_is_transform(len: usize) -> bool;

    /// Whether the full-tower product plan for `(len_a, len_b)` specifically
    /// uses Schönhage-Strassen (`Ssa`) rather than another transform backend.
    #[cfg(not(target_pointer_width = "16"))]
    #[must_use]
    fn mul_uses_ssa(len_a: usize, len_b: usize) -> bool {
        Self::mul_is_transform(len_a, len_b)
    }

    /// Structural product work estimate used by SSA cost planning.
    #[cfg(not(target_pointer_width = "16"))]
    #[must_use]
    fn structural_product_work(len_a: usize, len_b: usize) -> usize;

    /// Structural square work estimate used by SSA cost planning.
    #[cfg(not(target_pointer_width = "16"))]
    #[must_use]
    fn structural_square_work(len: usize) -> usize;

    /// Multiplies `a` and `b` capped at `ceiling` under the ambient executor policy.
    #[inline]
    fn mul(
        dst: &mut [impl LimbOutput],
        a: &[Limb],
        b: &[Limb],
        scratch: &mut [Limb],
        ceiling: TierCeiling,
    ) {
        if matches!(ceiling, TierCeiling::Full | TierCeiling::Toom6)
            && (Self::mul_is_transform(a.len(), b.len()) || a.len() != b.len())
        {
            Budgeted::resolve(|executor| {
                Self::mul_with_executor(dst, a, b, scratch, ceiling, executor);
            });
        } else {
            Self::mul_with_executor(dst, a, b, scratch, ceiling, &Sequential::new());
        }
    }

    /// Scratch limbs required by [`Self::mul`] under the ambient executor policy,
    /// or `None` if the workspace overflows `usize`.
    #[inline]
    #[must_use]
    fn mul_scratch_len_default(len_a: usize, len_b: usize, ceiling: TierCeiling) -> Option<usize> {
        if matches!(ceiling, TierCeiling::Full | TierCeiling::Toom6)
            && (Self::mul_is_transform(len_a, len_b) || len_a != len_b)
        {
            Budgeted::resolve(|executor| {
                Self::mul_scratch_len(len_a, len_b, ceiling, executor.budget().get())
            })
        } else {
            Self::mul_scratch_len(len_a, len_b, ceiling, 1)
        }
    }

    /// Squares `a` capped at `ceiling` under the ambient executor policy.
    #[inline]
    fn sqr(dst: &mut [Limb], a: &[Limb], scratch: &mut [Limb], ceiling: TierCeiling) {
        if ceiling == TierCeiling::Full && Self::sqr_is_transform(a.len()) {
            Budgeted::resolve(|executor| {
                Self::sqr_with_executor(dst, a, scratch, ceiling, executor);
            });
        } else {
            Self::sqr_with_executor(dst, a, scratch, ceiling, &Sequential::new());
        }
    }

    /// Scratch limbs required by [`Self::sqr`] under the ambient executor policy,
    /// or `None` if the workspace overflows `usize`.
    #[inline]
    #[must_use]
    fn sqr_scratch_len_default(len: usize, ceiling: TierCeiling) -> Option<usize> {
        if ceiling == TierCeiling::Full && Self::sqr_is_transform(len) {
            Budgeted::resolve(|executor| {
                Self::sqr_scratch_len(len, ceiling, executor.budget().get())
            })
        } else {
            Self::sqr_scratch_len(len, ceiling, 1)
        }
    }

    /// Initializes the exact product of two nonempty distinct operands into
    /// caller-reserved uninitialized storage, growing `scratch` as needed.
    ///
    /// # Safety
    ///
    /// Both operands are nonempty, initialized, and distinct from `output`, and
    /// `output.len() >= a.len() + b.len()`.
    #[inline]
    unsafe fn mul_nonempty_distinct_into_uninit<'output>(
        a: &[Limb],
        b: &[Limb],
        output: &'output mut [MaybeUninit<Limb>],
        scratch: &mut MulScratch,
    ) -> &'output mut [Limb] {
        debug_assert!(
            !a.is_empty() && !b.is_empty(),
            "the product initializer receives two nonempty operands"
        );
        // SAFETY: each valid slice spans at most isize::MAX bytes with Limb >= 2 bytes,
        // so their summed limb counts fit usize on 16/32/64-bit targets.
        let product_len = unsafe { a.len().unchecked_add(b.len()) };
        debug_assert!(
            output.len() >= product_len,
            "the complete product is reserved"
        );
        // SAFETY: the caller reserves product_len disjoint writable elements.
        let product = unsafe { output.get_unchecked_mut(..product_len) };
        if a.len() < Self::KARATSUBA_THRESHOLD || b.len() < Self::KARATSUBA_THRESHOLD {
            Schoolbook::mul_nonempty_distinct(product, a, b);
        } else if let Some(scratch_len) =
            Self::mul_scratch_len_default(a.len(), b.len(), TierCeiling::Full)
        {
            let work = scratch.prepare(scratch_len);
            Self::mul(product, a, b, work, TierCeiling::Full);
        } else {
            Schoolbook::mul_nonempty_distinct(product, a, b);
        }
        // SAFETY: the selected tier initializes every limb of product.
        unsafe { LimbOutput::assume_init_mut(product) }
    }

    /// Writes the canonical product `a * b` into `out`, reusing `scratch`.
    ///
    /// Handles empty operands and equal-pointer aliasing (routing to
    /// [`Self::sqr_into_sink`]).
    #[inline]
    fn mul_into_sink(a: &[Limb], b: &[Limb], out: &mut impl LimbSink, scratch: &mut MulScratch) {
        if eq(a.as_ptr(), b.as_ptr()) && a.len() == b.len() {
            Self::sqr_into_sink(a, out, scratch);
            return;
        }
        if a.is_empty() || b.is_empty() {
            out.clear();
            return;
        }
        // SAFETY: each valid slice spans at most isize::MAX bytes with Limb >= 2 bytes,
        // so their summed limb counts fit usize on 16/32/64-bit targets.
        let product_len = unsafe { a.len().unchecked_add(b.len()) };
        let dst = out.prepare_write(product_len);
        // SAFETY: both nonempty operands are initialized and distinct from `out`,
        // which reserved `product_len` limbs; every limb is initialized before commit.
        unsafe {
            let _ = Self::mul_nonempty_distinct_into_uninit(a, b, dst, scratch);
            out.commit_len(product_len);
        }
        out.normalize();
    }

    /// Writes the canonical square `a * a` into `out`, reusing `scratch`.
    #[inline]
    fn sqr_into_sink(a: &[Limb], out: &mut impl LimbSink, scratch: &mut MulScratch) {
        if a.is_empty() {
            out.clear();
            return;
        }
        // SAFETY: a valid slice spans at most isize::MAX bytes with Limb >= 2 bytes,
        // so twice its limb count fits usize on 16/32/64-bit targets.
        let square_len = unsafe { a.len().unchecked_mul(2) };
        if a.len() < Self::SQR_KARATSUBA_THRESHOLD {
            let dst = out.prepare_write(square_len);
            Schoolbook::sqr_nonempty(dst, a);
            // SAFETY: Schoolbook initialized all `square_len` limbs.
            unsafe {
                out.commit_len(square_len);
            }
            out.normalize();
            return;
        }
        if let Some(scratch_len) = Self::sqr_scratch_len_default(a.len(), TierCeiling::Full) {
            let dst = out.prepare_zeroed(square_len);
            let work = scratch.prepare(scratch_len);
            Self::sqr(dst, a, work, TierCeiling::Full);
        } else {
            let dst = out.prepare_write(square_len);
            Schoolbook::sqr_nonempty(dst, a);
            // SAFETY: Schoolbook initialized all `square_len` limbs.
            unsafe {
                out.commit_len(square_len);
            }
        }
        out.normalize();
    }
}
