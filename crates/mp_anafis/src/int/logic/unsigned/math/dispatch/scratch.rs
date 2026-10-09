//! Memoized scratch sizing, Mulders cutoffs, and structural work models for [`MpDispatch`].

#![expect(
    unsafe_code,
    reason = "Ordered nonempty widths prove positive lopsided splits and fixed Mulders ratios <= 40 cannot overflow"
)]

use core::num::NonZeroUsize;
#[cfg(target_has_atomic = "ptr")]
use core::sync::atomic::{AtomicUsize, Ordering};

use mp_anafis_kernels::{
    Karatsuba, Lopsided, TierCeiling, Toom3, Toom4, Toom6, Toom8, Toom32, Toom43, Widths,
};
#[cfg(not(target_pointer_width = "16"))]
use mp_anafis_kernels::{
    MulDispatch, Ssa, TOOM8_BALANCED_PARTS, TOOM8_HALF_LARGE_PARTS, TOOM8_HALF_SMALL_PARTS,
};

#[cfg(not(target_pointer_width = "16"))]
use super::NttBridge;
use super::{
    KARATSUBA_THRESHOLD, MpDispatch, MulPlan, SquarePlan, TOOM_COOK_4_THRESHOLD,
    TOOM_COOK_6_THRESHOLD, TOOM_COOK_85_THRESHOLD, TOOM_COOK_THRESHOLD,
};

/// Balanced operand widths covered by lock-free O(1) scratch memoization.
#[cfg(target_has_atomic = "ptr")]
const BALANCED_MEMO_LEN: usize = 512;

/// Lock-free memo table for balanced-width scratch lengths of one tier.
///
/// Each scratch length depends solely on width and build-time thresholds.
/// Zero marks an empty slot; every memoized tier requires positive scratch.
#[cfg(target_has_atomic = "ptr")]
struct BalancedMemo([AtomicUsize; BALANCED_MEMO_LEN]);

#[cfg(target_has_atomic = "ptr")]
impl BalancedMemo {
    const fn new() -> Self {
        Self([const { AtomicUsize::new(0) }; BALANCED_MEMO_LEN])
    }

    #[inline]
    fn get(&self, len: usize) -> Option<usize> {
        self.0
            .get(len)
            .map(|slot| slot.load(Ordering::Relaxed))
            .filter(|&memoized| memoized != 0)
    }

    #[inline]
    fn store(&self, len: usize, scratch_len: usize) {
        if let Some(slot) = self.0.get(len) {
            slot.store(scratch_len, Ordering::Relaxed);
        }
    }
}

#[cfg(target_has_atomic = "ptr")]
static KARATSUBA_MUL_MEMO: BalancedMemo = BalancedMemo::new();
#[cfg(target_has_atomic = "ptr")]
static KARATSUBA_SQR_MEMO: BalancedMemo = BalancedMemo::new();
#[cfg(target_has_atomic = "ptr")]
static TOOM3_MUL_MEMO: BalancedMemo = BalancedMemo::new();
#[cfg(target_has_atomic = "ptr")]
static TOOM3_SQR_MEMO: BalancedMemo = BalancedMemo::new();

impl MpDispatch {
    /// Computes the required multiplication scratch length with O(1) balanced memoization.
    pub fn compute_mul_scratch_len(
        len_a: usize,
        len_b: usize,
        ceiling: TierCeiling,
        parallelism: usize,
    ) -> Option<usize> {
        match Self::select_mul(len_a, len_b, ceiling) {
            MulPlan::Schoolbook => Some(0),
            MulPlan::Lopsided => {
                let widths = Widths::new(len_a, len_b);
                let Some(smaller_width) = NonZeroUsize::new(widths.smaller()) else {
                    return Some(0);
                };
                // SAFETY: `Widths` orders `larger >= smaller > 0`.
                let larger_width = unsafe { NonZeroUsize::new_unchecked(widths.larger()) };
                let block_len = Lopsided::block_len::<Self>(larger_width, smaller_width);
                Lopsided::mul_scratch_len::<Self>(len_a, len_b, block_len, parallelism)
            }
            MulPlan::Karatsuba => {
                #[cfg(target_has_atomic = "ptr")]
                if len_a == len_b
                    && let Some(cached) = KARATSUBA_MUL_MEMO.get(len_a)
                {
                    return Some(cached);
                }
                let scratch = Karatsuba::mul_scratch_len::<Self>(len_a, len_b)?;
                #[cfg(target_has_atomic = "ptr")]
                if len_a == len_b {
                    KARATSUBA_MUL_MEMO.store(len_a, scratch);
                }
                Some(scratch)
            }
            MulPlan::Toom3 => {
                #[cfg(target_has_atomic = "ptr")]
                if len_a == len_b
                    && let Some(cached) = TOOM3_MUL_MEMO.get(len_a)
                {
                    return Some(cached);
                }
                let scratch = Toom3::mul_scratch_len::<Self>(len_a, len_b)?;
                #[cfg(target_has_atomic = "ptr")]
                if len_a == len_b {
                    TOOM3_MUL_MEMO.store(len_a, scratch);
                }
                Some(scratch)
            }
            MulPlan::Toom32 => Toom32::mul_scratch_len::<Self>(len_a, len_b),
            MulPlan::Toom43 => Toom43::mul_scratch_len::<Self>(len_a, len_b),
            MulPlan::Toom4 => Toom4::mul_scratch_len::<Self>(len_a, len_b),
            MulPlan::Toom6 => Toom6::mul_scratch_len::<Self>(len_a, len_b),
            MulPlan::Toom8 => Toom8::mul_scratch_len::<Self>(len_a, len_b),
            #[cfg(not(target_pointer_width = "16"))]
            MulPlan::Ntt => NttBridge::mul_scratch_len(len_a, len_b),
            #[cfg(not(target_pointer_width = "16"))]
            MulPlan::Ssa => Ssa::mul_scratch_len_for_parallelism::<Self>(len_a, len_b, parallelism),
        }
    }

    /// Computes the required squaring scratch length with O(1) balanced memoization.
    pub fn compute_sqr_scratch_len(
        len: usize,
        ceiling: TierCeiling,
        parallelism: usize,
    ) -> Option<usize> {
        #[cfg(target_pointer_width = "16")]
        let _ = parallelism;
        match Self::select_sqr(len, ceiling) {
            SquarePlan::Schoolbook => Some(0),
            SquarePlan::Karatsuba => {
                #[cfg(target_has_atomic = "ptr")]
                if let Some(cached) = KARATSUBA_SQR_MEMO.get(len) {
                    return Some(cached);
                }
                let scratch = Karatsuba::sqr_scratch_len::<Self>(len)?;
                #[cfg(target_has_atomic = "ptr")]
                KARATSUBA_SQR_MEMO.store(len, scratch);
                Some(scratch)
            }
            SquarePlan::Toom3 => {
                #[cfg(target_has_atomic = "ptr")]
                if let Some(cached) = TOOM3_SQR_MEMO.get(len) {
                    return Some(cached);
                }
                let scratch = Toom3::sqr_scratch_len::<Self>(len)?;
                #[cfg(target_has_atomic = "ptr")]
                TOOM3_SQR_MEMO.store(len, scratch);
                Some(scratch)
            }
            SquarePlan::Toom4 => Toom4::sqr_scratch_len::<Self>(len),
            SquarePlan::Toom6 => Toom6::sqr_scratch_len::<Self>(len),
            SquarePlan::Toom8 => Toom8::sqr_scratch_len::<Self>(len),
            #[cfg(not(target_pointer_width = "16"))]
            SquarePlan::Ntt => NttBridge::sqr_scratch_len(len),
            #[cfg(not(target_pointer_width = "16"))]
            SquarePlan::Ssa => Ssa::sqr_scratch_len_for_parallelism::<Self>(len, parallelism),
        }
    }

    /// Selects Mulders's optimal small-half width for low/high short products.
    pub fn compute_mulders_small_len<const FALLBACK_DIVISOR: usize>(len: usize) -> usize {
        const TOOM4_THRESHOLD: usize =
            Widths::new(TOOM_COOK_THRESHOLD, TOOM_COOK_4_THRESHOLD).larger();
        const TOOM6_THRESHOLD: usize = Widths::new(TOOM4_THRESHOLD, TOOM_COOK_6_THRESHOLD).larger();
        const TOOM8_THRESHOLD: usize =
            Widths::new(TOOM6_THRESHOLD, TOOM_COOK_85_THRESHOLD).larger();
        const TOOM4_ENABLED: bool = TOOM_COOK_4_THRESHOLD != 0;
        const TOOM6_ENABLED: bool = TOOM4_ENABLED && TOOM_COOK_6_THRESHOLD != 0;
        const TOOM8_ENABLED: bool = TOOM6_ENABLED && TOOM_COOK_85_THRESHOLD != 0;
        const {
            assert!(
                matches!(FALLBACK_DIVISOR, 2 | 3),
                "Mulders fallback halves or thirds the input"
            );
        }

        let toom8_small = len.div_euclid(10);
        // SAFETY: `floor(len / 10) <= len` on every pointer width.
        let toom8_large = unsafe { len.unchecked_sub(toom8_small) };
        if toom8_small != 0 && TOOM8_ENABLED && toom8_large >= TOOM8_THRESHOLD {
            return toom8_small;
        }
        let toom6_small = len.div_euclid(8);
        // SAFETY: `floor(len / 8) <= len`.
        let toom6_large = unsafe { len.unchecked_sub(toom6_small) };
        if toom6_small != 0 && TOOM6_ENABLED && toom6_large >= TOOM6_THRESHOLD {
            return toom6_small;
        }
        let toom4_small = scaled_split(len, 7, 39);
        // SAFETY: `floor(7 * len / 39) <= len`.
        let toom4_large = unsafe { len.unchecked_sub(toom4_small) };
        if toom4_small != 0 && TOOM4_ENABLED && toom4_large >= TOOM4_THRESHOLD {
            return toom4_small;
        }
        let toom3_small = scaled_split(len, 9, 40);
        // SAFETY: `floor(9 * len / 40) <= len`.
        let toom3_large = unsafe { len.unchecked_sub(toom3_small) };
        if toom3_small != 0 && toom3_large >= TOOM_COOK_THRESHOLD {
            return toom3_small;
        }
        let karatsuba_small = scaled_split(len, 11, 36);
        // SAFETY: `floor(11 * len / 36) <= len`.
        let karatsuba_large = unsafe { len.unchecked_sub(karatsuba_small) };
        if karatsuba_small != 0 && karatsuba_large >= KARATSUBA_THRESHOLD {
            return karatsuba_small;
        }
        len.div_euclid(FALLBACK_DIVISOR)
    }

    /// Structural recurrence work model of one multiplication for SSA planning.
    #[cfg(not(target_pointer_width = "16"))]
    pub fn compute_structural_product_work(len_a: usize, len_b: usize) -> usize {
        let widths = Widths::new(len_a, len_b);
        if widths.smaller() == 0 {
            return 0;
        }
        let plan = Self::select_mul(len_a, len_b, TierCeiling::Full);
        if plan == MulPlan::Ntt {
            return NttBridge::product_work(len_a, len_b);
        }
        if plan == MulPlan::Ssa {
            return Ssa::product_work::<Self>(len_a, len_b).unwrap_or(usize::MAX);
        }
        conventional_product_work(plan, widths)
    }

    /// Structural recurrence work model of one squaring for SSA planning.
    #[cfg(not(target_pointer_width = "16"))]
    pub fn compute_structural_square_work(len: usize) -> usize {
        if len == 0 {
            return 0;
        }
        let parts: usize = match Self::select_sqr(len, TierCeiling::Full) {
            SquarePlan::Schoolbook => {
                return len
                    .saturating_mul(len.saturating_add(1))
                    .div_euclid(2)
                    .saturating_add(len.saturating_mul(2));
            }
            SquarePlan::Karatsuba => 2,
            SquarePlan::Toom3 => 3,
            SquarePlan::Toom4 => 4,
            SquarePlan::Toom6 => 6,
            SquarePlan::Toom8 => TOOM8_BALANCED_PARTS,
            SquarePlan::Ntt => {
                return NttBridge::square_work(len);
            }
            SquarePlan::Ssa => {
                return Ssa::square_work::<Self>(len).unwrap_or(usize::MAX);
            }
        };
        let points = parts.saturating_mul(2).saturating_sub(1);
        let child = len.div_ceil(parts).saturating_add(1);
        let child_work = if child >= len {
            child
                .saturating_mul(child)
                .saturating_add(child.saturating_mul(2))
        } else {
            Self::structural_square_work(child)
        };
        child_work
            .saturating_mul(points)
            .saturating_add(len.saturating_mul(points))
    }
}

/// Computes `floor(len * numerator / denominator)` without overflowing `usize`.
#[inline]
fn scaled_split(len: usize, numerator: usize, denominator: usize) -> usize {
    debug_assert!(numerator <= denominator, "split ratio exceeds one");
    let quotient = len.div_euclid(denominator);
    let remainder = len.rem_euclid(denominator);
    // SAFETY: `numerator <= denominator <= 40` at every call site, so
    // `quotient * numerator <= len` and `remainder * numerator < 1600`.
    unsafe {
        quotient
            .unchecked_mul(numerator)
            .unchecked_add(remainder.unchecked_mul(numerator).div_euclid(denominator))
    }
}

/// Structural recurrence work model of one conventional multiplication tier.
#[cfg(not(target_pointer_width = "16"))]
fn conventional_product_work(plan: MulPlan, widths: Widths) -> usize {
    match plan {
        MulPlan::Schoolbook => widths.smaller().saturating_mul(widths.larger()),
        MulPlan::Lopsided => {
            let full_blocks = widths.larger().div_euclid(widths.smaller());
            let remainder = widths.larger().rem_euclid(widths.smaller());
            MpDispatch::structural_product_work(widths.smaller(), widths.smaller())
                .saturating_mul(full_blocks)
                .saturating_add(MpDispatch::structural_product_work(
                    widths.smaller(),
                    remainder,
                ))
        }
        MulPlan::Karatsuba => split_recurrence_work(widths, 2, 2),
        MulPlan::Toom32 => split_recurrence_work(widths, 3, 2),
        MulPlan::Toom3 => split_recurrence_work(widths, 3, 3),
        MulPlan::Toom43 => split_recurrence_work(widths, 4, 3),
        MulPlan::Toom4 => split_recurrence_work(widths, 4, 4),
        MulPlan::Toom6 => {
            split_recurrence_work(widths, if widths.toom6_balanced() { 6 } else { 7 }, 6)
        }
        MulPlan::Toom8 => split_recurrence_work(
            widths,
            if widths.toom8_balanced() {
                TOOM8_BALANCED_PARTS
            } else {
                TOOM8_HALF_LARGE_PARTS
            },
            TOOM8_HALF_SMALL_PARTS,
        ),
        MulPlan::Ntt => NttBridge::product_work(widths.larger(), widths.smaller()),
        MulPlan::Ssa => usize::MAX,
    }
}

/// Conservative upper bound on one Toom/Karatsuba node for SSA cost planning.
#[cfg(not(target_pointer_width = "16"))]
fn split_recurrence_work(widths: Widths, larger_parts: usize, smaller_parts: usize) -> usize {
    let points = larger_parts.saturating_add(smaller_parts).saturating_sub(1);
    let child_width = widths
        .larger()
        .div_ceil(larger_parts)
        .max(widths.smaller().div_ceil(smaller_parts))
        .saturating_add(1);
    let child_work = if child_width >= widths.larger() {
        child_width.saturating_mul(child_width)
    } else {
        MpDispatch::structural_product_work(child_width, child_width)
    };
    let products = child_work.saturating_mul(points);
    let linear = widths
        .larger()
        .saturating_add(widths.smaller())
        .saturating_mul(points);
    products.saturating_add(linear)
}
