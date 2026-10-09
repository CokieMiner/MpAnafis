//! Recursive cost model used to select an SSA transform geometry and CRT width.

#![expect(
    unsafe_code,
    reason = "Validated capacity bits bound significant-width arithmetic; finite exponent searches bound recursion and candidate slots"
)]

use core::{mem::size_of, num::NonZeroUsize};

use core_anafis::{LIMB_BITS, Limb};

use super::{CostMemo, Geometry, MAX_COST_RECURSION_DEPTH, MulDispatch, NegacyclicPlan, SsaRing};

/// Modeled overhead of one coefficient visit relative to single-limb product cost.
const COEFFICIENT_VISIT_OVERHEAD: usize = 16;
/// Penalty weight (in 1/16ths) for nested transforms beyond modeled arithmetic.
const NESTED_COST_PENALTY_16THS: usize = 20;
/// Exact arithmetic pass overhead for sqrt(2) shifts across forward and inverse transforms.
const SQRT2_TWIST_PASSES: usize = 4;
/// Maximum exponent steps below `min(search_centre, exponent_ceiling - 1)` explored.
///
/// Smaller exponents leave `inner_bits` exponentially wider than `sqrt(N)` and
/// only inflate recursive depth; bounding the lower window keeps nested pricing
/// polynomial even on virtual 64-bit ring widths while preserving every
/// competitive basecase and nested geometry.
const EXPONENT_SEARCH_BELOW_ANCHOR: u32 = 6;
/// Exact exponent ceiling above `search_centre`: for `k >= floor(log2(N)/2) + 4`
/// and every `N >= 64`, `inner_bits >= 2^(k-1) > 2*(2*(N/2^k) + k)`, so the
/// dominance filter in [`SsaPlan::price_geometry`] rejects all wider exponents.
const EXPONENT_SEARCH_ABOVE_CENTRE: u32 = 3;

/// Operation whose transform geometry the cost model prices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SsaOperation {
    /// Two forward transforms, one inverse, one pointwise product per frequency.
    Multiply,
    /// One forward transform, one inverse, one pointwise square per frequency.
    Square,
    /// Three forward transforms, two inverses, two pointwise products.
    Pair,
}

/// Global planning and cost-modeling routines for SSA.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SsaPlan;

impl SsaPlan {
    /// Compares a complete direct ring with the legal CRT candidate.
    pub fn direct_fermat_is_cheaper<D: MulDispatch>(width: usize, operation: SsaOperation) -> bool {
        let Some(bits) = width
            .checked_mul(LIMB_BITS)
            .and_then(|bits| bits.checked_mul(2))
        else {
            return false;
        };
        let mut memo = CostMemo::new();
        let direct = Self::best_exponent::<D>(bits, 0, operation, &mut memo)
            .map_or(usize::MAX, |(cost, _)| cost);
        direct < Self::crt_work_for_width::<D>(width, operation, &mut memo)
    }

    /// Prices the Fermat children, terminal Mersenne leaf, and linear folding
    /// and reconstruction visits for a legal CRT half-width.
    pub fn crt_work_for_width<D: MulDispatch>(
        width: usize,
        operation: SsaOperation,
        memo: &mut CostMemo,
    ) -> usize {
        let (staging, merge): (usize, usize) = match operation {
            SsaOperation::Multiply => (2, 2),
            SsaOperation::Square => (1, 2),
            SsaOperation::Pair => (3, 4),
        };
        let Some(bits) = width.checked_mul(LIMB_BITS) else {
            return usize::MAX;
        };
        let mut cost = Self::ring_cost_for_operation::<D>(bits, 0, operation, memo)
            .saturating_add(width.saturating_mul(staging.saturating_add(merge)));
        let mut remaining = width;
        while remaining > D::SSA_BNM1_BASECASE_LIMBS {
            let parent = remaining;
            remaining >>= 1;
            let child_bits = remaining.saturating_mul(LIMB_BITS);
            cost = cost
                .saturating_add(Self::ring_cost_for_operation::<D>(
                    child_bits, 0, operation, memo,
                ))
                .saturating_add(
                    parent.saturating_mul(staging.saturating_mul(2).saturating_add(merge)),
                );
        }
        let leaf = match operation {
            SsaOperation::Multiply => D::structural_product_work(remaining, remaining),
            SsaOperation::Square => D::structural_square_work(remaining),
            SsaOperation::Pair => {
                D::structural_product_work(remaining, remaining).saturating_mul(2)
            }
        };
        cost.saturating_add(leaf)
    }

    /// Computes the number of significant bits in a limb slice.
    ///
    /// # Safety
    /// `limbs.len() * LIMB_BITS` must be representable.
    pub unsafe fn significant_bits_of_slice(limbs: &[Limb]) -> usize {
        limbs
            .iter()
            .enumerate()
            .rfind(|(_, limb)| **limb != 0)
            .map_or(0, |(last_nonzero_idx, &top_limb)| {
                #[expect(
                    clippy::as_conversions,
                    reason = "LIMB_BITS is at most 64; leading_zeros fits in usize across all supported pointer widths"
                )]
                let leading_zeros = top_limb.leading_zeros() as usize;
                // SAFETY: top_limb != 0 => leading_zeros < LIMB_BITS; caller
                // validated limbs.len() * LIMB_BITS fits usize.
                unsafe {
                    let top_bits = LIMB_BITS.unchecked_sub(leading_zeros);
                    last_nonzero_idx
                        .unchecked_mul(LIMB_BITS)
                        .unchecked_add(top_bits)
                }
            })
    }

    /// Returns the cheapest geometry for a ring together with its modeled cost.
    pub fn best_exponent<D: MulDispatch>(
        modulus_bits: usize,
        depth: u32,
        operation: SsaOperation,
        memo: &mut CostMemo,
    ) -> Option<(usize, Geometry)> {
        let exponent_ceiling = modulus_bits.trailing_zeros();
        let centre = Self::search_centre(modulus_bits);
        let high = exponent_ceiling
            .saturating_sub(1)
            .min(centre.saturating_add(EXPONENT_SEARCH_ABOVE_CENTRE));
        let anchor = centre.min(high);
        let low = anchor.saturating_sub(EXPONENT_SEARCH_BELOW_ANCHOR).max(1);

        let mut winner: Option<(usize, Geometry)> = None;
        let mut probe = low;
        while probe <= high {
            let candidates = [
                Geometry::for_exponent_candidates::<D>(probe, modulus_bits, false),
                Geometry::for_exponent_candidates::<D>(probe, modulus_bits, true),
            ];
            for (index, slot) in candidates.iter().flatten().enumerate() {
                let Some(candidate) = slot else {
                    continue;
                };
                if candidates
                    .iter()
                    .flatten()
                    .take(index)
                    .flatten()
                    .any(|previous| previous.inner_bits == candidate.inner_bits)
                {
                    continue;
                }
                if let Some((cost, _)) =
                    Self::price_geometry::<D>(candidate, modulus_bits, depth, operation, memo)
                    && winner.as_ref().is_none_or(|(best, _)| cost < *best)
                {
                    winner = Some((cost, *candidate));
                }
            }
            // SAFETY: probe <= high <= usize::BITS - 1 <= 63, so probe + 1 fits u32.
            probe = unsafe { probe.unchecked_add(1) };
        }
        winner
    }

    /// Centre of the exponent search at every recursion level: `floor(log2(N) / 2)`.
    pub fn search_centre(modulus_bits: usize) -> u32 {
        if modulus_bits == 0 {
            return 1;
        }
        modulus_bits.ilog2().div_euclid(2).max(1)
    }

    /// Prices one constructed geometry, including its recursive pointwise products.
    pub fn price_geometry<D: MulDispatch>(
        geometry: &Geometry,
        modulus_bits: usize,
        depth: u32,
        operation: SsaOperation,
        memo: &mut CostMemo,
    ) -> Option<(usize, Geometry)> {
        let geometry = *geometry;
        let required_inner_bits = geometry
            .chunk_bits
            .get()
            .checked_mul(2)?
            .checked_add(geometry.transform_log)?;
        if required_inner_bits.checked_mul(2)? < geometry.inner_bits {
            return None;
        }
        let nests = geometry.inner_bits > D::SSA_BASE_MODULUS_BITS;
        if nests && geometry.inner_bits >= modulus_bits {
            return None;
        }
        let inner_cl = SsaRing::coeff_limbs(geometry.inner_bits).get();

        let sqrt2_passes = if geometry.twist_step_half.is_multiple_of(2) {
            0
        } else {
            SQRT2_TWIST_PASSES
        };
        let visit_cost = inner_cl.checked_add(COEFFICIENT_VISIT_OVERHEAD)?;
        let (forwards, inverses): (usize, usize) = match operation {
            SsaOperation::Multiply => (2, 1),
            SsaOperation::Square => (1, 1),
            SsaOperation::Pair => (3, 2),
        };
        let forward = geometry
            .transform_log
            .checked_add(1)?
            .checked_add(sqrt2_passes)?;
        let inverse = geometry
            .transform_log
            .checked_add(2)?
            .checked_add(sqrt2_passes)?;
        let passes = forwards
            .checked_mul(forward)?
            .checked_add(inverses.checked_mul(inverse)?)?;
        let transform_cost = geometry
            .transform_len
            .checked_mul(passes)?
            .checked_mul(visit_cost)?;
        let pointwise_factor: usize = match operation {
            SsaOperation::Pair => 2,
            SsaOperation::Multiply | SsaOperation::Square => 1,
        };

        let modelled = Self::ring_cost_for_operation::<D>(
            geometry.inner_bits,
            // SAFETY: ring_cost_for_operation stops at MAX_COST_RECURSION_DEPTH.
            unsafe { depth.unchecked_add(1) },
            match operation {
                SsaOperation::Square => SsaOperation::Square,
                SsaOperation::Multiply | SsaOperation::Pair => SsaOperation::Multiply,
            },
            memo,
        );
        let unit_product = if nests {
            modelled
                .saturating_mul(NESTED_COST_PENALTY_16THS)
                .div_euclid(16)
        } else {
            modelled
        };
        let pointwise_cost = geometry
            .transform_len
            .checked_mul(unit_product)?
            .checked_mul(pointwise_factor)?;
        Some((transform_cost.checked_add(pointwise_cost)?, geometry))
    }

    /// Structural work estimate (`n^(7/4)`) for lower-tower coefficient products.
    pub const fn basecase_product_cost(coefficient_limbs: usize) -> usize {
        let three_halves = coefficient_limbs.saturating_mul(coefficient_limbs.isqrt());
        coefficient_limbs.saturating_mul(three_halves.isqrt())
    }

    /// Smallest legal CRT half-width (in limbs) for `required_bits`.
    pub fn crt_half_width<D: MulDispatch>(required_bits: usize) -> Option<usize> {
        let minimum = required_bits.div_ceil(LIMB_BITS.checked_mul(2)?).max(2);
        let divisor = NonZeroUsize::new(D::SSA_BNM1_BASECASE_LIMBS)?;
        let step = minimum
            .div_ceil(divisor.get())
            .checked_next_power_of_two()?;
        minimum.div_ceil(step).checked_mul(step)
    }

    /// Cheapest legal CRT half-width for `required_bits` under `operation`.
    pub fn best_crt_half_width<D: MulDispatch>(
        required_bits: usize,
        operation: SsaOperation,
    ) -> Option<usize> {
        #[cfg(feature = "std")]
        if let Some(width) = Self::cached_crt_half_width::<D>(required_bits, operation) {
            return Some(width);
        }
        let candidates = Self::crt_candidates::<D>(required_bits);
        let mut memo = CostMemo::new();
        let mut winner: Option<(usize, usize)> = None;
        for candidate in candidates {
            let cost = Self::crt_work_for_width::<D>(candidate, operation, &mut memo);
            if cost == usize::MAX {
                continue;
            }
            if winner.is_none_or(|(best, _)| cost < best) {
                winner = Some((cost, candidate));
            }
        }
        let width = winner.map(|(_, width)| width);
        #[cfg(feature = "std")]
        if let Some(cached) = width {
            Self::cache_crt_half_width::<D>(required_bits, operation, cached);
        }
        width
    }

    /// Cheapest legal CRT half-width covering these operand widths.
    pub fn best_crt_half_width_for_operands<D: MulDispatch>(
        len_a: usize,
        len_b: usize,
        operation: SsaOperation,
    ) -> Option<usize> {
        let product_bits = len_a.checked_add(len_b)?.checked_mul(LIMB_BITS)?;
        Self::best_crt_half_width::<D>(product_bits, operation)
    }

    /// All legal CRT half-widths near the minimum for `required_bits`.
    pub fn crt_candidates<D: MulDispatch>(required_bits: usize) -> impl Iterator<Item = usize> {
        #[expect(
            clippy::manual_bits,
            reason = "const array length avoids a primitive cast and covers 32- and 64-bit usize"
        )]
        let mut candidates = [0; size_of::<usize>() * 8];
        let mut count = 0_usize;
        let half_limb_bits = LIMB_BITS * 2;
        let minimum = required_bits.div_ceil(half_limb_bits).max(2);
        if minimum <= D::SSA_BNM1_BASECASE_LIMBS {
            // SAFETY: every supported pointer width provides a nonempty array.
            unsafe {
                *candidates.get_unchecked_mut(0) = minimum;
            }
            return candidates.into_iter().take(1);
        }
        let mut previous = 0;
        let mut step_log = 0_u32;
        while let Some(step) = 1_usize.checked_shl(step_log) {
            let blocks = minimum.div_ceil(step);
            if blocks <= D::SSA_BNM1_BASECASE_LIMBS
                && let Some(candidate) = blocks.checked_mul(step)
                && candidate != previous
            {
                // SAFETY: at most usize::BITS representable shifts match the array length.
                unsafe {
                    *candidates.get_unchecked_mut(count) = candidate;
                    count = count.unchecked_add(1);
                }
                previous = candidate;
            }
            if step >= minimum {
                break;
            }
            // SAFETY: checked_shl admitted step_log < usize::BITS <= 64.
            step_log = unsafe { step_log.unchecked_add(1) };
        }
        candidates.into_iter().take(count)
    }

    /// Cost of one Fermat-ring product under `operation`.
    pub fn ring_cost_for_operation<D: MulDispatch>(
        modulus_bits: usize,
        depth: u32,
        operation: SsaOperation,
        memo: &mut CostMemo,
    ) -> usize {
        if modulus_bits <= D::SSA_BASE_MODULUS_BITS {
            let limbs = SsaRing::mod_limbs(modulus_bits);
            return match operation {
                SsaOperation::Multiply => NegacyclicPlan::product_cost::<D>(limbs),
                SsaOperation::Square => D::structural_square_work(limbs),
                SsaOperation::Pair => NegacyclicPlan::product_cost::<D>(limbs).saturating_mul(2),
            };
        }
        if depth >= MAX_COST_RECURSION_DEPTH {
            let base = Self::basecase_product_cost(SsaRing::mod_limbs(modulus_bits));
            return match operation {
                SsaOperation::Pair => base.saturating_mul(2),
                SsaOperation::Multiply | SsaOperation::Square => base,
            };
        }
        if let Some(cost) = memo.get(modulus_bits, depth, operation) {
            return cost;
        }
        let cost = Self::best_exponent::<D>(modulus_bits, depth, operation, memo).map_or_else(
            || {
                let base = Self::basecase_product_cost(SsaRing::coeff_limbs(modulus_bits).get());
                match operation {
                    SsaOperation::Pair => base.saturating_mul(2),
                    SsaOperation::Multiply | SsaOperation::Square => base,
                }
            },
            |(cost, _)| cost,
        );
        memo.insert(modulus_bits, depth, operation, cost);
        cost
    }
}
