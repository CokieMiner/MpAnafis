//! Finite-value and threshold-chain predicates for tuning validation.

/// Namespace for tuning input and dispatch-order contracts.
#[derive(Clone, Copy, Debug)]
pub struct Validation;

impl Validation {
    /// Returns whether an input is nonzero and below both reserved sentinels.
    #[must_use]
    pub const fn valid_finite(value: usize) -> bool {
        value != 0 && value < usize::MAX - 1
    }

    /// Returns whether crossover thresholds are nonzero, nondecreasing, and below `usize::MAX`.
    ///
    /// Adjacent equal thresholds shadow lower tiers. The sentinel `usize::MAX - 1`
    /// is permitted in a terminating tail of disabled tiers.
    #[must_use]
    pub fn valid_threshold_chain(values: &[usize]) -> bool {
        if values
            .iter()
            .any(|&value| value == 0 || value == usize::MAX)
        {
            return false;
        }
        values.windows(2).all(|pair| {
            let [first, second] = pair else {
                return false;
            };
            first <= second
        })
    }

    /// Returns whether an optional crossover is disabled or follows its predecessor.
    ///
    /// Enabled crossovers must remain below `usize::MAX - 1`.
    #[must_use]
    pub const fn valid_optional_crossover(value: usize, predecessor: usize) -> bool {
        value == 0 || (value < usize::MAX - 1 && value > predecessor)
    }

    /// Returns whether an NTT crossover is disabled or at least `karatsuba`.
    ///
    /// NTT may cross over below Toom-3/Toom-4/Toom-6/Toom-8 on wide SIMD targets
    /// (for example 192 limbs on AVX-512 IFMA), so it is not constrained above
    /// `TOOM_COOK_85_THRESHOLD`.
    #[must_use]
    pub const fn valid_ntt_crossover(value: usize, karatsuba: usize) -> bool {
        value == 0 || (value < usize::MAX - 1 && value >= karatsuba)
    }

    /// Returns whether an SSA crossover is disabled or follows the active lower tier.
    ///
    /// When NTT is enabled (`ntt != 0`), SSA must strictly exceed `ntt` so NTT is
    /// not shadowed. When NTT is disabled (`ntt == 0`), SSA must follow the active
    /// conventional Toom ladder.
    #[must_use]
    pub fn valid_ssa_crossover(
        value: usize,
        ntt: usize,
        toom_cook_85: usize,
        conventional_chain: &[usize],
    ) -> bool {
        if value == 0 {
            return true;
        }
        if value >= usize::MAX - 1 {
            return false;
        }
        if ntt != 0 {
            return value > ntt;
        }
        let predecessor = if toom_cook_85 < usize::MAX - 1 {
            toom_cook_85
        } else {
            conventional_chain
                .iter()
                .rev()
                .copied()
                .find(|&val| val != 0 && val < usize::MAX - 1)
                .unwrap_or(0)
        };
        value > predecessor
    }
}
