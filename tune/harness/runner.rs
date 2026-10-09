//! Frozen candidate execution for paired crossovers and production validation.

use std::path::{Path, PathBuf};

use super::{Executables, MeasurementContext, PairedStatistics, ProbeQuality, TuningProfile};

/// Ratio scale in parts per million (`1_000_000 == 1.0x`).
pub const SCORE_SCALE: u128 = 1_000_000;

/// Pilot slot count before selecting the fresh confirmation schedule.
const PILOT_SLOTS: usize = 9;

/// Specification for one in-process paired crossover probe inside a frozen binary.
#[derive(Clone, Copy, Debug)]
pub struct PairSpec<'spec> {
    /// Crossover family identifier (`mul`, `sqr`, `low`, `cyclic`, `div`, `pow`, `gcd`, `xgcd`, `fmt`, `parse`).
    pub family: &'spec str,
    /// Baseline algorithm name.
    pub baseline: &'spec str,
    /// Candidate algorithm name.
    pub candidate: &'spec str,
    /// Width parameter (limbs, or radix chunks for `parse`).
    pub len: usize,
    /// Screening or fresh confirmation quality.
    pub quality: ProbeQuality,
    /// Base inner repetition budget.
    pub iterations: u32,
    /// Required improvement margin in ppm (sets the confirmation ceiling `1_000_000 - margin`).
    pub margin_ppm: u32,
}

/// One weighted relative-score guard checked during production validation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScoreLimit {
    /// Nonnegative per-cell weights matching the production catalog length.
    pub weights: Vec<u32>,
    /// Upper bound on the conservative weighted ratio in ppm.
    pub maximum: u128,
}

/// Frozen aggregate, family, and per-cell limits for production validation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComparisonRule {
    /// Aggregate limit (index 0) followed by one limit per family.
    pub scores: Vec<ScoreLimit>,
    /// Independent upper bound for every single production cell in ppm.
    pub cell_maximum: u128,
}

/// Summary of fresh paired production validation (`candidate` vs `baseline`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductionComparison {
    /// True only when aggregate, every family, and every cell upper bound stayed within limits.
    pub passed: bool,
    /// Number of fresh symmetric confirmation slots measured.
    pub slots: usize,
    /// Median aggregate relative score in ppm (`< 1_000_000` is faster).
    pub aggregate_median: u128,
    /// Upper order-statistic confidence bound on aggregate score in ppm.
    pub aggregate_upper: u128,
    /// Worst upper bound across all family scores in ppm.
    pub worst_family_upper: u128,
    /// Worst upper bound across all individual cells in ppm.
    pub worst_cell_upper: u128,
}

/// Orchestrates frozen candidate compilation, context verification, and paired timing.
#[derive(Debug)]
pub struct CandidateHarness {
    context_hash: u64,
    context_valid: bool,
    comparisons: u64,
    executables: Executables,
}

impl CandidateHarness {
    /// Creates a harness anchored to the current workspace context hash.
    ///
    /// # Errors
    /// Returns an error if the workspace source hash or worker directory fails.
    pub fn new(machine_dir: &Path) -> Result<Self, String> {
        let context_hash = MeasurementContext::workspace_hash()
            .ok_or_else(|| "cannot compute workspace measurement context hash".to_owned())?;
        let executables = Executables::new(machine_dir)
            .map_err(|error| format!("cannot initialize worker directory: {error}"))?;
        Ok(Self {
            context_hash,
            context_valid: true,
            comparisons: 0,
            executables,
        })
    }

    /// Marks the session context invalid after a worker or measurement error.
    pub fn reject(&mut self, reason: &str) {
        eprintln!("Rejecting tuning session context: {reason}");
        self.context_valid = false;
    }

    /// Verifies that no prior failure occurred and workspace sources did not change.
    pub fn check_context(&mut self) -> bool {
        if !self.context_valid {
            return false;
        }
        let matches = MeasurementContext::workspace_hash() == Some(self.context_hash);
        if !matches {
            self.reject("workspace source or build environment changed during tuning");
        }
        matches
    }

    /// Compiles and caches the frozen worker binary for `profile`.
    ///
    /// # Errors
    /// Returns an error if validation or compilation fails.
    pub fn prepare_binary(&mut self, profile: &TuningProfile) -> Result<PathBuf, String> {
        let features = if cfg!(feature = "rayon") { "rayon" } else { "" };
        self.executables.prepare(profile, features)
    }

    /// Executes an already prepared frozen binary and parses `prefix` output.
    ///
    /// # Errors
    /// Returns an error if execution or parsing fails.
    pub fn run_raw(
        &mut self,
        executable: &Path,
        flag: &str,
        prefix: &str,
    ) -> Result<Vec<u128>, String> {
        self.executables.run(executable, flag, prefix)
    }

    /// Measures one adjacent-tier pair inside a frozen binary compiled with `profile`.
    ///
    /// Returns `(baseline_ns, candidate_ns, upper_ratio_ppm)`.
    pub fn score_pair(
        &mut self,
        profile: &TuningProfile,
        spec: PairSpec<'_>,
    ) -> Option<(u128, u128, u128)> {
        if !self.check_context() {
            return None;
        }
        let executable = match self.prepare_binary(profile) {
            Ok(path) => path,
            Err(error) => {
                self.reject(&error);
                return None;
            }
        };
        let (quality_name, confidence_bits) = match spec.quality {
            ProbeQuality::Coarse => ("coarse", 0),
            ProbeQuality::Precise => {
                self.comparisons = self.comparisons.saturating_add(1);
                (
                    "precise",
                    PairedStatistics::confidence_bits(self.comparisons, 1),
                )
            }
        };
        let maximum_ratio = SCORE_SCALE.saturating_sub(u128::from(spec.margin_ppm));
        let flag = format!(
            "--pair={}:{}:{}:{}:{quality_name}:{}:{confidence_bits}:{maximum_ratio}",
            spec.family, spec.baseline, spec.candidate, spec.len, spec.iterations
        );
        let values = match self
            .executables
            .run(&executable, &flag, "MP_ANAFIS_PAIR_RESULT=")
        {
            Ok(values) if values.len() == 3 => values,
            Ok(_) => {
                self.reject("pair worker returned unexpected field count");
                return None;
            }
            Err(error) => {
                self.reject(&error);
                return None;
            }
        };
        Some((*values.first()?, *values.get(1)?, *values.get(2)?))
    }

    /// Compares `candidate` against `baseline` across the full production catalog using
    /// symmetric A/B/B/A + B/A/A/B outer slots and exact order-statistic confidence bounds.
    pub fn compare_production(
        &mut self,
        baseline: &TuningProfile,
        candidate: &TuningProfile,
        rule: &ComparisonRule,
    ) -> Option<ProductionComparison> {
        if !self.check_context() {
            return None;
        }
        let base_bin = self.prepare_or_reject(baseline)?;
        let cand_bin = self.prepare_or_reject(candidate)?;
        let cell_count = rule.scores.first()?.weights.len();
        let total_checks = rule.scores.len().saturating_add(cell_count);
        self.comparisons = self.comparisons.saturating_add(1);
        let confidence_bits = PairedStatistics::confidence_bits(self.comparisons, total_checks);

        let mut pilot_agg = Vec::with_capacity(PILOT_SLOTS);
        for slot in 0..PILOT_SLOTS {
            let (base_cells, cand_cells) = self.run_production_slot(&base_bin, &cand_bin, slot)?;
            if base_cells.len() != cell_count || cand_cells.len() != cell_count {
                self.reject("production worker cell count does not match rule");
                return None;
            }
            pilot_agg.push(Self::relative_score(
                &cand_cells,
                &base_cells,
                &rule.scores.first()?.weights,
            ));
        }

        let mut target_slots = PairedStatistics::confirmation_samples(&pilot_agg, confidence_bits);
        let mut score_samples: Vec<Vec<u128>> = vec![Vec::new(); rule.scores.len()];
        let mut cell_samples: Vec<Vec<u128>> = vec![Vec::new(); cell_count];

        loop {
            let completed = score_samples.first().map_or(0, Vec::len);
            for slot in completed..target_slots {
                let (base_cells, cand_cells) =
                    self.run_production_slot(&base_bin, &cand_bin, slot)?;
                if base_cells.len() != cell_count || cand_cells.len() != cell_count {
                    self.reject("production worker cell count changed across slots");
                    return None;
                }
                for (series, limit) in score_samples.iter_mut().zip(&rule.scores) {
                    series.push(Self::relative_score(
                        &cand_cells,
                        &base_cells,
                        &limit.weights,
                    ));
                }
                for ((series, &cand), &base) in
                    cell_samples.iter_mut().zip(&cand_cells).zip(&base_cells)
                {
                    series.push(ratio_ppm(cand, base));
                }
            }

            let (summary, any_unresolved) = evaluate_production_slots(
                &score_samples,
                &cell_samples,
                rule,
                confidence_bits,
                target_slots,
            );
            if !summary.passed && any_unresolved && target_slots < 127 {
                target_slots = if target_slots == 31 { 63 } else { 127 };
                continue;
            }
            return Some(summary);
        }
    }

    fn prepare_or_reject(&mut self, profile: &TuningProfile) -> Option<PathBuf> {
        match self.prepare_binary(profile) {
            Ok(path) => Some(path),
            Err(error) => {
                self.reject(&error);
                None
            }
        }
    }

    /// Computes a conservative weighted relative score (`candidate / baseline` in ppm).
    #[must_use]
    pub fn relative_score(candidate: &[u128], baseline: &[u128], weights: &[u32]) -> u128 {
        if candidate.len() != baseline.len() || candidate.len() != weights.len() {
            return u128::MAX;
        }
        let mut weighted_sum = 0_u128;
        let mut total_weight = 0_u128;
        for ((&cand, &base), &weight) in candidate.iter().zip(baseline).zip(weights) {
            if weight == 0 {
                continue;
            }
            if cand == 0 || base == 0 {
                return u128::MAX;
            }
            let ratio = ratio_ppm(cand, base);
            let w = u128::from(weight);
            let Some(term) = ratio.checked_mul(w) else {
                return u128::MAX;
            };
            let Some(next_sum) = weighted_sum.checked_add(term) else {
                return u128::MAX;
            };
            weighted_sum = next_sum;
            total_weight = total_weight.saturating_add(w);
        }
        if total_weight == 0 {
            SCORE_SCALE
        } else {
            weighted_sum.div_ceil(total_weight)
        }
    }

    /// Runs one symmetric A/B/B/A (even) or B/A/A/B (odd) slot of `--score-production`.
    fn run_production_slot(
        &mut self,
        base_bin: &Path,
        cand_bin: &Path,
        slot: usize,
    ) -> Option<(Vec<u128>, Vec<u128>)> {
        const FLAG: &str = "--score-production";
        const PREFIX: &str = "MP_ANAFIS_PRODUCTION=";
        let mut run_one = |bin: &Path| match self.executables.run(bin, FLAG, PREFIX) {
            Ok(values) => Some(values),
            Err(error) => {
                self.reject(&error);
                None
            }
        };
        let (a1, b1, b2, a2) = if slot.is_multiple_of(2) {
            (
                run_one(base_bin)?,
                run_one(cand_bin)?,
                run_one(cand_bin)?,
                run_one(base_bin)?,
            )
        } else {
            let b1 = run_one(cand_bin)?;
            let a1 = run_one(base_bin)?;
            let a2 = run_one(base_bin)?;
            let b2 = run_one(cand_bin)?;
            (a1, b1, b2, a2)
        };
        let base_sum = a1
            .into_iter()
            .zip(a2)
            .map(|(x, y)| x.saturating_add(y))
            .collect();
        let cand_sum = b1
            .into_iter()
            .zip(b2)
            .map(|(x, y)| x.saturating_add(y))
            .collect();
        Some((base_sum, cand_sum))
    }
}

fn evaluate_production_slots(
    score_samples: &[Vec<u128>],
    cell_samples: &[Vec<u128>],
    rule: &ComparisonRule,
    confidence_bits: u32,
    slots: usize,
) -> (ProductionComparison, bool) {
    let mut all_passed = true;
    let mut any_unresolved = false;
    let mut aggregate_median = 0;
    let mut aggregate_upper = 0;
    let mut worst_family_upper = 0;
    let mut worst_cell_upper = 0;

    for (idx, (series, limit)) in score_samples.iter().zip(&rule.scores).enumerate() {
        let mut sorted = series.clone();
        let est = PairedStatistics::median_bounds(&mut sorted, confidence_bits);
        if idx == 0 {
            aggregate_median = est.median;
            aggregate_upper = est.upper;
        } else {
            worst_family_upper = worst_family_upper.max(est.upper);
        }
        if est.upper > limit.maximum {
            all_passed = false;
            if est.lower <= limit.maximum {
                any_unresolved = true;
            }
        }
    }
    for series in cell_samples {
        let mut sorted = series.clone();
        let est = PairedStatistics::median_bounds(&mut sorted, confidence_bits);
        worst_cell_upper = worst_cell_upper.max(est.upper);
        if est.upper > rule.cell_maximum {
            all_passed = false;
            if est.lower <= rule.cell_maximum {
                any_unresolved = true;
            }
        }
    }
    (
        ProductionComparison {
            passed: all_passed,
            slots,
            aggregate_median,
            aggregate_upper,
            worst_family_upper,
            worst_cell_upper,
        },
        any_unresolved,
    )
}

fn ratio_ppm(candidate: u128, baseline: u128) -> u128 {
    candidate
        .checked_mul(SCORE_SCALE)
        .map_or(u128::MAX, |scaled| scaled.div_ceil(baseline.max(1)))
}
