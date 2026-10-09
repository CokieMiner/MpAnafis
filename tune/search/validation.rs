//! End-to-end production validation against defaults and `--check` worker verification.

use std::env::consts::ARCH;

use core_anafis::Limb;

use super::{
    CandidateHarness, ComparisonRule, PairSpec, ProbeQuality, ProductionCatalog, ReportStore,
    SCORE_SCALE, ScoreLimit, TuneSession, TuningProfile,
};

/// Maximum aggregate regression tolerance allowed for timing jitter (0.5%).
pub const VALIDATION_AGGREGATE_TOLERANCE_PPM: u128 = 5_000;

/// Maximum individual family regression tolerance allowed for timing jitter (1.5%).
pub const VALIDATION_FAMILY_TOLERANCE_PPM: u128 = 15_000;

/// Per-cell regression allowance (3.0%).
pub const VALIDATION_CELL_TOLERANCE_PPM: u128 = 30_000;

/// End-to-end validation gate and worker protocol smoke checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Validation;

impl Validation {
    /// Builds the frozen aggregate, per-family, and per-cell comparison rule.
    #[must_use]
    pub fn production_rule() -> ComparisonRule {
        let weights = ProductionCatalog::weights();
        let families = ProductionCatalog::families();
        let mut scores = vec![ScoreLimit {
            weights: weights.clone(),
            maximum: SCORE_SCALE.saturating_add(VALIDATION_AGGREGATE_TOLERANCE_PPM),
        }];
        for (_, range) in families {
            let mut family_weights = vec![0; weights.len()];
            if let (Some(dst), Some(src)) =
                (family_weights.get_mut(range.clone()), weights.get(range))
            {
                dst.copy_from_slice(src);
            }
            if family_weights.iter().any(|&weight| weight > 0) {
                scores.push(ScoreLimit {
                    weights: family_weights,
                    maximum: SCORE_SCALE.saturating_add(VALIDATION_FAMILY_TOLERANCE_PPM),
                });
            }
        }
        ComparisonRule {
            scores,
            cell_maximum: SCORE_SCALE.saturating_add(VALIDATION_CELL_TOLERANCE_PPM),
        }
    }

    /// Compares `session.profile` against `session.defaults` on the public production
    /// and holdout catalog with fresh symmetric A/B/B/A confirmation slots.
    pub fn end_to_end(session: &mut TuneSession) -> bool {
        println!("\nEnd-to-end production validation (candidate vs defaults)");
        let rule = Self::production_rule();
        let Some(result) =
            session
                .harness
                .compare_production(&session.defaults, &session.profile, &rule)
        else {
            session.record(
                "PRODUCTION_VALIDATION",
                "rejected: worker execution failed during end-to-end validation",
            );
            return false;
        };
        let summary = format!(
            "passed={} slots={} aggregate_median_ppm={} aggregate_upper_ppm={} worst_family_upper_ppm={} worst_cell_upper_ppm={}",
            result.passed,
            result.slots,
            result.aggregate_median,
            result.aggregate_upper,
            result.worst_family_upper,
            result.worst_cell_upper
        );
        println!("  {summary}");
        session.record("PRODUCTION_VALIDATION", summary);
        result.passed
    }

    /// Verifies worker compilation, numerical agreement, and wire protocols across all families.
    ///
    /// # Errors
    /// Returns an error if worker compilation or any smoke probe fails.
    pub fn smoke_check() -> Result<(), String> {
        println!("Running mp-tune --check (worker build, numerical agreement, and wire protocol)");
        let pointer_width = Limb::BITS.to_string();
        let profile = TuningProfile::for_target(
            ARCH,
            &pointer_width,
            env!("MP_TARGET_FEATURES"),
            env!("MP_TARGET_ENDIAN"),
        );
        let check_dir = ReportStore::machine_dir("check").join("checks");
        let mut harness = CandidateHarness::new(&check_dir)?;

        let mut checks: Vec<(&str, &str, &str, usize, u32)> = vec![
            ("mul", "schoolbook", "karatsuba", 24, 10),
            ("sqr", "schoolbook", "karatsuba", 24, 10),
            ("low", "schoolbook", "mulders", 32, 10),
            ("div", "alg_d", "burnikel", 32, 10),
            ("pow", "montgomery", "barrett", 16, 4),
            ("gcd", "lehmer", "hgcd", 64, 4),
            ("xgcd", "lehmer", "hgcd", 32, 4),
            ("fmt", "schoolbook", "recursive", 32, 10),
            ("parse", "schoolbook", "recursive", 48, 10),
        ];
        #[cfg(not(target_pointer_width = "16"))]
        {
            checks.push(("mul", "production", "ntt", 256, 4));
            checks.push(("sqr", "production", "ntt", 256, 4));
            checks.push(("cyclic", "full", "cyclic", 256, 4));
        }

        for (family, baseline, candidate, len, iterations) in checks {
            let Some((base_ns, cand_ns, ratio)) = harness.score_pair(
                &profile,
                PairSpec {
                    family,
                    baseline,
                    candidate,
                    len,
                    quality: ProbeQuality::Coarse,
                    iterations,
                    margin_ppm: 7_500,
                },
            ) else {
                return Err(format!(
                    "smoke check failed for {family}:{baseline}:{candidate}@{len}"
                ));
            };
            println!(
                "  ok {family}:{baseline}:{candidate}@{len} (base={base_ns}ns cand={cand_ns}ns ratio={ratio}ppm)"
            );
        }

        let bin = harness.prepare_binary(&profile)?;
        let cells = harness.run_raw(&bin, "--score-production", "MP_ANAFIS_PRODUCTION=")?;
        let expected = ProductionCatalog::weights().len();
        if cells.len() != expected {
            return Err(format!(
                "production worker returned {} cells, expected {expected}",
                cells.len()
            ));
        }
        println!("  ok --score-production ({expected} cells verified)");
        println!("All worker checks passed.");
        Ok(())
    }
}
