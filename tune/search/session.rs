//! Session lifecycle, host calibration, phase orchestration, and atomic publication.

use core::hint::black_box;
use std::{
    env::{consts::ARCH, var, var_os},
    fs::read_to_string,
    path::{Path, PathBuf},
    process::id,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use core_anafis::Limb;
use mp_tune::{MultiplicationAlgorithm, MultiplicationRunner};

use super::{
    AlgorithmTuner, CandidateHarness, CrossoverMeasure, HASH_A, HASH_B, Mode, Operands, PairSpec,
    Platform, ProfileWriter, ReportStore, TowerTuner, TuningProfile, Validation,
};

/// Parameters describing one sustained paired crossover search.
#[derive(Clone, Copy, Debug)]
pub struct CrossoverRequest<'req> {
    pub family: &'req str,
    pub baseline: &'req str,
    pub candidate: &'req str,
    pub start: usize,
    pub sizes: &'req [usize],
    pub tag: &'req str,
    pub iterations: u32,
}

/// Host timing dispersion and coarse performance-state bucket from calibration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Calibration {
    /// Coefficient of variation in parts per million.
    pub noise_cv_ppm: u32,
    /// Mean batch time rounded to milliseconds.
    pub timing_bucket_ms: u128,
}

/// Mutable state for one hardware tuning session.
#[derive(Debug)]
pub struct TuneSession {
    /// Built-in default profile for the current host target.
    pub defaults: TuningProfile,
    /// Active candidate profile updated in arithmetic dependency order.
    pub profile: TuningProfile,
    /// Measured host timing calibration.
    pub calibration: Calibration,
    /// Practical improvement floor in ppm derived from host timing noise.
    pub margin_ppm: u32,
    /// Frozen worker compiler and paired execution harness.
    pub harness: CandidateHarness,
    /// Per-machine artifact directory under `target/tune/`.
    pub machine_dir: PathBuf,
    /// Recorded CPU model and pinned affinity description.
    pub cpu: String,
    /// Recorded ISO calendar date.
    pub date: String,
    /// Ordered audit trail written to `report.json`.
    pub decisions: Vec<(String, String)>,
}

impl TuneSession {
    /// Executes the selected tuning or validation mode and persists its report.
    ///
    /// # Errors
    /// Returns an error for invalid inputs, failed affinity/context/validation checks,
    /// partial modes (which preserve the candidate without installing), or I/O failures.
    pub fn run(mode: &Mode) -> Result<(), String> {
        if matches!(mode, Mode::ValidateOnly) && var_os("MP_TUNING_START").is_none() {
            return Err(
                "--validate-only requires MP_TUNING_START pointing to a complete candidate profile"
                    .to_owned(),
            );
        }
        let mut session = Self::start()?;
        session.run_phases(mode);

        let mut rejection_reason = None;
        let context_valid = session.harness.check_context();
        if !context_valid {
            session.record(
                "MEASUREMENT_CONTEXT_VALIDATION",
                "rejected: source/build context or earlier worker failure",
            );
            rejection_reason = Some("measurement context or worker validation failed".to_owned());
        }
        let semantically_valid = context_valid
            && match session.profile.validate() {
                Ok(()) => true,
                Err(reason) => {
                    println!("Validation failed: candidate profile is invalid: {reason}");
                    session.record("PROFILE_SEMANTIC_VALIDATION", format!("rejected: {reason}"));
                    rejection_reason = Some(format!("candidate profile is invalid: {reason}"));
                    false
                }
            };
        let complete_mode = matches!(mode, Mode::All | Mode::ValidateOnly);
        if !complete_mode {
            println!("Partial tuner mode: preserving candidate without installing a local profile");
            session.record(
                "PARTIAL_MODE_INSTALL",
                "rejected: complete end-to-end validation was not requested",
            );
            rejection_reason = Some("partial tuner modes cannot install a profile".to_owned());
        }
        let production_valid = if semantically_valid && complete_mode {
            let passed = Validation::end_to_end(&mut session);
            if !passed {
                rejection_reason = Some("end-to-end production validation failed".to_owned());
            }
            passed
        } else {
            false
        };
        let mut validated = semantically_valid && production_valid;
        let round_trip_failure = match TuningProfile::from_source(
            &session.profile.render("// tuner candidate round-trip"),
        ) {
            Ok(parsed) if parsed == session.profile => None,
            Ok(_) => Some("rendered tuner profile changed during parser round-trip".to_owned()),
            Err(reason) => Some(format!("rendered tuner profile did not parse: {reason}")),
        };
        if let Some(reason) = round_trip_failure {
            validated = false;
            session.record("PROFILE_ROUND_TRIP", format!("rejected: {reason}"));
            rejection_reason = Some(reason);
        }

        let run_directory = session.write_report()?;
        println!("\nTuning finished");
        if validated {
            ProfileWriter::write_profile(&session.profile, &session.cpu, &session.date)
                .map_err(|error| format!("cannot install tuning profile: {error}"))
        } else {
            ProfileWriter::write_rejected_profile(
                &session.profile,
                &run_directory,
                &session.cpu,
                &session.date,
            )
            .map_err(|error| format!("cannot preserve rejected tuning profile: {error}"))?;
            Err(rejection_reason.unwrap_or_else(|| "tuning profile was rejected".to_owned()))
        }
    }

    /// Appends one decision record to the session audit trail.
    pub fn record(&mut self, knob: impl Into<String>, outcome: impl Into<String>) {
        self.decisions.push((knob.into(), outcome.into()));
    }

    /// Runs a sustained crossover search for one family inside frozen workers compiled
    /// with `scoring_profile`.
    ///
    /// # Errors
    /// Returns an error if any worker build or execution fails.
    pub fn search_crossover(
        &mut self,
        scoring_profile: &TuningProfile,
        request: CrossoverRequest<'_>,
    ) -> Result<Option<usize>, String> {
        let mut worker_error = None;
        let margin_ppm = self.margin_ppm;
        let crossover = CrossoverMeasure::sustained_crossover(
            request.start,
            request.sizes,
            request.tag,
            |len, quality| {
                let Some((_, _, upper_ratio)) = self.harness.score_pair(
                    scoring_profile,
                    PairSpec {
                        family: request.family,
                        baseline: request.baseline,
                        candidate: request.candidate,
                        len,
                        quality,
                        iterations: request.iterations,
                        margin_ppm,
                    },
                ) else {
                    worker_error = Some(format!(
                        "worker failed measuring {} pair ({} vs {}) at {len}",
                        request.family, request.baseline, request.candidate
                    ));
                    return false;
                };
                CrossoverMeasure::confidently_faster_nanos(upper_ratio, 1_000_000, margin_ppm)
            },
        );
        worker_error.map_or(Ok(crossover), Err)
    }

    /// Runs the selected tuning phases in strict arithmetic dependency order.
    fn run_phases(&mut self, mode: &Mode) {
        if matches!(mode, Mode::All | Mode::MulOnly) {
            TowerTuner::mul_and_transforms(self);
            TowerTuner::cyclic_product(self);
            TowerTuner::low_product(self);
        }
        if matches!(mode, Mode::All | Mode::DivOnly) {
            AlgorithmTuner::division(self);
        }
        if matches!(mode, Mode::All | Mode::ModularOnly) {
            AlgorithmTuner::modular_pow(self);
        }
        if matches!(mode, Mode::All | Mode::GcdOnly) {
            AlgorithmTuner::gcd(self);
        }
        if matches!(mode, Mode::All | Mode::ConvertOnly) {
            AlgorithmTuner::conversion(self);
        }
    }

    /// Initializes affinity validation, noise calibration, defaults, and artifact store.
    fn start() -> Result<Self, String> {
        println!("mp-anafis hardware autotuner (24 crossovers)");
        println!("Target limb width: {} bits", Limb::BITS);
        if cfg!(feature = "rayon") && var("RAYON_NUM_THREADS").is_ok_and(|value| value != "1") {
            return Err(
                "single-CPU tuning requires RAYON_NUM_THREADS=1 or the default pool budget"
                    .to_owned(),
            );
        }
        let affinity = Platform::single_cpu_affinity()
            .map_err(|reason| format!("measurement affinity validation failed: {reason}"))?;
        println!("Pinned measurement context: {}", affinity.description);
        let frequency_warning = Platform::frequency_stability_warning();
        if let Some(warning) = &frequency_warning {
            println!("WARNING: {warning}");
        }
        let calibration = calibrate_noise();
        let margin_ppm = CrossoverMeasure::acceptance_margin(calibration.noise_cv_ppm);
        let pointer_width = Limb::BITS.to_string();
        let defaults = TuningProfile::for_target(
            ARCH,
            &pointer_width,
            env!("MP_TARGET_FEATURES"),
            env!("MP_TARGET_ENDIAN"),
        );
        let cpu_model = Platform::cpu_model();
        let cpu = format!("{cpu_model} [{}]", affinity.description);
        let date = Platform::today();
        let machine_dir = ReportStore::machine_dir(&cpu);
        let harness = CandidateHarness::new(&machine_dir)?;
        let mut session = Self {
            defaults,
            profile: defaults,
            calibration,
            margin_ppm,
            harness,
            machine_dir,
            cpu,
            date,
            decisions: Vec::new(),
        };
        if let Some(path) = var_os("MP_TUNING_START") {
            let source = read_to_string(&path)
                .map_err(|error| format!("cannot read MP_TUNING_START: {error}"))?;
            session.profile = TuningProfile::from_source(&source)
                .map_err(|error| format!("invalid MP_TUNING_START profile: {error}"))?;
            session
                .profile
                .validate()
                .map_err(|error| format!("invalid MP_TUNING_START profile: {error}"))?;
            session.record("START_PROFILE", format!("{}", Path::new(&path).display()));
        }
        session.record(
            "MEASUREMENT_CALIBRATION",
            format!(
                "noise_cv_ppm={}; timing_bucket_ms={}",
                session.calibration.noise_cv_ppm, session.calibration.timing_bucket_ms
            ),
        );
        session.record(
            "FREQUENCY_HYGIENE",
            frequency_warning.map_or_else(
                || "frequency controls not flagged".to_owned(),
                |warning| format!("warning: {warning}"),
            ),
        );
        Ok(session)
    }

    fn write_report(&self) -> Result<PathBuf, String> {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| format!("cannot timestamp tuning report: {error}"))?
            .as_nanos();
        let directory =
            self.machine_dir
                .join("runs")
                .join(format!("{}-{}-{stamp}", self.date, id()));
        let path = directory.join("report.json");
        ReportStore::write_report(&path, &self.cpu, &self.date, &self.profile, &self.decisions)
            .map_err(|error| {
                format!(
                    "cannot preserve tuning report at {}: {error}",
                    path.display()
                )
            })?;
        Ok(directory)
    }
}

/// Estimates host timing CV (`stddev / mean` in ppm) using repeated forced Toom-8.5 products.
fn calibrate_noise() -> Calibration {
    const CALIBRATION_LEN: usize = 4_096;
    const CALIBRATION_ITERATIONS: u32 = 8;
    const CALIBRATION_SAMPLES: usize = 21;

    let left = Operands::limbs(CALIBRATION_LEN, HASH_A);
    let right = Operands::limbs(CALIBRATION_LEN, HASH_B);
    let mut dst = vec![
        0;
        CALIBRATION_LEN
            .checked_mul(2)
            .expect("calibration span fits")
    ];
    let mut runner = MultiplicationRunner::new(
        MultiplicationAlgorithm::ToomCook85,
        CALIBRATION_LEN,
        CALIBRATION_LEN,
    );
    let mut prepared = runner.prepare(&mut dst, &left, &right);
    for _ in 0..CALIBRATION_SAMPLES {
        for _ in 0..CALIBRATION_ITERATIONS {
            black_box(&mut prepared).run();
        }
    }
    let mut samples = Vec::with_capacity(CALIBRATION_SAMPLES);
    for _ in 0..CALIBRATION_SAMPLES {
        let started = Instant::now();
        for _ in 0..CALIBRATION_ITERATIONS {
            black_box(&mut prepared).run();
        }
        samples.push(started.elapsed().as_nanos());
    }
    let count = u128::try_from(samples.len()).unwrap_or(1);
    let mean = samples.iter().sum::<u128>().div_euclid(count);
    let variance = samples
        .iter()
        .map(|sample| sample.abs_diff(mean).saturating_pow(2))
        .sum::<u128>()
        .div_euclid(count);
    let stddev = integer_sqrt(variance);
    let noise_cv_ppm = u32::try_from(
        stddev
            .saturating_mul(1_000_000)
            .checked_div(mean.max(1))
            .unwrap_or_else(|| u128::from(u32::MAX)),
    )
    .unwrap_or(u32::MAX);
    if noise_cv_ppm > 50_000 {
        println!(
            "WARNING: High host timing noise detected (CV {}.{:02}%).",
            noise_cv_ppm.div_euclid(10_000),
            noise_cv_ppm.rem_euclid(10_000).div_euclid(100)
        );
    }
    let margin_ppm = CrossoverMeasure::acceptance_margin(noise_cv_ppm);
    println!(
        "Host timing noise: CV {}.{:02}% -> acceptance margin {}.{:02}%",
        noise_cv_ppm.div_euclid(10_000),
        noise_cv_ppm.rem_euclid(10_000).div_euclid(100),
        margin_ppm.div_euclid(10_000),
        margin_ppm.rem_euclid(10_000).div_euclid(100)
    );
    Calibration {
        noise_cv_ppm,
        timing_bucket_ms: mean.div_euclid(1_000_000),
    }
}

fn integer_sqrt(value: u128) -> u128 {
    if value <= 1 {
        return value;
    }
    let mut previous = value;
    let mut current = value.div_euclid(2).saturating_add(1);
    while current < previous {
        previous = current;
        current = previous
            .saturating_add(value.div_euclid(previous.max(1)))
            .div_euclid(2);
    }
    previous
}
