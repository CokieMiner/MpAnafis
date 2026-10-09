//! Host hardware autotuner (`mp-tune`) for all 24 `mp_anafis` tier crossovers.
//!
//! Search follows arithmetic dependencies with symmetric paired A/B/B/A + B/A/A/B
//! measurements, exact Pascal order-statistic confidence bounds, and end-to-end
//! production validation gating profile installation.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "the tuner is an interactive command-line measurement tool"
)]

use self::{
    harness::{CandidateHarness, ComparisonRule, PairSpec, SCORE_SCALE, ScoreLimit},
    measure::{CrossoverMeasure, InterleavedMeasure, PairedStatistics, ProbeQuality},
    platform::Platform,
    search::{Mode, TuneSession, Validation},
    store::{MeasurementContext, ProfileWriter, ReportStore},
    tuning_profile::{Parameter, TuningProfile},
    worker::{HASH_A, HASH_B, Operands, PairWorker, ProductionCatalog, ProductionWorker},
};

#[path = "../crates/mp_anafis/build_support/mod.rs"]
mod tuning_profile;

mod harness;
mod measure;
mod platform;
mod search;
mod store;
mod worker;

fn main() -> Result<(), String> {
    match Mode::selected()? {
        Mode::Pair(spec) => PairWorker::run(&spec),
        Mode::ScoreProduction => ProductionWorker::run(),
        Mode::ProfileFor(target_arch) => ProfileWriter::write_target_profile(&target_arch)
            .map_err(|error| format!("cannot write target profile: {error}")),
        Mode::Check => Validation::smoke_check(),
        Mode::Help => {
            print_help();
            Ok(())
        }
        mode @ (Mode::All
        | Mode::MulOnly
        | Mode::DivOnly
        | Mode::ModularOnly
        | Mode::GcdOnly
        | Mode::ConvertOnly
        | Mode::ValidateOnly) => TuneSession::run(&mode),
    }
}

fn print_help() {
    println!(
        "Usage: mp-tune [--mul-only | --div-only | --modular-only | --gcd-only | --convert-only | --validate-only | --check | --profile-for <arch>]\n\
         \n\
         With no mode, tunes all 24 crossovers in dependency order, runs end-to-end\n\
         production validation against built-in defaults, and atomically installs\n\
         crates/mp_anafis/src/int/tuned_thresholds.rs:\n\
         1. Multiplication & squaring towers, NTT/SSA transforms, cyclic & low products\n\
         2. Division (Algorithm D -> Burnikel-Ziegler -> Newton-Raphson)\n\
         3. Modular exponentiation (Montgomery -> Barrett)\n\
         4. GCD & extended GCD (Lehmer -> Half-GCD)\n\
         5. Decimal formatting & parsing recursion\n\
         6. End-to-end production & holdout validation\n\
         \n\
         --mul-only       Tune multiplication, squaring, NTT/SSA, cyclic, and low products.\n\
         --div-only       Tune Burnikel-Ziegler and Newton-Raphson division crossovers.\n\
         --modular-only   Tune Montgomery-to-Barrett modular exponentiation crossover.\n\
         --gcd-only       Tune ordinary and extended Half-GCD crossovers.\n\
         --convert-only   Tune decimal formatting and parsing recursion crossovers.\n\
         --validate-only  Validate MP_TUNING_START against defaults and install if accepted.\n\
         --check          Verify worker compilation, numerical agreement, and protocols.\n\
         --profile-for <arch>\n\
                          Install the built-in default for a target architecture without\n\
                          running measurements.\n\
         MP_TUNING_START  Optional path to a complete starting profile."
    );
}
