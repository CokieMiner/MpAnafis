//! Mutually exclusive command-line mode selection for `mp-tune`.

use std::env::args;

/// Selected execution mode for the `mp-tune` CLI binary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Mode {
    /// Complete 24-crossover tuning, end-to-end production validation, and atomic installation.
    All,
    /// Tune multiplication, squaring, transforms (NTT/SSA), cyclic product, and low product.
    MulOnly,
    /// Tune Burnikel-Ziegler and Newton-Raphson division crossovers.
    DivOnly,
    /// Tune Montgomery-to-Barrett modular exponentiation crossover.
    ModularOnly,
    /// Tune ordinary and extended Half-GCD crossovers.
    GcdOnly,
    /// Tune decimal formatting and parsing recursion crossovers.
    ConvertOnly,
    /// Validate `MP_TUNING_START` against built-in defaults and install if accepted.
    ValidateOnly,
    /// Verify worker compilation, numerical agreement, and measurement protocols.
    Check,
    /// Install a built-in target profile without running measurements.
    ProfileFor(String),
    /// Internal worker: run one symmetric A/B/B/A pair measurement.
    Pair(String),
    /// Internal worker: run the complete public production validation catalog.
    ScoreProduction,
    /// Print CLI usage and exit cleanly.
    Help,
}

impl Mode {
    /// Parses `std::env::args()` into one validated execution mode.
    ///
    /// # Errors
    /// Returns a diagnostic if arguments are unknown, incomplete, or conflicting.
    pub fn selected() -> Result<Self, String> {
        let raw: Vec<String> = args().skip(1).collect();
        Self::parse(&raw)
    }

    /// Parses an explicit argument slice into one validated execution mode.
    ///
    /// # Errors
    /// Returns a diagnostic if arguments are unknown, incomplete, or conflicting.
    pub fn parse(arguments: &[String]) -> Result<Self, String> {
        if arguments.is_empty() {
            return Ok(Self::All);
        }
        if arguments.len() == 2 && arguments.first().map(String::as_str) == Some("--profile-for") {
            let arch = arguments
                .get(1)
                .filter(|value| !value.trim().is_empty())
                .ok_or_else(|| "--profile-for requires a target architecture name".to_owned())?;
            return Ok(Self::ProfileFor(arch.clone()));
        }
        if arguments.len() > 1 {
            return Err(format!(
                "modes are mutually exclusive; got unexpected arguments: {}",
                arguments.join(" ")
            ));
        }
        let arg = arguments.first().map_or("", String::as_str);
        if let Some(spec) = arg.strip_prefix("--pair=") {
            return Ok(Self::Pair(spec.to_owned()));
        }
        if let Some(arch) = arg.strip_prefix("--profile-for=") {
            if arch.trim().is_empty() {
                return Err("--profile-for requires a target architecture name".to_owned());
            }
            return Ok(Self::ProfileFor(arch.to_owned()));
        }
        match arg {
            "-h" | "--help" => Ok(Self::Help),
            "--mul-only" => Ok(Self::MulOnly),
            "--div-only" => Ok(Self::DivOnly),
            "--modular-only" => Ok(Self::ModularOnly),
            "--gcd-only" => Ok(Self::GcdOnly),
            "--convert-only" => Ok(Self::ConvertOnly),
            "--validate-only" => Ok(Self::ValidateOnly),
            "--check" => Ok(Self::Check),
            "--score-production" => Ok(Self::ScoreProduction),
            other => Err(format!(
                "unknown argument '{other}'; run with --help for usage"
            )),
        }
    }
}
