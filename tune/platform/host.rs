//! Host metadata, single-CPU affinity validation, and frequency-stability checks.

#[cfg(target_os = "linux")]
use std::fs::read_to_string;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
    process::Command,
    thread::available_parallelism,
};

/// Identity of the one logical CPU available to the tuner.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AffinityIdentity {
    /// Validated affinity and selected CPU metadata.
    pub description: String,
}

/// Host hardware queries and single-CPU measurement hygiene.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Platform;

impl Platform {
    /// Best-effort processor model string.
    #[must_use]
    pub fn cpu_model() -> String {
        let path = Path::new("/proc/cpuinfo");
        if let Ok(file) = File::open(path) {
            let reader = BufReader::new(file);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(value) = line.strip_prefix("model name\t: ") {
                    return value.trim().to_owned();
                }
            }
        }
        if let Ok(output) = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            && let Ok(value) = String::from_utf8(output.stdout)
        {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
        "unknown".to_owned()
    }

    /// Best-effort ISO calendar date.
    #[must_use]
    pub fn today() -> String {
        for (program, arguments) in [
            ("date", &["+%Y-%m-%d"][..]),
            (
                "powershell",
                &["-Command", "Get-Date -Format yyyy-MM-dd"][..],
            ),
        ] {
            if let Ok(output) = Command::new(program).args(arguments).output()
                && let Ok(value) = String::from_utf8(output.stdout)
            {
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
        }
        "unknown".to_owned()
    }

    /// Best-effort CPU frequency-stability warning for measurement hygiene.
    #[must_use]
    pub fn frequency_stability_warning() -> Option<String> {
        #[cfg(target_os = "linux")]
        {
            let cpu = linux_allowed_cpu().ok().flatten().unwrap_or(0);
            let mut warnings = Vec::new();
            let governor_path =
                format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor");
            if let Ok(raw) = read_to_string(governor_path) {
                let name = raw.trim();
                if !name.is_empty() && name != "performance" {
                    warnings.push(format!(
                        "CPU frequency governor is '{name}', not 'performance'"
                    ));
                }
            }
            if let Ok(no_turbo) = read_to_string("/sys/devices/system/cpu/intel_pstate/no_turbo")
                && no_turbo.trim() == "0"
            {
                warnings.push("Intel turbo is enabled".to_owned());
            }
            let boost_path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/boost");
            if let Ok(boost) = read_to_string(boost_path)
                && boost.trim() == "1"
            {
                warnings.push("CPU frequency boost is enabled".to_owned());
            }
            if warnings.is_empty() {
                None
            } else {
                Some(format!(
                    "{}; thresholds may reflect frequency transitions rather than algorithm cost",
                    warnings.join(", ")
                ))
            }
        }
        #[cfg(not(target_os = "linux"))]
        return None;
    }

    /// Identifies the single logical CPU to which the launcher pinned this process.
    ///
    /// # Errors
    /// Returns an error if the process is not pinned to a single logical CPU.
    pub fn single_cpu_affinity() -> Result<AffinityIdentity, String> {
        #[cfg(target_os = "linux")]
        if let Some(cpu) = linux_allowed_cpu()? {
            let root = format!("/sys/devices/system/cpu/cpu{cpu}");
            let mut parts = vec![format!("logical-cpu={cpu}")];
            if let Ok(value) = read_to_string(format!("{root}/topology/core_id")) {
                parts.push(format!("core={}", value.trim()));
            }
            for path in [
                format!("{root}/cpufreq/cpuinfo_max_freq"),
                format!("{root}/cpufreq/scaling_max_freq"),
            ] {
                if let Ok(value) = read_to_string(path)
                    && let Ok(khz) = value.trim().parse::<u64>()
                {
                    parts.push(format!("max-mhz={}", khz.div_euclid(1_000)));
                    break;
                }
            }
            return Ok(AffinityIdentity {
                description: parts.join(","),
            });
        }

        let available = available_parallelism()
            .map_err(|error| format!("could not inspect process affinity: {error}"))?
            .get();
        if available != 1 {
            return Err(format!(
                "the tuner can run on {available} logical CPUs; launch it with single-CPU affinity"
            ));
        }
        Ok(AffinityIdentity {
            description: "one-logical-cpu".to_owned(),
        })
    }

    /// Parses a Linux single-CPU `Cpus_allowed_list` field, rejecting multi-CPU masks.
    ///
    /// # Errors
    /// Returns an error if the mask allows more than one CPU or is malformed.
    pub fn parse_single_allowed_cpu(allowed: &str) -> Result<usize, String> {
        let trimmed = allowed.trim();
        if trimmed.contains(',') {
            return Err(format!(
                "the Linux affinity mask allows CPUs {trimmed}; launch the tuner with one CPU"
            ));
        }
        if let Some((start_text, end_text)) = trimmed.split_once('-') {
            let start = start_text
                .parse::<usize>()
                .map_err(|error| format!("invalid Linux CPU affinity {trimmed}: {error}"))?;
            let end = end_text
                .parse::<usize>()
                .map_err(|error| format!("invalid Linux CPU affinity {trimmed}: {error}"))?;
            if start != end {
                return Err(format!(
                    "the Linux affinity mask allows CPUs {trimmed}; launch the tuner with one CPU"
                ));
            }
            return Ok(start);
        }
        trimmed
            .parse::<usize>()
            .map_err(|error| format!("invalid Linux CPU affinity {trimmed}: {error}"))
    }
}

#[cfg(target_os = "linux")]
fn linux_allowed_cpu() -> Result<Option<usize>, String> {
    let Ok(status) = read_to_string("/proc/self/status") else {
        return Ok(None);
    };
    let Some(allowed) = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
    else {
        return Ok(None);
    };
    Platform::parse_single_allowed_cpu(allowed).map(Some)
}
