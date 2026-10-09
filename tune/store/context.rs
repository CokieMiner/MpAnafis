//! Hardware, toolchain, and workspace source identity for tuning integrity.

use core::num::NonZeroUsize;
use std::{
    env::{
        consts::{ARCH, FAMILY, OS},
        var, var_os, vars_os,
    },
    ffi::OsString,
    fs::{metadata, read, read_dir},
    path::{Path, PathBuf},
    process::Command,
    thread::available_parallelism,
};

use super::Platform;

const CONTEXT_SCHEMA_VERSION: &str = "mp-tune-context-v2";

/// Hardware and toolchain metadata embedded in reports and installed profiles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MeasurementContext {
    /// Processor model string.
    pub cpu: String,
    /// Target architecture, system, and pointer width.
    pub target: String,
    /// Compiler version and identity.
    pub compiler: String,
    /// Build flags and executor environment.
    pub flags: String,
    /// Executor kind and available worker count.
    pub executor: String,
}

impl MeasurementContext {
    /// Collects the current process's hardware and toolchain context.
    #[must_use]
    pub fn current() -> Self {
        let cpu = Platform::cpu_model();
        let target = format!(
            "arch={};os={};family={};pointer_bits={}",
            ARCH,
            OS,
            FAMILY,
            usize::BITS,
        );
        let compiler = compiler_identity();
        let flags = ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RAYON_NUM_THREADS"]
            .iter()
            .filter_map(|name| var(name).ok().map(|value| format!("{name}={value}")))
            .collect::<Vec<_>>()
            .join(",");
        let workers = available_parallelism().map_or(1, NonZeroUsize::get);
        let executor = format!(
            "{};workers={workers}",
            if cfg!(feature = "rayon") {
                "rayon"
            } else {
                "sequential"
            },
        );
        Self {
            cpu,
            target,
            compiler,
            flags,
            executor,
        }
    }

    /// Stable single-line rendering suitable for headers and reports.
    #[must_use]
    pub fn key(&self) -> String {
        [
            ("cpu", self.cpu.as_str()),
            ("target", self.target.as_str()),
            ("compiler", self.compiler.as_str()),
            ("flags", self.flags.as_str()),
            ("executor", self.executor.as_str()),
        ]
        .into_iter()
        .map(|(name, value)| format!("{name}={}:{}", value.len(), compact_context(value)))
        .collect::<Vec<_>>()
        .join("|")
    }

    /// FNV-1a 64-bit hash over workspace sources, flags, and toolchain identity.
    #[must_use]
    pub fn workspace_hash() -> Option<u64> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent()?;
        // The Cargo workspace that owns the lockfile may enclose this repository.
        let workspace = root
            .ancestors()
            .find(|directory| directory.join("Cargo.lock").is_file())?;
        let mut files = Vec::new();
        for path in [
            "crates/mp_anafis_kernels/src",
            "crates/mp_anafis/src",
            "crates/mp_anafis/build_support",
            "tune",
        ] {
            collect_files(&root.join(path), &mut files)?;
        }
        for path in [
            "crates/mp_anafis_kernels/Cargo.toml",
            "crates/mp_anafis/build.rs",
            "crates/mp_anafis/Cargo.toml",
            "tune/build.rs",
            "tune/Cargo.toml",
        ] {
            files.push(root.join(path));
        }
        files.push(workspace.join("Cargo.toml"));
        files.push(workspace.join("Cargo.lock"));
        for base in [root, workspace] {
            for path in [
                ".cargo/config.toml",
                ".cargo/config",
                "rust-toolchain.toml",
                "rust-toolchain",
            ] {
                let candidate = base.join(path);
                if candidate.try_exists().ok()? {
                    files.push(candidate);
                }
            }
        }
        files.sort_unstable();
        files.dedup();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(CONTEXT_SCHEMA_VERSION.as_bytes());
        for variable in ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC"] {
            bytes.extend_from_slice(variable.as_bytes());
            if let Some(value) = var_os(variable) {
                bytes.extend_from_slice(value.to_string_lossy().as_bytes());
            }
        }
        let mut cargo_env_vars: Vec<(String, OsString)> = vars_os()
            .filter_map(|(key, value)| {
                let name = key.to_string_lossy();
                (name.starts_with("CARGO_PROFILE_RELEASE_")
                    || name.starts_with("CARGO_TARGET_")
                    || name.starts_with("CARGO_BUILD_"))
                .then(|| (name.into_owned(), value))
            })
            .collect();
        cargo_env_vars.sort_by(|a, b| a.0.cmp(&b.0));
        for (key, value) in cargo_env_vars {
            bytes.extend_from_slice(key.as_bytes());
            bytes.extend_from_slice(value.to_string_lossy().as_bytes());
        }
        bytes.extend_from_slice(Self::current().key().as_bytes());
        for path in files {
            if path.ends_with("src/int/tuned_thresholds.rs") {
                continue;
            }
            let relative = path.strip_prefix(workspace).ok()?;
            bytes.extend_from_slice(relative.to_string_lossy().as_bytes());
            bytes.extend_from_slice(&read(path).ok()?);
        }
        Some(Self::fnv1a(&bytes))
    }

    /// FNV-1a 64-bit hash over arbitrary bytes.
    #[must_use]
    pub fn fnv1a(bytes: &[u8]) -> u64 {
        let mut hash = 0xCBF2_9CE4_8422_2325_u64;
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
        hash
    }
}

fn compiler_identity() -> String {
    let rustc = var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    Command::new(rustc)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .arg("-vV")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map_or_else(|| "unknown".to_owned(), |value| value.trim().to_owned())
}

fn compact_context(value: &str) -> String {
    value
        .chars()
        .map(|character| match character {
            '\\' => "\\\\".to_owned(),
            '\n' => "\\n".to_owned(),
            '\r' => "\\r".to_owned(),
            '|' => "\\|".to_owned(),
            _ => character.to_string(),
        })
        .collect()
}

fn collect_files(directory: &Path, files: &mut Vec<PathBuf>) -> Option<()> {
    for entry in read_dir(directory).ok()? {
        let path = entry.ok()?.path();
        if metadata(&path).ok()?.is_dir() {
            collect_files(&path, files)?;
        } else if matches!(
            path.extension().and_then(|extension| extension.to_str()),
            Some("rs" | "toml" | "lock")
        ) {
            files.push(path);
        }
    }
    Some(())
}
