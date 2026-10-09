//! Atomic publication of validated complete profiles.

use core::sync::atomic::{AtomicUsize, Ordering};
use std::{
    env::consts::{ARCH, OS},
    fs::{File, create_dir_all, remove_file, rename},
    io::{Error, ErrorKind, Write},
    path::Path,
    process::id,
};

use core_anafis::Limb;

use super::{MeasurementContext, TuningProfile};

/// Relative path from `tune/` to the local `mp_anafis` tuned override file.
const TUNED_PROFILE_RELATIVE: &str = "../crates/mp_anafis/src/int/tuned_thresholds.rs";

/// Profile output, validation rejection preservation, and build overrides.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfileWriter;

impl ProfileWriter {
    /// Write a measured complete profile as the local build override.
    ///
    /// # Errors
    /// Returns an error if validation or atomic profile publication fails.
    pub fn write_profile(profile: &TuningProfile, cpu: &str, date: &str) -> Result<(), Error> {
        let source = render_with_header(profile, cpu, date);
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(TUNED_PROFILE_RELATIVE);
        Self::write_source(&source, &path)?;
        println!("Wrote complete tuned profile to {}", path.display());
        Ok(())
    }

    /// Write a rejected profile to the machine report directory for inspection.
    ///
    /// # Errors
    /// Returns an error if the directory or rejected profile cannot be written.
    pub fn write_rejected_profile(
        profile: &TuningProfile,
        directory: &Path,
        cpu: &str,
        date: &str,
    ) -> Result<(), Error> {
        let source = render_with_header(profile, cpu, date);
        create_dir_all(directory)?;
        let path = directory.join(format!("rejected-{date}.rs"));
        Self::write_source(&source, &path)?;
        println!(
            "Validation failed; the rejected profile was preserved at {}",
            path.display()
        );
        Ok(())
    }

    /// Install the selected target's built-in default without measurement.
    ///
    /// # Errors
    /// Returns an error if the built-in profile cannot be published.
    pub fn write_target_profile(target_arch: &str) -> Result<(), Error> {
        let (pointer_width, features, endian) = match target_arch {
            "avr" | "msp430" => ("16", "", "little"),
            "x86" | "arm" | "armv7" | "thumbv7neon" | "thumbv7a" | "thumbv7m" | "mips"
            | "mipsel" | "sparc" | "powerpc" | "sh" | "or1k" | "nios2" | "hexagon" | "csky"
            | "wasm32" | "riscv32" | "loongarch32" | "xtensa" | "m68k" => ("32", "", "little"),
            "aarch64" => ("64", "neon", "little"),
            "powerpc64le" => ("64", "vsx", "little"),
            "s390x" => ("64", "vector", "big"),
            _ => ("64", "", "little"),
        };
        let normalized_arch = if target_arch == "powerpc64le" {
            "powerpc64"
        } else {
            target_arch
        };
        let profile = TuningProfile::for_target(normalized_arch, pointer_width, features, endian);
        println!(
            "Installing the built-in default for {target_arch} \
             (this command performs no measurements)"
        );
        let header = format!(
            "// Built-in default for {target_arch} from build_support/.\n\
             // Rendered without measurements by `mp-tune --profile-for {target_arch}`.\n\
             // Generated local build override; keep this file untracked.",
        );
        let source = profile.render(&header);
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(TUNED_PROFILE_RELATIVE);
        Self::write_source(&source, &path)?;
        println!(
            "Wrote the {target_arch} architecture profile to {}",
            path.display()
        );
        Ok(())
    }

    /// Write validated source code atomically to the destination file.
    ///
    /// # Errors
    /// Returns an error for invalid source or any publication failure.
    pub fn write_source(source: &str, path: &Path) -> Result<(), Error> {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

        TuningProfile::from_source(source)
            .map_err(|error| Error::new(ErrorKind::InvalidInput, error))?
            .validate()
            .map_err(|error| Error::new(ErrorKind::InvalidInput, error))?;
        let (temporary, mut file) = loop {
            let mut ordinal = NEXT_ID.load(Ordering::Relaxed);
            loop {
                let next = ordinal
                    .checked_add(1)
                    .ok_or_else(|| Error::other("profile temporary-file ordinal exhausted"))?;
                match NEXT_ID.compare_exchange_weak(
                    ordinal,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(current) => ordinal = current,
                }
            }
            let temporary = path.with_extension(format!("{}-{ordinal}.tmp", id()));
            match File::create_new(&temporary) {
                Ok(file) => break (temporary, file),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        };
        let result = (|| {
            file.write_all(source.as_bytes())?;
            file.sync_all()?;
            drop(file);
            rename(&temporary, path)
        })();
        if result.is_err() {
            drop(remove_file(&temporary));
        }
        result
    }
}

fn render_with_header(profile: &TuningProfile, cpu: &str, date: &str) -> String {
    let context = MeasurementContext::current().key();
    let header = format!(
        "// Tuning session profile generated by mp-tune.\n\
         // System: arch={}, os={}, cpu={}, limb_bits={}\n\
         // Measurement context: {}\n\
         // Tuned on: {}\n\
         // Generated local build override; keep this file untracked.",
        ARCH,
        OS,
        cpu,
        Limb::BITS,
        context,
        date,
    );
    profile.render(&header)
}
