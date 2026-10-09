//! Build-time target selection, tuning profiles, and native-prime bitmap generation.

#![expect(
    clippy::exit,
    clippy::print_stderr,
    reason = "invalid build-time profile input must stop compilation with a diagnostic"
)]

use std::{
    env, fs,
    io::{Write, stdout},
    path::{Path, PathBuf},
    process::exit,
};

#[path = "build_support/prime_bitmap.rs"]
mod prime_bitmap;
#[path = "build_support/mod.rs"]
mod tuning;

use tuning::TuningProfile;

fn main() {
    emit_thread_local_configuration();

    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR not set");
    let destination = Path::new(&out_dir).join("thresholds.rs");
    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    let root = Path::new(&manifest_dir);
    let tuned_path = root.join("src/int/tuned_thresholds.rs");
    let candidate_path = env::var_os("MP_TUNING_PROFILE").map(PathBuf::from);
    let has_custom_profile = candidate_path.is_some() || tuned_path.exists();
    emit_runtime_ntt_configuration(has_custom_profile);
    let content = candidate_path.as_deref().map_or_else(
        || resolve_installed_profile(&tuned_path),
        |path| resolve_candidate_profile(&root.join(path)),
    );

    if fs::read(&destination).ok().as_deref() != Some(content.as_bytes()) {
        fs::write(destination, content).expect("failed to write thresholds.rs");
    }
    let pointer_width = env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap_or_default();
    prime_bitmap::write_bitmap(
        &Path::new(&out_dir).join("prime_bitmap.bin"),
        &pointer_width,
    );

    drop(writeln!(stdout(), "cargo:rerun-if-changed=build.rs"));
    drop(writeln!(stdout(), "cargo:rerun-if-changed=build_support"));
    if tuned_path.exists() {
        drop(writeln!(
            stdout(),
            "cargo:rerun-if-changed=src/int/tuned_thresholds.rs"
        ));
    } else {
        drop(writeln!(stdout(), "cargo:rerun-if-changed=src/int"));
    }
    drop(writeln!(
        stdout(),
        "cargo:rerun-if-env-changed=MP_TUNING_PROFILE"
    ));
}

fn emit_thread_local_configuration() {
    drop(writeln!(
        stdout(),
        "cargo:rustc-check-cfg=cfg(mp_eager_thread_local)"
    ));
    let target_family = env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let single_thread_backend = (target_family.split(',').any(|family| family == "wasm")
        && !target_features
            .split(',')
            .any(|feature| feature == "atomics"))
        || matches!(target_os.as_str(), "uefi" | "zkvm" | "trusty" | "vexos");
    if env::var_os("CARGO_CFG_TARGET_THREAD_LOCAL").is_some() || single_thread_backend {
        drop(writeln!(stdout(), "cargo:rustc-cfg=mp_eager_thread_local"));
    }
}

fn emit_runtime_ntt_configuration(has_custom_profile: bool) {
    drop(writeln!(
        stdout(),
        "cargo:rustc-check-cfg=cfg(mp_runtime_ntt_threshold)"
    ));
    if has_custom_profile || env::var_os("CARGO_FEATURE_STD").is_none() {
        return;
    }
    let pointer_width = env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap_or_default();
    if pointer_width == "16" {
        return;
    }
    let has_ptr_atomic = env::var("CARGO_CFG_TARGET_HAS_ATOMIC")
        .unwrap_or_default()
        .split(',')
        .any(|width| width == "ptr");
    if !has_ptr_atomic {
        return;
    }
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |name: &str| target_features.split(',').any(|feature| feature == name);
    let needs_runtime = match target_arch.as_str() {
        "x86" | "x86_64" => !(has("avx512f") && has("avx2") && has("fma")),
        "loongarch64" => !has("lasx"),
        "s390x" => !(has("vector") || has("vector-enhancements-1")),
        _ => false,
    };
    if needs_runtime {
        drop(writeln!(
            stdout(),
            "cargo:rustc-cfg=mp_runtime_ntt_threshold"
        ));
    }
}

fn resolve_installed_profile(tuned_path: &Path) -> String {
    if tuned_path.exists() {
        drop(writeln!(
            stdout(),
            "cargo:warning=mp_anafis: Using tuned profile from src/int/tuned_thresholds.rs"
        ));
        read_complete_profile(tuned_path)
    } else {
        let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        let pointer_width = env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap_or_default();
        let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let target_endian = env::var("CARGO_CFG_TARGET_ENDIAN").unwrap_or_default();
        let profile = TuningProfile::for_target(
            &target_arch,
            &pointer_width,
            &target_features,
            &target_endian,
        );
        profile
            .validate()
            .expect("built-in tuning profile must satisfy tuning contracts");
        profile.render("// Automatically generated by build.rs")
    }
}

fn resolve_candidate_profile(path: &Path) -> String {
    drop(writeln!(
        stdout(),
        "cargo:warning=mp_anafis: Using autotuner candidate profile {}",
        path.display()
    ));
    drop(writeln!(
        stdout(),
        "cargo:rerun-if-changed={}",
        path.display()
    ));
    read_complete_profile(path)
}

fn read_complete_profile(path: &Path) -> String {
    let source = fs::read_to_string(path).expect("failed to read tuning profile");
    let profile = TuningProfile::from_source(&source).unwrap_or_else(|error| {
        eprintln!(
            "mp_anafis: tuning profile {} could not be parsed: {error}",
            path.display()
        );
        exit(1);
    });
    if let Err(error) = profile.validate() {
        eprintln!(
            "mp_anafis: tuning profile {} failed semantic validation: {error}",
            path.display()
        );
        exit(1);
    }
    profile.render("// Validated tuning profile generated by build.rs")
}
