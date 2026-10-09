//! Build-time thread-local configuration for scratch arenas and caches.

use std::{
    env,
    io::{Write, stdout},
};

fn main() {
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
    drop(writeln!(stdout(), "cargo:rerun-if-changed=build.rs"));
}
