//! Configures native library search paths for external FLINT benchmarks.

use std::{
    env,
    io::{Write, stdout},
};

fn main() {
    drop(writeln!(
        stdout(),
        "cargo:rerun-if-env-changed=MP_ANAFIS_FLINT_LIB_DIR"
    ));
    let supported_host = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && env::var("CARGO_CFG_TARGET_POINTER_WIDTH").as_deref() == Ok("64");
    if supported_host && let Some(configured) = env::var_os("MP_ANAFIS_FLINT_LIB_DIR") {
        let dir = configured.to_string_lossy();
        drop(writeln!(stdout(), "cargo:rustc-link-search=native={dir}"));
        drop(writeln!(
            stdout(),
            "cargo:rustc-link-arg-benches=-Wl,-rpath,{dir}"
        ));
    }
}
