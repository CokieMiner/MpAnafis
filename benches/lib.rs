//! Benchmark harness crate for `mp_anafis`.

#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
#[path = "public_api/int/support/flint/mod.rs"]
mod flint;
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[path = "public_api/int/support/outcome.rs"]
mod outcome;
#[path = "public_api/int/support/verification.rs"]
mod verification;

#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub use flint::{FlintInt, configure_flint_threads};
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
pub use outcome::Outcome;
#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub use verification::verify_flint_matches_mp;
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
pub use verification::{verify_assignment, verify_extended_gcd_pairs, verify_pair};
pub use verification::{verify_mp_int_division_pairs, verify_mp_uint_division_pairs};
