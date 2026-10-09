//! Integer powers, power-of-two residues, and NTT integration tests.

use super::InternalMpUint;

#[cfg(not(target_pointer_width = "16"))]
mod ntt;
mod pow;
mod wrapping;
