//! Build-time tuned crossover thresholds and fixed dispatch geometry bounds.
//!
//! `build.rs` generates the 24 empirical crossover constants into
//! `OUT_DIR/thresholds.rs`.

include!(concat!(env!("OUT_DIR"), "/thresholds.rs"));

/// Target larger-to-smaller block ratio for lopsided transform blocks.
pub const LOPSIDED_TRANSFORM_BLOCK_RATIO: usize = 16;

/// Minimum smaller-operand width admitted into single-transform multiplication.
#[cfg(not(target_pointer_width = "16"))]
pub const TRANSFORM_MIN_SMALLER_LIMBS: usize = 1_100;

/// Maximum operand aspect ratio admitted into single-transform multiplication.
#[cfg(not(target_pointer_width = "16"))]
pub const TRANSFORM_MAX_OPERAND_RATIO: usize = 32;
