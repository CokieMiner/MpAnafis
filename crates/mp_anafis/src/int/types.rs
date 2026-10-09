//! Inline limb storage capacity constant.
//!
//! `Limb`, `DoubleLimb`, `LIMB_BITS`, and `LIMB_BYTES` are imported directly
//! from `core_anafis` by every module that uses them.
//!
//! # 16-bit targets
//!
//! All bit-counting casts from `u32` to `Limb` (`usize`) are safe because
//! the maximum bit count for a 64-bit limb is 64, which fits in `u16` (65 535).

/// Number of limbs stored inline before spilling to heap.
/// Fixed at 4 limbs; capacity scales with target pointer width:
/// 256 bits (64-bit), 128 bits (32-bit), 64 bits (16-bit).
pub const INLINE_LIMBS: usize = 4;
