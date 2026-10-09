//! Deterministic operand fixtures shared by calibration, pair workers, and validation.

use core_anafis::{LIMB_BYTES, Limb};
use mp_anafis::MpUint;

/// Distinct deterministic hash seeds for paired operand generation.
#[cfg(target_pointer_width = "64")]
pub const HASH_A: usize = 0x9E37_79B9_7F4A_7C15;
#[cfg(target_pointer_width = "64")]
pub const HASH_B: usize = 0xBF58_476D_1CE4_E5B9;
#[cfg(target_pointer_width = "64")]
const HASH_MIX: usize = 0x94D0_49BB_1331_11EB;

#[cfg(target_pointer_width = "32")]
pub const HASH_A: usize = 0x9E37_79B9;
#[cfg(target_pointer_width = "32")]
pub const HASH_B: usize = 0x85EB_CA6B;
#[cfg(target_pointer_width = "32")]
const HASH_MIX: usize = 0xC2B2_AE35;

#[cfg(target_pointer_width = "16")]
pub const HASH_A: usize = 0x9E37;
#[cfg(target_pointer_width = "16")]
pub const HASH_B: usize = 0x85EB;
#[cfg(target_pointer_width = "16")]
const HASH_MIX: usize = 0xC2B3;

/// Deterministic limb and `MpUint` operand constructors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Operands;

impl Operands {
    /// Generates `len` deterministic limbs with the top bit set so the width is canonical.
    #[must_use]
    pub fn limbs(len: usize, seed: usize) -> Vec<Limb> {
        let mut out: Vec<Limb> = (0..len)
            .map(|idx| {
                idx.wrapping_add(1)
                    .wrapping_mul(seed)
                    .wrapping_add(seed.rotate_left(7))
                    .wrapping_mul(HASH_MIX)
                    | 1
            })
            .collect();
        if let Some(top) = out.last_mut() {
            *top |= 1 << (Limb::BITS - 1);
        }
        out
    }

    /// Generates `len` deterministic limbs guaranteed odd with the top bit set.
    #[must_use]
    pub fn odd_modulus(len: usize, seed: usize) -> Vec<Limb> {
        let mut out = Self::limbs(len, seed);
        if let Some(low) = out.first_mut() {
            *low |= 1;
        }
        out
    }

    /// Generates `len` deterministic limbs guaranteed even with the top bit set.
    #[must_use]
    pub fn even_modulus(len: usize, seed: usize) -> Vec<Limb> {
        let mut out = Self::limbs(len, seed);
        if let Some(low) = out.first_mut() {
            *low &= !1;
        }
        out
    }

    /// Converts little-endian limbs into a public [`MpUint`].
    #[must_use]
    pub fn mp_uint_from_limbs(words: &[Limb]) -> MpUint {
        let mut bytes = Vec::with_capacity(words.len().saturating_mul(LIMB_BYTES));
        for &word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        MpUint::from_le_bytes(&bytes)
    }

    /// Generates a deterministic `len`-limb [`MpUint`] with canonical width.
    #[must_use]
    pub fn mp_uint(len: usize, seed: usize) -> MpUint {
        Self::mp_uint_from_limbs(&Self::limbs(len, seed))
    }

    /// Generates `count` distinct deterministic limb pairs of width `(len_a, len_b)`.
    #[must_use]
    pub fn limb_pairs(count: usize, len_a: usize, len_b: usize) -> Vec<(Vec<Limb>, Vec<Limb>)> {
        (0..count)
            .map(|idx| {
                let seed_a = HASH_A.wrapping_add(idx.wrapping_mul(HASH_MIX));
                let seed_b = HASH_B.wrapping_add(idx.wrapping_mul(HASH_A));
                (Self::limbs(len_a, seed_a), Self::limbs(len_b, seed_b))
            })
            .collect()
    }
}
