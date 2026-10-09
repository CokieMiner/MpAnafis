//! Proptest limb strategies and `MpUint` conversion helpers for runner tests.

use core_anafis::{LIMB_BYTES, Limb};
use mp_anafis::MpUint;
use proptest::{
    collection::vec,
    prelude::{Strategy, any},
};

/// Generates a nonempty limb vector of length `1..=max_len`.
pub fn limbs(max_len: usize) -> impl Strategy<Value = Vec<Limb>> {
    vec(any::<Limb>(), 1..=max_len)
}

/// Converts a little-endian limb slice into an `MpUint`.
pub fn integer(words: &[Limb]) -> MpUint {
    let mut bytes = Vec::with_capacity(words.len().saturating_mul(LIMB_BYTES));
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    MpUint::from_le_bytes(&bytes)
}
