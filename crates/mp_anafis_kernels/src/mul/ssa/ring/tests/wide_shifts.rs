//! Wide negated digit traversal against Fermat-ring modular shifts.

#![expect(
    unsafe_code,
    clippy::indexing_slicing,
    reason = "Fixed ring widths bound complete disjoint initialized coefficients and reduced negated shifts"
)]

use alloc::{vec, vec::Vec};

use core_anafis::{LIMB_BITS, Limb};

use crate::tests::Oracle;

use super::SsaRing;

fn fermat_negated_shift(source: &[Limb], ml: usize, shift: usize) -> Vec<Limb> {
    let bits = ml.checked_mul(LIMB_BITS).expect("bits fit");
    let delta = shift.checked_sub(bits).expect("shift exceeds bits");
    let word_shift = delta.div_euclid(LIMB_BITS);
    let bit_shift = u32::try_from(delta.rem_euclid(LIMB_BITS)).expect("bit shift fits u32");
    // value * 2^delta = low + high * 2^bits === low - high (mod 2^bits + 1)
    let shifted = Oracle::shl_bits(source, word_shift, bit_shift);
    let low = &shifted[..shifted.len().min(ml)];
    let high = if shifted.len() > ml {
        &shifted[ml..]
    } else {
        &[]
    };
    let mut modulus = vec![0; ml.checked_add(1).expect("modulus fits")];
    modulus[0] = 1;
    modulus[ml] = 1;
    // positive = (low - high) mod (2^bits + 1); then negate mod (2^bits + 1)
    let diff = if Oracle::cmp(low, high) == core::cmp::Ordering::Less {
        Oracle::sub_vecs(&Oracle::add_vecs(low, &modulus), high)
    } else {
        Oracle::sub_vecs(low, high)
    };
    let reduced = if Oracle::cmp(&diff, &modulus) == core::cmp::Ordering::Less {
        diff
    } else {
        Oracle::sub_vecs(&diff, &modulus)
    };
    if reduced.is_empty() {
        reduced
    } else {
        Oracle::sub_vecs(&modulus, &reduced)
    }
}

#[cfg_attr(
    miri,
    ignore = "the fixed 65-, 128-, and 256-limb cases exercise wide shift traversals; smaller arbitrary shifts run under Miri"
)]
#[test]
fn wide_negated_traversals_match_integer_modular_shifts() {
    for ml in [65_usize, 128, 256] {
        let bits = ml * LIMB_BITS;
        let source: Vec<_> = (0..ml)
            .map(|index| {
                Limb::MAX
                    .wrapping_sub(index.wrapping_mul(0x9E37_79B9))
                    .rotate_left(13)
            })
            .chain([0])
            .collect();
        for shift in [
            bits + 1,
            bits + 31,
            bits + 63,
            bits + LIMB_BITS + 31,
            2 * bits - 1,
        ] {
            let expected = fermat_negated_shift(&source[..ml], ml, shift);
            let mut actual = source.clone();
            let mut separate = vec![Limb::MAX; ml + 1];
            let mut scratch = vec![Limb::MAX; ml + 1];
            // SAFETY: complete disjoint initialized coefficients use a canonical
            // zero guard; every selected negated exponent is below 2*bits.
            unsafe {
                SsaRing::shift_in_place(&mut actual, shift, bits, &mut scratch);
                SsaRing::shift_from(&mut separate, &source, shift, bits);
                let _ = SsaRing::normalize(&mut actual, bits);
                let _ = SsaRing::normalize(&mut separate, bits);
            }
            assert_eq!(actual, separate);
            assert_eq!(Oracle::trim(&actual), expected.as_slice());
        }
    }
}
