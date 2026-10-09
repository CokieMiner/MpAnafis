//! Integer-power bounds and arithmetic identities.

use core_anafis::LIMB_BITS;

use crate::int::logic::unsigned::math::pow::limb_bound;

use super::InternalMpUint;

#[test]
fn powers_match_repeated_products_and_primitive_results() {
    for native in [0_u128, 1, 2, 3, 7, 255, u128::MAX] {
        let base = InternalMpUint::from_u128(native);
        let mut reference = InternalMpUint::one();
        for exponent in 0..=8 {
            assert_eq!(base.pow(exponent), reference);
            if let Some(expected) = native.checked_pow(exponent) {
                assert_eq!(reference.to_u128(), Some(expected));
            }
            reference = reference.mul(&base);
        }
    }
    for bit in [
        1,
        LIMB_BITS - 1,
        LIMB_BITS,
        4 * LIMB_BITS,
        5 * LIMB_BITS + 1,
    ] {
        let base = InternalMpUint::power_of_two(bit);
        for exponent in [0, 1, 2, 3, 4, 7, 31, 64, 129] {
            let degree = usize::try_from(exponent).expect("fixture degree fits usize");
            assert_eq!(
                base.pow(exponent),
                InternalMpUint::power_of_two(bit * degree)
            );
        }
    }
}

#[test]
fn capacity_bounds_cover_width_transitions_and_overflow() {
    for bits in [0, 1, 2, LIMB_BITS - 1, LIMB_BITS, LIMB_BITS + 1, usize::MAX] {
        for exponent in [0, 1, 2, 127, 128, 129, u32::MAX] {
            let expected = if bits == 0 || exponent == 0 {
                Some(0)
            } else if usize::try_from(exponent).is_err() {
                None
            } else {
                let bound = (u128::try_from(bits).expect("usize fits u128") * u128::from(exponent))
                    .div_ceil(u128::try_from(LIMB_BITS).expect("limb width fits u128"));
                usize::try_from(bound).ok()
            };
            assert_eq!(limb_bound(bits, exponent), expected);
        }
    }
}
