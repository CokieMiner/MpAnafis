//! Native FLINT reference contracts for positive Bezout inputs and modular inverses.

#![cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
#![expect(
    unsafe_code,
    reason = "property fixtures prove positive FLINT moduli before invoking the benchmark adapters"
)]

use mp_anafis::MpUint;
use mp_anafis_bench::{FlintInt, Outcome, verify_extended_gcd_pairs};
use proptest::{collection, prelude::*};
use rug::Integer;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    #[cfg_attr(miri, ignore = "FLINT and GMP execute native C code outside Miri")]
    fn signed_bezout_algorithms_obey_unsigned_residue_contracts(
        first in collection::vec(any::<u8>(), 0..=128),
        second in collection::vec(any::<u8>(), 0..=128),
        factor in prop_oneof![Just(1_u8), Just(2), 3_u8..=255],
        equal in any::<bool>(),
    ) {
        let scale = MpUint::from(factor);
        let left = MpUint::from_le_bytes(&first).checked_add(&MpUint::one())
            .and_then(|positive| positive.checked_mul(&scale)).expect("unlimited positive product");
        let right = if equal { left.clone() } else {
            MpUint::from_le_bytes(&second).checked_add(&MpUint::one())
                .and_then(|positive| positive.checked_mul(&scale)).expect("unlimited positive product")
        };
        let inputs = [(left, right)];
        let peers = inputs.each_ref().map(|(a, b)| (
            FlintInt::from_str_radix(&a.to_string_radix(16), 16),
            FlintInt::from_str_radix(&b.to_string_radix(16), 16),
        ));
        for canonical in [false, true] {
            verify_extended_gcd_pairs(&inputs, &peers,
                |(a, b)| a.extended_gcd(b),
                |(a, b)| {
                    // SAFETY: adding one to each magnitude and multiplying by
                    // a positive scale establishes both positive input moduli.
                    Some(unsafe {
                        if canonical { a.extended_gcd_positive::<true>(b) }
                        else { a.extended_gcd_positive::<false>(b) }
                    })
                });
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "FLINT and GMP execute native C code outside Miri")]
    fn inversion_matches_gmp_for_zero_unit_moduli_and_shared_factors(
        source in prop_oneof![Just(Vec::<u8>::new()), collection::vec(any::<u8>(), 0..=128)],
        modulus_words in prop_oneof![Just(Vec::<u8>::new()), collection::vec(any::<u8>(), 0..=128)],
        factor in prop_oneof![Just(1_u8), Just(2), 3_u8..=255],
    ) {
        let scale = MpUint::from(factor);
        let value = MpUint::from_le_bytes(&source).checked_mul(&scale).expect("unlimited product");
        let modulus = MpUint::from_le_bytes(&modulus_words).checked_add(&MpUint::one())
            .and_then(|positive| positive.checked_mul(&scale)).expect("unlimited positive modulus");
        let native_value = Integer::from_str_radix(&value.to_string_radix(16), 16).expect("value parses");
        let native_modulus = Integer::from_str_radix(&modulus.to_string_radix(16), 16).expect("modulus parses");
        let reference_value = FlintInt::from_str_radix(&value.to_string_radix(16), 16);
        let reference_modulus = FlintInt::from_str_radix(&modulus.to_string_radix(16), 16);
        // SAFETY: the modulus is a positive magnitude times a positive scale.
        let actual = unsafe { reference_value.invert_positive(&reference_modulus) };
        let expected = native_value.invert_ref(&native_modulus).map(Integer::from);
        prop_assert_eq!(actual.encode(), expected.encode());
        prop_assert_eq!(value.invert(&modulus).encode(), expected.encode());
    }
}
