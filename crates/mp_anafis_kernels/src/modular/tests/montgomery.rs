//! Radix inverses, CIOS multiplication, and product/cyclic REDC across tiers.

use core::cmp::Ordering;

use alloc::vec;

use core_anafis::{LIMB_BITS, Limb};
use proptest::{collection, prelude::*};

use crate::{
    add::Addition,
    div::Division,
    modular::{Modular, ModularDispatch, MontgomeryDomain, MontgomeryScratch},
    scratch::{LimbSink, ScratchBuffer},
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{add_vecs, mul_vecs, power_of_two, rem_vecs, shl_limbs, shr_1, sub_vecs};

#[test]
#[cfg_attr(
    miri,
    ignore = "Radix inverses through 1024 limbs require native execution; proptest covers bounded widths under Miri."
)]
fn radix_inverse_preserves_exact_congruence_across_product_tiers() {
    for width in [
        2_usize, 3, 4, 8, 16, 32, 33, 34, 63, 64, 65, 71, 72, 73, 127, 128, 129, 257, 512, 1_024,
    ]
    .into_iter()
    .filter(|width| width.checked_mul(LIMB_BITS).is_some())
    {
        let bits = width.checked_mul(LIMB_BITS).expect("bounded radix width");
        let radix = power_of_two(bits);
        for modulus in [
            sub_vecs(&radix, &[1]),
            add_vecs(&shr_1(&radix), &[1]),
            add_vecs(&power_of_two(bits - LIMB_BITS), &[1]),
        ] {
            let seed = Division::modular_inverse_limb(*modulus.first().expect("nonempty modulus"));
            let inverse = MontgomeryDomain::inverse_mod_radix::<TestMulDispatch>(&modulus, seed);
            assert_eq!(inverse.len(), width);
            let value = Oracle::trim(&inverse);
            assert_eq!(rem_vecs(&mul_vecs(&modulus, value), &radix), vec![1]);
        }
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "Wide product reduction requires native execution; bounded properties run under Miri."
)]
fn reduction_preserves_radix_congruence_and_reuses_product_storage() {
    for width in [31_usize, 32, 33, 64, 65, 72, 73, 129, 257, 600]
        .into_iter()
        .filter(|width| {
            width
                .checked_mul(LIMB_BITS)
                .and_then(|bits| bits.checked_mul(2))
                .is_some()
        })
    {
        let bits = width.checked_mul(LIMB_BITS).expect("bounded radix width");
        let radix = power_of_two(bits);
        for modulus in [
            sub_vecs(&radix, &[1]),
            add_vecs(&shr_1(&radix), &[1]),
            add_vecs(&power_of_two(bits - LIMB_BITS), &[1]),
        ] {
            let domain = MontgomeryDomain::new::<TestMulDispatch, false>(&modulus);
            assert_eq!(domain.r2(), []);
            let bound = shl_limbs(&modulus, width);
            let mut scratch = MontgomeryScratch::default();
            let mut output = ScratchBuffer::acquire(width + 4);
            let warm = sub_vecs(&bound, &[1]);
            domain.reduce_into::<TestMulDispatch>(&warm, &mut output, &mut scratch);
            let capacities = (
                scratch.coefficients.capacity(),
                scratch.high_product.capacity(),
                scratch.carry_product.capacity(),
            );
            let m_minus_1 = sub_vecs(&modulus, &[1]);
            for input in [
                sub_vecs(&bound, &[1]),
                sub_vecs(&bound, &radix),
                mul_vecs(&m_minus_1, &m_minus_1),
                modulus.clone(),
                vec![1],
                vec![],
            ] {
                let expected = rem_vecs(&input, &modulus);
                domain.reduce_into::<TestMulDispatch>(&input, &mut output, &mut scratch);
                assert_eq!(Addition::cmp_limbs(&output, &modulus), Ordering::Less);
                assert_eq!(rem_vecs(&shl_limbs(&output, width), &modulus), expected);
                assert_eq!(
                    (
                        scratch.coefficients.capacity(),
                        scratch.high_product.capacity(),
                        scratch.carry_product.capacity(),
                    ),
                    capacities,
                );
            }
        }
    }
}

#[test]
fn cios_and_product_multiplication_preserve_congruence_across_crossovers() {
    let cios_max = TestMulDispatch::MONTGOMERY_CIOS_MAX_LIMBS;
    let widths = if cfg!(miri) {
        vec![1_usize, 4, 5]
    } else {
        vec![1, 2, 3, 4, 5, cios_max - 1, cios_max, cios_max + 1]
    };
    for width in widths {
        let bits = width.checked_mul(LIMB_BITS).expect("bounded radix width");
        let modulus = sub_vecs(&power_of_two(bits), &[3]);
        let domain = MontgomeryDomain::new::<TestMulDispatch, false>(&modulus);
        assert_eq!(domain.inverse().is_empty(), width <= cios_max);
        let factors = [vec![], vec![1], shr_1(&modulus), sub_vecs(&modulus, &[1])];
        let mut output = ScratchBuffer::acquire(width + 3);
        let original_capacity = output.capacity();
        let mut scratch = MontgomeryScratch::default();
        let mut one_shot = ScratchBuffer::new();
        for left in &factors {
            for right in &factors {
                let expected = rem_vecs(&mul_vecs(left, right), &modulus);
                domain.mul_into::<TestMulDispatch>(left, right, &mut output, &mut scratch);
                assert_eq!(Addition::cmp_limbs(&output, &modulus), Ordering::Less);
                assert_eq!(rem_vecs(&shl_limbs(&output, width), &modulus), expected);
                assert_eq!(output.capacity(), original_capacity);
                Modular::montgomery_mul_into::<TestMulDispatch>(
                    left,
                    right,
                    &modulus,
                    &mut one_shot,
                );
                assert_eq!(one_shot.as_slice(), output.as_slice());
            }
        }
    }
}

#[test]
fn encoding_and_decoding_cross_reduction_tiers() {
    let widths = if cfg!(miri) {
        &[1_usize, 4, 5][..]
    } else {
        &[1_usize, 3, 4, 5, 31, 32, 33, 64][..]
    };
    for &width in widths {
        for top in [1, Limb::MAX] {
            for low in [1, 3, 5, Limb::MAX] {
                let mut modulus = vec![Limb::MAX; width];
                *modulus.last_mut().expect("nonempty") = top;
                *modulus.first_mut().expect("nonempty") = low;
                let domain = MontgomeryDomain::new::<TestMulDispatch, true>(&modulus);
                assert_eq!(low.wrapping_mul(domain.m_inv()), Limb::MAX);
                let mut scratch = MontgomeryScratch::default();
                let mut encoded = ScratchBuffer::acquire(width + 2);
                let mut decoded = ScratchBuffer::acquire(width + 2);
                for value in [
                    vec![],
                    vec![1],
                    sub_vecs(&modulus, &[1]),
                    modulus.clone(),
                    vec![Limb::MAX; width],
                    vec![Limb::MAX; width + 1],
                ] {
                    domain.transform_into::<TestMulDispatch>(&value, &mut encoded, &mut scratch);
                    assert_eq!(Addition::cmp_limbs(&encoded, &modulus), Ordering::Less);
                    domain.reduce_into::<TestMulDispatch>(&encoded, &mut decoded, &mut scratch);
                    assert_eq!(decoded.as_slice(), rem_vecs(&value, &modulus).as_slice());
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 2 } else { 64 }))]

    #[test]
    fn radix_inverse_matches_independent_congruence(
        mut modulus_limbs in collection::vec(any::<Limb>(), 2..=if cfg!(miri) { 34 } else { 600 }),
    ) {
        *modulus_limbs.first_mut().expect("nonempty") |= 1;
        *modulus_limbs.last_mut().expect("nonempty") |= 1;
        let radix = power_of_two(
            modulus_limbs
                .len()
                .checked_mul(LIMB_BITS)
                .expect("bounded radix width"),
        );
        let domain = MontgomeryDomain::new::<TestMulDispatch, false>(&modulus_limbs);
        prop_assert_eq!(
            domain.inverse().is_empty(),
            modulus_limbs.len() <= TestMulDispatch::MONTGOMERY_CIOS_MAX_LIMBS
        );
        let seed = Division::modular_inverse_limb(*modulus_limbs.first().expect("nonempty"));
        let coeffs = MontgomeryDomain::inverse_mod_radix::<TestMulDispatch>(&modulus_limbs, seed);
        prop_assert_eq!(coeffs.len(), modulus_limbs.len());
        prop_assert_eq!(
            rem_vecs(&mul_vecs(&modulus_limbs, Oracle::trim(&coeffs)), &radix),
            vec![1]
        );
    }

    #[test]
    fn product_reduction_matches_independent_radix_congruence(
        mut modulus_limbs in collection::vec(any::<Limb>(), 1..=if cfg!(miri) { 5 } else { 260 }),
        input_limbs in collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 11 } else { 520 }),
    ) {
        *modulus_limbs.first_mut().expect("nonempty") |= 1;
        *modulus_limbs.last_mut().expect("nonempty") |= 1;
        let bound = shl_limbs(&modulus_limbs, modulus_limbs.len());
        let input = rem_vecs(Oracle::trim(&input_limbs), &bound);
        let expected = rem_vecs(&input, &modulus_limbs);
        let domain = MontgomeryDomain::new::<TestMulDispatch, false>(&modulus_limbs);
        let mut output = ScratchBuffer::new();
        output.copy_from_limbs(&vec![Limb::MAX; if cfg!(miri) { 11 } else { 524 }]);
        domain.reduce_into::<TestMulDispatch>(&input, &mut output, &mut MontgomeryScratch::default());
        prop_assert_eq!(Addition::cmp_limbs(&output, &modulus_limbs), Ordering::Less);
        prop_assert_eq!(
            rem_vecs(&shl_limbs(&output, modulus_limbs.len()), &modulus_limbs),
            expected
        );
    }
}
