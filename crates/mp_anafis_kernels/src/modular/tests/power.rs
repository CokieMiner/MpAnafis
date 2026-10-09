//! Sliding-window, power-of-two, and even-CRT modular exponentiation tests.

use alloc::vec;

use core_anafis::{LIMB_BITS, Limb};
use proptest::{collection, prelude::*};

use crate::{
    modular::{BarrettDomain, Modular, MontgomeryDomain, MontgomeryScratch},
    mul::MulScratch,
    scratch::ScratchBuffer,
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{add_vecs, binary_pow_mod_oracle, power_of_two, shl_limbs, sub_vecs};

#[test]
fn small_windows_unit_even_and_power_of_two_moduli_match_oracle() {
    for width in [1, 2, 4, 5] {
        let pow2 = power_of_two(width * LIMB_BITS);
        let odd = add_vecs(&pow2, &[3]);
        let even_composite = add_vecs(&pow2, &[6]);
        for modulus in [
            vec![1],
            vec![2],
            vec![4],
            vec![6],
            vec![12],
            pow2,
            odd,
            even_composite,
        ] {
            let barrett = BarrettDomain::new::<TestMulDispatch>(&modulus);
            let mut mul_scratch = MulScratch::default();
            let mut out = ScratchBuffer::new();
            let mut barrett_out = ScratchBuffer::new();
            for base in [vec![], vec![1], vec![2], vec![6], add_vecs(&modulus, &[7])] {
                for exponent in 0_usize..=9 {
                    let exp = if exponent == 0 {
                        vec![]
                    } else {
                        vec![exponent]
                    };
                    let expected = binary_pow_mod_oracle(&base, &exp, &modulus);
                    Modular::pow_mod_into::<TestMulDispatch>(&base, &exp, &modulus, &mut out);
                    assert_eq!(out.as_slice(), expected.as_slice());
                    barrett.pow::<TestMulDispatch>(&base, &exp, &mut mul_scratch, &mut barrett_out);
                    assert_eq!(barrett_out.as_slice(), expected.as_slice());
                    if (*modulus.first().expect("nonempty") & 1) != 0 {
                        let mont = MontgomeryDomain::new::<TestMulDispatch, true>(&modulus);
                        let mut scratch = MontgomeryScratch::default();
                        let mut mont_out = ScratchBuffer::new();
                        mont.pow::<TestMulDispatch>(
                            &base,
                            &exp,
                            &mut scratch,
                            false,
                            &mut mont_out,
                        );
                        assert_eq!(mont_out.as_slice(), expected.as_slice());
                        let mut raw = ScratchBuffer::new();
                        let mut decoded = ScratchBuffer::new();
                        mont.pow::<TestMulDispatch>(&base, &exp, &mut scratch, true, &mut raw);
                        mont.reduce_into::<TestMulDispatch>(&raw, &mut decoded, &mut scratch);
                        assert_eq!(decoded.as_slice(), expected.as_slice());
                    }
                }
            }
        }
    }
}

#[test]
fn power_of_two_and_even_crt_moduli_match_oracle_across_bit_and_limb_alignments() {
    let shift_cases: &[(usize, u32)] = &[
        (0, 1),
        (0, 7),
        (0, Limb::BITS - 1),
        (1, 0),
        (1, 1),
        (1, 5),
        (2, 0),
        (2, Limb::BITS - 1),
        (4, 0),
        (5, 3),
    ];
    let odd_cofactors = [
        vec![1],
        vec![3],
        vec![Limb::MAX],
        vec![3, 7],
        vec![5, Limb::MAX, 1, 9],
        vec![7, 11, 13, 17, 19],
    ];
    let mut out = ScratchBuffer::new();
    for &(zlimbs, zbits) in shift_cases {
        let shift_total = zlimbs * LIMB_BITS + usize::try_from(zbits).expect("shift fits usize");
        let pow2 = power_of_two(shift_total);
        for odd in &odd_cofactors {
            let modulus = if odd == &[1] {
                pow2.clone()
            } else {
                let mut shifted = shl_limbs(odd, zlimbs);
                if zbits != 0 {
                    let mut carry = 0_usize;
                    for limb in &mut shifted {
                        let next_carry = *limb >> (Limb::BITS - zbits);
                        *limb = (*limb << zbits) | carry;
                        carry = next_carry;
                    }
                    if carry != 0 {
                        shifted.push(carry);
                    }
                }
                shifted
            };
            for base in [
                vec![],
                vec![1],
                vec![2],
                vec![3],
                vec![4],
                vec![6],
                vec![Limb::MAX],
                add_vecs(&modulus, &[5]),
                sub_vecs(&modulus, &[1]),
            ] {
                for exp in [
                    vec![],
                    vec![1],
                    vec![2],
                    vec![3],
                    vec![17],
                    vec![255],
                    vec![0x5555, 0x3],
                ] {
                    let expected = binary_pow_mod_oracle(&base, &exp, &modulus);
                    Modular::pow_mod_into::<TestMulDispatch>(&base, &exp, &modulus, &mut out);
                    assert_eq!(out.as_slice(), expected.as_slice());
                }
            }
        }
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "Long exponent ladders run natively; small-window and proptest properties run under Miri."
)]
fn truncated_power_tables_match_binary_at_native_and_window_boundaries() {
    for width in 1..=5 {
        let modulus = vec![Limb::MAX; width];
        let base = sub_vecs(&modulus, &[7]);
        let montgomery = MontgomeryDomain::new::<TestMulDispatch, true>(&modulus);
        let barrett = BarrettDomain::new::<TestMulDispatch>(&modulus);
        let mut scratch = MontgomeryScratch::default();
        let mut multiplication = MulScratch::default();
        let mut out = ScratchBuffer::new();
        let mut mont_out = ScratchBuffer::new();
        let mut barrett_out = ScratchBuffer::new();
        for bits in [
            7,
            LIMB_BITS - 1,
            LIMB_BITS,
            LIMB_BITS + 1,
            63,
            64,
            65,
            255,
            256,
            257,
            513,
        ] {
            let high = power_of_two(bits - 1);
            let mut alternating = vec![];
            for position in (0..bits).rev().step_by(2) {
                alternating = add_vecs(&alternating, &power_of_two(position));
            }
            for exponent in [
                add_vecs(&high, &[7]),
                add_vecs(&high, &[63]),
                sub_vecs(&power_of_two(bits), &[1]),
                alternating,
            ] {
                let expected = binary_pow_mod_oracle(&base, &exponent, &modulus);
                Modular::pow_mod_into::<TestMulDispatch>(&base, &exponent, &modulus, &mut out);
                assert_eq!(out.as_slice(), expected.as_slice());
                montgomery.pow::<TestMulDispatch>(
                    &base,
                    &exponent,
                    &mut scratch,
                    false,
                    &mut mont_out,
                );
                assert_eq!(mont_out.as_slice(), expected.as_slice());
                barrett.pow::<TestMulDispatch>(
                    &base,
                    &exponent,
                    &mut multiplication,
                    &mut barrett_out,
                );
                assert_eq!(barrett_out.as_slice(), expected.as_slice());
            }
        }
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "64-to-128-limb domain comparisons require native execution."
)]
fn domains_agree_across_montgomery_barrett_crossover() {
    let repeated_nibble = Limb::MAX.div_euclid(15);
    let mut out = ScratchBuffer::new();
    let mut mont_out = ScratchBuffer::new();
    let mut barrett_out = ScratchBuffer::new();
    for width in [33, 63, 64, 65, 96] {
        let mut base = vec![repeated_nibble.saturating_mul(10); width];
        *base.first_mut().expect("nonempty") |= 1;
        let mut exponent = vec![repeated_nibble.saturating_mul(5); 3];
        *exponent.first_mut().expect("nonempty") |= 1;
        let mut modulus = vec![repeated_nibble.saturating_mul(14); width];
        *modulus.first_mut().expect("nonempty") |= 1;

        MontgomeryDomain::new::<TestMulDispatch, true>(&modulus).pow::<TestMulDispatch>(
            &base,
            &exponent,
            &mut MontgomeryScratch::default(),
            false,
            &mut mont_out,
        );
        BarrettDomain::new::<TestMulDispatch>(&modulus).pow::<TestMulDispatch>(
            &base,
            &exponent,
            &mut MulScratch::default(),
            &mut barrett_out,
        );
        Modular::pow_mod_into::<TestMulDispatch>(&base, &exponent, &modulus, &mut out);
        assert_eq!(mont_out.as_slice(), barrett_out.as_slice());
        assert_eq!(out.as_slice(), barrett_out.as_slice());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 256 }))]

    #[test]
    fn scalar_inline_and_even_pow_mod_match_binary_oracle(
        mut words in prop_oneof![
            collection::vec(any::<Limb>(), 1..=1),
            collection::vec(any::<Limb>(), 2..=6),
        ],
        base_words in collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 5 } else { 24 }),
        exponent_words in collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 1 } else { 6 }),
    ) {
        *words.last_mut().expect("nonempty") |= 1;
        let base = Oracle::trim(&base_words);
        let exponent = Oracle::trim(&exponent_words);
        let expected = binary_pow_mod_oracle(base, exponent, &words);
        let mut out = ScratchBuffer::new();
        Modular::pow_mod_into::<TestMulDispatch>(base, exponent, &words, &mut out);
        prop_assert_eq!(out.as_slice(), expected.as_slice());
    }
}
