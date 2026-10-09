//! Canonical modular addition, subtraction, multiplication, negation, and inversion tests.

use core::cmp::Ordering;

use alloc::vec;

use core_anafis::{LIMB_BITS, Limb};
use proptest::{collection, prelude::*};

use crate::{
    add::Addition,
    div::DivScratch,
    gcd::Gcd,
    modular::Modular,
    scratch::{LimbSink, ScratchBuffer},
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{add_vecs, mul_vecs, power_of_two, rem_vecs, sub_vecs};

#[test]
fn subtraction_complements_residues_and_preserves_capacity() {
    for width in [3, 4, 5, 8] {
        let modulus = power_of_two(width * LIMB_BITS);
        let mut output = ScratchBuffer::acquire(width + 3);
        let capacity = output.capacity();
        for difference in [
            vec![1_usize],
            sub_vecs(&modulus, &[1]),
            modulus.clone(),
            add_vecs(&modulus, &[1]),
            mul_vecs(&modulus, &[3]),
            add_vecs(&mul_vecs(&modulus, &[3]), &[1]),
        ] {
            let residue = rem_vecs(&difference, &modulus);
            let expected = if residue.is_empty() {
                residue
            } else {
                sub_vecs(&modulus, &residue)
            };
            Modular::sub_mod_into::<TestMulDispatch>(&[], &difference, &modulus, &mut output);
            assert_eq!(output.as_slice(), expected.as_slice());
            assert_eq!(output.capacity(), capacity);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 256 }))]

    #[test]
    fn arithmetic_and_inverses_match_exact_residues(
        first in collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 5 } else { 12 }),
        second in collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 5 } else { 12 }),
        words in collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 5 } else { 9 }),
    ) {
        let a = Oracle::trim(&first);
        let b = Oracle::trim(&second);
        let modulus = add_vecs(Oracle::trim(&words), &[1]);
        let reduced_a = rem_vecs(a, &modulus);
        let reduced_b = rem_vecs(b, &modulus);
        let expected_difference = if Addition::cmp_limbs(&reduced_a, &reduced_b) == Ordering::Less {
            sub_vecs(&modulus, &sub_vecs(&reduced_b, &reduced_a))
        } else {
            sub_vecs(&reduced_a, &reduced_b)
        };

        let mut output = ScratchBuffer::new();
        output.copy_from_limbs(&[Limb::MAX; 16]);
        Modular::sub_mod_into::<TestMulDispatch>(a, b, &modulus, &mut output);
        prop_assert_eq!(output.as_slice(), expected_difference.as_slice());

        Modular::sub_mod_into::<TestMulDispatch>(a, a, &modulus, &mut output);
        prop_assert!(output.is_empty());

        Modular::add_mod_into::<TestMulDispatch>(a, b, &modulus, &mut output);
        prop_assert_eq!(Addition::cmp_limbs(&output, &modulus), Ordering::Less);
        let expected_sum = rem_vecs(&add_vecs(a, b), &modulus);
        prop_assert_eq!(output.as_slice(), expected_sum.as_slice());

        let mut swapped = ScratchBuffer::new();
        Modular::add_mod_into::<TestMulDispatch>(b, a, &modulus, &mut swapped);
        prop_assert_eq!(output.as_slice(), swapped.as_slice());

        Modular::mul_mod_into::<TestMulDispatch>(a, b, &modulus, &mut output);
        prop_assert_eq!(Addition::cmp_limbs(&output, &modulus), Ordering::Less);
        let expected_prod = rem_vecs(&mul_vecs(a, b), &modulus);
        prop_assert_eq!(output.as_slice(), expected_prod.as_slice());

        Modular::mul_mod_into::<TestMulDispatch>(b, a, &modulus, &mut swapped);
        prop_assert_eq!(output.as_slice(), swapped.as_slice());

        let mut inv = ScratchBuffer::new();
        let has_inv = Gcd::mod_inverse_into::<TestMulDispatch>(
            a,
            &modulus,
            &mut inv,
            &mut DivScratch::default(),
        );
        let mut g = ScratchBuffer::new();
        Gcd::gcd_into::<TestMulDispatch>(a, &modulus, &mut g);
        prop_assert_eq!(has_inv, g.as_slice() == [1]);
        if has_inv {
            prop_assert_eq!(Addition::cmp_limbs(&inv, &modulus), Ordering::Less);
            let expected_one = if modulus == [1] { vec![] } else { vec![1] };
            prop_assert_eq!(rem_vecs(&mul_vecs(a, &inv), &modulus), expected_one);
        }
    }
}
