//! Scalar products, borrow chains, shifted reconstruction, and paired points.

#![expect(
    unsafe_code,
    reason = "The test reserves the complete shifted sum and compares its initialized output to arbitrary-precision arithmetic"
)]

use core::cmp::Ordering;

use alloc::{vec, vec::Vec};

use core_anafis::Limb;
use proptest::{collection, prelude::*};

use crate::tests::Oracle;

use super::SharedEval;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 32 }))]

    #[test]
    fn fixed_width_arithmetic_matches_arbitrary_precision(
        inputs in collection::vec(collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 5 } else { 24 }), 4),
        scalar in any::<Limb>(), shift in 0_usize..=4,
    ) {
        let width = inputs.iter().map(Vec::len).max().expect("four inputs").checked_add(2).expect("guards fit");
        let [original, first, second, third] = <&[Vec<Limb>; 4]>::try_from(inputs.as_slice()).expect("four generated inputs");
        let original_trim = Oracle::trim(original);
        let first_trim = Oracle::trim(first);
        let second_trim = Oracle::trim(second);
        let third_trim = Oracle::trim(third);
        let mut padded = original.clone();
        padded.resize(width, 0);
        let mut source = first.clone();
        source.resize(width, 0);
        let product = Oracle::product(first_trim, &[scalar]);

        let mut added = padded.clone();
        SharedEval::add_mul_word_in_place(&mut added, &source, scalar);
        let expected_added = Oracle::add_vecs(original_trim, &product);
        prop_assert_eq!(Oracle::trim(&added), expected_added.as_slice());
        SharedEval::sub_mul_word_in_place(&mut added, &source, scalar);
        prop_assert_eq!(added, padded.clone());

        for count in 1..=3 {
            let mut difference = padded.clone();
            let mut expected = padded.clone();
            match count {
                1 => {
                    SharedEval::sub_full_slices_in_place(&mut difference, first_trim);
                    let mut r = first_trim.to_vec();
                    r.resize(width, 0);
                    let _ = Oracle::sub(&mut expected, &r);
                }
                2 => {
                    SharedEval::sub_two_full_slices_in_place(&mut difference, first_trim, second_trim);
                    for s in [first_trim, second_trim] {
                        let mut r = s.to_vec();
                        r.resize(width, 0);
                        let _ = Oracle::sub(&mut expected, &r);
                    }
                }
                _ => {
                    SharedEval::sub_three_full_slices_in_place(&mut difference, first_trim, second_trim, third_trim);
                    for s in [first_trim, second_trim, third_trim] {
                        let mut r = s.to_vec();
                        r.resize(width, 0);
                        let _ = Oracle::sub(&mut expected, &r);
                    }
                }
            }
            prop_assert_eq!(difference, expected);
        }

        let mut sum = padded.clone();
        let mut difference = source.clone();
        let negative = SharedEval::sum_and_absolute_difference(&mut sum, &mut difference);
        prop_assert_eq!(negative, Oracle::cmp(first_trim, original_trim) == Ordering::Greater);
        let expected_sum = Oracle::add_vecs(original_trim, first_trim);
        prop_assert_eq!(Oracle::trim(&sum), expected_sum.as_slice());
        let absolute = if Oracle::cmp(original_trim, first_trim) == Ordering::Less {
            Oracle::sub_vecs(first_trim, original_trim)
        } else {
            Oracle::sub_vecs(original_trim, first_trim)
        };
        prop_assert_eq!(Oracle::trim(&difference), absolute.as_slice());
        SharedEval::overwrite_sum_with_absolute_difference(&mut sum, &mut source, negative);
        prop_assert_eq!(Oracle::trim(&sum), absolute.as_slice());

        let mut destination = vec![0; width.checked_add(shift).expect("shifted buffer fits")];
        // SAFETY: first_trim.len()+shift <= width+shift, and the zero
        // destination retains two guard limbs above the complete shifted value.
        let frontier = unsafe { SharedEval::fused_add_shifted_in_place(&mut destination, first_trim, shift) };
        prop_assert!(frontier <= destination.len());
        let shifted = Oracle::shl_bits(first_trim, shift, 0);
        prop_assert_eq!(Oracle::trim(&destination), shifted.as_slice());
        SharedEval::add_coefficient_in_place(&mut destination, first_trim, shift);
        let expected_double = Oracle::add_vecs(&shifted, &shifted);
        prop_assert_eq!(Oracle::trim(&destination), expected_double.as_slice());
    }
}
