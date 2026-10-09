//! Exact odd division, signed shifts, and fused halving identities.

use alloc::vec::Vec;

use core_anafis::Limb;
use proptest::{collection, prelude::*};

use crate::tests::Oracle;

use super::SharedEval;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 32 }))]

    #[test]
    fn odd_division_round_trips_modular_products_and_fused_subtractions(
        quotient in collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 8 } else { 48 }),
        odd_seed in any::<Limb>(), scalar in any::<Limb>(),
    ) {
        let width = quotient.len();
        let source_words: Vec<_> = quotient.iter().rev().copied().collect();
        for divisor in [3, 15, 255, odd_seed | 1, Limb::MAX] {
            let inverse = SharedEval::invert_odd(divisor);
            prop_assert_eq!(divisor.wrapping_mul(inverse), 1);
            let product = Oracle::product(&quotient, &[divisor]);
            let mut dividend: Vec<_> = product.iter().copied().take(width).collect();
            dividend.resize(width, 0);
            let mut specialized = dividend.clone();
            match divisor {
                3 => SharedEval::exact_div_radix_minus_one_in_place::<3>(&mut specialized),
                15 => SharedEval::exact_div_radix_minus_one_in_place::<15>(&mut specialized),
                255 => SharedEval::exact_div_radix_minus_one_in_place::<255>(&mut specialized),
                _ => SharedEval::exact_div_odd_in_place(&mut specialized, divisor, inverse),
            }
            prop_assert_eq!(specialized, quotient.clone());
            SharedEval::exact_div_odd_in_place(&mut dividend, divisor, inverse);
            prop_assert_eq!(dividend, quotient.clone());

            let combined = Oracle::add_vecs(&product, &Oracle::product(&source_words, &[scalar]));
            let mut fused: Vec<_> = combined.iter().copied().take(width).collect();
            fused.resize(width, 0);
            SharedEval::exact_sub_mul_word_odd_in_place(&mut fused, &source_words, scalar, divisor);
            prop_assert_eq!(fused, quotient.clone());
        }
    }

    #[test]
    fn exact_shifts_and_halves_match_widening_and_modular_identities(
        words in collection::vec(any::<Limb>(), 0..=if cfg!(miri) { 8 } else { 48 }),
        shift in 0_u32..Limb::BITS,
    ) {
        let mut divisible = words;
        if let Some(low) = divisible.first_mut() { *low &= Limb::MAX << shift; }
        let mut expected_shifted = divisible.clone();
        if shift != 0 {
            let _ = Oracle::rshift(&mut expected_shifted, shift);
        }
        let mut shifted = divisible.clone();
        SharedEval::exact_div_power_of_two_in_place(&mut shifted, shift);
        prop_assert_eq!(&shifted, &expected_shifted);
        let negative = divisible.last().is_some_and(|word| word >> (Limb::BITS - 1) != 0);
        if negative && shift != 0 {
            *shifted.last_mut().expect("negative value is nonempty") |= Limb::MAX << Limb::BITS.checked_sub(shift).expect("shift is below the limb width");
        }
        let mut signed = divisible.clone();
        SharedEval::exact_signed_div_power_of_two_in_place(&mut signed, shift);
        prop_assert_eq!(signed, shifted);

        if let Some(low) = divisible.first_mut() { *low &= !3; }
        let mut expected_half = divisible.clone();
        let _ = Oracle::rshift(&mut expected_half, 1);
        let mut expected_quarter = divisible.clone();
        let _ = Oracle::rshift(&mut expected_quarter, 2);

        let mut half = divisible.clone();
        SharedEval::exact_div2_in_place(&mut half);
        prop_assert_eq!(&half, &expected_half);
        let mut quarter = divisible.clone();
        SharedEval::exact_div4_in_place(&mut quarter);
        prop_assert_eq!(&quarter, &expected_quarter);

        let mut widening = divisible.clone();
        SharedEval::exact_half_sum_in_place(&mut widening, &divisible);
        prop_assert_eq!(widening, divisible.clone());
        let mut modular = divisible.clone();
        SharedEval::exact_half_modular_sum_in_place(&mut modular, &divisible);
        let mut doubled = divisible.clone();
        let _ = Oracle::add(&mut doubled, &divisible);
        let _ = Oracle::rshift(&mut doubled, 1);
        prop_assert_eq!(modular, doubled);
        SharedEval::exact_half_reverse_difference_in_place(&mut half, &divisible);
        prop_assert_eq!(half, expected_quarter);
    }
}
