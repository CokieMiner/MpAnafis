//! Ordinary and extended GCD algorithm selection, normalization, and result ownership.

use core_anafis::Limb;
use proptest::test_runner::{Config, TestRunner};

use crate::{ExtendedGcdAlgorithm, ExtendedGcdRunner, GcdAlgorithm, GcdRunner};

use super::strategies::{integer, limbs};

#[test]
fn algorithms_return_owned_canonical_results_across_reuse() {
    for (left, right) in [(0, 0), (0, 42), (48, 18), (35, 64)] {
        check_runners(&[left], &[right]);
    }
    let max_len = if cfg!(miri) { 8 } else { 64 };
    let mut cases = TestRunner::new(Config {
        cases: if cfg!(miri) { 4 } else { 32 },
        source_file: Some(file!()),
        ..Config::default()
    });
    cases
        .run(&(limbs(max_len), limbs(max_len)), |(left, right)| {
            check_runners(&left, &right);
            Ok(())
        })
        .expect("GCD runner contracts hold for generated operands");
}

#[test]
fn extended_gcd_algorithms_match_bezout_identity() {
    let left: Vec<Limb> = (0..128_usize).map(|i| i.wrapping_mul(0x9E37) | 1).collect();
    let right: Vec<Limb> = (0..128_usize)
        .map(|i| i.wrapping_mul(0x85EB).wrapping_add(7) | 1)
        .collect();
    let lhs = integer(&left);
    let rhs = integer(&right);
    let expected = lhs.gcd(&rhs);
    let mut runner = ExtendedGcdRunner::new(&left, &right);
    for algorithm in [
        ExtendedGcdAlgorithm::Production,
        ExtendedGcdAlgorithm::Lehmer,
        ExtendedGcdAlgorithm::HalfGcd,
    ] {
        let x_pos = runner.run(algorithm);
        let gcd = integer(runner.gcd_limbs());
        let coeff_x = integer(runner.x_limbs());
        let coeff_y = integer(runner.y_limbs());
        assert_eq!(gcd, expected, "{algorithm:?} GCD mismatch");
        if x_pos {
            assert_eq!(&lhs * &coeff_x, &rhs * &coeff_y + &gcd);
        } else {
            assert_eq!(&rhs * &coeff_y, &lhs * &coeff_x + &gcd);
        }
    }
}

fn check_runners(left: &[Limb], right: &[Limb]) {
    let expected = integer(left).gcd(&integer(right));
    let mut left_words = left.to_vec();
    let mut right_words = right.to_vec();
    left_words.extend_from_slice(&[0, 0]);
    right_words.extend_from_slice(&[0, 0]);
    let mut runner = GcdRunner::new(&left_words, &right_words);
    let retained = runner.run(GcdAlgorithm::Production);
    for _ in 0..2 {
        for algorithm in [
            GcdAlgorithm::Production,
            GcdAlgorithm::Lehmer,
            GcdAlgorithm::HalfGcd,
        ] {
            let result = runner.run(algorithm);
            assert_eq!(result, retained);
            assert_eq!(integer(result.as_ref()), expected);
            assert!(result.as_ref().last().is_none_or(|word| *word != 0));
        }
    }
    drop(runner);
    assert_eq!(integer(retained.as_ref()), expected);
}
