//! Exact high-product certification across diagonal, trimmed, and recursive tiers.

use alloc::{vec, vec::Vec};

use core_anafis::Limb;
use proptest::{collection, prelude::*};

use crate::{
    mul::{MulScratch, Schoolbook, tests::TestMulDispatch},
    scratch::ScratchBuffer,
};

use super::HighProduct;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 64 }))]

    #[test]
    fn high_products_match_full_suffix_across_all_tiers_and_skips(
        a in collection::vec(any::<Limb>(), 1..=if cfg!(miri) { 10 } else { 96 }),
        b in collection::vec(any::<Limb>(), 1..=if cfg!(miri) { 10 } else { 96 }),
        skip_seed in any::<usize>(),
    ) {
        let total = a.len().checked_add(b.len()).expect("bounded total width");
        let skip = skip_seed.rem_euclid(total);
        check_high(&a, &b, skip);
    }
}

#[test]
fn high_products_certify_ambiguous_carries_across_schoolbook_trimmed_and_recursive() {
    let widths: &[(usize, usize)] = if cfg!(miri) {
        &[(1, 1), (3, 4), (6, 6), (8, 5)]
    } else {
        &[
            (1, 1),
            (2, 3),
            (4, 4),
            (10, 10),
            (17, 17),
            (18, 18),
            (24, 24),
            (40, 20),
            (20, 40),
            (64, 64),
            (80, 64),
        ]
    };
    for &(len_a, len_b) in widths {
        let total = len_a.checked_add(len_b).expect("bounded total width");
        let max_a = vec![Limb::MAX; len_a];
        let max_b = vec![Limb::MAX; len_b];
        let alt_a: Vec<Limb> = (0..len_a)
            .map(|i| if i % 2 == 0 { Limb::MAX } else { 0 })
            .collect();
        let alt_b: Vec<Limb> = (0..len_b)
            .map(|i| if i % 2 == 0 { 1 } else { Limb::MAX })
            .collect();
        for skip in [
            0,
            1,
            2,
            3,
            len_a.min(len_b),
            len_a.max(len_b),
            total.saturating_sub(3),
            total.saturating_sub(1),
        ] {
            if skip >= total {
                continue;
            }
            check_high(&max_a, &max_b, skip);
            check_high(&alt_a, &alt_b, skip);
        }
    }
}

fn check_high(a: &[Limb], b: &[Limb], skip: usize) {
    let total = a.len().checked_add(b.len()).expect("bounded total width");
    let mut full = vec![0; total];
    Schoolbook::mul(&mut full, a, b);
    let expected = full.get(skip..).expect("valid high suffix");
    let mut output = ScratchBuffer::acquire(0);
    let mut carry_product = ScratchBuffer::acquire(0);
    let mut mul_scratch = MulScratch::default();
    let actual = HighProduct::mul::<TestMulDispatch>(
        a,
        b,
        skip,
        &mut output,
        &mut carry_product,
        &mut mul_scratch,
    );
    assert_eq!(
        actual,
        expected,
        "a={}, b={}, skip={skip}",
        a.len(),
        b.len()
    );
    assert!(
        output.capacity() > output.len(),
        "high product must reserve one carry slot above exposed length"
    );
}
