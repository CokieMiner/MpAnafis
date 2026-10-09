//! Exact part counts, disjoint band coverage, and workspace sizing.

use crate::mul::{MulDispatch, TierCeiling, Toom43, Widths, tests::TestMulDispatch};

#[test]
fn admitted_shapes_split_four_by_three_and_reach_the_fractional_band() {
    let end = if cfg!(miri) { 112_usize } else { 600_usize };
    let mut named = false;
    let mut below_three_by_two = false;
    for larger in 2_usize..end {
        for smaller in 1..=larger {
            let widths = Widths::new(larger, smaller);
            if widths.toom43_suitable() {
                let split = larger.div_ceil(4);
                assert!(larger > split.checked_mul(3).expect("test split fits"));
                assert!(
                    smaller > split.checked_mul(2).expect("test split fits")
                        && smaller <= split.checked_mul(3).expect("test split fits")
                );
                if widths.prefers_fractional_split() && !widths.toom32_suitable() {
                    named = true;
                    below_three_by_two |= larger.checked_mul(2).expect("test ratio fits")
                        < smaller.checked_mul(3).expect("test ratio fits");
                }
            }
        }
    }
    assert!(
        named && below_three_by_two,
        "four-by-three admission must cover the fractional band below three-by-two"
    );

    for (larger, smaller) in [(4_usize, 3_usize), (7, 5)] {
        assert!(
            Widths::new(larger, smaller).toom43_suitable(),
            "small four-by-three shape ({larger}, {smaller}) must be admitted"
        );
    }

    for (larger, smaller) in [
        (12_usize, 9_usize),
        (20, 15),
        (80, 56),
        (120, 84),
        (200, 140),
    ] {
        let widths = Widths::new(larger, smaller);
        assert!(
            widths.toom43_suitable() && !widths.toom32_suitable(),
            "representative shape ({larger}, {smaller}) must be admitted exclusively to Toom-4-by-3"
        );
        let split = larger.div_ceil(4);
        let base = split
            .checked_mul(10)
            .and_then(|value| value.checked_add(10))
            .expect("base workspace fits");
        let scratch = Toom43::mul_scratch_len::<TestMulDispatch>(larger, smaller)
            .expect("Toom-4-by-3 workspace fits");
        assert!(
            scratch >= base,
            "workspace {scratch} must cover base slots {base} for ({larger}, {smaller})"
        );
        assert_eq!(
            Some(scratch),
            Toom43::mul_scratch_len::<TestMulDispatch>(smaller, larger),
            "workspace sizing must be symmetric for ({larger}, {smaller})"
        );
        if larger >= 80 && widths.prefers_fractional_split() {
            assert_eq!(
                TestMulDispatch::mul_scratch_len_default(larger, smaller, TierCeiling::Toom6),
                Some(scratch),
                "dispatcher must route fractional-band ({larger}, {smaller}) to Toom-4-by-3"
            );
        }
    }
}
