//! Shape admission, ceiling-rounding bounds, and workspace sizing.

use crate::mul::{MulDispatch, TierCeiling, Toom32, Widths, tests::TestMulDispatch};

#[test]
fn admitted_shapes_have_three_by_two_parts_and_consistent_scratch() {
    let end = if cfg!(miri) { 112_usize } else { 600_usize };
    let mut fractional_band_reached = false;
    for larger in 2_usize..end {
        for smaller in 1..=larger {
            let widths = Widths::new(larger, smaller);
            if !widths.toom32_suitable() {
                continue;
            }
            let split = larger.div_ceil(3);
            let twice = split.checked_mul(2).expect("test split fits");
            assert!(
                larger > twice && smaller > split && smaller <= twice,
                "admitted shape ({larger}, {smaller}) must split three-by-two with m={split}"
            );
            assert!(
                larger < smaller.checked_mul(3).expect("test ratio fits"),
                "admitted shape ({larger}, {smaller}) must satisfy larger < 3*smaller"
            );
            assert!(
                smaller.checked_mul(3).expect("test ratio fits")
                    <= larger
                        .checked_mul(2)
                        .and_then(|value| value.checked_add(4))
                        .expect("rounded bound fits"),
                "admitted shape ({larger}, {smaller}) must satisfy 3*smaller <= 2*larger + 4"
            );
            fractional_band_reached |= widths.prefers_fractional_split();
        }
    }
    assert!(
        fractional_band_reached,
        "admitted three-by-two shapes must intersect the fractional-split band"
    );

    for (larger, smaller) in [(3_usize, 2_usize), (5, 3), (60, 36), (90, 54), (150, 90)] {
        let widths = Widths::new(larger, smaller);
        assert!(
            widths.toom32_suitable(),
            "representative shape ({larger}, {smaller}) must be admitted"
        );
        let split = larger.div_ceil(3);
        let base = split
            .checked_mul(6)
            .and_then(|value| value.checked_add(6))
            .expect("base workspace fits");
        let scratch = Toom32::mul_scratch_len::<TestMulDispatch>(larger, smaller)
            .expect("Toom-3-by-2 workspace fits");
        assert!(
            scratch >= base,
            "workspace {scratch} must cover base slots {base} for ({larger}, {smaller})"
        );
        assert_eq!(
            Some(scratch),
            Toom32::mul_scratch_len::<TestMulDispatch>(smaller, larger),
            "workspace sizing must be symmetric for ({larger}, {smaller})"
        );
        if larger >= 60 && widths.prefers_fractional_split() {
            assert_eq!(
                TestMulDispatch::mul_scratch_len_default(larger, smaller, TierCeiling::Toom6),
                Some(scratch),
                "dispatcher must route fractional-band ({larger}, {smaller}) to Toom-3-by-2"
            );
        }
    }
}
