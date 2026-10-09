//! Virtual-width overflow and packed destination interval admission.

use super::Layout;

#[test]
fn destination_placement_rejects_unrepresentable_intervals() {
    let split = usize::MAX.div_euclid(16);
    let packed = split.checked_mul(3).expect("virtual packed width fits");
    assert!(Layout::destination_points_fit(
        usize::MAX,
        split,
        packed,
        split
    ));
    assert!(!Layout::destination_points_fit(
        usize::MAX,
        split,
        packed,
        usize::MAX
    ));
    assert!(!Layout::destination_points_fit(
        usize::MAX,
        usize::MAX,
        packed,
        0
    ));
    assert!(!Layout::destination_points_fit(31, 2, 9, 0));
}
