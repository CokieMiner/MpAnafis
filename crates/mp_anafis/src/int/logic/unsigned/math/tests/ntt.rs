//! End-to-end `InternalMpUint` tests across the NTT multiplication/squaring crossover.

use alloc::vec::Vec;

use core_anafis::Limb;
use mp_anafis_kernels::MulScratch;

use super::InternalMpUint;

fn patterned_uint(len: usize, seed: u64) -> InternalMpUint {
    let mut state = seed | 1;
    let mut limbs = Vec::with_capacity(len);
    for index in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "deterministic PRNG word truncation to native Limb in tests"
        )]
        let mut limb = state as Limb;
        if index.saturating_add(1) == len && limb == 0 {
            limb = 1;
        }
        limbs.push(limb);
    }
    InternalMpUint::from_limbs(limbs)
}

#[test]
fn internal_mp_uint_arithmetic_identities_above_ntt_crossover() {
    // 1,100 limbs exceeds NTT thresholds on every 64-bit SIMD tier (including scalar 1,024).
    let a = patterned_uint(1_100, 0x1111_2222);
    let b = patterned_uint(1_100, 0x3333_4444);
    let c = patterned_uint(1_350, 0x5555_6666);

    // Commutativity and reusable-destination consistency.
    let ab = a.mul(&b);
    let ba = b.mul(&a);
    assert_eq!(ab, ba, "multiplication above NTT crossover must commute");

    let mut assigned = patterned_uint(400, 0x9999);
    assigned.assign_product(&a, &b);
    assert_eq!(
        assigned, ab,
        "assign_product must match mul above NTT crossover"
    );

    let mut scratch = MulScratch::default();
    let mut with_scratch = InternalMpUint::zero();
    with_scratch.assign_product_with_scratch(&a, &b, &mut scratch);
    assert_eq!(
        with_scratch, ab,
        "assign_product_with_scratch must match mul above NTT crossover"
    );

    let mut in_place = a.clone();
    in_place.mul_assign(&b);
    assert_eq!(
        in_place, ab,
        "mul_assign must match mul above NTT crossover"
    );

    // Squaring consistency and algebraic identity: (a + b)^2 == a^2 + 2ab + b^2.
    let a_sq = a.square();
    let b_sq = b.square();
    let mut sq_assigned = InternalMpUint::zero();
    sq_assigned.assign_square(&a);
    assert_eq!(sq_assigned, a_sq, "assign_square must match square");
    let mut sq_scratch = InternalMpUint::zero();
    sq_scratch.assign_square_with_scratch(&a, &mut scratch);
    assert_eq!(
        sq_scratch, a_sq,
        "assign_square_with_scratch must match square"
    );

    let sum = a.add(&b);
    let lhs = sum.square();
    let two_ab = ab.add(&ab);
    let rhs = a_sq.add(&two_ab).add(&b_sq);
    assert_eq!(
        lhs, rhs,
        "(a + b)^2 must equal a^2 + 2ab + b^2 above NTT crossover"
    );

    // Division round-trip above NTT crossover: (c * a + b) / a == (c, b) when b < a (use b >> 1).
    let rem_in = b.shr(1);
    let dividend = c.mul(&a).add(&rem_in);
    let (quotient, remainder) = dividend.div_rem(&a);
    assert_eq!(
        quotient, c,
        "division quotient round-trip above NTT crossover"
    );
    assert_eq!(
        remainder, rem_in,
        "division remainder round-trip above NTT crossover"
    );
}
