//! Entry dispatch tests: full division, quotient truncation, normalized windows, exact division, and divisibility.

#![expect(
    clippy::indexing_slicing,
    reason = "test fixtures index and slice fixed-length limb vectors with known bounds"
)]

use alloc::{vec, vec::Vec};

use core_anafis::Limb;

use crate::{
    div::{DivScratch, Division, DivisionAttempt, QuotientAndRemainder},
    scratch::{LimbSink, ScratchBuffer},
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{WrappedDivDispatch, assert_euclidean, gen_canonical};

#[test]
fn entry_div_rem_div_and_rem_agree_across_all_tiers() {
    let mut scratch = DivScratch::default();
    let cases = [
        (0, 1),
        (1, 1),
        (1, 2),
        (2, 2),
        (3, 2),
        (5, 3),
        (10, 4),
        (12, 8),
        (15, 11),
        (25, 12),
        (26, 20), // exercises truncated_quotient scalar/short
        (35, 34), // exercises truncated_quotient 1-limb
        (50, 18),
        (75, 35),
        (100, 36),
    ];
    for &(u_len, v_len) in &cases {
        let u = gen_canonical(
            u_len,
            0xa000_usize
                .wrapping_add(u_len.wrapping_mul(37))
                .wrapping_add(v_len),
        );
        let v = gen_canonical(v_len, 0xb000_usize.wrapping_add(v_len.wrapping_mul(41)));

        let mut q = ScratchBuffer::new();
        let mut r = ScratchBuffer::new();
        Division::div_rem_into::<TestMulDispatch>(&u, &v, &mut q, &mut r, &mut scratch);
        assert_euclidean(&u, &v, q.as_limbs(), r.as_limbs());

        let mut q_div = ScratchBuffer::new();
        Division::div_into::<TestMulDispatch, true, false>(&u, &v, &mut q_div, &mut scratch);
        assert_eq!(q_div.as_limbs(), q.as_limbs());

        let mut q_trunc = ScratchBuffer::new();
        if Division::truncated_quotient::<TestMulDispatch, false>(&u, &v, &mut q_trunc) {
            assert_eq!(q_trunc.as_limbs(), q.as_limbs());
            let mut q_trunc_into = ScratchBuffer::new();
            assert!(Division::truncated_quotient_into::<TestMulDispatch, false>(
                &u,
                &v,
                &mut q_trunc_into,
                &mut scratch
            ));
            assert_eq!(q_trunc_into.as_limbs(), q.as_limbs());
        }

        let mut r_only = ScratchBuffer::new();
        Division::rem_into::<TestMulDispatch>(&u, &v, &mut r_only, &mut scratch);
        assert_eq!(r_only.as_limbs(), r.as_limbs());

        let mut q_unsc = ScratchBuffer::new();
        let mut r_unsc = ScratchBuffer::new();
        if Division::try_algorithm_d_unscratched::<QuotientAndRemainder, TestMulDispatch, true>(
            &u,
            &v,
            &mut q_unsc,
            &mut r_unsc,
        ) == DivisionAttempt::Complete
        {
            assert_eq!(q_unsc.as_limbs(), q.as_limbs());
            assert_eq!(r_unsc.as_limbs(), r.as_limbs());
        }
    }
}

#[test]
fn truncated_quotient_scalar_and_multi_limb_overshoot_correction() {
    // Construct u = q * v - 1 where high prefix yields q but low prefix requires decrementing q to q - 1.
    for v_len in [10, 12, 20] {
        let mut v = vec![Limb::MAX; v_len];
        v[v_len - 1] = 1_usize << (Limb::BITS - 1);
        for q_len in [1, 2, 3] {
            let mut q_target = vec![Limb::MAX; q_len];
            q_target[0] = 5;
            let prod = Oracle::product(&q_target, &v);
            let u = Oracle::sub_vecs(&prod, &[1]);

            let mut q_trunc = ScratchBuffer::new();
            assert!(Division::truncated_quotient::<TestMulDispatch, false>(
                &u,
                &v,
                &mut q_trunc
            ));
            let expected = Oracle::sub_vecs(&q_target, &[1]);
            assert_eq!(q_trunc.as_limbs(), Oracle::trim(&expected));

            // Also verify zero low divisor prefix shortcut in correct_truncated_quotient.
            let mut v_zero_low = vec![0; v_len];
            v_zero_low[v_len - 1] = 1_usize << (Limb::BITS - 1);
            v_zero_low[v_len - 2] = 1;
            let u2 = Oracle::trim(&Oracle::product(&q_target, &v_zero_low)).to_vec();
            let mut q_trunc2 = ScratchBuffer::new();
            assert!(Division::truncated_quotient::<TestMulDispatch, false>(
                &u2,
                &v_zero_low,
                &mut q_trunc2
            ));
            assert_eq!(q_trunc2.as_limbs(), Oracle::trim(&q_target));
        }
    }
}

#[test]
fn div_rem_normalized_all_three_tiers() {
    let mut scratch = DivScratch::default();
    for (v_len, q_len) in [(5, 6), (14, 15), (36, 40)] {
        let mut v = gen_canonical(v_len, 0xc000_usize.wrapping_add(v_len));
        *v.last_mut().expect("nonempty") |= 1_usize << (Limb::BITS - 1);
        let q_true = gen_canonical(q_len, 0xd000_usize.wrapping_add(q_len));
        let r_true = gen_canonical(v_len - 1, 0xe000_usize.wrapping_add(v_len));
        let u = Oracle::add_vecs(&Oracle::product(&q_true, &v), &r_true);
        let mut window = vec![0; v_len + q_len];
        window[..u.len()].copy_from_slice(&u);

        let mut q_out = vec![0; q_len];
        Division::div_rem_normalized::<TestMulDispatch, true>(
            &mut window,
            &v,
            &mut q_out,
            &mut scratch,
        );
        assert_eq!(Oracle::trim(&q_out), Oracle::trim(&q_true));
        assert_eq!(Oracle::trim(&window[..v_len]), Oracle::trim(&r_true));

        let mut window2 = vec![0; v_len + q_len];
        window2[..u.len()].copy_from_slice(&u);
        let mut q_out2 = vec![0; q_len];
        Division::div_rem_normalized::<WrappedDivDispatch, false>(
            &mut window2,
            &v,
            &mut q_out2,
            &mut scratch,
        );
        assert_eq!(Oracle::trim(&q_out2), Oracle::trim(&q_true));
    }
}

#[test]
fn div_exact_and_divisibility_predicates() {
    let mut scratch = DivScratch::default();

    // Zero conventions: 0 | 0 is true, nonzero | 0 is true, 0 | nonzero is false.
    assert!(Division::is_divisible_by::<TestMulDispatch>(&[], &[]));
    assert!(Division::is_divisible_by::<TestMulDispatch>(&[], &[7]));
    assert!(!Division::is_divisible_by::<TestMulDispatch>(&[7], &[]));

    let divisors: Vec<Vec<Limb>> = vec![
        vec![1],
        vec![2],
        vec![3],
        vec![12],
        vec![Limb::MAX],
        vec![0, 1],
        vec![1_usize << (Limb::BITS - 1), 1], // 2-limb with 1-limb odd part after shift
        vec![0, 0, 12, 5],
        gen_canonical(4, 0xf001),
        gen_canonical(15, 0xf002),
        gen_canonical(36, 0xf003),
    ];

    for (idx, v) in divisors.iter().enumerate() {
        for q_len in [0, 1, 2, 5, 16, 40] {
            let q = gen_canonical(
                q_len,
                0xf100_usize
                    .wrapping_add(idx.wrapping_mul(53))
                    .wrapping_add(q_len),
            );
            let exact_u = Oracle::trim(&Oracle::product(&q, v)).to_vec();

            assert!(
                Division::is_divisible_by::<TestMulDispatch>(&exact_u, v),
                "exact multiple must be divisible (v_len={}, q_len={q_len})",
                v.len()
            );

            let mut q_out = ScratchBuffer::new();
            Division::div_exact_into::<TestMulDispatch>(&exact_u, v, &mut q_out, &mut scratch);
            assert_eq!(q_out.as_limbs(), Oracle::trim(&q));

            if v.as_slice() != [1] {
                let non_mult = Oracle::add_vecs(&exact_u, &[1]);
                assert!(
                    !Division::is_divisible_by::<TestMulDispatch>(&non_mult, v),
                    "exact_u + 1 must not be divisible by v > 1 (v_len={}, q_len={q_len})",
                    v.len()
                );
            }
        }
    }
}
