//! Basecase division tests: scalar, 2..=8 limb, prepared full/short, Algorithm D, and small shortcuts.

#![expect(
    clippy::indexing_slicing,
    reason = "test fixtures index and slice fixed-length limb vectors with known bounds"
)]

use core::{cmp::Ordering, num::NonZeroUsize};

use alloc::{vec, vec::Vec};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::{
        DivScratch, Division, PreparedDivisor, QuotientAndRemainder, QuotientOnly,
        RemainderCertificate, RemainderOnly, TruncatedPrefix,
    },
    scratch::{LimbSink, ScratchBuffer},
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{assert_euclidean, gen_canonical};

#[test]
fn single_limb_division_and_blocked_remainders() {
    let divisors: [Limb; 12] = [
        1,
        2,
        3,
        5,
        7,
        16,
        255,
        257,
        Limb::MAX >> 1,
        (Limb::MAX >> 1) + 1,
        Limb::MAX - 3,
        Limb::MAX,
    ];
    for len in [0, 1, 2, 3, 7, 8, 16, 33, 64] {
        let u = gen_canonical(len, 0x101_usize.wrapping_add(len));
        for d in divisors {
            let mut q = ScratchBuffer::new();
            let r_full = Division::div_rem_1::<TestMulDispatch, true>(&u, d, &mut q);
            let mut unused = ScratchBuffer::new();
            let r_only = Division::div_rem_1::<TestMulDispatch, false>(&u, d, &mut unused);
            assert_eq!(r_full, r_only);

            let mut assigned = ScratchBuffer::new();
            assigned.copy_from_limbs(&u);
            let r_assign = Division::div_rem_1_assign::<TestMulDispatch>(&mut assigned, d);
            assert_eq!(r_assign, r_full);
            assert_eq!(assigned.as_limbs(), q.as_limbs());

            let r_slice = if r_full == 0 {
                Vec::new()
            } else {
                vec![r_full]
            };
            assert_euclidean(&u, &[d], q.as_limbs(), &r_slice);
        }
    }
}

#[test]
fn fixed_width_divisors_two_through_eight_all_modes_and_shifts() {
    let high_bit = 1_usize << (Limb::BITS - 1);
    let top_patterns: [Limb; 6] = [1, 2, 7, high_bit, high_bit | 1, Limb::MAX];

    for v_len in 2..=8 {
        for (p_idx, &top) in top_patterns.iter().enumerate() {
            let mut v = gen_canonical(
                v_len,
                0x200_usize
                    .wrapping_add(v_len.wrapping_mul(31))
                    .wrapping_add(p_idx),
            );
            *v.last_mut().expect("nonempty divisor") = top;

            for u_len in [v_len, v_len + 1, v_len + 2, v_len + 5, v_len + 11] {
                let u = gen_canonical(
                    u_len,
                    0x300_usize
                        .wrapping_add(u_len.wrapping_mul(17))
                        .wrapping_add(p_idx),
                );
                let mut q = ScratchBuffer::new();
                let mut r = ScratchBuffer::new();
                Division::algorithm_d_stack::<QuotientAndRemainder, TestMulDispatch>(
                    &u, &v, &mut q, &mut r,
                );
                assert_euclidean(&u, &v, q.as_limbs(), r.as_limbs());

                let mut q_only = ScratchBuffer::new();
                let mut r_unused = ScratchBuffer::new();
                Division::algorithm_d_stack::<QuotientOnly, TestMulDispatch>(
                    &u,
                    &v,
                    &mut q_only,
                    &mut r_unused,
                );
                assert_eq!(q_only.as_limbs(), q.as_limbs());

                let mut q_unused = ScratchBuffer::new();
                let mut r_only = ScratchBuffer::new();
                Division::algorithm_d_stack::<RemainderOnly, TestMulDispatch>(
                    &u,
                    &v,
                    &mut q_unused,
                    &mut r_only,
                );
                assert_eq!(r_only.as_limbs(), r.as_limbs());

                // Also test exact multiples through QuotientOnly<true> and low >= estimate boundary.
                let exact_u = Oracle::trim(&Oracle::product(q.as_limbs(), &v)).to_vec();
                if exact_u.len() >= v.len() {
                    let mut q_exact = ScratchBuffer::new();
                    Division::algorithm_d_stack::<QuotientOnly<true>, TestMulDispatch>(
                        &exact_u,
                        &v,
                        &mut q_exact,
                        &mut r_unused,
                    );
                    assert_eq!(q_exact.as_limbs(), q.as_limbs());
                }
            }
        }
    }
}

#[test]
fn fixed_width_leading_pair_equality_and_zero_quotient_digits() {
    let high_bit = 1_usize << (Limb::BITS - 1);
    for v_len in 2..=8 {
        // Construct normalized divisor and dividend forcing (r_hi, r_mid) == (d_hi, d_mid)
        // and sparse zero digits.
        let mut v = vec![Limb::MAX; v_len];
        v[0] = 3;
        v[v_len - 1] = high_bit;
        v[v_len - 2] = 0;

        let mut u = vec![0; v_len + 4];
        u[v_len + 3] = high_bit;
        u[v_len + 2] = 0;
        u[v_len + 1] = 1;
        u[0] = Limb::MAX;

        let mut q = ScratchBuffer::new();
        let mut r = ScratchBuffer::new();
        Division::algorithm_d_stack::<QuotientAndRemainder, TestMulDispatch>(
            &u, &v, &mut q, &mut r,
        );
        assert_euclidean(&u, &v, q.as_limbs(), r.as_limbs());

        let mut q_only = ScratchBuffer::new();
        let mut unused = ScratchBuffer::new();
        Division::algorithm_d_stack::<QuotientOnly, TestMulDispatch>(
            &u,
            &v,
            &mut q_only,
            &mut unused,
        );
        assert_eq!(q_only.as_limbs(), q.as_limbs());

        // Exercise zero estimate and low == estimate / low == estimate - 1 on final digit.
        let q_zero_low = vec![0, 1, 0, 5];
        let prod = Oracle::product(&q_zero_low, &v);
        for offset in [0, 1, Limb::MAX] {
            let num = Oracle::add_vecs(&prod, &[offset]);
            let mut q_out = ScratchBuffer::new();
            let mut r_out = ScratchBuffer::new();
            Division::algorithm_d_stack::<QuotientAndRemainder, TestMulDispatch>(
                &num, &v, &mut q_out, &mut r_out,
            );
            assert_euclidean(&num, &v, q_out.as_limbs(), r_out.as_limbs());

            let mut q_only_out = ScratchBuffer::new();
            Division::algorithm_d_stack::<QuotientOnly, TestMulDispatch>(
                &num,
                &v,
                &mut q_only_out,
                &mut unused,
            );
            assert_eq!(q_only_out.as_limbs(), q_out.as_limbs());
        }
    }
}

#[test]
fn small_quotient_normalized_estimate_and_single_addback() {
    // Cover q = 0, 1 (including u_top = 2*v_top with v_next = MAX), 2..=8, and q = 9 rejection.
    for len in [1, 2, 3, 5, 10] {
        let mut v = vec![Limb::MAX; len];
        v[len - 1] = 1;
        if len >= 2 {
            // Triggers q_hat == q + 1 add-back when u_low < q_hat * v_low.
            v[0] = Limb::MAX;
        }
        for true_q in 0..=10_usize {
            let base = if true_q == 0 {
                vec![0]
            } else {
                Oracle::product(&v, &[true_q])
            };
            for sub in [0_usize, 1] {
                let u = if sub == 1 && !Oracle::trim(&base).is_empty() {
                    Oracle::sub_vecs(&base, &[1])
                } else {
                    Oracle::trim(&base).to_vec()
                };
                if u.len() != v.len() {
                    continue;
                }
                let mut q = ScratchBuffer::new();
                let mut r = ScratchBuffer::new();
                if Division::small_quotient_div_rem(&u, &v, &mut q, &mut r) {
                    assert_euclidean(&u, &v, q.as_limbs(), r.as_limbs());
                } else {
                    // Must only reject when quotient estimate exceeds DIVISION_SMALL_QUOTIENT_MAX (8).
                    assert!(true_q >= 8);
                }
            }
        }
    }
}

#[test]
fn power_of_two_and_prepared_short_and_knuth_stack_and_heap() {
    let mut scratch = DivScratch::default();

    // Power-of-two multi-limb divisors.
    for word_shift in 0..=5 {
        for bit_shift in [0, 1, Limb::BITS >> 1, Limb::BITS - 1] {
            let mut v = vec![0; word_shift + 1];
            v[word_shift] = 1_usize << bit_shift;
            let u = gen_canonical(
                word_shift + 4,
                0x555_usize
                    .wrapping_add(word_shift)
                    .wrapping_add(usize::try_from(bit_shift).expect("bit shift fits usize")),
            );
            let mut q = ScratchBuffer::new();
            let mut r = ScratchBuffer::new();
            assert!(Division::power_of_two::<QuotientAndRemainder>(
                &u, &v, &mut q, &mut r
            ));
            assert_euclidean(&u, &v, q.as_limbs(), r.as_limbs());
        }
    }

    // Algorithm D across stack (< 128) and heap (>= 128) widths, plus TruncatedPrefix certificate.
    for (u_len, v_len) in [(20, 9), (30, 10), (135, 11), (140, 20)] {
        let u = gen_canonical(u_len, 0x600_usize.wrapping_add(u_len));
        let v = gen_canonical(v_len, 0x700_usize.wrapping_add(v_len));
        let mut q = ScratchBuffer::new();
        let mut r = ScratchBuffer::new();
        Division::algorithm_d::<QuotientAndRemainder, TestMulDispatch>(
            &u,
            &v,
            &mut q,
            &mut r,
            &mut scratch,
        );
        assert_euclidean(&u, &v, q.as_limbs(), r.as_limbs());

        let mut q_only = ScratchBuffer::new();
        let mut unused = ScratchBuffer::new();
        Division::algorithm_d::<QuotientOnly, TestMulDispatch>(
            &u,
            &v,
            &mut q_only,
            &mut unused,
            &mut scratch,
        );
        assert_eq!(q_only.as_limbs(), q.as_limbs());
    }

    // Exercise PreparedDivisor::divide_quotient with TruncatedPrefix and zero-digit sparse input.
    let v_norm = {
        let mut d = gen_canonical(11, 0x888);
        *d.last_mut().expect("nonempty") |= 1_usize << (Limb::BITS - 1);
        d
    };
    let n = v_norm.len();
    let mut num = vec![0; 2 * n - 1];
    num[2 * n - 3] = 1;
    num[0] = Limb::MAX;
    let mut num_copy = num.clone();
    let mut q_short = vec![0; n - 1];
    let mut q_full = vec![0; n - 1];
    let prepared = PreparedDivisor::new(&v_norm);
    let cert = prepared.divide_quotient::<TruncatedPrefix>(&mut num, &v_norm, &mut q_short, 0);
    prepared.divide(&mut num_copy, &v_norm, &mut q_full);
    assert_eq!(q_short, q_full);
    if cert == RemainderCertificate::Written {
        assert_eq!(&num[..n], &num_copy[..n]);
    } else {
        assert_eq!(
            Addition::cmp_limbs(Oracle::trim(&num_copy[..n]), Oracle::trim(&q_full)),
            Ordering::Greater
        );
    }
}

#[test]
fn modular_inverse_and_modexact_1_odd() {
    for d in [1_usize, 3, 5, 17, 255, 257, 65_535, Limb::MAX] {
        let inv = Division::modular_inverse_limb(d);
        assert_eq!(d.wrapping_mul(inv), 1);

        for len in [1, 2, 5, 17] {
            let u = gen_canonical(len, 0x999_usize.wrapping_add(len).wrapping_add(d));
            let r_exact = Division::modexact_1_odd(&u, d);
            assert!(r_exact < d);
            let mut unused = ScratchBuffer::new();
            let rem = Division::div_rem_1::<TestMulDispatch, false>(&u, d, &mut unused);
            assert_eq!(r_exact == 0, rem == 0);
            if len == 1 {
                let expected = if rem == 0 { 0 } else { d - rem };
                assert_eq!(r_exact, expected);
            }
        }
    }

    // Verify half_limb_remainder directly for small odd divisors.
    let u = gen_canonical(40, 0xabc);
    for d in [3_usize, 5, 7, 13, 127] {
        let half = Division::half_limb_remainder(&u, NonZeroUsize::new(d).expect("nonzero"));
        let mut unused = ScratchBuffer::new();
        let full = Division::div_rem_1::<TestMulDispatch, false>(&u, d, &mut unused);
        assert_eq!(half, full);
    }
}

#[test]
fn rem_2_limbs_streaming_matches_div_rem() {
    let high_bit = 1_usize << (Limb::BITS - 1);
    let divisors: [[Limb; 2]; 8] = [
        [0, 1],
        [1, 1],
        [Limb::MAX, 1],
        [Limb::MAX, high_bit - 1],
        [0, high_bit],
        [1, high_bit],
        [Limb::MAX, high_bit],
        [Limb::MAX, Limb::MAX],
    ];
    let mut scratch = DivScratch::default();
    let mut rem_ref = ScratchBuffer::new();

    for (d_idx, divisor) in divisors.into_iter().enumerate() {
        // Exact match yields zero; smaller two-limb dividend is returned unchanged.
        assert_eq!(Division::rem_2_limbs(&divisor, divisor), [0, 0]);
        if divisor != [0, 1] {
            assert_eq!(Division::rem_2_limbs(&[0, 1], divisor), [0, 1]);
        }

        for len in [2_usize, 3, 4, 7, 20] {
            let mut u = gen_canonical(len, 0x1200_usize.wrapping_add(len).wrapping_add(d_idx));
            let got = Division::rem_2_limbs(&u, divisor);
            Division::rem_into::<TestMulDispatch>(&u, &divisor, &mut rem_ref, &mut scratch);
            let expected = [
                rem_ref.first().copied().unwrap_or(0),
                rem_ref.get(1).copied().unwrap_or(0),
            ];
            assert_eq!(got, expected);

            // Force u_top >= d1 on both normalized and unnormalized divisors.
            u[len - 1] = Limb::MAX;
            let got_max = Division::rem_2_limbs(&u, divisor);
            Division::rem_into::<TestMulDispatch>(&u, &divisor, &mut rem_ref, &mut scratch);
            let expected_max = [
                rem_ref.first().copied().unwrap_or(0),
                rem_ref.get(1).copied().unwrap_or(0),
            ];
            assert_eq!(got_max, expected_max);

            // Exact multiple of divisor must yield [0, 0].
            let exact = Oracle::product(&u, &divisor);
            assert_eq!(Division::rem_2_limbs(Oracle::trim(&exact), divisor), [0, 0]);
        }
    }
}
