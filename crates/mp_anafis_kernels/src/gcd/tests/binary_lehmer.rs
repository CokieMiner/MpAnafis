//! Tests for binary 1-/2-limb GCD, odd-scalar GCD, wide division, and Lehmer simulation/updates.

#![expect(
    clippy::indexing_slicing,
    reason = "test fixtures index fixed-length limb arrays and vectors with known bounds"
)]

use core::num::NonZeroUsize;

use alloc::{vec, vec::Vec};

use core_anafis::{DoubleLimb, LIMB_BITS, Limb};

use crate::{
    add::Addition,
    gcd::Gcd,
    scratch::{LimbSink, ScratchBuffer},
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{gen_canonical, oracle_gcd};

fn pack_double(lo: Limb, hi: Limb) -> DoubleLimb {
    DoubleLimb::try_from(lo).expect("limb fits")
        | (DoubleLimb::try_from(hi).expect("limb fits") << LIMB_BITS)
}

fn ref_gcd_double(mut a: DoubleLimb, mut b: DoubleLimb) -> DoubleLimb {
    while b != 0 {
        let r = a.rem_euclid(b);
        a = b;
        b = r;
    }
    a
}

#[test]
fn binary_gcd_1_and_2_match_euclid_across_edges() {
    let vals: [Limb; 13] = [
        0,
        1,
        2,
        3,
        4,
        15,
        16,
        17,
        255,
        1_usize << (Limb::BITS - 1),
        (1_usize << (Limb::BITS - 1)) | 1,
        Limb::MAX - 1,
        Limb::MAX,
    ];
    for &u in &vals {
        for &v in &vals {
            let expected = ref_gcd_double(
                DoubleLimb::try_from(u).expect("fits"),
                DoubleLimb::try_from(v).expect("fits"),
            );
            assert_eq!(
                DoubleLimb::try_from(Gcd::gcd_1(u, v)).expect("fits"),
                expected,
                "gcd_1({u}, {v})"
            );
        }
    }

    // Two-limb pairs covering common shifts across limb boundary, scalar collapses, and high bits.
    let pairs: [[Limb; 2]; 12] = [
        [0, 0],
        [0, 1],
        [1, 0],
        [0, 1_usize << (Limb::BITS - 1)],
        [Limb::MAX, Limb::MAX],
        [Limb::MAX, 1_usize << (Limb::BITS - 1)],
        [0, Limb::MAX],
        [1, 1],
        [6, 12],
        [12, 24],
        [3, 1_usize << (Limb::BITS - 1)],
        [Limb::MAX - 2, Limb::MAX - 1],
    ];
    for &u in &pairs {
        for &v in &pairs {
            let g = Gcd::gcd_2(u, v);
            let expected = ref_gcd_double(pack_double(u[0], u[1]), pack_double(v[0], v[1]));
            assert_eq!(pack_double(g[0], g[1]), expected, "gcd_2({u:?}, {v:?})");
        }
    }

    // Also test lshift_2 across 0, sub-limb, exact limb, above limb, and >= 2*LIMB_BITS.
    for shift in [
        0_u32,
        1,
        Limb::BITS - 1,
        Limb::BITS,
        Limb::BITS + 1,
        2 * Limb::BITS,
    ] {
        let mut val = [0x1234, 0x5678];
        let orig = pack_double(val[0], val[1]);
        Gcd::lshift_2(&mut val, shift);
        let expected = if shift >= 2 * Limb::BITS {
            0
        } else {
            orig << shift
        };
        assert_eq!(pack_double(val[0], val[1]), expected);
    }
}

#[test]
fn odd_scalar_gcd_matches_oracle_across_blocked_and_unblocked_widths() {
    let odd_divisors: [Limb; 7] = [
        1,
        3,
        5,
        17,
        255,
        (1_usize << (Limb::BITS - 1)) | 1,
        Limb::MAX,
    ];
    for len in [2, 3, 7, 8, 15, 25] {
        let a = gen_canonical(len, 0x100_usize.wrapping_add(len));
        for &d in &odd_divisors {
            let nz = NonZeroUsize::new(d).expect("odd is nonzero");
            let g = Gcd::gcd_odd_limb::<TestMulDispatch>(&a, nz);
            let ref_g = oracle_gcd(&a, &[d]);
            assert_eq!(ref_g.as_slice(), &[g], "len={len}, d={d}");
            if len == 2 {
                assert_eq!(Gcd::gcd_odd_limb_2([a[0], a[1]], nz), g);
            }
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "single end-to-end test covers div_rem_wide, fast_small_div_step, and Lehmer simulation/update matrices"
)]
fn div_rem_wide_and_lehmer_simulations_and_fast_small_div() {
    // Exercise div_rem_wide across divisor_high == 0, q <= d_hi fast path,
    // normalized shift == 0 and shift > 0, including double add-back cases.
    let nums: [(Limb, Limb); 8] = [
        (0, 1),
        (Limb::MAX, Limb::MAX),
        (0, Limb::MAX),
        (1, 1_usize << (Limb::BITS - 1)),
        (Limb::MAX - 1, 1_usize << (Limb::BITS - 2)),
        (12345, 54321),
        (0, 7),
        (Limb::MAX, 2),
    ];
    let dens: [(Limb, Limb); 8] = [
        (3, 0),
        (Limb::MAX, 0),
        (0, 1),
        (Limb::MAX, 1),
        (Limb::MAX, 2),
        (Limb::MAX, 1_usize << (Limb::BITS - 1)),
        (1, 1_usize << (Limb::BITS - 2)),
        (Limb::MAX - 1, Limb::MAX),
    ];
    for &(n0, n1) in &nums {
        for &(d0, d1) in &dens {
            let n = pack_double(n0, n1);
            let d = pack_double(d0, d1);
            let (q, r) = Gcd::div_rem_wide(n, d);
            let true_q = n.div_euclid(d);
            let true_r = n.rem_euclid(d);
            if true_q > DoubleLimb::try_from(Limb::MAX).expect("fits") {
                assert_eq!(q, DoubleLimb::from(1_u8) << LIMB_BITS);
                assert_eq!(r, 0);
            } else {
                assert_eq!(q, true_q, "n={n}, d={d}");
                assert_eq!(r, true_r, "n={n}, d={d}");
            }
        }
    }

    // Verify fast_small_div_step across equal-width, +1 width, q==1, q==B-1, and rejection.
    for v_len in [2, 3, 5, 10] {
        for q_val in [1_usize, 2, 5, 17, Limb::MAX >> 1, Limb::MAX - 1, Limb::MAX] {
            let v = gen_canonical(v_len, 0x400_usize.wrapping_add(v_len));
            let rem_true = gen_canonical(v_len - 1, 0x500_usize.wrapping_add(v_len));
            let u_vec = Oracle::add_vecs(&Oracle::product(&v, &[q_val]), &rem_true);
            let mut u = ScratchBuffer::new();
            u.copy_from_limbs(&u_vec);
            if let Some(q_got) = Gcd::fast_small_div_step(&mut u, &v) {
                assert_eq!(q_got, q_val);
                assert_eq!(u.as_slice(), Oracle::trim(&rem_true));
            }
        }
        // Construct a >1-limb quotient case that must reject and preserve u.
        let v = vec![1, 1];
        let u_orig = vec![0, 0, 5];
        let mut u = ScratchBuffer::new();
        u.copy_from_limbs(&u_orig);
        assert!(Gcd::fast_small_div_step(&mut u, &v).is_none());
        assert_eq!(u.as_slice(), u_orig.as_slice());
    }

    // Verify configured Lehmer modes (narrow/wide, fused/separate) all match oracle.
    for (u_len, v_len) in [(4, 4), (7, 7), (8, 8), (11, 9), (14, 14), (18, 12)] {
        let g_factor = gen_canonical(2, 0x700_usize.wrapping_add(u_len));
        let a = Oracle::trim(&Oracle::product(
            &gen_canonical(u_len, 0x710_usize.wrapping_add(u_len)),
            &g_factor,
        ))
        .to_vec();
        let b = Oracle::trim(&Oracle::product(
            &gen_canonical(v_len, 0x720_usize.wrapping_add(v_len)),
            &g_factor,
        ))
        .to_vec();
        let expected = oracle_gcd(&a, &b);

        for force_wide in [None, Some(false), Some(true)] {
            let mut out_fused = ScratchBuffer::new();
            Gcd::compute_lehmer_configured_into::<TestMulDispatch, true>(
                &a,
                &b,
                force_wide,
                &mut out_fused,
            );
            assert_eq!(out_fused.as_slice(), expected.as_slice());

            let mut out_sep = ScratchBuffer::new();
            Gcd::compute_lehmer_configured_into::<TestMulDispatch, false>(
                &a,
                &b,
                force_wide,
                &mut out_sep,
            );
            assert_eq!(out_sep.as_slice(), expected.as_slice());
        }
    }

    // Verify lehmer_simulate branchless == non-branchless on identical windows.
    for seed in 1_usize..40 {
        let pair = gen_canonical(2, 0x800_usize.wrapping_add(seed));
        let (u_hat, v_hat) = if pair[1] >= pair[0] {
            (pair[1], pair[0])
        } else {
            (pair[0], pair[1])
        };
        let mut q_a: Vec<Limb> = Vec::new();
        let mut q_b: Vec<Limb> = Vec::new();
        let m_a = Gcd::lehmer_simulate::<false>(u_hat, v_hat, |q| q_a.push(q));
        let m_b = Gcd::lehmer_simulate::<true>(u_hat, v_hat, |q| q_b.push(q));
        assert_eq!(m_a, m_b);
        assert_eq!(q_a, q_b);
        assert_eq!(Addition::normalized_len(&[u_hat]), usize::from(u_hat != 0));
    }
}
