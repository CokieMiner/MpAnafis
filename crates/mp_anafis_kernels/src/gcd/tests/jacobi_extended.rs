//! Tests for Jacobi symbols (1-limb, 2-limb, Lehmer, HGCD) and extended Euclid
//! (Bézout identity, cofactor reconstruction, modular inversion).

#![expect(
    clippy::indexing_slicing,
    reason = "test fixtures index fixed-length limb vectors with known bounds"
)]

use core::mem::swap;

use alloc::{vec, vec::Vec};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::{DivScratch, Division},
    gcd::Gcd,
    scratch::ScratchBuffer,
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{fibonacci_pair, gen_canonical, oracle_gcd};

/// Independent reference Jacobi symbol on u64 via textbook quadratic reciprocity.
fn ref_jacobi_u64(mut a: u64, mut n: u64) -> i8 {
    assert_eq!(n & 1, 1);
    if n == 1 {
        return 1;
    }
    a = a.rem_euclid(n);
    let mut result: i8 = 1;
    while a != 0 {
        while a & 1 == 0 {
            a >>= 1;
            if matches!(n & 7, 3 | 5) {
                result = result.wrapping_neg();
            }
        }
        swap(&mut a, &mut n);
        if (a & 3) == 3 && (n & 3) == 3 {
            result = result.wrapping_neg();
        }
        a = a.rem_euclid(n);
    }
    if n == 1 { result } else { 0 }
}

fn assert_bezout(
    lhs: &[Limb],
    rhs: &[Limb],
    gcd_val: &[Limb],
    x_coeff: &[Limb],
    y_coeff: &[Limb],
    x_positive: bool,
) {
    assert_eq!(
        gcd_val,
        oracle_gcd(lhs, rhs).as_slice(),
        "extended_gcd mismatch"
    );
    let ax = Oracle::product(lhs, x_coeff);
    let by = Oracle::product(rhs, y_coeff);
    if x_positive {
        assert!(Addition::cmp_limbs(Oracle::trim(&ax), Oracle::trim(&by)).is_ge());
        assert_eq!(Oracle::trim(&Oracle::sub_vecs(&ax, &by)), gcd_val);
    } else {
        assert!(Addition::cmp_limbs(Oracle::trim(&by), Oracle::trim(&ax)).is_ge());
        assert_eq!(Oracle::trim(&Oracle::sub_vecs(&by, &ax)), gcd_val);
    }
}

#[test]
fn jacobi_scalar_two_limb_and_multi_limb_reciprocity_and_multiplicativity() {
    // Exhaustive small odd moduli against textbook reference.
    for n in (1_usize..65).step_by(2) {
        for a in 0_usize..80 {
            let expected = ref_jacobi_u64(
                u64::try_from(a).expect("fits"),
                u64::try_from(n).expect("fits"),
            );
            assert_eq!(Gcd::jacobi_limb(a, n, false), expected, "({a} | {n})");
            assert_eq!(Gcd::jacobi_limb(a, n, true), -expected);
            let a_slice: &[Limb] = if a == 0 { &[] } else { &[a] };
            assert_eq!(
                Gcd::jacobi_symbol::<TestMulDispatch>(a_slice, &[n]),
                expected
            );
        }
    }

    // Two-limb register Jacobi: verify (a*b | n) == (a | n) * (b | n) and reciprocity.
    let odd_mod = gen_canonical(2, 0x5001);
    let mut n2 = [odd_mod[0] | 1, odd_mod[1]];
    let a2 = gen_canonical(2, 0x5002);
    let b2 = gen_canonical(2, 0x5003);
    let ab = Oracle::trim(&Oracle::product(&a2, &b2)).to_vec();
    let sym_first = Gcd::jacobi_2([a2[0], a2[1]], n2, false);
    let sym_second = Gcd::jacobi_2([b2[0], b2[1]], n2, false);
    let sym_prod = Gcd::jacobi_symbol::<TestMulDispatch>(&ab, &n2);
    assert_eq!(sym_prod, sym_first * sym_second);
    // Zero low numerator limb fast path in jacobi_2.
    let j_zero_low = Gcd::jacobi_2([0, a2[1]], n2, false);
    assert_eq!(
        j_zero_low,
        Gcd::jacobi_symbol::<TestMulDispatch>(&[0, a2[1]], &n2)
    );
    n2[0] |= 3;
    assert_eq!(Gcd::jacobi_2([0, 1], n2, false), 1);

    // Multi-limb Jacobi across Lehmer (< 10) and HGCD (>= 10) widths:
    // verify quadratic reciprocity (m | n) * (n | m) == (-1)^((m-1)(n-1)/4) and multiplicativity.
    for len in [3, 6, 12, 24, 36] {
        let mut m = gen_canonical(len, 0x5100_usize.wrapping_add(len));
        let mut n = gen_canonical(len, 0x5200_usize.wrapping_add(len));
        let mut k = gen_canonical(len + 2, 0x5300_usize.wrapping_add(len));
        m[0] |= 1;
        n[0] |= 1;
        k[0] |= 1;

        let sym_mn = Gcd::jacobi_symbol::<TestMulDispatch>(&m, &n);
        let sym_nm = Gcd::jacobi_symbol::<TestMulDispatch>(&n, &m);
        if sym_mn == 0 {
            assert_eq!(sym_nm, 0);
            assert_ne!(oracle_gcd(&m, &n).as_slice(), &[1]);
        } else {
            let sign: i8 = if (m[0] & 3) == 3 && (n[0] & 3) == 3 {
                -1
            } else {
                1
            };
            assert_eq!(sym_mn * sym_nm, sign, "reciprocity failed at len={len}");
        }

        // Multiplicativity in numerator: (m * k | n) == (m | n) * (k | n).
        let mk = Oracle::trim(&Oracle::product(&m, &k)).to_vec();
        let factor_sym = Gcd::jacobi_symbol::<TestMulDispatch>(&k, &n);
        let wide_prod_sym = Gcd::jacobi_symbol::<TestMulDispatch>(&mk, &n);
        assert_eq!(
            wide_prod_sym,
            sym_mn * factor_sym,
            "multiplicativity failed at len={len}"
        );

        // Close-operand fast path: (n - 2 | n) and (n + 2 | n).
        let mut n_plus_2 = n.clone();
        n_plus_2[0] = n_plus_2[0].wrapping_add(2);
        if n_plus_2[0] > n[0] {
            let expected_two: i8 = if matches!(n[0] & 7, 3 | 5) { -1 } else { 1 };
            assert_eq!(
                Gcd::jacobi_symbol::<TestMulDispatch>(&n_plus_2, &n),
                expected_two
            );
        }
    }
}

#[test]
fn extended_gcd_and_mod_inverse_cover_all_tiers_and_edge_cases() {
    let mut scratch = DivScratch::default();

    // Scalar extended_gcd_limb including q == 1, q == 2, and large q.
    let scalars: [Limb; 10] = [0, 1, 2, 3, 5, 8, 13, 21, 997, Limb::MAX];
    for &a in &scalars {
        for &b in &scalars {
            let (g, x, y, neg) = Gcd::extended_gcd_limb(a, b);
            assert_eq!(g, Gcd::gcd_1(a, b));
            let a_s: &[Limb] = if a == 0 { &[] } else { &[a] };
            let b_s: &[Limb] = if b == 0 { &[] } else { &[b] };
            let g_s: &[Limb] = if g == 0 { &[] } else { &[g] };
            let x_s: &[Limb] = if x == 0 { &[] } else { &[x] };
            let y_s: &[Limb] = if y == 0 { &[] } else { &[y] };
            assert_bezout(a_s, b_s, g_s, x_s, y_s, !neg);
        }
    }

    // Multi-limb extended_gcd_into across scalar tail, close operands, Lehmer,
    // extended HGCD blocks, cofactor batching, and Fibonacci worst cases.
    let mut pairs: Vec<(Vec<Limb>, Vec<Limb>)> = vec![
        (Vec::new(), gen_canonical(4, 0x6001)),
        (gen_canonical(4, 0x6002), Vec::new()),
        (gen_canonical(5, 0x6003), vec![37]),
        (vec![37], gen_canonical(5, 0x6004)),
        (gen_canonical(6, 0x6005), vec![16]),
        (gen_canonical(8, 0x6006), gen_canonical(8, 0x6007)),
        (gen_canonical(14, 0x6008), gen_canonical(14, 0x6009)),
        (gen_canonical(28, 0x600a), gen_canonical(28, 0x600b)),
        (gen_canonical(40, 0x600c), gen_canonical(16, 0x600d)),
        (gen_canonical(16, 0x600e), gen_canonical(40, 0x600f)),
        fibonacci_pair(180),
    ];
    // Add close-operand pairs (|a - b| in {1, 2, 7} for both even and odd b).
    let base = gen_canonical(12, 0x6100);
    for diff in [1_usize, 2, 7] {
        let mut b_even = base.clone();
        b_even[0] &= !1;
        let a_hi = Oracle::add_vecs(&b_even, &[diff]);
        pairs.push((a_hi, b_even));

        let mut b_odd = base.clone();
        b_odd[0] |= 1;
        let a_hi2 = Oracle::add_vecs(&b_odd, &[diff]);
        pairs.push((a_hi2, b_odd));
    }

    for (a, b) in &pairs {
        let mut g = ScratchBuffer::new();
        let mut x = ScratchBuffer::new();
        let mut y = ScratchBuffer::new();
        let x_pos =
            Gcd::extended_gcd_into::<TestMulDispatch>(a, b, &mut g, &mut x, &mut y, &mut scratch);
        assert_bezout(a, b, &g, &x, &y, x_pos);

        // Also check mod_inverse_into against extended_gcd when b > 0.
        if !b.is_empty() {
            let mut inv = ScratchBuffer::new();
            let ok = Gcd::mod_inverse_into::<TestMulDispatch>(a, b, &mut inv, &mut scratch);
            assert_eq!(ok, g.as_slice() == [1]);
            if ok {
                assert!(Addition::cmp_limbs(&inv, b).is_lt());
                if b.as_slice() == [1] {
                    assert!(inv.is_empty());
                } else {
                    let prod = Oracle::trim(&Oracle::product(a, &inv)).to_vec();
                    let mut rem = ScratchBuffer::new();
                    Division::rem_into::<TestMulDispatch>(&prod, b, &mut rem, &mut scratch);
                    assert_eq!(rem.as_slice(), &[1], "a * inv != 1 (mod b)");
                }
            }
        }
    }

    // Explicitly test modulus-predecessor fast path (m - 1)^(-1) == m - 1, including m = B^n.
    for len in [1, 4, 15] {
        let m = gen_canonical(len, 0x6200_usize.wrapping_add(len));
        let pred = Oracle::trim(&Oracle::sub_vecs(&m, &[1])).to_vec();
        let mut inv = ScratchBuffer::new();
        assert!(Gcd::mod_inverse_into::<TestMulDispatch>(
            &pred,
            &m,
            &mut inv,
            &mut scratch
        ));
        assert_eq!(inv.as_slice(), pred.as_slice());

        let mut pow_b = vec![0_usize; len + 1];
        pow_b[len] = 1;
        let all_max = vec![Limb::MAX; len];
        let mut inv_pow = ScratchBuffer::new();
        assert!(Gcd::mod_inverse_into::<TestMulDispatch>(
            &all_max,
            &pow_b,
            &mut inv_pow,
            &mut scratch
        ));
        assert_eq!(inv_pow.as_slice(), all_max.as_slice());
    }
}
