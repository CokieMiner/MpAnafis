//! Tests for HGCD recursion, 2x2 matrix products (paired + Bodrato-Strassen),
//! GCD entry dispatch, coprimality, and admission shortcuts.

#![expect(
    clippy::indexing_slicing,
    reason = "test fixtures index fixed-length limb vectors with known bounds"
)]

use alloc::{vec, vec::Vec};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::DivScratch,
    gcd::{Gcd, HgcdMatrix, HgcdWorkspace},
    scratch::{LimbSink, ScratchBuffer},
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{assert_divides_both, fibonacci_pair, gen_canonical, oracle_gcd};

#[test]
fn gcd_entry_lehmer_and_half_gcd_agree_across_all_shapes() {
    let mut workspace = HgcdWorkspace::default();
    let shapes = [
        (0, 0),
        (0, 3),
        (3, 0),
        (1, 1),
        (2, 2),
        (5, 1),
        (1, 5),
        (5, 2),
        (4, 4),
        (8, 8),
        (12, 12),
        (18, 17),
        (28, 28),
        (45, 36),
        (64, 64),
    ];

    for &(u_len, v_len) in &shapes {
        let a = gen_canonical(u_len, 0x1000_usize.wrapping_add(u_len.wrapping_mul(17)));
        let b = gen_canonical(v_len, 0x1100_usize.wrapping_add(v_len.wrapping_mul(23)));
        let expected = oracle_gcd(&a, &b);

        let mut g_entry = ScratchBuffer::new();
        Gcd::gcd_into::<TestMulDispatch>(&a, &b, &mut g_entry);
        assert_eq!(g_entry.as_slice(), expected.as_slice());

        let mut g_lehmer = ScratchBuffer::new();
        Gcd::compute_lehmer_into::<TestMulDispatch>(&a, &b, &mut g_lehmer);
        assert_eq!(g_lehmer.as_slice(), expected.as_slice());

        let mut g_hgcd = ScratchBuffer::new();
        Gcd::compute_half_gcd_into::<TestMulDispatch, true>(&a, &b, &mut g_hgcd, &mut workspace);
        assert_eq!(g_hgcd.as_slice(), expected.as_slice());

        assert_eq!(
            Gcd::is_coprime::<TestMulDispatch>(&a, &b),
            expected.as_slice() == [1]
        );
    }

    // Shared high-prefix admission, exact native multiple admission, power-of-two factors, and Fibonacci.
    let base = gen_canonical(20, 0x1200);
    let mut close = base.clone();
    close[0] = close[0].wrapping_add(6);
    let mut g_close = ScratchBuffer::new();
    Gcd::gcd_into::<TestMulDispatch>(&base, &close, &mut g_close);
    assert_eq!(g_close.as_slice(), oracle_gcd(&base, &close).as_slice());

    let mult = Oracle::trim(&Oracle::product(&base, &[7])).to_vec();
    let mut g_mult = ScratchBuffer::new();
    Gcd::gcd_into::<TestMulDispatch>(&mult, &base, &mut g_mult);
    assert_eq!(g_mult.as_slice(), base.as_slice());

    // Common power-of-two factor spanning whole limbs + sub-limb bits.
    let mut shifted_a = vec![0_usize; 3];
    shifted_a.extend_from_slice(&gen_canonical(16, 0x1300));
    shifted_a[3] <<= 3;
    if shifted_a[3] == 0 {
        shifted_a[3] = 8;
    }
    let mut shifted_b = vec![0_usize; 2];
    shifted_b.extend_from_slice(&gen_canonical(16, 0x1310));
    shifted_b[2] <<= 5;
    if shifted_b[2] == 0 {
        shifted_b[2] = 32;
    }
    let mut g_shifted = ScratchBuffer::new();
    Gcd::gcd_into::<TestMulDispatch>(&shifted_a, &shifted_b, &mut g_shifted);
    assert_eq!(
        g_shifted.as_slice(),
        oracle_gcd(&shifted_a, &shifted_b).as_slice()
    );

    // Fibonacci pair triggers maximal quotient-1 runs through HGCD.
    let (fib_a, fib_b) = fibonacci_pair(200);
    let mut g_fib = ScratchBuffer::new();
    Gcd::gcd_into::<TestMulDispatch>(&fib_a, &fib_b, &mut g_fib);
    assert_eq!(g_fib.as_slice(), &[1]);
    assert!(Gcd::is_coprime::<TestMulDispatch>(&fib_a, &fib_b));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies hgcd_block_matrix, matrix identities, determinant sign, and Bodrato-Strassen composition together"
)]
fn hgcd_block_matrix_and_bodrato_strassen_matrix_product_preserve_identities() {
    let mut scratch = DivScratch::default();
    let mut workspace = HgcdWorkspace::default();

    // Verify input = M * reduced_pair and det(M) == +/- 1 across multiple widths.
    for len in [12, 24, 48] {
        let u_orig = gen_canonical(len, 0x2000_usize.wrapping_add(len));
        let v_orig = gen_canonical(len, 0x2100_usize.wrapping_add(len));
        let (u_init, v_init) = if Addition::cmp_limbs(&u_orig, &v_orig).is_ge() {
            (u_orig, v_orig)
        } else {
            (v_orig, u_orig)
        };
        let mut u = ScratchBuffer::new();
        let mut v = ScratchBuffer::new();
        u.copy_from_limbs(&u_init);
        v.copy_from_limbs(&v_init);
        let mut matrix = HgcdMatrix::empty();

        assert!(Gcd::hgcd_block_matrix::<TestMulDispatch>(
            &mut u,
            &mut v,
            &mut matrix,
            &mut scratch,
            &mut workspace,
        ));
        assert!(Addition::cmp_limbs(&v, &v_init).is_lt());

        // Reconstruct u_init = m00 * u + m01 * v and v_init = m10 * u + m11 * v.
        let rec_u = Oracle::add_vecs(
            &Oracle::product(&matrix.m00, &u),
            &Oracle::product(&matrix.m01, &v),
        );
        let rec_v = Oracle::add_vecs(
            &Oracle::product(&matrix.m10, &u),
            &Oracle::product(&matrix.m11, &v),
        );
        assert_eq!(Oracle::trim(&rec_u), u_init.as_slice());
        assert_eq!(Oracle::trim(&rec_v), v_init.as_slice());

        // Verify |m00*m11 - m01*m10| == 1 with matching positive_det sign.
        let diag = Oracle::product(&matrix.m00, &matrix.m11);
        let anti = Oracle::product(&matrix.m01, &matrix.m10);
        if matrix.positive_det {
            assert_eq!(Oracle::trim(&Oracle::sub_vecs(&diag, &anti)), &[1]);
        } else {
            assert_eq!(Oracle::trim(&Oracle::sub_vecs(&anti, &diag)), &[1]);
        }
    }

    // Directly exercise HgcdMatrix::multiply_right on dense matrices >= STRASSEN threshold (4)
    // and sparse/small matrices < STRASSEN threshold.
    for entry_len in [2, 6, 10] {
        let mut lhs = HgcdMatrix::empty();
        lhs.m00.copy_from_limbs(&gen_canonical(
            entry_len,
            0x3001_usize.wrapping_add(entry_len),
        ));
        lhs.m01.copy_from_limbs(&gen_canonical(
            entry_len,
            0x3002_usize.wrapping_add(entry_len),
        ));
        lhs.m10.copy_from_limbs(&gen_canonical(
            entry_len,
            0x3003_usize.wrapping_add(entry_len),
        ));
        lhs.m11.copy_from_limbs(&gen_canonical(
            entry_len,
            0x3004_usize.wrapping_add(entry_len),
        ));
        lhs.positive_det = true;

        let mut rhs = HgcdMatrix::empty();
        rhs.m00.copy_from_limbs(&gen_canonical(
            entry_len,
            0x3011_usize.wrapping_add(entry_len),
        ));
        rhs.m01.copy_from_limbs(&gen_canonical(
            entry_len,
            0x3012_usize.wrapping_add(entry_len),
        ));
        rhs.m10.copy_from_limbs(&gen_canonical(
            entry_len,
            0x3013_usize.wrapping_add(entry_len),
        ));
        rhs.m11.copy_from_limbs(&gen_canonical(
            entry_len,
            0x3014_usize.wrapping_add(entry_len),
        ));
        rhs.positive_det = false;

        let exp00 = Oracle::add_vecs(
            &Oracle::product(&lhs.m00, &rhs.m00),
            &Oracle::product(&lhs.m01, &rhs.m10),
        );
        let exp01 = Oracle::add_vecs(
            &Oracle::product(&lhs.m00, &rhs.m01),
            &Oracle::product(&lhs.m01, &rhs.m11),
        );
        let exp10 = Oracle::add_vecs(
            &Oracle::product(&lhs.m10, &rhs.m00),
            &Oracle::product(&lhs.m11, &rhs.m10),
        );
        let exp11 = Oracle::add_vecs(
            &Oracle::product(&lhs.m10, &rhs.m01),
            &Oracle::product(&lhs.m11, &rhs.m11),
        );

        let mut next = HgcdMatrix::empty();
        let (mut t0, mut t1, mut t2, mut t3) = (
            ScratchBuffer::new(),
            ScratchBuffer::new(),
            ScratchBuffer::new(),
            ScratchBuffer::new(),
        );
        lhs.multiply_right::<TestMulDispatch>(
            &rhs,
            &mut next,
            [&mut t0, &mut t1, &mut t2, &mut t3],
            &mut scratch,
        );

        assert!(!lhs.positive_det);
        assert_eq!(lhs.m00.as_slice(), Oracle::trim(&exp00));
        assert_eq!(lhs.m01.as_slice(), Oracle::trim(&exp01));
        assert_eq!(lhs.m10.as_slice(), Oracle::trim(&exp10));
        assert_eq!(lhs.m11.as_slice(), Oracle::trim(&exp11));
    }

    // Verify sparse operands (zero low windows) through HGCD.
    let mut sparse_u = vec![0_usize; 32];
    sparse_u[31] = Limb::MAX;
    sparse_u[30] = 5;
    sparse_u[15] = 3;
    let mut sparse_v = vec![0_usize; 32];
    sparse_v[31] = Limb::MAX >> 1;
    sparse_v[29] = 11;
    sparse_v[14] = 9;
    let mut g_sparse = ScratchBuffer::new();
    Gcd::compute_half_gcd_into::<TestMulDispatch, true>(
        &sparse_u,
        &sparse_v,
        &mut g_sparse,
        &mut workspace,
    );
    assert_divides_both(&sparse_u, &sparse_v, &g_sparse);
    assert_eq!(
        g_sparse.as_slice(),
        oracle_gcd(&sparse_u, &sparse_v).as_slice()
    );

    // Also test a nontrivial multi-limb common factor preserved across HGCD.
    let common = gen_canonical(8, 0x4000);
    let m1: Vec<Limb> =
        Oracle::trim(&Oracle::product(&common, &gen_canonical(20, 0x4001))).to_vec();
    let m2: Vec<Limb> =
        Oracle::trim(&Oracle::product(&common, &gen_canonical(20, 0x4002))).to_vec();
    let mut g_common = ScratchBuffer::new();
    Gcd::gcd_into::<TestMulDispatch>(&m1, &m2, &mut g_common);
    assert_eq!(g_common.as_slice(), oracle_gcd(&m1, &m2).as_slice());
}

#[test]
fn scaled_add_propagates_a_full_limb_carry() {
    let rhs = [Limb::MAX];
    let scalar = Limb::MAX;
    let product = Oracle::product(&rhs, &[scalar]);
    for dst_seed in [&[Limb::MAX][..], &[0, Limb::MAX][..]] {
        let mut dst = ScratchBuffer::new();
        dst.copy_from_limbs(dst_seed);
        Gcd::add_scaled_assign_limbs(&mut dst, &rhs, scalar);
        let sum = Oracle::add_vecs(dst_seed, &product);
        let expected = Oracle::trim(&sum);
        assert_eq!(dst.as_slice(), expected);
    }
}
