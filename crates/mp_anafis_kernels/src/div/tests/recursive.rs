//! Recursive division tests: Burnikel-Ziegler, approximate/guarded, Newton, Karp-Markstein, and Mersenne wrapping.

#![expect(
    clippy::indexing_slicing,
    reason = "test fixtures index and slice fixed-length limb vectors with known bounds"
)]

use core::mem::MaybeUninit;

use alloc::{vec, vec::Vec};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::{
        DivScratch, Division, QuotientAccuracy, QuotientAndRemainder, QuotientOnly, RemainderOnly,
    },
    scratch::{LimbSink, ScratchBuffer},
    tests::{Oracle, TestMulDispatch},
};

use super::dispatch::{WrappedDivDispatch, assert_euclidean, gen_canonical};

#[test]
fn burnikel_ziegler_dense_unbalanced_and_sparse() {
    let mut scratch = DivScratch::default();
    let shapes = [
        (12, 12),
        (13, 12),
        (24, 12),
        (25, 12),
        (37, 13),
        (60, 19),
        (95, 29),
    ];
    for &(u_len, v_len) in &shapes {
        let u = gen_canonical(u_len, 0x1000_usize.wrapping_add(u_len.wrapping_mul(13)));
        let v = gen_canonical(v_len, 0x2000_usize.wrapping_add(v_len.wrapping_mul(17)));
        let mut q = ScratchBuffer::new();
        let mut r = ScratchBuffer::new();
        Division::burnikel_ziegler::<TestMulDispatch, true>(&u, &v, &mut q, &mut r, &mut scratch);
        assert_euclidean(&u, &v, q.as_limbs(), r.as_limbs());

        let mut q_only = ScratchBuffer::new();
        let mut r_unused = ScratchBuffer::new();
        Division::burnikel_ziegler::<TestMulDispatch, false>(
            &u,
            &v,
            &mut q_only,
            &mut r_unused,
            &mut scratch,
        );
        assert_eq!(q_only.as_limbs(), q.as_limbs());
    }

    // Sparse divisor with zero omitted blocks and sparse dividend (exercises zero-trimming in repair).
    let mut v_sparse = vec![0; 28];
    v_sparse[27] = 1_usize << (Limb::BITS - 2);
    v_sparse[26] = 3;
    let mut u_sparse = vec![0; 64];
    u_sparse[63] = Limb::MAX;
    u_sparse[30] = 7;
    let mut q = ScratchBuffer::new();
    let mut r = ScratchBuffer::new();
    Division::burnikel_ziegler::<TestMulDispatch, true>(
        &u_sparse,
        &v_sparse,
        &mut q,
        &mut r,
        &mut scratch,
    );
    assert_euclidean(&u_sparse, &v_sparse, q.as_limbs(), r.as_limbs());
}

#[test]
fn burnikel_approximate_bounds_and_guarded_quotient() {
    let mut scratch = DivScratch::default();
    let error_limit = usize::try_from(Limb::BITS)
        .expect("limb bits fit usize")
        .checked_mul(2)
        .expect("error bound fits");

    for (n, q_len) in [(6, 5), (13, 13), (20, 31), (25, 19)] {
        let mut v = gen_canonical(n, 0x3000_usize.wrapping_add(n));
        *v.last_mut().expect("nonempty") |= 1_usize << (Limb::BITS - 1);
        let q_true = gen_canonical(q_len, 0x4000_usize.wrapping_add(q_len));
        let prod = Oracle::product(&v, &q_true);
        let mut r_max = v.clone();
        let _ = Addition::propagate_borrow(&mut r_max, 1);

        for residue in [Vec::new(), r_max] {
            let u = Oracle::add_vecs(&prod, &residue);
            let mut window = vec![0; n + q_len];
            window[..u.len()].copy_from_slice(&u);
            let mut q_approx = vec![0; q_len];
            let mut work = vec![MaybeUninit::uninit(); n];
            let acc = Division::burnikel_div_approximate::<TestMulDispatch>(
                &mut window,
                &v,
                &mut q_approx,
                &mut work,
                &mut scratch.mul_scratch,
            );
            let q_trimmed = Oracle::trim(&q_approx);
            assert!(Oracle::cmp(q_trimmed, &q_true).is_ge());
            let upper = Oracle::add_vecs(&q_true, &[error_limit]);
            assert!(Oracle::cmp(q_trimmed, &upper).is_lt());
            if acc == QuotientAccuracy::Exact {
                assert_eq!(q_trimmed, Oracle::trim(&q_true));
            }
        }
    }

    // Guarded quotient across Burnikel and Newton thresholds, with split == 0 and split > 0.
    for (u_len, v_len, split) in [(32, 16, 0), (45, 22, 0), (40, 36, 30), (70, 36, 0)] {
        let u = gen_canonical(u_len, 0x5000_usize.wrapping_add(u_len));
        let v = gen_canonical(v_len, 0x6000_usize.wrapping_add(v_len));
        let mut q_ref = ScratchBuffer::new();
        let mut r_ref = ScratchBuffer::new();
        Division::burnikel_ziegler::<TestMulDispatch, true>(
            &u,
            &v,
            &mut q_ref,
            &mut r_ref,
            &mut scratch,
        );
        let mut q_guarded = ScratchBuffer::new();
        Division::guarded_quotient::<TestMulDispatch, false>(
            &u,
            &v,
            &mut q_guarded,
            split,
            &mut scratch,
        );
        assert_eq!(q_guarded.as_limbs(), q_ref.as_limbs());

        let exact_u = Oracle::trim(&Oracle::product(q_ref.as_limbs(), &v)).to_vec();
        if exact_u.len() == u.len() {
            let mut q_exact = ScratchBuffer::new();
            Division::guarded_quotient::<TestMulDispatch, true>(
                &exact_u,
                &v,
                &mut q_exact,
                split,
                &mut scratch,
            );
            assert_eq!(q_exact.as_limbs(), q_ref.as_limbs());
        }
    }
}

#[test]
fn newton_reciprocal_and_linear_and_wrapped_division() {
    let mut scratch = DivScratch::default();

    // Verify reciprocal contract: V * D <= B^(2n) < (V + 2) * D across basecase, linear, and Mersenne.
    for n in [1, 2, 3, 6, 7, 13, 24, 35] {
        let mut den = gen_canonical(n, 0x7000_usize.wrapping_add(n));
        *den.last_mut().expect("nonempty") |= 1_usize << (Limb::BITS - 1);

        let v_lin = Division::newton_reciprocal::<TestMulDispatch>(&den, &mut scratch);
        let v_wrap = Division::newton_reciprocal::<WrappedDivDispatch>(&den, &mut scratch);
        for v_rec in [&v_lin, &v_wrap] {
            assert_eq!(v_rec.len(), n + 1);
            assert_eq!(v_rec.last(), Some(&1));
            let mut b2n = vec![0; 2 * n + 1];
            b2n[2 * n] = 1;
            let vd = Oracle::product(v_rec.as_limbs(), &den);
            assert!(Oracle::cmp(&vd, &b2n).is_le(), "V*D must not exceed B^(2n)");
            let v_plus_2 = Oracle::add_vecs(v_rec.as_limbs(), &[2]);
            let v2d = Oracle::product(&v_plus_2, &den);
            assert!(
                Oracle::cmp(&b2n, &v2d).is_lt(),
                "B^(2n) must be strictly below (V+2)*D"
            );
        }
    }

    // Exercise Newton QuotientAndRemainder, QuotientOnly, QuotientOnly<true>, RemainderOnly,
    // and Karp-Markstein (q in (n/3, n/2]) under both linear and Mersenne-wrapped dispatch.
    let shapes = [
        (36, 36),
        (48, 36),
        (52, 36), // triggers Karp-Markstein (q = 16 in (12, 18])
        (72, 36),
        (110, 36),
        (70, 50), // triggers Karp-Markstein (q = 20 in (16, 25])
    ];
    for &(u_len, v_len) in &shapes {
        let u = gen_canonical(
            u_len,
            0x8000_usize
                .wrapping_add(u_len.wrapping_mul(29))
                .wrapping_add(v_len),
        );
        let v = gen_canonical(v_len, 0x9000_usize.wrapping_add(v_len.wrapping_mul(31)));

        let mut q_lin = ScratchBuffer::new();
        let mut r_lin = ScratchBuffer::new();
        Division::newton::<QuotientAndRemainder, TestMulDispatch>(
            &u,
            &v,
            &mut q_lin,
            &mut r_lin,
            &mut scratch,
        );
        assert_euclidean(&u, &v, q_lin.as_limbs(), r_lin.as_limbs());

        let mut q_wrap = ScratchBuffer::new();
        let mut r_wrap = ScratchBuffer::new();
        Division::newton::<QuotientAndRemainder, WrappedDivDispatch>(
            &u,
            &v,
            &mut q_wrap,
            &mut r_wrap,
            &mut scratch,
        );
        assert_eq!(q_wrap.as_limbs(), q_lin.as_limbs());
        assert_eq!(r_wrap.as_limbs(), r_lin.as_limbs());

        let mut q_only = ScratchBuffer::new();
        let mut r_dummy = ScratchBuffer::new();
        Division::newton::<QuotientOnly, WrappedDivDispatch>(
            &u,
            &v,
            &mut q_only,
            &mut r_dummy,
            &mut scratch,
        );
        assert_eq!(q_only.as_limbs(), q_lin.as_limbs());

        let mut q_dummy = ScratchBuffer::new();
        let mut r_only = ScratchBuffer::new();
        Division::newton::<RemainderOnly, WrappedDivDispatch>(
            &u,
            &v,
            &mut q_dummy,
            &mut r_only,
            &mut scratch,
        );
        assert_eq!(r_only.as_limbs(), r_lin.as_limbs());

        // Exact multiple through QuotientOnly<true> (exercises newton_exact_correction + cyclic zero).
        let exact_u = Oracle::trim(&Oracle::product(q_lin.as_limbs(), &v)).to_vec();
        if exact_u.len() >= v.len() {
            let mut q_exact = ScratchBuffer::new();
            Division::newton::<QuotientOnly<true>, WrappedDivDispatch>(
                &exact_u,
                &v,
                &mut q_exact,
                &mut r_dummy,
                &mut scratch,
            );
            assert_eq!(q_exact.as_limbs(), q_lin.as_limbs());

            let mut r_exact = ScratchBuffer::new();
            Division::newton::<RemainderOnly, WrappedDivDispatch>(
                &exact_u,
                &v,
                &mut q_dummy,
                &mut r_exact,
                &mut scratch,
            );
            assert!(r_exact.is_empty());
        }
    }
}
