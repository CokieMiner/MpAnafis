//! Crossover, scratch, initialization, and fallback tests for [`MpDispatch`] and NTT.

#![cfg(not(target_pointer_width = "16"))]

use core::mem::MaybeUninit;

use alloc::{vec, vec::Vec};

use core_anafis::{Limb, Sequential};
use mp_anafis_kernels::{MulDispatch, MulScratch, Schoolbook, TierCeiling};

use super::{MpDispatch, MulPlan, NttBridge, SquarePlan};

fn pattern_limbs(len: usize, seed: u64) -> Vec<Limb> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(len);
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
        out.push(limb);
    }
    out
}

fn reference_mul(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    let out_len = a.len().saturating_add(b.len());
    let mut dst = vec![0; out_len];
    let scratch_len = MpDispatch::mul_scratch_len(a.len(), b.len(), TierCeiling::Toom6, 1)
        .expect("Toom6 scratch must fit usize");
    let mut scratch = vec![0; scratch_len];
    MpDispatch::mul_with_executor(
        &mut dst,
        a,
        b,
        &mut scratch,
        TierCeiling::Toom6,
        &Sequential::new(),
    );
    dst
}

fn reference_sqr(a: &[Limb]) -> Vec<Limb> {
    let out_len = a.len().saturating_mul(2);
    let mut dst = vec![0; out_len];
    let scratch_len = MpDispatch::sqr_scratch_len(a.len(), TierCeiling::Toom6, 1)
        .expect("Toom6 square scratch must fit usize");
    let mut scratch = vec![0; scratch_len];
    MpDispatch::sqr_with_executor(
        &mut dst,
        a,
        &mut scratch,
        TierCeiling::Toom6,
        &Sequential::new(),
    );
    dst
}

#[test]
fn ntt_mul_and_sqr_crossover_selection_and_ceilings() {
    let mul_t = NttBridge::mul_threshold();
    let sqr_t = NttBridge::sqr_threshold();
    assert!(mul_t > 0, "default non-16-bit target must enable NTT mul");
    assert!(sqr_t > 0, "default non-16-bit target must enable NTT sqr");

    // Below, at, and above balanced multiplication crossover.
    assert_ne!(
        MpDispatch::select_mul(
            mul_t.saturating_sub(1),
            mul_t.saturating_sub(1),
            TierCeiling::Full
        ),
        MulPlan::Ntt,
        "below balanced NTT crossover must stay on conventional ladder"
    );
    assert_eq!(
        MpDispatch::select_mul(mul_t, mul_t, TierCeiling::Full),
        MulPlan::Ntt,
        "at balanced NTT crossover must select NTT"
    );
    assert_eq!(
        MpDispatch::select_mul(
            mul_t.saturating_add(37),
            mul_t.saturating_add(37),
            TierCeiling::Full
        ),
        MulPlan::Ntt,
        "above balanced NTT crossover must select NTT"
    );
    assert_eq!(
        MpDispatch::select_mul(3_000, 3_000, TierCeiling::Full),
        MulPlan::Ntt,
        "NTT must stay primary above fallback SSA_THRESHOLD"
    );
    assert_eq!(
        MpDispatch::select_sqr(3_000, TierCeiling::Full),
        SquarePlan::Ntt,
        "NTT squaring must stay primary above fallback SQR_SSA_THRESHOLD"
    );

    // Transform hooks distinguish NTT from SSA.
    assert!(
        MpDispatch::mul_is_transform(mul_t, mul_t),
        "NTT must report as a transform tier"
    );
    assert!(
        !MpDispatch::mul_uses_ssa(mul_t, mul_t),
        "NTT must not report as SSA (keeps HGCD two-by-one SSA-only)"
    );
    assert!(
        MpDispatch::mul_reaches_widest_tier(mul_t, mul_t),
        "NTT must report as reaching widest tier"
    );

    // Lower ceilings must never select NTT.
    for ceiling in [
        TierCeiling::Karatsuba,
        TierCeiling::Toom3,
        TierCeiling::Toom4,
        TierCeiling::Toom6,
    ] {
        assert_ne!(
            MpDispatch::select_mul(mul_t.saturating_mul(2), mul_t.saturating_mul(2), ceiling),
            MulPlan::Ntt,
            "lower ceiling {ceiling:?} must exclude NTT multiplication"
        );
        assert_ne!(
            MpDispatch::select_sqr(sqr_t.saturating_mul(2), ceiling),
            SquarePlan::Ntt,
            "lower ceiling {ceiling:?} must exclude NTT squaring"
        );
    }

    // Unbalanced admission: very thin operand stays on Lopsided, medium-thin enters NTT.
    let thin = (mul_t >> 1).saturating_sub(1).max(18);
    if thin < mul_t >> 1 {
        assert_eq!(
            MpDispatch::select_mul(mul_t.saturating_mul(8), thin, TierCeiling::Full),
            MulPlan::Lopsided,
            "operand thinner than half NTT crossover must stay on Lopsided"
        );
    }
    let medium_thin = (mul_t >> 1).max(18);
    assert_eq!(
        MpDispatch::select_mul(mul_t.saturating_mul(4), medium_thin, TierCeiling::Full),
        MulPlan::Ntt,
        "unbalanced operand at or above half NTT crossover with sufficient sum must enter NTT"
    );

    // Below, at, and above squaring crossover.
    assert_ne!(
        MpDispatch::select_sqr(sqr_t.saturating_sub(1), TierCeiling::Full),
        SquarePlan::Ntt,
        "below NTT squaring crossover must stay on conventional ladder"
    );
    assert_eq!(
        MpDispatch::select_sqr(sqr_t, TierCeiling::Full),
        SquarePlan::Ntt,
        "at NTT squaring crossover must select NTT"
    );
    assert!(
        MpDispatch::sqr_is_transform(sqr_t),
        "NTT square must report as transform tier"
    );
    assert!(
        NttBridge::product_work(mul_t, mul_t) > 0 && NttBridge::square_work(sqr_t) > 0,
        "NTT structural work estimates must be positive"
    );
}

#[test]
fn ntt_matches_reference_across_balanced_unbalanced_and_squaring_shapes() {
    let mul_t = NttBridge::mul_threshold();
    let sqr_t = NttBridge::sqr_threshold();
    let half_t = (mul_t >> 1).max(18);

    let shapes = [
        (mul_t.saturating_sub(1), mul_t.saturating_sub(1)),
        (mul_t, mul_t),
        (mul_t.saturating_add(1), mul_t.saturating_add(1)),
        (mul_t.saturating_add(137), mul_t.saturating_add(89)),
        (mul_t.saturating_mul(3), half_t),
        (half_t, mul_t.saturating_mul(5)),
        (
            mul_t.saturating_mul(4).saturating_add(13),
            mul_t.saturating_add(7),
        ),
    ];

    for (index, &(len_a, len_b)) in shapes.iter().enumerate() {
        let seed_a = u64::try_from(index)
            .unwrap_or(0)
            .wrapping_mul(17)
            .wrapping_add(3);
        let seed_b = seed_a.wrapping_add(97);
        let a = pattern_limbs(len_a, seed_a);
        let b = pattern_limbs(len_b, seed_b);
        let expected = reference_mul(&a, &b);

        // Initialized `&mut [Limb]` destination with guard suffix preservation.
        let out_len = len_a.saturating_add(len_b);
        let sentinel: Limb = 0xA5A5;
        let mut dst = vec![Limb::MAX; out_len.saturating_add(3)];
        for slot in dst.iter_mut().skip(out_len) {
            *slot = sentinel;
        }
        let scratch_len = MpDispatch::mul_scratch_len_default(len_a, len_b, TierCeiling::Full)
            .expect("production scratch must fit");
        let mut scratch = vec![Limb::MAX; scratch_len];
        MpDispatch::mul(&mut dst, &a, &b, &mut scratch, TierCeiling::Full);
        assert_eq!(
            dst.get(..out_len),
            Some(expected.as_slice()),
            "NTT product mismatch for shape ({len_a}, {len_b})"
        );
        if MpDispatch::select_mul(len_a, len_b, TierCeiling::Full) == MulPlan::Ntt {
            assert!(
                dst.get(out_len..)
                    .is_some_and(|guard| guard.iter().all(|&v| v == sentinel)),
                "NTT product must preserve destination guard suffix for shape ({len_a}, {len_b})"
            );
        }

        // Uninitialized `&mut [MaybeUninit<Limb>]` output path (`O::IS_INITIALIZED == false`).
        let mut uninit = vec![MaybeUninit::new(Limb::MAX); out_len];
        let mut pool = MulScratch::default();
        #[expect(
            unsafe_code,
            reason = "test verifies LimbOutput::IS_INITIALIZED == false path through mul_nonempty_distinct_into_uninit"
        )]
        // SAFETY: `a` and `b` are nonempty, disjoint from `uninit`, and `uninit.len() == a.len() + b.len()`.
        let initialized = unsafe {
            MpDispatch::mul_nonempty_distinct_into_uninit(&a, &b, &mut uninit, &mut pool)
        };
        assert_eq!(
            initialized,
            expected.as_slice(),
            "MaybeUninit NTT product mismatch for shape ({len_a}, {len_b})"
        );
    }

    for &len in &[
        sqr_t.saturating_sub(1),
        sqr_t,
        sqr_t.saturating_add(1),
        sqr_t.saturating_mul(2).saturating_add(19),
    ] {
        let a = pattern_limbs(len, 0x1234_5678);
        let expected = reference_sqr(&a);
        let sq_len = len.saturating_mul(2);
        let mut dst = vec![Limb::MAX; sq_len.saturating_add(2)];
        let scratch_len = MpDispatch::sqr_scratch_len_default(len, TierCeiling::Full)
            .expect("production square scratch must fit");
        let mut scratch = vec![Limb::MAX; scratch_len];
        MpDispatch::sqr(&mut dst, &a, &mut scratch, TierCeiling::Full);
        assert_eq!(
            dst.get(..sq_len),
            Some(expected.as_slice()),
            "NTT square mismatch for len {len}"
        );
        assert!(
            dst.get(sq_len..)
                .is_some_and(|guard| guard.iter().all(|&v| v == 0)),
            "sqr_with_executor must zero destination guard suffix for len {len}"
        );
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "A 65,537-limb product and its schoolbook oracle exceed the interpreter test budget"
)]
fn ntt_oversized_stateless_path_matches_schoolbook_block() {
    // Exceeds the 65,536-limb TLS MulWorkspace ceiling to exercise stateless MulPlan::mul.
    let long_len = 65_537_usize;
    let short_len = NttBridge::mul_threshold().max(192);
    let a = pattern_limbs(long_len, 0xCAFE_BABE);
    let b = pattern_limbs(short_len, 0xDEAD_BEEF);

    let out_len = long_len.saturating_add(short_len);
    let scratch_len = MpDispatch::mul_scratch_len_default(long_len, short_len, TierCeiling::Full)
        .expect("stateless NTT scratch must fit");
    assert!(
        scratch_len > 0,
        "operands above TLS workspace ceiling must request positive stateless scratch"
    );
    let mut actual = vec![0; out_len];
    let mut scratch = vec![Limb::MAX; scratch_len];
    MpDispatch::mul(&mut actual, &a, &b, &mut scratch, TierCeiling::Full);

    let mut expected = vec![0; out_len];
    Schoolbook::mul(&mut expected, &a, &b);
    assert_eq!(
        actual, expected,
        "stateless NTT product above workspace ceiling must match schoolbook"
    );
}
