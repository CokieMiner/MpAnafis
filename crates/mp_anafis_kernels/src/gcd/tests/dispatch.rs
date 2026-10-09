//! Test GCD dispatch profile with compact thresholds to exercise every tier
//! (Lehmer, wide Lehmer, branchless, HGCD, Bodrato-Strassen, extended HGCD,
//! and cofactor batching) deterministically.

use core::mem::swap;

use alloc::{vec, vec::Vec};

use core_anafis::Limb;

use crate::{
    add::Addition,
    div::{DivScratch, Division},
    gcd::GcdDispatch,
    scratch::{LimbSink, ScratchBuffer},
    tests::{Oracle, TestMulDispatch},
};

impl GcdDispatch for TestMulDispatch {
    const HGCD_CROSSOVER_THRESHOLD: usize = 10;
    const EXTENDED_HGCD_CROSSOVER_THRESHOLD: usize = 10;
    const HGCD_BLOCK_THRESHOLD: usize = 6;
    const HGCD_MATRIX_STRASSEN_THRESHOLD: usize = 4;
    const EXTENDED_GCD_WIDE_THRESHOLD: usize = 4;
    const EXTENDED_GCD_COFACTOR_BATCH_MIN_LIMBS: usize = 8;
    const EXTENDED_GCD_COFACTOR_BATCH_RATIO: usize = 2;
    const LEHMER_FUSED_UPDATE_MAX_LIMBS: usize = 7;
    const WIDE_LEHMER_THRESHOLD: usize = 8;
    const LEHMER_BRANCHLESS_THRESHOLD: usize = 12;
    const GCD_SCALAR_BLOCK_THRESHOLD: usize = 8;
}

/// Deterministic pseudo-random canonical limb vector of exact length `len`.
pub fn gen_canonical(len: usize, seed: usize) -> Vec<Limb> {
    let mut state = u64::try_from(seed).unwrap_or(0);
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "test generator narrows a pseudo-random u64 to native Limb on 16/32/64-bit targets"
        )]
        let mut word = (state ^ (state >> 17)) as Limb;
        if len.checked_sub(1) == Some(idx) && word == 0 {
            word = 1;
        }
        out.push(word);
    }
    out
}

/// Generates a Fibonacci-like pair `(F_{k+1}, F_k)` exercising long quotient-1 runs.
pub fn fibonacci_pair(steps: usize) -> (Vec<Limb>, Vec<Limb>) {
    let mut a = vec![1_usize];
    let mut b = vec![1_usize];
    for _ in 0..steps {
        let next = Oracle::add_vecs(&a, &b);
        b = a;
        a = next;
    }
    (Oracle::trim(&a).to_vec(), Oracle::trim(&b).to_vec())
}

/// Reference Euclidean GCD via division remainders for verifying all fast tiers.
pub fn oracle_gcd(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    let mut u = ScratchBuffer::new();
    let mut v = ScratchBuffer::new();
    let mut rem = ScratchBuffer::new();
    let mut scratch = DivScratch::default();
    u.copy_from_limbs(a);
    v.copy_from_limbs(b);
    while !v.is_empty() {
        Division::rem_into::<TestMulDispatch>(&u, &v, &mut rem, &mut scratch);
        swap(&mut u, &mut v);
        swap(&mut v, &mut rem);
    }
    u.as_slice().to_vec()
}

/// Checks `a % g == 0`, `b % g == 0`, and canonical normalization.
pub fn assert_divides_both(a: &[Limb], b: &[Limb], g: &[Limb]) {
    assert!(g.last().is_none_or(|&top| top != 0), "gcd not canonical");
    if a.is_empty() && b.is_empty() {
        assert_eq!(g, []);
        return;
    }
    assert_ne!(g, []);
    assert!(Division::is_divisible_by::<TestMulDispatch>(a, g));
    assert!(Division::is_divisible_by::<TestMulDispatch>(b, g));
    assert_eq!(Addition::normalized_len(g), g.len());
}
