//! Test dispatch profile and pure-slice modular arithmetic helpers.

use alloc::{vec, vec::Vec};

use core_anafis::{LIMB_BITS, Limb};

use crate::{
    add::Addition,
    div::{DivScratch, Division},
    modular::ModularDispatch,
    mul::{MulDispatch, MulScratch},
    scratch::ScratchBuffer,
    tests::{Oracle, TestMulDispatch},
};

impl ModularDispatch for TestMulDispatch {
    const MONTGOMERY_POW_MOD_THRESHOLD: usize = 64;
    const MONTGOMERY_CIOS_MAX_LIMBS: usize = 32;
}

/// Returns `2^bits` as a canonical little-endian limb vector.
pub fn power_of_two(bits: usize) -> Vec<Limb> {
    let limb_idx = bits.div_euclid(LIMB_BITS);
    let bit_idx = bits.rem_euclid(LIMB_BITS);
    let mut limbs = vec![0; limb_idx.checked_add(1).expect("test shift fits usize")];
    if let Some(slot) = limbs.get_mut(limb_idx) {
        *slot = 1_usize << bit_idx;
    }
    limbs
}

/// Returns `a + b` canonically.
pub fn add_vecs(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    Oracle::trim(&Oracle::add_vecs(a, b)).to_vec()
}

/// Returns `a - b` canonically (`a >= b`).
pub fn sub_vecs(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    let mut out = ScratchBuffer::new();
    let underflow = Addition::sub_limbs_into(a, b, &mut out);
    assert!(!underflow, "test subtraction requires a >= b");
    out.as_slice().to_vec()
}

/// Returns `a * b` canonically using the test dispatch.
pub fn mul_vecs(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    let mut out = ScratchBuffer::new();
    let mut scratch = MulScratch::default();
    TestMulDispatch::mul_into_sink(a, b, &mut out, &mut scratch);
    out.as_slice().to_vec()
}

/// Returns `(a / b, a % b)` canonically.
pub fn div_rem_vecs(a: &[Limb], b: &[Limb]) -> (Vec<Limb>, Vec<Limb>) {
    let mut q = ScratchBuffer::new();
    let mut r = ScratchBuffer::new();
    Division::div_rem_into::<TestMulDispatch>(a, b, &mut q, &mut r, &mut DivScratch::default());
    (q.as_slice().to_vec(), r.as_slice().to_vec())
}

/// Returns `a % b` canonically.
pub fn rem_vecs(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    let mut r = ScratchBuffer::new();
    Division::rem_into::<TestMulDispatch>(a, b, &mut r, &mut DivScratch::default());
    r.as_slice().to_vec()
}

/// Returns `a << (limbs * LIMB_BITS)` canonically.
pub fn shl_limbs(a: &[Limb], limbs: usize) -> Vec<Limb> {
    if a.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0; limbs];
    out.extend_from_slice(a);
    out
}

/// Returns `a >> 1` canonically.
pub fn shr_1(a: &[Limb]) -> Vec<Limb> {
    let mut out = a.to_vec();
    let mut carry = 0_usize;
    for limb in out.iter_mut().rev() {
        let next_carry = *limb & 1;
        *limb = (*limb >> 1) | (carry << (LIMB_BITS - 1));
        carry = next_carry;
    }
    Oracle::trim(&out).to_vec()
}

/// Independent binary right-to-left modular exponentiation oracle.
pub fn binary_pow_mod_oracle(base: &[Limb], exponent: &[Limb], modulus: &[Limb]) -> Vec<Limb> {
    if modulus == [1] {
        return Vec::new();
    }
    let mut power = rem_vecs(base, modulus);
    let mut remaining = exponent.to_vec();
    let mut result = vec![1_usize];
    while !remaining.is_empty() {
        if (remaining.first().copied().unwrap_or(0) & 1) != 0 {
            let prod = mul_vecs(&result, &power);
            result = rem_vecs(&prod, modulus);
        }
        remaining = shr_1(&remaining);
        if !remaining.is_empty() {
            let sq = mul_vecs(&power, &power);
            power = rem_vecs(&sq, modulus);
        }
    }
    result
}
