//! Test dispatch and reference helpers for radix conversion tests.

use alloc::{vec, vec::Vec};

use core_anafis::{LIMB_BITS, LIMB_BYTES, Limb};

use crate::{
    add::Addition,
    convert::ConvertDispatch,
    mul::{MulDispatch, MulScratch},
    scratch::ScratchBuffer,
    tests::TestMulDispatch,
};

impl ConvertDispatch for TestMulDispatch {
    const RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD: usize = 8;
    const RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD: usize = 16;
    const RADIX_PARSE_SMALL_RECURSIVE_THRESHOLD: usize = 16;
    const RADIX_PARSE_LARGE_RECURSIVE_THRESHOLD: usize = 16;
    const RADIX_PARSE_LEAF_CHUNKS: usize = 4;
}

pub fn max_for_bits(bits: usize) -> Vec<Limb> {
    if bits == 0 {
        return vec![];
    }
    let full = bits.div_euclid(LIMB_BITS);
    let rem = bits.rem_euclid(LIMB_BITS);
    let mut out = vec![Limb::MAX; full];
    if rem != 0 {
        out.push((1_usize << rem).checked_sub(1).expect("positive shift"));
    }
    out
}

pub fn power_of_two(bits: usize) -> Vec<Limb> {
    let words = bits.div_euclid(LIMB_BITS);
    let bit = bits.rem_euclid(LIMB_BITS);
    let mut out = vec![0; words.checked_add(1).expect("bounded limbs")];
    *out.last_mut().expect("nonempty") = 1_usize << bit;
    out
}

pub fn from_le_bytes(bytes: &[u8]) -> Vec<Limb> {
    let mut out = Vec::with_capacity(bytes.len().div_ceil(LIMB_BYTES));
    for chunk in bytes.chunks(LIMB_BYTES) {
        let mut limb = 0_usize;
        for (i, &byte) in chunk.iter().enumerate() {
            limb |= usize::from(byte) << i.checked_mul(8).expect("bounded byte shift");
        }
        out.push(limb);
    }
    while out.last() == Some(&0) {
        let _ = out.pop();
    }
    out
}

pub fn to_u128(limbs: &[Limb]) -> Option<u128> {
    let mut acc = 0_u128;
    for (i, &limb) in limbs.iter().enumerate() {
        let shift = i.checked_mul(LIMB_BITS)?;
        if shift >= 128 {
            return None;
        }
        acc |= u128::try_from(limb).ok()? << shift;
    }
    Some(acc)
}

pub fn add_vecs(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    let mut out = ScratchBuffer::new();
    Addition::add_limbs_into(a, b, &mut out);
    out.as_slice().to_vec()
}

pub fn sub_vecs(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    let mut out = ScratchBuffer::new();
    let underflow = Addition::sub_limbs_into(a, b, &mut out);
    assert!(!underflow, "ordered subtraction required");
    out.as_slice().to_vec()
}

pub fn mul_vecs(a: &[Limb], b: &[Limb]) -> Vec<Limb> {
    let mut out = ScratchBuffer::new();
    TestMulDispatch::mul_into_sink(a, b, &mut out, &mut MulScratch::default());
    out.as_slice().to_vec()
}

pub fn pow_limb(base: Limb, exp: u32) -> Vec<Limb> {
    let mut acc = vec![1_usize];
    let mut factor = vec![base];
    let mut e = exp;
    while e != 0 {
        if (e & 1) != 0 {
            acc = mul_vecs(&acc, &factor);
        }
        e >>= 1;
        if e != 0 {
            factor = mul_vecs(&factor, &factor);
        }
    }
    acc
}
