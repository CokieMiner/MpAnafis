//! Fermat negation and halving using ordinary multi-limb integer arithmetic.

#![expect(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "Nonempty bounded data spans retain an extra limb for each ordinary integer oracle"
)]

use alloc::{vec, vec::Vec};

use core_anafis::Limb;

use super::SsaRing;

pub fn oracle_add_mod(lhs: &[Limb], rhs: &[Limb], mod_bits: usize) -> Vec<Limb> {
    let cl = SsaRing::coeff_limbs(mod_bits).get();
    let mut result = vec![0; cl];
    let mut carry = 0_u128;
    for ((result_limb, lhs_limb), rhs_limb) in result.iter_mut().zip(lhs).zip(rhs) {
        let sum = u128::try_from(*lhs_limb)
            .expect("limb fits u128")
            .wrapping_add(u128::try_from(*rhs_limb).expect("limb fits u128"))
            .wrapping_add(carry);
        *result_limb = Limb::try_from(sum & u128::try_from(Limb::MAX).expect("limb fits u128"))
            .expect("masked digit fits one limb");
        carry = sum >> Limb::BITS;
    }
    assert_eq!(
        carry, 0,
        "the fixed oracle slot must hold a sum of residues"
    );
    let guard = result.last().copied().expect("complete guard");
    let data_nonzero = result
        .get(..cl.wrapping_sub(1))
        .expect("complete data")
        .iter()
        .any(|limb| *limb != 0);
    if guard > 1 || (guard == 1 && data_nonzero) {
        let mut borrow = false;
        for (index, limb) in result.iter_mut().enumerate() {
            let modulus_limb = Limb::from(index == 0 || index == cl.wrapping_sub(1));
            let (after_modulus, modulus_borrow) = limb.overflowing_sub(modulus_limb);
            let (after_borrow, incoming_borrow) = after_modulus.overflowing_sub(Limb::from(borrow));
            *limb = after_borrow;
            borrow = modulus_borrow || incoming_borrow;
        }
        assert!(!borrow, "the oracle residue subtraction must not underflow");
    }
    result
}

pub fn oracle_shift(value: &[Limb], shift: usize, mod_bits: usize) -> Vec<Limb> {
    let period = mod_bits.wrapping_mul(2);
    let reduced_shift = shift.rem_euclid(period);
    let mut result = value.to_vec();
    for _ in 0..reduced_shift {
        result = oracle_add_mod(&result, &result, mod_bits);
    }
    result
}

pub fn oracle_negation(data: &[Limb], guard: Limb) -> Vec<Limb> {
    let ml = data.len();
    // q+guard-L is positive. A one-bit guard requires at most one
    // modulus subtraction to obtain the canonical ring residue.
    let mut result = vec![0; ml + 1];
    result[0] = 1 + guard;
    result[ml] = 1;
    let mut borrow = false;
    for (index, digit) in result.iter_mut().enumerate() {
        let source = data.get(index).copied().unwrap_or(0);
        let (difference, first) = digit.overflowing_sub(source);
        let (value, second) = difference.overflowing_sub(Limb::from(borrow));
        *digit = value;
        borrow = first || second;
    }
    assert!(!borrow, "q+guard bounds the unsigned data value");
    if result[ml] != 0 && result[..ml].iter().any(|&limb| limb != 0) {
        let mut correction_borrow = false;
        for (index, digit) in result.iter_mut().enumerate() {
            let modulus_digit = Limb::from(index == 0 || index == ml);
            let (difference, first) = digit.overflowing_sub(modulus_digit);
            let (value, second) = difference.overflowing_sub(Limb::from(correction_borrow));
            *digit = value;
            correction_borrow = first || second;
        }
        assert!(!correction_borrow);
    }
    result
}

pub fn oracle_half(canonical: &[Limb]) -> Vec<Limb> {
    let ml = canonical.len() - 1;
    let mut integer = canonical.to_vec();
    // Odd x uses (x+p)/2 as an ordinary integer; 2p-1 fits the guard.
    if integer[0] & 1 != 0 {
        let mut carry = false;
        for (index, limb) in integer.iter_mut().enumerate() {
            let (sum, first) = limb.overflowing_add(Limb::from(index == 0 || index == ml));
            let (value, second) = sum.overflowing_add(Limb::from(carry));
            *limb = value;
            carry = first || second;
        }
        assert!(!carry);
    }
    let mut incoming = 0;
    for limb in integer.iter_mut().rev() {
        let next = *limb << (Limb::BITS - 1);
        *limb = (*limb >> 1) | incoming;
        incoming = next;
    }
    assert_eq!(incoming, 0, "the ordinary integer dividend is even");
    integer
}
