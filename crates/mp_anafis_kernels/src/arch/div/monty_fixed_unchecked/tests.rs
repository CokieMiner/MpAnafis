//! Exactness tests for fixed-width (`N = 2, 3, 4`) Montgomery multiplication and squaring.

#![expect(
    unsafe_code,
    reason = "Tests verify selected fixed-width Montgomery kernels against exact schoolbook+REDC reference"
)]

use core::cmp::Ordering;

use alloc::vec;

use core_anafis::Limb;
use proptest::prelude::*;

use crate::{
    add::Addition,
    div::Division,
    mul::{MulDispatch, MulScratch},
    scratch::ScratchBuffer,
    tests::TestMulDispatch,
};

use super::MontyFixed;

fn reference_monty_mul<const N: usize>(
    a: &[Limb; N],
    b: &[Limb; N],
    modulus: &[Limb; N],
) -> [Limb; N] {
    let m_inv = Division::modular_inverse_limb(*modulus.first().expect("nonempty")).wrapping_neg();
    let mut prod = ScratchBuffer::new();
    let a_trim = trim_prefix(a);
    let b_trim = trim_prefix(b);
    TestMulDispatch::mul_into_sink(a_trim, b_trim, &mut prod, &mut MulScratch::default());
    let mut work = vec![0_usize; N.checked_mul(2).expect("bounded")];
    for (dst, &src) in work.iter_mut().zip(prod.as_slice()) {
        *dst = src;
    }
    let mut pending = false;
    for row in 0..N {
        let coeff = work
            .get(row)
            .copied()
            .expect("in bounds")
            .wrapping_mul(m_inv);
        let mut carry = 0_usize;
        for (col, &mj) in modulus.iter().enumerate() {
            let idx = row.checked_add(col).expect("bounded");
            let slot = work.get_mut(idx).expect("in bounds");
            let (digit, next) = coeff.carrying_mul_add(mj, *slot, carry);
            *slot = digit;
            carry = next;
        }
        let top = work
            .get_mut(row.checked_add(N).expect("bounded"))
            .expect("in bounds");
        let (sum, ov) = top.carrying_add(carry, pending);
        *top = sum;
        pending = ov;
    }
    let high = work.get_mut(N..).expect("high half");
    if pending || Addition::cmp_limbs(high, modulus) != Ordering::Less {
        let _ = Addition::sub_slice_in_place(high, modulus);
    }
    let mut out = [0_usize; N];
    out.copy_from_slice(high);
    out
}

fn trim_prefix(limbs: &[Limb]) -> &[Limb] {
    let mut active = limbs;
    while let Some((&0, rest)) = active.split_last() {
        active = rest;
    }
    active
}

fn reduce_mod<const N: usize>(mut x: [Limb; N], m: &[Limb; N]) -> [Limb; N] {
    if Addition::cmp_limbs(&x, m) != Ordering::Less {
        let _ = Addition::sub_slice_in_place(&mut x, m);
    }
    x
}

#[test]
fn extremal_moduli_including_all_ones_match_reference() {
    let m2s = [
        [1, 1],
        [Limb::MAX, Limb::MAX],
        [3, 1_usize << (Limb::BITS - 1)],
        [Limb::MAX, 1_usize << (Limb::BITS - 1)],
    ];
    for m in m2s {
        let m_inv = Division::modular_inverse_limb(m[0]).wrapping_neg();
        let vals = [
            [0, 0],
            [1, 0],
            [Limb::MAX, Limb::MAX],
            reduce_mod([Limb::MAX, Limb::MAX], &m),
            [m[0].wrapping_sub(1), m[1]],
        ];
        for a in vals {
            // Test squaring whenever `a < m` (so `a^2 < m * R`).
            if Addition::cmp_limbs(&a, &m) == Ordering::Less {
                // SAFETY: `m` is odd and `a < m` implies `a^2 < m * R`.
                let got_sqr = unsafe { MontyFixed::sqr_2_unchecked(&a, &m, m_inv) };
                assert_eq!(got_sqr, reference_monty_mul(&a, &a, &m));
            }
            for b in vals {
                if Addition::cmp_limbs(&b, &m) == Ordering::Less {
                    // `a < R` and `b < m` proves `a * b < m * R` (including encoding `a >= m`!).
                    // SAFETY: `m` is odd and `a * b < m * R`.
                    let got = unsafe { MontyFixed::mul_2_unchecked(&a, &b, &m, m_inv) };
                    assert_eq!(got, reference_monty_mul(&a, &b, &m));
                }
            }
        }
    }

    let m3s = [
        [1, 0, 1],
        [Limb::MAX, Limb::MAX, Limb::MAX],
        [3, 0, 1_usize << (Limb::BITS - 1)],
    ];
    for m in m3s {
        let m_inv = Division::modular_inverse_limb(m[0]).wrapping_neg();
        let vals = [
            [0, 0, 0],
            [1, 0, 0],
            [Limb::MAX, Limb::MAX, Limb::MAX],
            reduce_mod([Limb::MAX, Limb::MAX, Limb::MAX], &m),
            [m[0].wrapping_sub(1), m[1], m[2]],
        ];
        for a in vals {
            if Addition::cmp_limbs(&a, &m) == Ordering::Less {
                // SAFETY: `m` is odd and `a < m` implies `a^2 < m * R`.
                let got_sqr = unsafe { MontyFixed::sqr_3_unchecked(&a, &m, m_inv) };
                assert_eq!(got_sqr, reference_monty_mul(&a, &a, &m));
            }
            for b in vals {
                if Addition::cmp_limbs(&b, &m) == Ordering::Less {
                    // SAFETY: `m` is odd and `a * b < m * R`.
                    let got = unsafe { MontyFixed::mul_3_unchecked(&a, &b, &m, m_inv) };
                    assert_eq!(got, reference_monty_mul(&a, &b, &m));
                }
            }
        }
    }

    let m4s = [
        [1, 0, 0, 1],
        [Limb::MAX, Limb::MAX, Limb::MAX, Limb::MAX],
        [Limb::MAX, 0, Limb::MAX, 1_usize << (Limb::BITS - 1)],
        [3, Limb::MAX, Limb::MAX, Limb::MAX],
    ];
    for m in m4s {
        let m_inv = Division::modular_inverse_limb(m[0]).wrapping_neg();
        let vals = [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [Limb::MAX, Limb::MAX, Limb::MAX, Limb::MAX],
            reduce_mod([Limb::MAX, Limb::MAX, Limb::MAX, Limb::MAX], &m),
            [m[0].wrapping_sub(1), m[1], m[2], m[3]],
        ];
        for a in vals {
            if Addition::cmp_limbs(&a, &m) == Ordering::Less {
                // SAFETY: `m` is odd and `a < m` implies `a^2 < m * R`.
                let got_sqr = unsafe { MontyFixed::sqr_4_unchecked(&a, &m, m_inv) };
                assert_eq!(got_sqr, reference_monty_mul(&a, &a, &m));
            }
            for b in vals {
                if Addition::cmp_limbs(&b, &m) == Ordering::Less {
                    // SAFETY: `m` is odd and `a * b < m * R`.
                    let got = unsafe { MontyFixed::mul_4_unchecked(&a, &b, &m, m_inv) };
                    assert_eq!(got, reference_monty_mul(&a, &b, &m));
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 8 } else { 256 }))]

    #[test]
    fn random_fixed_2_3_4_mul_and_sqr_match_reference(
        mut m2 in any::<[Limb; 2]>(),
        a2 in any::<[Limb; 2]>(),
        b2_raw in any::<[Limb; 2]>(),
        mut m3 in any::<[Limb; 3]>(),
        a3 in any::<[Limb; 3]>(),
        b3_raw in any::<[Limb; 3]>(),
        mut m4 in any::<[Limb; 4]>(),
        a4 in any::<[Limb; 4]>(),
        b4_raw in any::<[Limb; 4]>(),
    ) {
        m2[0] |= 1;
        m2[1] |= 1;
        let b2 = reduce_mod(b2_raw, &m2);
        let inv2 = Division::modular_inverse_limb(m2[0]).wrapping_neg();
        // SAFETY: `m2` is odd and `b2 < m2` guarantees `a2 * b2 < m2 * B^2` and `b2^2 < m2 * B^2`.
        unsafe {
            prop_assert_eq!(MontyFixed::mul_2_unchecked(&a2, &b2, &m2, inv2), reference_monty_mul(&a2, &b2, &m2));
            prop_assert_eq!(MontyFixed::sqr_2_unchecked(&b2, &m2, inv2), reference_monty_mul(&b2, &b2, &m2));
        }

        m3[0] |= 1;
        m3[2] |= 1;
        let b3 = reduce_mod(b3_raw, &m3);
        let inv3 = Division::modular_inverse_limb(m3[0]).wrapping_neg();
        // SAFETY: `m3` is odd and `b3 < m3` guarantees `a3 * b3 < m3 * B^3` and `b3^2 < m3 * B^3`.
        unsafe {
            prop_assert_eq!(MontyFixed::mul_3_unchecked(&a3, &b3, &m3, inv3), reference_monty_mul(&a3, &b3, &m3));
            prop_assert_eq!(MontyFixed::sqr_3_unchecked(&b3, &m3, inv3), reference_monty_mul(&b3, &b3, &m3));
        }

        m4[0] |= 1;
        m4[3] |= 1;
        let b4 = reduce_mod(b4_raw, &m4);
        let inv4 = Division::modular_inverse_limb(m4[0]).wrapping_neg();
        // SAFETY: `m4` is odd and `b4 < m4` guarantees `a4 * b4 < m4 * B^4` and `b4^2 < m4 * B^4`.
        unsafe {
            prop_assert_eq!(MontyFixed::mul_4_unchecked(&a4, &b4, &m4, inv4), reference_monty_mul(&a4, &b4, &m4));
            prop_assert_eq!(MontyFixed::sqr_4_unchecked(&b4, &m4, inv4), reference_monty_mul(&b4, &b4, &m4));
        }
    }
}
