//! Barrett quotient bounds, exact residues, and high-product crossovers.

#![expect(
    unsafe_code,
    reason = "Bounded Barrett division tests prove modulus <= input < B^(2k) before calling div_rem_bounded_unchecked"
)]

use core::cmp::Ordering;

use alloc::{vec, vec::Vec};

use core_anafis::{LIMB_BITS, Limb};

use crate::{
    add::Addition,
    modular::{BarrettDomain, BarrettScratch, Modular},
    mul::MulScratch,
    scratch::{LimbSink, ScratchBuffer},
    tests::TestMulDispatch,
};

use super::dispatch::{add_vecs, div_rem_vecs, mul_vecs, power_of_two, shl_limbs, shr_1, sub_vecs};

#[test]
fn reduction_matches_constructed_residues_across_operand_widths() {
    let widths = if cfg!(miri) {
        &[1_usize, 4, 5][..]
    } else {
        &[1_usize, 4, 5, 31, 32, 33, 64][..]
    };
    for &width in widths {
        let bits = width.checked_mul(LIMB_BITS).expect("small test radix");
        let radix = power_of_two(bits);
        for modulus in [
            sub_vecs(&radix, &[1]),
            add_vecs(&shr_1(&radix), &[1]),
            add_vecs(&power_of_two(bits - LIMB_BITS), &[1]),
        ] {
            let domain = BarrettDomain::new::<TestMulDispatch>(&modulus);
            let mut scratch = BarrettScratch::new();
            let mut multiplication = MulScratch::default();
            let mut output = ScratchBuffer::new();
            let mut one_shot = ScratchBuffer::new();
            for quotient in [
                vec![],
                vec![1],
                vec![Limb::MAX],
                power_of_two(LIMB_BITS),
                radix.clone(),
                mul_vecs(&radix, &radix),
            ] {
                for residue in [vec![], vec![1], sub_vecs(&modulus, &[1])] {
                    let input = add_vecs(&mul_vecs(&quotient, &modulus), &residue);
                    Modular::barrett_reduce_into::<TestMulDispatch>(
                        &input,
                        &modulus,
                        &mut one_shot,
                    );
                    assert_eq!(one_shot.as_slice(), residue.as_slice());
                    domain.reduce_into::<TestMulDispatch>(
                        &input,
                        &mut output,
                        &mut multiplication,
                        &mut scratch,
                    );
                    assert_eq!(output.as_slice(), residue.as_slice());
                }
            }
        }
    }
}

#[test]
fn quotient_and_residue_cross_high_product_boundaries() {
    let widths = if cfg!(miri) {
        &[1_usize, 2, 3][..]
    } else {
        &[
            1_usize, 2, 3, 17, 18, 19, 35, 36, 37, 64, 71, 72, 73, 129, 257,
        ][..]
    };
    for &width in widths {
        let radix = power_of_two(width * LIMB_BITS);
        let lower_radix = power_of_two((width - 1) * LIMB_BITS);
        for modulus in [
            sub_vecs(&radix, &[1]),
            lower_radix.clone(),
            add_vecs(&lower_radix, &[1]),
        ] {
            let domain = BarrettDomain::new::<TestMulDispatch>(&modulus);
            let mut scratch = BarrettScratch::new();
            let mut multiplication = MulScratch::default();
            let mut quotient = ScratchBuffer::new();
            let mut remainder = ScratchBuffer::new();
            let limit = mul_vecs(&radix, &radix);
            let maximum = sub_vecs(&limit, &[1]);
            let m_sq = mul_vecs(&modulus, &modulus);
            let max_shifted = maximum.get(1..).map_or_else(Vec::new, <[Limb]>::to_vec);
            for input in [
                vec![],
                maximum,
                modulus.clone(),
                sub_vecs(&modulus, &[1]),
                add_vecs(&modulus, &[1]),
                sub_vecs(&m_sq, &[1]),
                m_sq,
                max_shifted,
                limit.clone(),
                add_vecs(&limit, &[1]),
                shl_limbs(&modulus, width),
            ] {
                let (exp_q, exp_r) = div_rem_vecs(&input, &modulus);
                domain.reduce_into::<TestMulDispatch>(
                    &input,
                    &mut remainder,
                    &mut multiplication,
                    &mut scratch,
                );
                assert_eq!(remainder.as_slice(), exp_r.as_slice());
                if Addition::cmp_limbs(&input, &modulus) != Ordering::Less
                    && Addition::cmp_limbs(&input, &limit) == Ordering::Less
                {
                    quotient.copy_from_limbs(&limit);
                    remainder.copy_from_limbs(&limit);
                    // SAFETY: guard proves `modulus <= input < B^(2k)`.
                    unsafe {
                        domain.div_rem_bounded_unchecked::<TestMulDispatch>(
                            &input,
                            &mut quotient,
                            &mut remainder,
                            &mut multiplication,
                            &mut scratch,
                        );
                    }
                    assert_eq!(
                        (quotient.as_slice(), remainder.as_slice()),
                        (exp_q.as_slice(), exp_r.as_slice())
                    );
                }
            }
        }
    }
}
