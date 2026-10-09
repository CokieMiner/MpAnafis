//! Common-prefix and asymmetric GCD fixtures across algorithm boundaries.

use core::mem::size_of;

use mp_anafis::{MpInt, MpUint};
use rug::{Integer, integer::Order};

use crate::assert_integer;

#[test]
#[cfg_attr(
    miri,
    ignore = "GCD comparisons use GMP native FFI unavailable to Miri"
)]
fn gcd_matches_gmp_for_shared_high_limbs_and_asymmetric_tails() {
    for limbs in [
        1_usize, 2, 3, 4, 5, 63, 64, 65, 122, 123, 124, 127, 128, 129, 177, 178, 179, 257,
    ] {
        let bytes = limbs.checked_mul(size_of::<usize>()).unwrap();
        let mut state = 17_u8;
        let high: Vec<_> = (0..bytes)
            .map(|_| {
                state = state.wrapping_mul(157).wrapping_add(1);
                state
            })
            .collect();
        let mut first = vec![0, 0xff, 0x7f, 1];
        let mut second = vec![1, 0x80, 0xfe, 1];
        first.extend_from_slice(&high);
        second.extend_from_slice(&high);
        let left = MpUint::from_le_bytes(&first);
        for bytes in [second, vec![1], vec![0xff; size_of::<usize>()]] {
            let right = MpUint::from_le_bytes(&bytes);
            let reference = Integer::from_digits(&first, Order::Lsf)
                .gcd(&Integer::from_digits(&bytes, Order::Lsf));
            assert_integer(left.gcd(&right), &reference);
            assert_integer(right.gcd(&left), &reference);
        }
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "Recursive GCD comparisons use GMP native FFI unavailable to Miri"
)]
fn recursive_near_multiples_preserve_gcd_lcm_bezout_and_jacobi() {
    // v=2^k-1, u=q*(v+1)+1 give the small remainder q+1. High-half
    // windows omit the low one and reduce to the single-limb remainder q.
    let limb_bits = usize::BITS;
    let quotient = Integer::from(15) << (3 * limb_bits / 8);
    for words in [24, 72, 123, 128, 257] {
        let bits = (words - 1) * limb_bits + limb_bits / 4;
        let power = Integer::from(1) << bits;
        let ra = Integer::from(&power * &quotient) + 1_u32;
        let rb = Integer::from(&power - 1_u32);
        let a = MpUint::from_str_radix(&ra.to_string(), 10).unwrap();
        let b = MpUint::from_str_radix(&rb.to_string(), 10).unwrap();
        let gcd = ra.clone().gcd(&rb);
        let lcm = ra.clone().lcm(&rb);
        for (left, right, reference_left, reference_right) in
            [(&a, &b, &ra, &rb), (&b, &a, &rb, &ra)]
        {
            assert_integer(left.gcd(right), &gcd);
            assert_integer(left.lcm(right).unwrap(), &lcm);
            let (actual_gcd, actual_lcm) = left.gcd_lcm(right).unwrap();
            assert_integer(actual_gcd, &gcd);
            assert_integer(actual_lcm, &lcm);
            assert_eq!(left.is_coprime(right), gcd == 1);
            assert_eq!(
                left.jacobi_symbol(right).map(i32::from),
                Some(reference_left.jacobi(reference_right))
            );
        }
        for negative in [false, true] {
            let positive_a = MpInt::from(a.clone());
            let signed_a = if negative { -positive_a } else { positive_a };
            let signed_b = MpInt::from(b.clone());
            assert_integer(signed_a.gcd(&signed_b), &gcd);
            assert_integer(signed_b.gcd(&signed_a), &gcd);
            let (actual_gcd, x, y) = signed_a.extended_gcd(&signed_b).unwrap();
            assert_integer(actual_gcd, &gcd);
            let x = Integer::from_str_radix(&x.to_string(), 10).unwrap();
            let y = Integer::from_str_radix(&y.to_string(), 10).unwrap();
            let signed_reference = if negative { -ra.clone() } else { ra.clone() };
            assert_eq!(signed_reference * x + &rb * y, gcd);
        }
    }
}
