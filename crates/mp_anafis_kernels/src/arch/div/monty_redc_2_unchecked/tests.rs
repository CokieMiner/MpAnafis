//! Exactness and carry-bound verification for two-limb Montgomery REDC steps.

#![expect(
    unsafe_code,
    reason = "Tests call selected two-limb REDC kernel with validated len+2 buffers and guard canaries"
)]

use alloc::{vec, vec::Vec};

use core_anafis::{LIMB_BITS, Limb};
use proptest::{collection, prelude::*};

use super::selected_monty_redc_2_kernel;

fn reference_redc_2_step(dst: &mut [Limb], m: &[Limb], q0: Limb, q1: Limb, pending: Limb) -> Limb {
    let n = m.len();
    assert_eq!(dst.len(), n.checked_add(2).expect("bounded len"));
    let mut carry: u128 = 0;
    let q0_u = u128::try_from(q0).expect("Limb fits u128");
    let q1_u = u128::try_from(q1).expect("Limb fits u128");
    let base = 1_u128 << LIMB_BITS;
    let mask = base.checked_sub(1).expect("positive base");

    // Add `m * q0` into `dst[0..=n]`.
    for (i, &mi) in m.iter().enumerate() {
        let mi_u = u128::try_from(mi).expect("Limb fits u128");
        let cur = u128::try_from(*dst.get(i).expect("in bounds")).expect("Limb fits u128");
        let sum = cur
            .checked_add(mi_u.checked_mul(q0_u).expect("fits u128"))
            .and_then(|s| s.checked_add(carry))
            .expect("fits u128");
        *dst.get_mut(i).expect("in bounds") = Limb::try_from(sum & mask).expect("masked limb fits");
        carry = sum >> LIMB_BITS;
    }
    let cur_n = u128::try_from(*dst.get(n).expect("in bounds")).expect("Limb fits u128");
    let sum_n = cur_n
        .checked_add(carry)
        .and_then(|s| s.checked_add(u128::try_from(pending).expect("fits u128")))
        .expect("fits u128");
    *dst.get_mut(n).expect("in bounds") = Limb::try_from(sum_n & mask).expect("masked limb fits");
    let carry_into_n1 = sum_n >> LIMB_BITS;

    // Add `m * q1` into `dst[1..=n+1]`, plus `carry_into_n1` at `n+1`.
    let mut carry1: u128 = 0;
    for (i, &mi) in m.iter().enumerate() {
        let idx = i.checked_add(1).expect("in bounds");
        let mi_u = u128::try_from(mi).expect("Limb fits u128");
        let cur = u128::try_from(*dst.get(idx).expect("in bounds")).expect("Limb fits u128");
        let sum = cur
            .checked_add(mi_u.checked_mul(q1_u).expect("fits u128"))
            .and_then(|s| s.checked_add(carry1))
            .expect("fits u128");
        *dst.get_mut(idx).expect("in bounds") =
            Limb::try_from(sum & mask).expect("masked limb fits");
        carry1 = sum >> LIMB_BITS;
    }
    let idx_top = n.checked_add(1).expect("in bounds");
    let cur_top = u128::try_from(*dst.get(idx_top).expect("in bounds")).expect("Limb fits u128");
    let sum_top = cur_top
        .checked_add(carry1)
        .and_then(|s| s.checked_add(carry_into_n1))
        .expect("fits u128");
    *dst.get_mut(idx_top).expect("in bounds") =
        Limb::try_from(sum_top & mask).expect("masked limb fits");
    Limb::try_from(sum_top >> LIMB_BITS).expect("top carry fits Limb")
}

fn check(initial: &[Limb], m: &[Limb], q0: Limb, q1: Limb, pending: Limb) {
    let n = m.len();
    let mut expected = initial.to_vec();
    let expected_carry = reference_redc_2_step(&mut expected, m, q0, q1, pending);

    let mut actual: Vec<Limb> = vec![37; n.checked_add(4).expect("bounded")];
    actual
        .get_mut(1..n.checked_add(3).expect("bounded"))
        .expect("window")
        .copy_from_slice(initial);
    let kernel = selected_monty_redc_2_kernel();
    // SAFETY: `actual[1..n+3]` holds `n + 2` initialized limbs disjoint from `m[0..n]`.
    let actual_carry =
        unsafe { kernel(actual.as_mut_ptr().add(1), m.as_ptr(), n, q0, q1, pending) };
    assert_eq!(actual_carry, expected_carry);
    assert_eq!(
        actual
            .get(1..n.checked_add(3).expect("bounded"))
            .expect("window"),
        expected.as_slice()
    );
    assert_eq!((actual.first(), actual.last()), (Some(&37), Some(&37)));
}

#[test]
fn extremal_carries_match_reference_across_unroll_boundaries() {
    for n in 2_usize..=if cfg!(miri) { 10 } else { 36 } {
        for fill in [0_usize, 1, Limb::MAX, Limb::MAX >> 1] {
            let initial = vec![fill; n.checked_add(2).expect("bounded")];
            let m = vec![fill | 1; n];
            for q0 in [0, 1, Limb::MAX] {
                for q1 in [0, 1, Limb::MAX] {
                    for pending in [0, 1] {
                        check(&initial, &m, q0, q1, pending);
                    }
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 8 } else { 128 }))]
    #[test]
    fn random_redc_2_steps_match_reference(
        m in collection::vec(any::<Limb>(), 2..=36),
        extra in (any::<Limb>(), any::<Limb>()),
        q0 in any::<Limb>(),
        q1 in any::<Limb>(),
        pending in 0_usize..=1,
    ) {
        let mut initial = m.clone();
        initial.push(extra.0);
        initial.push(extra.1);
        check(&initial, &m, q0, q1, pending);
    }
}
