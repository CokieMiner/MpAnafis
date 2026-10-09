//! Untimed benchmark input and result verification.

use mp_anafis::{MpInt, MpUint};
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use rug::Integer;

#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
use super::FlintInt;
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use super::Outcome;

/// Checks operand identity and operation outcomes outside the timed loop.
///
/// # Panics
/// Panics if batch lengths, encoded operands, or operation outcomes differ.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
pub fn verify_pair<I: Outcome, J: Outcome, O: Outcome, P: Outcome>(
    inputs: &[I],
    peers: &[J],
    operation: impl Fn(&I) -> O,
    peer_operation: impl Fn(&J) -> P,
) {
    assert_eq!(inputs.len(), peers.len(), "paired batch lengths must match");
    for (input, peer) in inputs.iter().zip(peers) {
        assert_eq!(
            input.encode(),
            peer.encode(),
            "paired operands must be identical"
        );
        assert_eq!(
            operation(input).encode(),
            peer_operation(peer).encode(),
            "paired outcomes must agree"
        );
    }
}

/// Validates assignment outputs and operand identity before measurement.
///
/// # Panics
/// Panics if batch lengths, encoded operands, or assigned results differ.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
pub fn verify_assignment<I: Outcome, J: Outcome, S: Outcome, T: Outcome>(
    inputs: &[I],
    peers: &[J],
    mut state: S,
    mut peer_state: T,
    operation: impl Fn(&mut S, &I),
    peer_operation: impl Fn(&mut T, &J),
) {
    assert_eq!(inputs.len(), peers.len(), "paired batch lengths must match");
    for (input, peer) in inputs.iter().zip(peers) {
        assert_eq!(
            input.encode(),
            peer.encode(),
            "paired operands must be identical"
        );
        operation(&mut state, input);
        peer_operation(&mut peer_state, peer);
        assert_eq!(
            state.encode(),
            peer_state.encode(),
            "paired assignment outcomes must agree"
        );
    }
}

/// Verifies every public unsigned division result used by the benchmark batch.
///
/// This runs while constructing a benchmark cell, outside its timed closure.
/// The checks cover the quotient/remainder identity, the quotient-only and
/// remainder-only paths, and the unsigned rounding aliases.
///
/// # Panics
/// Panics for a zero divisor or a violated unsigned division identity.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "Untimed public unsigned arithmetic reconstructs and checks the division identity"
)]
pub fn verify_mp_uint_division_pairs(inputs: &[(MpUint, MpUint)]) {
    for (left, right) in inputs {
        let (quotient, remainder) = left
            .div_rem(right)
            .expect("division benchmark divisor must be non-zero");
        let reconstructed = (&quotient * right) + &remainder;
        assert_eq!(&reconstructed, left, "unsigned division identity");
        assert!(
            right > &remainder,
            "unsigned division remainder must be smaller than divisor"
        );
        assert_eq!(left.div_trunc(right), quotient, "unsigned quotient path");
        assert_eq!(left.rem_trunc(right), remainder, "unsigned remainder path");
        assert_eq!(
            left.div_euclid(right),
            quotient,
            "unsigned Euclidean quotient"
        );
        assert_eq!(
            left.rem_euclid(right),
            remainder,
            "unsigned Euclidean remainder"
        );
        assert_eq!(left.div_floor(right), quotient, "unsigned floor quotient");
        assert_eq!(left.mod_floor(right), remainder, "unsigned floor remainder");
        assert_eq!(
            left.checked_div(right),
            Some(quotient),
            "unsigned checked quotient"
        );
        assert_eq!(
            left.checked_rem(right),
            Some(remainder),
            "unsigned checked remainder"
        );
        assert_eq!(
            left.checked_div_ceil(right),
            Some(left.div_ceil(right)),
            "unsigned checked ceiling quotient"
        );
    }
}

/// Verifies every public signed division result used by the benchmark batch.
///
/// The batch uses a negative dividend, so the checks exercise distinct
/// truncating, Euclidean, floor, and ceiling semantics rather than only the
/// common positive-input case.
///
/// # Panics
/// Panics for a zero divisor or a violated signed division identity.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "Untimed public signed arithmetic reconstructs and checks each rounded division identity"
)]
pub fn verify_mp_int_division_pairs(inputs: &[(MpInt, MpInt)]) {
    for (left, right) in inputs {
        let (quotient, remainder) = left
            .div_rem(right)
            .expect("division benchmark divisor must be non-zero");
        let reconstructed = (&quotient * right) + &remainder;
        assert_eq!(&reconstructed, left, "signed division identity");
        assert!(
            remainder.abs() < right.abs(),
            "signed division remainder must be smaller than divisor magnitude"
        );
        assert_eq!(left.div_trunc(right), quotient, "signed quotient path");
        assert_eq!(left.rem_trunc(right), remainder, "signed remainder path");

        let (euclidean_quotient, euclidean_remainder) = left
            .div_rem_euclid(right)
            .expect("division benchmark divisor must be non-zero");
        let euclidean_reconstructed = (&euclidean_quotient * right) + &euclidean_remainder;
        assert_eq!(&euclidean_reconstructed, left, "signed Euclidean identity");
        assert!(
            !euclidean_remainder.is_negative(),
            "Euclidean remainder sign"
        );
        assert_eq!(
            left.div_euclid(right),
            euclidean_quotient,
            "signed Euclidean quotient"
        );
        assert_eq!(
            left.rem_euclid(right),
            euclidean_remainder,
            "signed Euclidean remainder"
        );

        let (floor_quotient, floor_remainder) = left
            .div_rem_floor(right)
            .expect("division benchmark divisor must be non-zero");
        let floor_reconstructed = (&floor_quotient * right) + &floor_remainder;
        assert_eq!(&floor_reconstructed, left, "signed floor identity");
        if !floor_remainder.is_zero() {
            assert_eq!(
                floor_remainder.is_negative(),
                right.is_negative(),
                "floor remainder sign"
            );
        }
        assert_eq!(
            left.div_floor(right),
            floor_quotient,
            "signed floor quotient"
        );
        assert_eq!(
            left.mod_floor(right),
            floor_remainder,
            "signed floor remainder"
        );
        assert_eq!(
            left.div_ceil(right),
            left.checked_div_ceil(right)
                .expect("ceiling division must fit"),
            "signed ceiling quotient"
        );
    }
}

/// Checks each GCD against GMP and verifies unsigned coefficient congruences.
///
/// Representatives are nonunique when gcd > 1; exact tuple equality would
/// reject valid coefficient choices. Positive inputs precede both operations.
/// A unit coefficient is also valid modulo one, matching the public unit cases.
///
/// # Panics
/// Panics for mismatched or nonpositive inputs, invalid numeric encodings,
/// missing results, incorrect GCDs, or violated coefficient bounds or congruences.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "Untimed GMP products and remainders verify the extended-GCD coefficient congruences"
)]
pub fn verify_extended_gcd_pairs<P: Outcome>(
    inputs: &[(MpUint, MpUint)],
    peers: &[(P, P)],
    operation: impl Fn(&(MpUint, MpUint)) -> Option<(MpUint, MpUint, MpUint)>,
    peer_operation: impl Fn(&(P, P)) -> Option<(P, P, P)>,
) {
    assert_eq!(inputs.len(), peers.len(), "paired batch lengths match");
    for (input, peer) in inputs.iter().zip(peers) {
        assert_eq!(input.encode(), peer.encode(), "paired inputs are identical");
        let [a, b] = [peer.0.encode(), peer.1.encode()].map(|value| {
            Integer::from_str_radix(&value, 16).expect("positive paired input parses")
        });
        assert!(a > 0 && b > 0, "extended-GCD inputs are positive");
        let (gcd, x, y) = operation(input).expect("positive extended-GCD operands");
        let (reference, peer_x, peer_y) =
            peer_operation(peer).expect("positive reference operands");
        let expected = Integer::from(a.gcd_ref(&b));
        assert_eq!(gcd.encode(), expected.encode(), "Mp GCD agrees with GMP");
        assert_eq!(
            reference.encode(),
            expected.encode(),
            "reference GCD agrees with GMP"
        );
        let [coefficient_x, coefficient_y, reference_x, reference_y] =
            [x.encode(), y.encode(), peer_x.encode(), peer_y.encode()]
                .map(|value| Integer::from_str_radix(&value, 16).expect("coefficient parses"));
        for (first, second) in [(coefficient_x, coefficient_y), (reference_x, reference_y)] {
            assert!(
                first >= 0 && (first < b || (b == 1 && first == 1)),
                "first coefficient is reduced or a unit representative modulo one"
            );
            assert!(
                second >= 0 && (second < a || (a == 1 && second == 1)),
                "second coefficient is reduced or a unit representative modulo one"
            );
            assert_eq!(
                Integer::from(&a * &first) % &b,
                Integer::from(&expected % &b),
                "a*x agrees with gcd modulo b"
            );
            assert_eq!(
                Integer::from(&b * &second) % &a,
                Integer::from(&expected % &a),
                "b*y agrees with gcd modulo a"
            );
        }
    }
}

/// Verifies that a FLINT input or result is numerically equal to an `MpUint`.
///
/// The conversion and comparison run while constructing a benchmark cell, so
/// neither the reference conversion nor this assertion is timed.
///
/// # Panics
/// Panics if the FLINT value differs from the unsigned reference.
#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub fn verify_flint_matches_mp(expected: &MpUint, actual: &FlintInt) {
    let expected_flint = FlintInt::from_str_radix(&format!("{expected:x}"), 16);
    assert!(
        actual == &expected_flint,
        "FLINT benchmark value differs from the MpUint reference"
    );
}
