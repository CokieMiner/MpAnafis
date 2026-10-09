//! Unsigned common-divisor functions, compared with Rug/GMP and FLINT.

#![cfg_attr(
    all(
        feature = "flint",
        target_arch = "x86_64",
        target_os = "linux",
        target_pointer_width = "64"
    ),
    expect(
        unsafe_code,
        reason = "unsigned fixtures establish positive FLINT operands before GCD, LCM, and coefficient measurements"
    )
)]

use mp_anafis::MpUint;
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use rug::{Complete, Integer, ops::RemRounding};

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use crate::int::support::rug_uint_pairs;
#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
use crate::int::support::{FlintInt, flint_uint_pairs};
use crate::int::{
    ladders::{EXTENDED_GCD, GCD},
    support::{SAMPLE_COUNT_GCD, SAMPLE_SIZE_GCD, mp_uint_pairs, paired_bench},
};

// The additional reference case keeps the same operands and unsigned result
// contract while selecting FLINT's canonical signed Bezout implementation.
macro_rules! extended_gcd_scenarios {
    ($widths:expr, $size:expr, $count:expr, $mp_op:expr, $rug_op:expr, $verify:expr,
        flint: $flint_op:expr $(,)?) => {
        crate::int::support::gcd_scenarios!(
            $widths, $size, $count, $mp_op, $rug_op, $verify, flint: $flint_op);
        paired_bench!(canonical_bezout, $widths, samples = ($size, $count),
            mp: mp_uint_pairs => $mp_op,
            rug: rug_uint_pairs => $rug_op,
            verify = $verify,
            flint: flint_uint_pairs => |(a, b): &(FlintInt, FlintInt)| {
                // SAFETY: both fixture magnitudes are positive, so both
                // coefficient-reduction moduli are nonzero.
                Some(unsafe { a.extended_gcd_positive::<true>(b) })
            },
            scenarios = crate::int::support::gcd_scenarios,
        );
    };
}

paired_bench!(gcd, GCD, samples = (SAMPLE_SIZE_GCD, SAMPLE_COUNT_GCD),
    mp: mp_uint_pairs => |(a, b): &(MpUint, MpUint)| a.gcd(b),
    rug: rug_uint_pairs => |(a, b): &(Integer, Integer)| Integer::from(a.gcd_ref(b)),
    flint: flint_uint_pairs => |(a, b): &(FlintInt, FlintInt)| a.gcd(b),
    scenarios = crate::int::support::gcd_scenarios,
);
paired_bench!(lcm, GCD, samples = (SAMPLE_SIZE_GCD, SAMPLE_COUNT_GCD),
    mp: mp_uint_pairs => |(a, b): &(MpUint, MpUint)| a.lcm(b),
    rug: rug_uint_pairs => |(a, b): &(Integer, Integer)| Some(Integer::from(a.lcm_ref(b))),
    flint: flint_uint_pairs => |(a, b): &(FlintInt, FlintInt)| Some(a.lcm(b)),
    scenarios = crate::int::support::gcd_scenarios,
);
paired_bench!(gcd_lcm, GCD, samples = (SAMPLE_SIZE_GCD, SAMPLE_COUNT_GCD),
    mp: mp_uint_pairs => |(a, b): &(MpUint, MpUint)| a.gcd_lcm(b),
    rug: rug_uint_pairs => |(a, b): &(Integer, Integer)| {
        let gcd = Integer::from(a.gcd_ref(b));
        let lcm = Integer::from(a / &gcd) * b;
        Some((gcd, lcm))
    },
    flint: flint_uint_pairs => |(a, b): &(FlintInt, FlintInt)| {
        // SAFETY: both generators supply nonnegative magnitudes before timing.
        Some(unsafe { a.gcd_lcm_nonnegative(b) })
    },
    scenarios = crate::int::support::gcd_scenarios,
);
paired_bench!(extended_gcd, EXTENDED_GCD, samples = (SAMPLE_SIZE_GCD, SAMPLE_COUNT_GCD),
    mp: mp_uint_pairs => |(a, b): &(MpUint, MpUint)| a.extended_gcd(b),
    rug: rug_uint_pairs => |(a, b): &(Integer, Integer)| {
        let (gcd, x, y) = a.extended_gcd_ref(b).complete();
        Some((gcd, x.rem_euc(b), y.rem_euc(a)))
    },
    verify = crate::int::support::verify_extended_gcd_pairs,
    flint: flint_uint_pairs => |(a, b): &(FlintInt, FlintInt)| {
        // SAFETY: both fixture magnitudes are positive, so both
        // coefficient-reduction moduli are nonzero.
        Some(unsafe { a.extended_gcd_positive::<false>(b) })
    },
    scenarios = extended_gcd_scenarios,
);
paired_bench!(is_coprime, GCD, samples = (SAMPLE_SIZE_GCD, SAMPLE_COUNT_GCD),
    mp: mp_uint_pairs => |(a, b): &(MpUint, MpUint)| a.is_coprime(b),
    rug: rug_uint_pairs => |(a, b): &(Integer, Integer)| Integer::from(a.gcd_ref(b)) == 1,
    flint: flint_uint_pairs => |(a, b): &(FlintInt, FlintInt)| a.is_coprime(b),
    scenarios = crate::int::support::gcd_scenarios,
);
