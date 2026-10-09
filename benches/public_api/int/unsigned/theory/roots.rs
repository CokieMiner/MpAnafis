//! Integer roots and the perfect-square test.

#![cfg_attr(
    all(
        feature = "flint",
        target_arch = "x86_64",
        target_os = "linux",
        target_pointer_width = "64"
    ),
    expect(
        unsafe_code,
        reason = "unsigned root fixtures establish nonnegative FLINT inputs and each declared root degree is positive"
    )
)]

use mp_anafis::MpUint;
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use rug::Integer;

#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
use crate::int::support::{FlintInt, configure_flint_threads, flint_uint};
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use crate::int::support::{rug_square_plus_one, rug_true_squares, rug_uint};
use crate::int::{
    ladders::{NARROW, ROOTS},
    support::{
        SAMPLE_COUNT_FAST, SAMPLE_COUNT_WIDE, SAMPLE_SIZE_FAST, SAMPLE_SIZE_WIDE,
        mp_square_plus_one, mp_true_squares, mp_uint, paired_bench,
    },
};

#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
#[derive(Clone, Copy)]
enum RootShape {
    Random,
    Square,
    SquarePlusOne,
}

/// Registers higher degrees below the cube-root comparison.
macro_rules! higher_degree_roots {
    ($widths:expr, $size:expr, $_count:expr, $_mp_op:expr, $_rug_op:expr, $verify:expr, flint: $_flint_op:expr) => {
        paired_bench!(degree_five, $widths, samples = ($size, SAMPLE_COUNT_WIDE),
            mp: |bits| vec![mp_uint(bits, 42)] => |value: &MpUint| value.nth_root(5),
            rug: |bits| vec![rug_uint(bits, 42)] => |value: &Integer| Some(Integer::from(value.root_ref(5))),
            verify = $verify,
            flint: |bits| flint_inputs(bits, RootShape::Random) => |value: &FlintInt| {
                // SAFETY: unsigned fixtures are nonnegative and the degree is five.
                Some(unsafe { value.nth_root_nonnegative(5) })
            },
        );
        paired_bench!(degree_seven, $widths, samples = ($size, SAMPLE_COUNT_WIDE),
            mp: |bits| vec![mp_uint(bits, 42)] => |value: &MpUint| value.nth_root(7),
            rug: |bits| vec![rug_uint(bits, 42)] => |value: &Integer| Some(Integer::from(value.root_ref(7))),
            verify = $verify,
            flint: |bits| flint_inputs(bits, RootShape::Random) => |value: &FlintInt| {
                // SAFETY: unsigned fixtures are nonnegative and the degree is seven.
                Some(unsafe { value.nth_root_nonnegative(7) })
            },
        );
        paired_bench!(degree_seventeen, $widths, samples = ($size, SAMPLE_COUNT_WIDE),
            mp: |bits| vec![mp_uint(bits, 42)] => |value: &MpUint| value.nth_root(17),
            rug: |bits| vec![rug_uint(bits, 42)] => |value: &Integer| Some(Integer::from(value.root_ref(17))),
            verify = $verify,
            flint: |bits| flint_inputs(bits, RootShape::Random) => |value: &FlintInt| {
                // SAFETY: unsigned fixtures are nonnegative and the degree is seventeen.
                Some(unsafe { value.nth_root_nonnegative(17) })
            },
        );
    };
}

paired_bench!(isqrt, ROOTS, samples = (SAMPLE_SIZE_WIDE, SAMPLE_COUNT_WIDE),
    mp: |bits| vec![mp_uint(bits, 42)] => |value: &MpUint| value.isqrt(),
    rug: |bits| vec![rug_uint(bits, 42)] => |value: &Integer| Some(Integer::from(value.sqrt_ref())),
    flint: |bits| flint_inputs(bits, RootShape::Random) => |value: &FlintInt| {
        // SAFETY: the unsigned fixtures are nonnegative.
        Some(unsafe { value.sqrt_nonnegative() })
    },
);
paired_bench!(sqrt_rem, ROOTS, samples = (SAMPLE_SIZE_WIDE, SAMPLE_COUNT_WIDE),
    mp: |bits| vec![mp_uint(bits, 42)] => |value: &MpUint| value.sqrt_rem(),
    rug: |bits| vec![rug_uint(bits, 42)] => |value: &Integer| Some(value.clone().sqrt_rem(Integer::new())),
    flint: |bits| flint_inputs(bits, RootShape::Random) => |value: &FlintInt| {
        // SAFETY: the unsigned fixtures are nonnegative.
        Some(unsafe { value.sqrt_rem_nonnegative() })
    },
);
paired_bench!(nth_root, ROOTS, samples = (SAMPLE_SIZE_FAST, SAMPLE_COUNT_FAST),
    mp: |bits| vec![mp_uint(bits, 42)] => |value: &MpUint| value.nth_root(3),
    rug: |bits| vec![rug_uint(bits, 42)] => |value: &Integer| Some(Integer::from(value.root_ref(3))),
    flint: |bits| flint_inputs(bits, RootShape::Random) => |value: &FlintInt| {
        // SAFETY: unsigned fixtures are nonnegative and the degree is three.
        Some(unsafe { value.nth_root_nonnegative(3) })
    },
    scenarios = higher_degree_roots,
);

// Random exact-width magnitudes.
paired_bench!(is_perfect_square_random, NARROW, samples = (SAMPLE_SIZE_FAST, SAMPLE_COUNT_FAST),
    mp: |bits| vec![mp_uint(bits, 42)] => |value: &MpUint| value.is_perfect_square(),
    rug: |bits| vec![rug_uint(bits, 42)] => |value: &Integer| value.is_perfect_square(),
    flint: |bits| flint_inputs(bits, RootShape::Random) => FlintInt::is_perfect_square,
);
// Exact squares requiring the integer square root.
paired_bench!(is_perfect_square_true, NARROW, samples = (SAMPLE_SIZE_FAST, SAMPLE_COUNT_FAST),
    mp: mp_true_squares => |value: &MpUint| value.is_perfect_square(),
    rug: rug_true_squares => |value: &Integer| value.is_perfect_square(),
    flint: |bits| flint_inputs(bits, RootShape::Square) => FlintInt::is_perfect_square,
);
// Non-squares k^2+1 may be rejected before the integer square root.
paired_bench!(is_perfect_square_plus_one, NARROW, samples = (SAMPLE_SIZE_FAST, SAMPLE_COUNT_FAST),
    mp: mp_square_plus_one => |value: &MpUint| value.is_perfect_square(),
    rug: rug_square_plus_one => |value: &Integer| value.is_perfect_square(),
    flint: |bits| flint_inputs(bits, RootShape::SquarePlusOne) => FlintInt::is_perfect_square,
);

/// Constructs the same raw, square, or square-plus-one inputs before timing.
#[cfg(all(
    feature = "flint",
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
fn flint_inputs(bits: usize, shape: RootShape) -> Vec<FlintInt> {
    configure_flint_threads();
    let values = match shape {
        RootShape::Random => return vec![flint_uint(bits, 42)],
        RootShape::Square => mp_true_squares(bits),
        RootShape::SquarePlusOne => mp_square_plus_one(bits),
    };
    values
        .iter()
        .map(|value| FlintInt::from_str_radix(&value.to_string_radix(16), 16))
        .collect()
}
