//! Owning FLINT benchmark references and their Linux LP64 bindings.

use super::Outcome;

mod ffi;
mod value;

use ffi::{
    Fmpz, flint_set_num_threads, fmpz_clear, fmpz_divexact, fmpz_divisible, fmpz_equal,
    fmpz_euler_phi, fmpz_fdiv_r, fmpz_gcd, fmpz_get_str, fmpz_invmod, fmpz_is_square, fmpz_jacobi,
    fmpz_lcm, fmpz_mul, fmpz_root, fmpz_set_str, fmpz_sgn, fmpz_sizeinbase, fmpz_sqrt,
    fmpz_sqrtrem, fmpz_tdiv_q, fmpz_tdiv_qr, fmpz_xgcd, fmpz_xgcd_canonical_bezout,
};

pub use value::{FlintInt, configure_flint_threads};
