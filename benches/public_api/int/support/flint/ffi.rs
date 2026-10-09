//! FLINT C declarations for the Linux LP64 benchmark target.

#![expect(
    unsafe_code,
    reason = "foreign declarations match the gated FLINT Linux LP64 ABI"
)]

use core::ffi::{c_char, c_int, c_long};

pub type Fmpz = c_long;

#[link(name = "flint")]
unsafe extern "C" {
    pub fn flint_set_num_threads(num_threads: c_int);
    pub fn fmpz_clear(value: *mut Fmpz);
    pub fn fmpz_set_str(value: *mut Fmpz, text: *const c_char, radix: c_int) -> c_int;
    pub fn fmpz_sizeinbase(value: *const Fmpz, radix: c_int) -> usize;
    pub fn fmpz_get_str(text: *mut c_char, radix: c_int, value: *const Fmpz) -> *mut c_char;
    pub fn fmpz_equal(left: *const Fmpz, right: *const Fmpz) -> c_int;
    pub fn fmpz_sgn(value: *const Fmpz) -> c_int;
    pub fn fmpz_euler_phi(result: *mut Fmpz, value: *const Fmpz);
    pub fn fmpz_sqrt(result: *mut Fmpz, value: *const Fmpz);
    pub fn fmpz_sqrtrem(root: *mut Fmpz, remainder: *mut Fmpz, value: *const Fmpz);
    pub fn fmpz_root(result: *mut Fmpz, value: *const Fmpz, degree: c_long) -> c_int;
    pub fn fmpz_is_square(value: *const Fmpz) -> c_int;
    pub fn fmpz_gcd(result: *mut Fmpz, left: *const Fmpz, right: *const Fmpz);
    pub fn fmpz_lcm(result: *mut Fmpz, left: *const Fmpz, right: *const Fmpz);
    pub fn fmpz_divexact(result: *mut Fmpz, numerator: *const Fmpz, divisor: *const Fmpz);
    pub fn fmpz_mul(result: *mut Fmpz, left: *const Fmpz, right: *const Fmpz);
    pub fn fmpz_jacobi(value: *const Fmpz, modulus: *const Fmpz) -> c_int;
    pub fn fmpz_divisible(numerator: *const Fmpz, divisor: *const Fmpz) -> c_int;
    pub fn fmpz_tdiv_q(result: *mut Fmpz, numerator: *const Fmpz, divisor: *const Fmpz);
    pub fn fmpz_fdiv_r(result: *mut Fmpz, numerator: *const Fmpz, divisor: *const Fmpz);
    pub fn fmpz_tdiv_qr(
        quotient: *mut Fmpz,
        remainder: *mut Fmpz,
        numerator: *const Fmpz,
        divisor: *const Fmpz,
    );
    pub fn fmpz_xgcd(
        gcd: *mut Fmpz,
        first: *mut Fmpz,
        second: *mut Fmpz,
        left: *const Fmpz,
        right: *const Fmpz,
    );
    pub fn fmpz_xgcd_canonical_bezout(
        gcd: *mut Fmpz,
        first: *mut Fmpz,
        second: *mut Fmpz,
        left: *const Fmpz,
        right: *const Fmpz,
    );
    pub fn fmpz_invmod(result: *mut Fmpz, value: *const Fmpz, modulus: *const Fmpz) -> c_int;
}
