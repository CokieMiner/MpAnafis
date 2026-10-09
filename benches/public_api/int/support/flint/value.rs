//! Owning FLINT integers for numeric benchmark references.
//! The module gate restricts these C declarations to the Linux LP64 ABI.

#![expect(
    clippy::std_instead_of_alloc,
    reason = "The benchmark harness uses std FFI strings"
)]
#![expect(unsafe_code, reason = "FLINT C FFI requires unsafe blocks")]

use core::ffi::{CStr, c_char, c_int, c_long};
use std::{ffi::CString, sync::Once};

#[cfg(feature = "rayon")]
use rayon::current_num_threads;

use super::{
    Fmpz, Outcome, flint_set_num_threads, fmpz_clear, fmpz_divexact, fmpz_divisible, fmpz_equal,
    fmpz_euler_phi, fmpz_fdiv_r, fmpz_gcd, fmpz_get_str, fmpz_invmod, fmpz_is_square, fmpz_jacobi,
    fmpz_lcm, fmpz_mul, fmpz_root, fmpz_set_str, fmpz_sgn, fmpz_sizeinbase, fmpz_sqrt,
    fmpz_sqrtrem, fmpz_tdiv_q, fmpz_tdiv_qr, fmpz_xgcd, fmpz_xgcd_canonical_bezout,
};

static FLINT_THREADS: Once = Once::new();

/// An owning, initialized FLINT integer; ownership is never duplicated.
/// FLINT's `fmpz_init` initializes its LP64 coefficient to zero.
#[derive(Debug, Default)]
pub struct FlintInt {
    inner: Fmpz,
}

/// Sets FLINT's worker budget from the benchmark's Rayon pool before timing.
/// Builds without Rayon use one worker.
///
/// # Panics
/// Panics if the worker budget exceeds FLINT's signed thread count.
pub fn configure_flint_threads() {
    FLINT_THREADS.call_once(|| {
        #[cfg(feature = "rayon")]
        let workers = current_num_threads();
        #[cfg(not(feature = "rayon"))]
        let workers = 1_usize;
        let count = c_int::try_from(workers).expect("FLINT worker budget fits c_int");
        // SAFETY: the pool reports a positive worker budget and the conversion
        // proves it fits FLINT's signed count. Once completes runtime setup
        // before any timed operation or concurrent fixture constructor.
        unsafe {
            flint_set_num_threads(count);
        }
    });
}

impl FlintInt {
    /// Parses a radix-2 through radix-62 integer.
    /// # Panics
    /// Panics on an invalid radix, embedded NUL, or invalid integer literal.
    #[must_use]
    pub fn from_str_radix(text: &str, radix: i32) -> Self {
        assert!((2..=62).contains(&radix), "radix must be in 2..=62");
        let mut value = Self::default();
        let c_text = CString::new(text).expect("literal has no NUL");
        // SAFETY: value is initialized and exclusively borrowed. text owns a
        // live NUL-terminated buffer. The radix is validated in FLINT's domain.
        let status = unsafe { fmpz_set_str(&raw mut value.inner, c_text.as_ptr(), radix) };
        assert_eq!(status, 0, "FLINT rejected the literal");
        value
    }

    /// Multiplies two initialized integers into a new owning result.
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        let mut result = Self::default();
        // SAFETY: both immutable input owners are initialized and live. The
        // initialized output is exclusive and distinct from both inputs;
        // FLINT permits identical read-only inputs for its square path.
        unsafe {
            fmpz_mul(
                &raw mut result.inner,
                &raw const self.inner,
                &raw const other.inner,
            );
        }
        result
    }

    /// Overwrites a destination with the product while retaining its allocation.
    pub fn assign_mul(&mut self, left: &Self, right: &Self) {
        // SAFETY: exclusive self and shared input borrows belong to distinct
        // initialized owners. Identical read-only inputs are permitted. FLINT
        // reuses self's storage and replaces its complete integer value.
        unsafe {
            fmpz_mul(
                &raw mut self.inner,
                &raw const left.inner,
                &raw const right.inner,
            );
        }
    }

    /// Computes the floor square root of a nonnegative integer.
    ///
    /// # Safety
    /// The input must be nonnegative.
    #[must_use]
    pub unsafe fn sqrt_nonnegative(&self) -> Self {
        let mut result = Self::default();
        // SAFETY: the caller proves the nonnegative domain. The initialized
        // output is exclusively borrowed and distinct from the live input.
        unsafe {
            fmpz_sqrt(&raw mut result.inner, &raw const self.inner);
        }
        result
    }

    /// Computes the floor square root and its exact nonnegative remainder.
    ///
    /// # Safety
    /// The input must be nonnegative.
    #[must_use]
    pub unsafe fn sqrt_rem_nonnegative(&self) -> (Self, Self) {
        let mut root = Self::default();
        let mut remainder = Self::default();
        // SAFETY: the caller proves the domain. Both initialized outputs are
        // exclusive, mutually distinct, and disjoint from the live input.
        unsafe {
            fmpz_sqrtrem(
                &raw mut root.inner,
                &raw mut remainder.inner,
                &raw const self.inner,
            );
        }
        (root, remainder)
    }

    /// Computes the floor root for a positive degree and nonnegative input.
    ///
    /// # Safety
    /// The input must be nonnegative and `degree` positive.
    #[must_use]
    pub unsafe fn nth_root_nonnegative(&self, degree: c_long) -> Self {
        let mut result = Self::default();
        // SAFETY: the caller proves the input and degree domains. The live
        // immutable input and initialized exclusive output have distinct owners.
        unsafe {
            let _ = fmpz_root(&raw mut result.inner, &raw const self.inner, degree);
        }
        result
    }

    /// Tests whether this integer is a perfect square.
    #[must_use]
    pub fn is_perfect_square(&self) -> bool {
        // SAFETY: the initialized integer remains live under a shared borrow;
        // FLINT accepts every signed input and returns false for negative values.
        unsafe { fmpz_is_square(&raw const self.inner) != 0 }
    }

    /// Computes the totient of a positive integer.
    /// # Panics
    /// Panics for nonpositive input.
    #[must_use]
    pub fn euler_phi(&self) -> Self {
        // SAFETY: self.inner is a live initialized fmpz, immutably borrowed for
        // the duration of this read-only query.
        let positive = unsafe { fmpz_sgn(&raw const self.inner) > 0 };
        assert!(positive, "Euler's totient requires positive input");
        let mut result = Self::default();
        // SAFETY: Both fmpz values are live and initialized. result has exclusive
        // access and is distinct from the immutable input. The input is positive.
        unsafe {
            fmpz_euler_phi(&raw mut result.inner, &raw const self.inner);
        }
        result
    }

    /// Computes a GCD and coefficient residues in `[0,right)` and `[0,self)`.
    /// `CANONICAL` selects FLINT's canonical signed Bezout algorithm before
    /// both coefficients are reduced to the unsigned public result convention.
    ///
    /// # Safety
    /// Both inputs must be positive. Fixtures establish this before timing.
    #[must_use]
    pub unsafe fn extended_gcd_positive<const CANONICAL: bool>(
        &self,
        right: &Self,
    ) -> (Self, Self, Self) {
        let mut gcd = Self::default();
        let mut first = Self::default();
        let mut second = Self::default();
        // SAFETY: every owner is initialized and live. All three exclusive
        // outputs are mutually distinct and disjoint from both shared inputs.
        // The caller proves positive input moduli. FLINT permits each floor
        // remainder to overwrite its numerator, producing nonnegative residues.
        unsafe {
            if CANONICAL {
                fmpz_xgcd_canonical_bezout(
                    &raw mut gcd.inner,
                    &raw mut first.inner,
                    &raw mut second.inner,
                    &raw const self.inner,
                    &raw const right.inner,
                );
            } else {
                fmpz_xgcd(
                    &raw mut gcd.inner,
                    &raw mut first.inner,
                    &raw mut second.inner,
                    &raw const self.inner,
                    &raw const right.inner,
                );
            }
            fmpz_fdiv_r(
                &raw mut first.inner,
                &raw const first.inner,
                &raw const right.inner,
            );
            fmpz_fdiv_r(
                &raw mut second.inner,
                &raw const second.inner,
                &raw const self.inner,
            );
        }
        (gcd, first, second)
    }

    /// Returns the nonnegative inverse modulo `modulus`, or `None` if absent.
    /// Modulus one succeeds with zero.
    ///
    /// # Safety
    /// The modulus must be positive. Fixtures establish this before timing.
    #[must_use]
    pub unsafe fn invert_positive(&self, modulus: &Self) -> Option<Self> {
        let mut result = Self::default();
        // SAFETY: both shared inputs are initialized and live. The initialized
        // output is exclusively writable and distinct from both inputs. The
        // caller proves a positive modulus, excluding FLINT's zero-divisor error.
        let success = unsafe {
            fmpz_invmod(
                &raw mut result.inner,
                &raw const self.inner,
                &raw const modulus.inner,
            )
        };
        (success != 0).then_some(result)
    }

    /// Computes a shared GCD and `lcm(a,b) = (a/gcd(a,b))*b`.
    /// The pair `(0,0)` produces `(0,0)` without exact division.
    ///
    /// # Safety
    /// Both inputs must be nonnegative. Fixtures establish this before timing.
    #[must_use]
    pub unsafe fn gcd_lcm_nonnegative(&self, other: &Self) -> (Self, Self) {
        let gcd = self.gcd(other);
        let mut lcm = Self::default();
        if gcd.inner != 0 {
            let mut quotient = Self::default();
            // SAFETY: every owner is initialized and each output is distinct
            // from its immutable inputs. A nonzero GCD divides self exactly.
            // The caller supplies nonnegative inputs, so the product is the LCM.
            unsafe {
                fmpz_divexact(
                    &raw mut quotient.inner,
                    &raw const self.inner,
                    &raw const gcd.inner,
                );
                fmpz_mul(
                    &raw mut lcm.inner,
                    &raw const quotient.inner,
                    &raw const other.inner,
                );
            }
        }
        (gcd, lcm)
    }

    /// Tests whether the GCD is one using FLINT's canonical unit encoding.
    #[must_use]
    pub fn is_coprime(&self, other: &Self) -> bool {
        let gcd = self.gcd(other);
        // fmpz_is_one compares the initialized canonical fmpz directly with 1.
        gcd.inner == 1
    }

    /// Computes the nonnegative greatest common divisor.
    #[must_use]
    pub fn gcd(&self, other: &Self) -> Self {
        let mut result = Self::default();
        // SAFETY: both immutable inputs remain initialized and live. The
        // initialized output is distinct and exclusively writable. GCD is total.
        unsafe {
            fmpz_gcd(
                &raw mut result.inner,
                &raw const self.inner,
                &raw const other.inner,
            );
        }
        result
    }

    /// Computes the nonnegative least common multiple.
    #[must_use]
    pub fn lcm(&self, other: &Self) -> Self {
        let mut result = Self::default();
        // SAFETY: both immutable inputs remain initialized and live. The
        // initialized output is distinct and exclusively writable. LCM is total.
        unsafe {
            fmpz_lcm(
                &raw mut result.inner,
                &raw const self.inner,
                &raw const other.inner,
            );
        }
        result
    }

    /// Computes `(self | modulus)` for a positive odd modulus.
    ///
    /// # Safety
    /// The caller must establish that `modulus` is positive and odd.
    /// The benchmark fixtures validate this domain outside timing.
    #[must_use]
    pub unsafe fn jacobi_symbol_odd(&self, modulus: &Self) -> i32 {
        // SAFETY: both owners retain live initialized fmpz values under shared
        // borrows. The caller establishes FLINT's positive odd modulus domain.
        unsafe { fmpz_jacobi(&raw const self.inner, &raw const modulus.inner) }
    }

    /// Tests whether the divisor divides this value exactly.
    ///
    /// # Safety
    /// The divisor must be nonzero. Fixtures validate this domain before timing.
    #[must_use]
    pub unsafe fn is_divisible_by(&self, divisor: &Self) -> bool {
        // SAFETY: both owners retain live initialized fmpz values under shared
        // borrows. The caller establishes the nonzero divisor required by FLINT.
        unsafe { fmpz_divisible(&raw const self.inner, &raw const divisor.inner) != 0 }
    }

    /// Computes the quotient truncated toward zero.
    ///
    /// # Safety
    /// The divisor must be nonzero. Fixtures validate this domain before timing.
    #[must_use]
    pub unsafe fn div_trunc(&self, divisor: &Self) -> Self {
        let mut quotient = Self::default();
        // SAFETY: all owners retain initialized fmpz values. The output has
        // exclusive access and is distinct from both immutable inputs. The
        // caller establishes the nonzero divisor required by FLINT.
        unsafe {
            fmpz_tdiv_q(
                &raw mut quotient.inner,
                &raw const self.inner,
                &raw const divisor.inner,
            );
        }
        quotient
    }

    /// Computes the truncated remainder for nonnegative operands.
    /// Floor and truncated division coincide when the numerator is nonnegative
    /// and the divisor is positive.
    ///
    /// # Safety
    /// The numerator must be nonnegative and the divisor positive.
    /// Fixtures validate this domain before timing.
    #[must_use]
    pub unsafe fn rem_trunc_nonnegative(&self, divisor: &Self) -> Self {
        let mut remainder = Self::default();
        // SAFETY: the initialized output has exclusive access and is disjoint
        // from the live immutable inputs. The caller proves the numerator is
        // nonnegative and the divisor positive, so floor computes the desired
        // truncated remainder without a domain failure.
        unsafe {
            fmpz_fdiv_r(
                &raw mut remainder.inner,
                &raw const self.inner,
                &raw const divisor.inner,
            );
        }
        remainder
    }

    /// Computes the truncated quotient and remainder in one call.
    ///
    /// # Safety
    /// The divisor must be nonzero. Fixtures validate this domain before timing.
    #[must_use]
    pub unsafe fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        let mut quotient = Self::default();
        let mut remainder = Self::default();
        // SAFETY: both outputs are initialized, distinct and exclusively
        // borrowed. The immutable inputs remain live throughout the call,
        // and the caller establishes that the divisor is nonzero.
        unsafe {
            fmpz_tdiv_qr(
                &raw mut quotient.inner,
                &raw mut remainder.inner,
                &raw const self.inner,
                &raw const divisor.inner,
            );
        }
        (quotient, remainder)
    }
}

impl Outcome for FlintInt {
    fn encode(&self) -> String {
        // SAFETY: the owner retains an initialized fmpz under a shared borrow,
        // and 16 is within FLINT's supported radix range.
        let digits = unsafe { fmpz_sizeinbase(&raw const self.inner, 16) };
        let capacity = digits
            .checked_add(2)
            .expect("hexadecimal string fits memory");
        let mut text: Vec<c_char> = vec![0; capacity];
        // SAFETY: digits bounds the magnitude's hexadecimal digits. The two
        // additional initialized bytes cover its possible sign and NUL. FLINT
        // writes within this exclusive buffer and terminates the ASCII string.
        let encoded = unsafe {
            let _ = fmpz_get_str(text.as_mut_ptr(), 16, &raw const self.inner);
            CStr::from_ptr(text.as_ptr())
        };
        encoded
            .to_str()
            .expect("hexadecimal digits are ASCII")
            .to_owned()
    }
}

impl PartialEq for FlintInt {
    fn eq(&self, other: &Self) -> bool {
        // SAFETY: Both pointers refer to live initialized fmpz values and
        // remain immutably borrowed throughout the read-only comparison.
        unsafe { fmpz_equal(&raw const self.inner, &raw const other.inner) != 0 }
    }
}

impl Eq for FlintInt {}

impl Drop for FlintInt {
    fn drop(&mut self) {
        // FLINT's LP64 COEFF_IS_MPZ tag is exactly (coefficient >> 62) == 1.
        // Inline coefficients own no allocation and require no clear call.
        if self.inner >> 62 == 1 {
            // SAFETY: the tag identifies this live initialized heap fmpz.
            // Ownership is unique and drop has exclusive access, so clear
            // releases its allocation exactly once.
            unsafe {
                fmpz_clear(&raw mut self.inner);
            }
        }
    }
}
