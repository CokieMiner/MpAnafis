//! Portable fixed-width (`N = 2, 3, 4`) Montgomery multiplication and squaring kernels.

use core::{array::from_fn, mem::MaybeUninit};

use core_anafis::Limb;

use super::ArchKernels;

/// Portable fixed-width (`N = 2, 3, 4`) Montgomery kernel namespace.
pub struct FallbackMontyFixed;

impl FallbackMontyFixed {
    /// Computes `a * b * R^-1 mod m` for a 2-limb odd modulus (`a * b < m * B^2`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod B`, and `a * b < m * B^2`.
    #[inline]
    #[must_use]
    pub unsafe fn mul_2_unchecked(
        a: &[Limb; 2],
        b: &[Limb; 2],
        m: &[Limb; 2],
        m_inv: Limb,
    ) -> [Limb; 2] {
        monty_fixed_portable::<2, false>(a, b, m, m_inv)
    }

    /// Computes `a^2 * R^-1 mod m` for a 2-limb odd modulus (`a^2 < m * B^2`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod B`, and `a^2 < m * B^2`.
    #[inline]
    #[must_use]
    pub unsafe fn sqr_2_unchecked(a: &[Limb; 2], m: &[Limb; 2], m_inv: Limb) -> [Limb; 2] {
        monty_fixed_portable::<2, true>(a, a, m, m_inv)
    }

    /// Computes `a * b * R^-1 mod m` for a 3-limb odd modulus (`a * b < m * B^3`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod B`, and `a * b < m * B^3`.
    #[inline]
    #[must_use]
    pub unsafe fn mul_3_unchecked(
        a: &[Limb; 3],
        b: &[Limb; 3],
        m: &[Limb; 3],
        m_inv: Limb,
    ) -> [Limb; 3] {
        monty_fixed_portable::<3, false>(a, b, m, m_inv)
    }

    /// Computes `a^2 * R^-1 mod m` for a 3-limb odd modulus (`a^2 < m * B^3`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod B`, and `a^2 < m * B^3`.
    #[inline]
    #[must_use]
    pub unsafe fn sqr_3_unchecked(a: &[Limb; 3], m: &[Limb; 3], m_inv: Limb) -> [Limb; 3] {
        monty_fixed_portable::<3, true>(a, a, m, m_inv)
    }

    /// Computes `a * b * R^-1 mod m` for a 4-limb odd modulus (`a * b < m * B^4`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod B`, and `a * b < m * B^4`.
    #[inline]
    #[must_use]
    pub unsafe fn mul_4_unchecked(
        a: &[Limb; 4],
        b: &[Limb; 4],
        m: &[Limb; 4],
        m_inv: Limb,
    ) -> [Limb; 4] {
        monty_fixed_portable::<4, false>(a, b, m, m_inv)
    }

    /// Computes `a^2 * R^-1 mod m` for a 4-limb odd modulus (`a^2 < m * B^4`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod B`, and `a^2 < m * B^4`.
    #[inline]
    #[must_use]
    pub unsafe fn sqr_4_unchecked(a: &[Limb; 4], m: &[Limb; 4], m_inv: Limb) -> [Limb; 4] {
        monty_fixed_portable::<4, true>(a, a, m, m_inv)
    }
}

/// Portable SOS fixed-width Montgomery multiply / square (`N in 2..=4`).
#[inline]
fn monty_fixed_portable<const N: usize, const SQUARE: bool>(
    a: &[Limb; N],
    b: &[Limb; N],
    m: &[Limb; N],
    m_inv: Limb,
) -> [Limb; N] {
    let mut product = [MaybeUninit::<Limb>::uninit(); 8];
    let dst = product.as_mut_ptr().cast::<Limb>();
    // SAFETY: `N in 2..=4` bounds `2 * N <= 8`; each fixed kernel initializes all `2 * N` limbs.
    unsafe {
        if SQUARE {
            match N {
                2 => ArchKernels::sqr_2_unchecked(dst, a.as_ptr()),
                3 => ArchKernels::sqr_3_unchecked(dst, a.as_ptr()),
                _ => ArchKernels::sqr_4_unchecked(dst, a.as_ptr()),
            }
        } else {
            match N {
                2 => ArchKernels::mul_2x2_portable_unchecked(dst, a.as_ptr(), b.as_ptr()),
                3 => ArchKernels::mul_3x3_portable_unchecked(dst, a.as_ptr(), b.as_ptr()),
                _ => ArchKernels::mul_4x4_unchecked(dst, a.as_ptr(), b.as_ptr()),
            }
        }
    }

    let mut pending = false;
    for row in 0..N {
        // SAFETY: `row < N < 2 * N` addresses an initialized product digit.
        let low = unsafe { product.get_unchecked(row).assume_init() };
        let correction = low.wrapping_mul(m_inv);
        // SAFETY: `N >= 2` bounds `m[0]`.
        let (_, high) = ArchKernels::mul_limb_lo_hi(correction, unsafe { *m.get_unchecked(0) });
        // SAFETY: `high <= B - 2`, so adding a binary carry fits `Limb`.
        let mut carry = unsafe { high.unchecked_add(Limb::from(low != 0)) };
        for column in 1..N {
            // SAFETY: `row + column < 2 * N` and `column < N` are in bounds and initialized.
            let (destination, modulus) = unsafe {
                (
                    product.get_unchecked_mut(row.unchecked_add(column)),
                    *m.get_unchecked(column),
                )
            };
            // SAFETY: `0..2N` is initialized.
            let old = unsafe { destination.assume_init() };
            let (digit, next_carry) = correction.carrying_mul_add(modulus, old, carry);
            let _ = destination.write(digit);
            carry = next_carry;
        }
        // SAFETY: `row + N < 2 * N` addresses an initialized upper product limb.
        let destination = unsafe { product.get_unchecked_mut(row.unchecked_add(N)) };
        // SAFETY: `0..2N` is initialized; `old + carry + pending < 2B`.
        let (digit, next_pending) =
            unsafe { destination.assume_init() }.carrying_add(carry, pending);
        let _ = destination.write(digit);
        pending = next_pending;
    }

    // SAFETY: `N + i < 2 * N` addresses the initialized upper half.
    let value: [Limb; N] =
        from_fn(|i| unsafe { product.get_unchecked(N.unchecked_add(i)).assume_init() });
    let mut borrow = false;
    let difference: [Limb; N] = from_fn(|i| {
        // SAFETY: `i < N` bounds both arrays.
        let (digit, modulus) = unsafe { (*value.get_unchecked(i), *m.get_unchecked(i)) };
        let (reduced, next) = digit.borrowing_sub(modulus, borrow);
        borrow = next;
        reduced
    });
    let use_diff = pending == borrow;
    from_fn(|i| {
        // SAFETY: `i < N` bounds both arrays.
        unsafe {
            if use_diff {
                *difference.get_unchecked(i)
            } else {
                *value.get_unchecked(i)
            }
        }
    })
}
