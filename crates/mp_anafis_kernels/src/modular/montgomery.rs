//! Montgomery domains, scratch storage, and CIOS/product multiplication for
//! positive odd moduli.
//!
//! # References
//!
//! - P. L. Montgomery, "Modular Multiplication Without Trial Division",
//!   *Mathematics of Computation* 44(170), 519–521, 1985.
//!   DOI: 10.1090/S0025-5718-1985-0777282-X.
//! - Ç. K. Koç, T. Acar, and B. S. Kaliski Jr., "Analyzing and Comparing
//!   Montgomery Multiplication Algorithms", *IEEE Micro* 16(3), 26–33, 1996.
//!   DOI: 10.1109/40.502403. Small-modulus multiplication uses CIOS;
//!   large-modulus reduction forms the radix-inverse product separately.

#![expect(
    unsafe_code,
    reason = "Odd moduli and materialized limb widths bound initialized carry slots and disjoint row spans"
)]
#![expect(
    clippy::self_named_module_files,
    reason = "private Montgomery domain fields require implementation children beneath their type owner; mod.rs files remain structural registries"
)]

use core::{
    cmp::Ordering,
    ptr::{copy_nonoverlapping, eq, write_bytes},
};

use core_anafis::Limb;

use crate::{
    add::Addition,
    arch::ArchKernels,
    div::Division,
    mul::{MulScratch, Schoolbook, TierCeiling},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{InlineMontgomery, LimbMontgomery, Modular, ModularDispatch, PowerTable};

mod inverse;
mod power;
mod reduction;

/// Reusable product, coefficient, high-product, and multiplication storage for
/// Montgomery reduction and exponentiation.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct MontgomeryScratch {
    /// Product workspace for squaring, wide multiplication, and scalar REDC.
    pub product: ScratchBuffer,
    /// Reduction coefficient `q = t_low * M^-1 mod R`.
    pub coefficients: ScratchBuffer,
    /// High-product or cyclic-product correction workspace.
    pub high_product: ScratchBuffer,
    /// Carry-certification workspace for `HighProduct` or low-prefix padding.
    pub carry_product: ScratchBuffer,
    /// Scratch workspace delegated to multiplication kernels.
    pub multiplication: MulScratch,
}

/// Montgomery reduction domain for modular arithmetic with positive odd moduli.
///
/// Stores the modulus `M` and precomputed constants for `R = B^n`, where
/// `B = 2^LIMB_BITS` and `n = M.len()`:
/// - `modulus`: canonical odd modulus `M`
/// - `m_inv`: `-M^-1 mod B`
/// - `m_inv2`: `-M^-1 mod B^2` (`[m_inv, 0]` when `n == 1`)
/// - `inverse`: `M^-1 mod R` when `n > D::MONTGOMERY_CIOS_MAX_LIMBS`
/// - `r2`: `R^2 mod M` when `ENCODE` is requested at construction
#[derive(Clone, Debug)]
pub struct MontgomeryDomain {
    modulus: ScratchBuffer,
    m_inv: Limb,
    m_inv2: [Limb; 2],
    inverse: ScratchBuffer,
    r2: ScratchBuffer,
}

impl MontgomeryDomain {
    /// Prepares reduction modulo a canonical positive odd modulus.
    ///
    /// `ENCODE` also prepares `R^2 mod M` for transformations and powers.
    /// Raw Montgomery products use `ENCODE = false` and skip that division.
    #[must_use]
    pub fn new<D: ModularDispatch, const ENCODE: bool>(modulus: &[Limb]) -> Self {
        debug_assert!(
            modulus.first().is_some_and(|&low| (low & 1) != 0)
                && modulus.last().is_some_and(|&high| high != 0),
            "Montgomery modulus must be canonical, non-zero, and odd"
        );
        // SAFETY: callers establish a canonical positive odd modulus.
        let m0 = unsafe { *modulus.get_unchecked(0) };
        let n = modulus.len();
        let inverse_limb = Division::modular_inverse_limb(m0);
        // The cancellation coefficient is the negative inverse modulo B.
        let m_inv = inverse_limb.wrapping_neg();
        let m_inv2 = if n >= 2 {
            // SAFETY: `n >= 2` bounds `modulus[1]`.
            let m1 = unsafe { *modulus.get_unchecked(1) };
            // With `inv0 = M^-1 mod B` and `m0 * inv0 = 1 + hi * B`, one Hensel step
            // gives `inv1 = -(hi + m1 * inv0) * inv0 mod B` satisfying
            // `M * (inv0 + inv1 * B) == 1 (mod B^2)`. Since `inv0` is odd (`!= 0`),
            // negating modulo `B^2` borrows once into limb 1: `-M^-1 mod B^2 = [m_inv, !inv1]`.
            let (_, hi) = ArchKernels::mul_limb_lo_hi(m0, inverse_limb);
            let err = hi.wrapping_add(m1.wrapping_mul(inverse_limb));
            let inv1 = err.wrapping_mul(inverse_limb).wrapping_neg();
            [m_inv, !inv1]
        } else {
            [m_inv, 0]
        };
        let inverse = if n > D::MONTGOMERY_CIOS_MAX_LIMBS {
            Self::inverse_mod_radix::<D>(modulus, inverse_limb)
        } else {
            ScratchBuffer::new()
        };
        let mut r2 = ScratchBuffer::new();
        if ENCODE {
            if n == 1 {
                if m0 > 1 {
                    // SAFETY: m0 > 1 bounds the high limb of B = (1, 0), and
                    // B mod m0 < m0 bounds the high limb of B^2 mod m0.
                    let square = unsafe {
                        let (_, one) = ArchKernels::divrem_1_unchecked(0, 1, m0);
                        let (_, square) = ArchKernels::divrem_1_unchecked(0, one, m0);
                        square
                    };
                    r2.set_limb(square);
                }
            } else {
                // SAFETY: a materialized Limb slice has at most isize::MAX / 2
                // limbs, so `2 * n` and `2 * n + 1` fit usize on all targets.
                let (two_n, radix_len) = unsafe {
                    let two_n = n.unchecked_mul(2);
                    (two_n, two_n.unchecked_add(1))
                };
                let mut radix_square = ScratchBuffer::new();
                let words = radix_square.prepare_zeroed(radix_len);
                // SAFETY: `two_n < radix_len` bounds the sole set top limb.
                unsafe {
                    *words.get_unchecked_mut(two_n) = 1;
                }
                Division::rem_unscratched::<D>(&radix_square, modulus, &mut r2);
            }
        }
        let mut owned_modulus = ScratchBuffer::acquire(n);
        owned_modulus.copy_from_limbs(modulus);
        Self {
            modulus: owned_modulus,
            m_inv,
            m_inv2,
            inverse,
            r2,
        }
    }

    /// Returns the canonical odd modulus limbs.
    #[must_use]
    #[inline]
    pub fn modulus(&self) -> &[Limb] {
        self.modulus.as_slice()
    }

    /// Returns `-M^-1 mod B`.
    #[must_use]
    #[inline]
    pub const fn m_inv(&self) -> Limb {
        self.m_inv
    }

    /// Returns `M^-1 mod R` when wide product reduction is active, or empty for CIOS.
    #[must_use]
    #[inline]
    pub fn inverse(&self) -> &[Limb] {
        self.inverse.as_slice()
    }

    /// Returns `R^2 mod M` (empty unless `ENCODE = true` and `M > 1`).
    #[must_use]
    #[inline]
    pub fn r2(&self) -> &[Limb] {
        self.r2.as_slice()
    }

    /// Writes `a * R mod M` into `out`; construction must request `ENCODE = true`.
    pub fn transform_into<D: ModularDispatch>(
        &self,
        a: &[Limb],
        out: &mut impl LimbSink,
        scratch: &mut MontgomeryScratch,
    ) {
        if a.is_empty() || self.modulus.as_slice() == [1] {
            out.clear();
            return;
        }
        if a.len() > self.modulus.len() {
            // Reducing `a` establishes `rem < M < R`, hence `rem * r2 < M * R`.
            let mut rem = ScratchBuffer::new();
            Division::rem_unscratched::<D>(a, &self.modulus, &mut rem);
            self.mul_into::<D>(&rem, &self.r2, out, scratch);
        } else {
            // Equal or shorter limb width establishes `a < R`; `r2 < M`, so `a * r2 < R * M`.
            self.mul_into::<D>(a, &self.r2, out, scratch);
        }
    }

    /// Squares a Montgomery residue (`a^2 * R^-1 mod M`) into `out`, reusing `scratch`.
    ///
    /// Requires `a^2 < M * R`.
    pub fn square_into<D: ModularDispatch>(
        &self,
        a: &[Limb],
        out: &mut impl LimbSink,
        scratch: &mut MontgomeryScratch,
    ) {
        if a.is_empty() || self.modulus.as_slice() == [1] {
            out.clear();
            return;
        }
        let n = self.modulus.len();
        let a_len = a.len();
        // SAFETY: `a` is a materialized slice (<= isize::MAX / 2 limbs), so `2 * a_len` fits usize.
        let sqr_len = unsafe { a_len.unchecked_mul(2) };
        if self.inverse.is_empty() {
            // SAFETY: materialized modulus has `n <= isize::MAX / 2` limbs, so `2 * n` fits usize.
            let double_n = unsafe { n.unchecked_mul(2) };
            debug_assert!(
                sqr_len <= double_n,
                "Montgomery square input satisfies a < R"
            );
            let dst = scratch.product.prepare_write(double_n);
            // SAFETY: `sqr_len <= double_n`; Schoolbook initializes `0..sqr_len`
            // without a zero pass, and optional zero-fill initializes `sqr_len..double_n`.
            unsafe {
                Schoolbook::sqr_nonempty(dst.get_unchecked_mut(..sqr_len), a);
                if sqr_len < double_n {
                    write_bytes(
                        dst.as_mut_ptr().cast::<Limb>().add(sqr_len),
                        0,
                        double_n.unchecked_sub(sqr_len),
                    );
                }
                scratch.product.commit_len(double_n);
            }
            self.reduce_scalar_buffer(scratch.product.as_mut_slice(), out);
            return;
        }
        let buf_len = sqr_len.max(n);
        if a_len >= D::SQR_KARATSUBA_THRESHOLD
            && let Some(work_len) = D::sqr_scratch_len_default(a_len, TierCeiling::Full)
        {
            let dst = scratch.product.prepare_zeroed(buf_len);
            let work = scratch.multiplication.prepare(work_len);
            // SAFETY: `sqr_len <= buf_len`; `dst` is zeroed so any trailing tail is already zero.
            D::sqr(
                unsafe { dst.get_unchecked_mut(..sqr_len) },
                a,
                work,
                TierCeiling::Full,
            );
        } else {
            let dst = scratch.product.prepare_write(buf_len);
            // SAFETY: `sqr_len <= buf_len`; Schoolbook initializes `0..sqr_len`
            // and optional zero-fill initializes `sqr_len..buf_len`.
            unsafe {
                Schoolbook::sqr_nonempty(dst.get_unchecked_mut(..sqr_len), a);
                if sqr_len < buf_len {
                    write_bytes(
                        dst.as_mut_ptr().cast::<Limb>().add(sqr_len),
                        0,
                        buf_len.unchecked_sub(sqr_len),
                    );
                }
                scratch.product.commit_len(buf_len);
            }
        }
        self.reduce_product_parts::<D>(
            &scratch.product,
            out,
            &mut scratch.coefficients,
            &mut scratch.high_product,
            &mut scratch.carry_product,
            &mut scratch.multiplication,
        );
    }

    /// Multiplies Montgomery residues (`a * b * R^-1 mod M`) into `out`, reusing `scratch`.
    ///
    /// Requires `a * b < M * R` (satisfied whenever `a < R` and `b < M`, or vice versa).
    pub fn mul_into<D: ModularDispatch>(
        &self,
        a: &[Limb],
        b: &[Limb],
        out: &mut impl LimbSink,
        scratch: &mut MontgomeryScratch,
    ) {
        if eq(a.as_ptr(), b.as_ptr()) && a.len() == b.len() {
            self.square_into::<D>(a, out, scratch);
            return;
        }
        if a.is_empty() || b.is_empty() || self.modulus.as_slice() == [1] {
            out.clear();
            return;
        }
        let m_limbs = self.modulus.as_slice();
        let n = m_limbs.len();

        // Coarsely Integrated Operand Scanning bounds scratch to n limbs plus a binary carry.
        if self.inverse.is_empty() {
            // Commutativity lets an n-limb operand take the inner `b` slot with zero padding copy.
            let (a_limbs, b_limbs) = if b.len() < n && a.len() >= n {
                (b, a)
            } else {
                (a, b)
            };
            let a_len = a_limbs.len();
            let b_len = b_limbs.len();
            let out_limbs = out.prepare_zeroed(n);
            let b_slice = if b_len >= n {
                // SAFETY: this branch proves `n <= b_len`; the prefix is disjoint from `out`.
                unsafe { b_limbs.get_unchecked(..n) }
            } else {
                let padded = scratch.product.prepare_write(n);
                // SAFETY: `b_len < n`; copying `b_limbs` and zeroing the tail initializes `0..n`.
                unsafe {
                    let ptr = padded.as_mut_ptr().cast::<Limb>();
                    copy_nonoverlapping(b_limbs.as_ptr(), ptr, b_len);
                    write_bytes(ptr.add(b_len), 0, n.unchecked_sub(b_len));
                    scratch.product.commit_len(n);
                }
                scratch.product.as_slice()
            };

            let mut c_prev: Limb = 0;
            let monty_step = ArchKernels::selected_monty_redc_step_unchecked();
            // SAFETY: nonzero modulus guarantees `n > 0`, so `n - 1 < n`.
            let last_index = unsafe { n.unchecked_sub(1) };
            for i in 0..n {
                let a_i = if i < a_len {
                    // SAFETY: `i < a_len` guarantees an initialized limb.
                    unsafe { *a_limbs.get_unchecked(i) }
                } else {
                    0
                };
                // SAFETY: `out_limbs`, `b_slice`, and `m_limbs` each hold `n`
                // initialized limbs; `out_limbs` is disjoint from both inputs.
                let mut c_out = unsafe {
                    monty_step(
                        out_limbs.as_mut_ptr(),
                        b_slice.as_ptr(),
                        m_limbs.as_ptr(),
                        n,
                        a_i,
                        self.m_inv,
                    )
                };
                if c_prev != 0 {
                    // SAFETY: `last_index = n - 1 < n` bounds the top output limb.
                    let out_top = unsafe { out_limbs.get_unchecked_mut(last_index) };
                    let (sum, ov) = out_top.overflowing_add(c_prev);
                    *out_top = sum;
                    // SAFETY: `T_{i+1} < M + b < 2 * R` proves `c_out + ov <= 1`.
                    c_out = unsafe { c_out.unchecked_add(Limb::from(ov)) };
                }
                c_prev = c_out;
            }
            // Since `a * b < M * R`, the accumulated value `c_prev * R + out_limbs`
            // is strictly below `2 * M`, so one subtraction restores `[0, M)`.
            if c_prev != 0 || Addition::cmp_limbs(out_limbs, m_limbs) != Ordering::Less {
                let borrow = Addition::sub_slice_in_place(out_limbs, m_limbs);
                debug_assert_eq!(borrow, c_prev, "CIOS correction consumes the top carry");
            }
            out.normalize();
            return;
        }
        // SAFETY: materialized Limb slices each occupy <= isize::MAX bytes, so sum fits usize.
        let prod_len = unsafe { a.len().unchecked_add(b.len()) };
        let buf_len = prod_len.max(n);
        let dst = scratch.product.prepare_write(buf_len);
        // SAFETY: both operands are nonempty and disjoint from `scratch.product`;
        // `prod_len <= buf_len`, and optional zero-fill covers `prod_len..buf_len`.
        unsafe {
            let _ = D::mul_nonempty_distinct_into_uninit(
                a,
                b,
                dst.get_unchecked_mut(..prod_len),
                &mut scratch.multiplication,
            );
            if prod_len < buf_len {
                write_bytes(
                    dst.as_mut_ptr().cast::<Limb>().add(prod_len),
                    0,
                    buf_len.unchecked_sub(prod_len),
                );
            }
            scratch.product.commit_len(buf_len);
        }
        self.reduce_product_parts::<D>(
            &scratch.product,
            out,
            &mut scratch.coefficients,
            &mut scratch.high_product,
            &mut scratch.carry_product,
            &mut scratch.multiplication,
        );
    }
}
