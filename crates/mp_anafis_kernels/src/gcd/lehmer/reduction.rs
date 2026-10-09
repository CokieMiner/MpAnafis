//! Reduction steps for the Lehmer tier.
//!
//! Unequal-width batches retain the longer operand's high contribution.
//! A rejected batch falls back to exact single-limb-quotient division.

#![expect(
    unsafe_code,
    reason = "ordered operand widths and caller-owned output spans establish scalar reduction and unequal matrix-kernel bounds"
)]

use core::cmp::Ordering;

use core_anafis::Limb;

use crate::{
    add::Addition,
    arch::ArchKernels,
    scratch::{LimbSink, ScratchBuffer},
};

use super::Gcd;

impl Gcd {
    /// Replaces ordered `u >= v > 0` with its remainder when the quotient fits
    /// a single limb. Rejection preserves `u`.
    #[expect(
        clippy::too_many_lines,
        reason = "single-limb quotient normalization, 3-by-2 estimate, in-place sub_mul, and add-back share one state without helper indirection"
    )]
    pub fn fast_small_div_step(u: &mut ScratchBuffer, v: &[Limb]) -> Option<Limb> {
        let u_len = u.len();
        let v_len = v.len();
        if v_len < 2 || u_len < v_len || u_len > v_len.wrapping_add(1) {
            return None;
        }

        // SAFETY: u_len >= v_len >= 2 proves both top indices exist.
        let (u_top, v_top) = unsafe {
            (
                *u.get_unchecked(u_len.unchecked_sub(1)),
                *v.get_unchecked(v_len.unchecked_sub(1)),
            )
        };

        // When u is strictly longer than v and u_top > v_top, q >= 2^LIMB_BITS
        // provably exceeds a single limb. Rejecting early hoists this check before
        // computing leading zeros, shifts, or reading secondary/tertiary limbs.
        // Equal leading limbs still admit a single-limb quotient (e.g. u_top ==
        // v_top == B/2 can yield q == B-2), so only strict inequality rejects.
        if u_len > v_len && u_top > v_top {
            return None;
        }

        // Equal widths and matching high limbs give an exact quotient of one.
        if u_len == v_len && u_top == v_top {
            Addition::sub_assign_limbs(u, v);
            return Some(1);
        }

        // SAFETY: u_len >= v_len >= 2 proves both second-from-top indices exist.
        let (u_second, v_second) = unsafe {
            (
                *u.get_unchecked(u_len.unchecked_sub(2)),
                *v.get_unchecked(v_len.unchecked_sub(2)),
            )
        };
        let v_third = if v_len >= 3 {
            // SAFETY: v_len >= 3 proves index v_len - 3 exists.
            unsafe { *v.get_unchecked(v_len.unchecked_sub(3)) }
        } else {
            0
        };

        let shift = v_top.leading_zeros();
        let (d1, d0) = if shift == 0 {
            (v_top, v_second)
        } else {
            // SAFETY: canonical `v_top > 0` and `shift > 0` give `0 < shift < Limb::BITS`.
            unsafe {
                let r_shift = Limb::BITS.unchecked_sub(shift);
                (
                    v_top.unchecked_shl(shift) | v_second.unchecked_shr(r_shift),
                    v_second.unchecked_shl(shift) | v_third.unchecked_shr(r_shift),
                )
            }
        };

        let (un2, un1, un0) = if u_len == v_len {
            let u_third = if u_len >= 3 {
                // SAFETY: u_len >= 3 proves index u_len - 3 exists.
                unsafe { *u.get_unchecked(u_len.unchecked_sub(3)) }
            } else {
                0
            };
            if shift == 0 {
                (0, u_top, u_second)
            } else {
                // SAFETY: `0 < shift < Limb::BITS` so `r_shift` is also in `1..Limb::BITS`.
                unsafe {
                    let r_shift = Limb::BITS.unchecked_sub(shift);
                    (
                        u_top.unchecked_shr(r_shift),
                        u_top.unchecked_shl(shift) | u_second.unchecked_shr(r_shift),
                        u_second.unchecked_shl(shift) | u_third.unchecked_shr(r_shift),
                    )
                }
            }
        } else {
            // SAFETY: u_len == v_len + 1 >= 3 proves index u_len - 3 exists.
            let u_third = unsafe { *u.get_unchecked(u_len.unchecked_sub(3)) };
            let u_fourth = if u_len >= 4 {
                // SAFETY: u_len >= 4 proves index u_len - 4 exists.
                unsafe { *u.get_unchecked(u_len.unchecked_sub(4)) }
            } else {
                0
            };
            if shift == 0 {
                (u_top, u_second, u_third)
            } else {
                // SAFETY: `0 < shift < Limb::BITS` so `r_shift` is also in `1..Limb::BITS`.
                unsafe {
                    let r_shift = Limb::BITS.unchecked_sub(shift);
                    (
                        u_top.unchecked_shl(shift) | u_second.unchecked_shr(r_shift),
                        u_second.unchecked_shl(shift) | u_third.unchecked_shr(r_shift),
                        u_third.unchecked_shl(shift) | u_fourth.unchecked_shr(r_shift),
                    )
                }
            }
        };

        if un2 > d1 || (un2 == d1 && un1 >= d0) {
            return None;
        }

        // Direct one-shot 3-by-2 quotient: avoids precomputing a reciprocal
        // (1 hardware divide + 1 multiply vs 1 divide + 5 multiplies for invert_pi1+udiv_qr_3by2).
        let mut q_hat = estimate_3by2_quotient(un2, un1, un0, d1, d0);
        if q_hat == 0 {
            q_hat = 1;
        }

        let sub_mul = ArchKernels::selected_sub_mul_limbs_unchecked();
        // SAFETY: `u` holds `v_len` (when equal) or `v_len + 1` initialized limbs,
        // disjoint from `v`, and `sub_mul` is a validated CPU backend.
        let (carry, borrow) = unsafe { sub_mul(u.as_mut_ptr(), v.as_ptr(), v_len, q_hat) };
        let underflow = if u_len == v_len {
            // `q_hat` overestimates by at most 1 (3-by-2 bound: 2/B < 1), so when
            // `u_len == v_len` the implied high limb is 0 and `carry + borrow <= 1`;
            // no `u.push(0)` guard allocation is needed.
            (carry | borrow) != 0
        } else {
            // SAFETY: `u_len == v_len + 1` guarantees index `v_len` exists.
            let u_val = unsafe { *u.get_unchecked(v_len) };
            let (diff, uf) = u_val.borrowing_sub(carry, borrow != 0);
            // SAFETY: index `v_len` remains exclusively borrowed.
            unsafe {
                *u.get_unchecked_mut(v_len) = diff;
            }
            uf
        };
        if underflow {
            let add_carry = Addition::add_slice_in_place(u.as_mut_slice(), v);
            if u_len > v_len {
                // SAFETY: `u_len == v_len + 1` guarantees index `v_len` exists;
                // add-back absorbs its carry into the top limb modulo `B^(v_len + 1)`.
                unsafe {
                    let top = u.get_unchecked_mut(v_len);
                    *top = top.wrapping_add(add_carry);
                }
            }
            q_hat = q_hat.wrapping_sub(1);
            u.normalize();
        } else {
            u.normalize();
            if Addition::cmp_limbs(u.as_limbs(), v) != Ordering::Less {
                Addition::sub_assign_limbs(u, v);
                q_hat = q_hat.wrapping_add(1);
            }
        }
        Some(q_hat)
    }
}

/// Computes `floor((un2 * B^2 + un1 * B + un0) / (d1 * B + d0))` directly for
/// normalized `d1 >= B/2` and `(un2, un1) < (d1, d0)` with one hardware divide.
#[inline]
fn estimate_3by2_quotient(un2: Limb, un1: Limb, un0: Limb, d1: Limb, d0: Limb) -> Limb {
    let (mut q_hat, mut rem_hi, mut overflow) = if un2 == d1 {
        let (sum, ov) = un1.overflowing_add(d1);
        (Limb::MAX, sum, ov)
    } else {
        // SAFETY: `d1 >= B/2 > 0` and `un2 < d1` satisfy native division preconditions.
        let (q, r) = unsafe { ArchKernels::divrem_1_unchecked(un1, un2, d1) };
        (q, r, false)
    };
    if !overflow {
        let (mut prod_lo, mut prod_hi) = ArchKernels::mul_limb_lo_hi(q_hat, d0);
        if prod_hi > rem_hi || (prod_hi == rem_hi && prod_lo > un0) {
            q_hat = q_hat.wrapping_sub(1);
            let (next_rem, next_ov) = rem_hi.overflowing_add(d1);
            rem_hi = next_rem;
            overflow = next_ov;
            if !overflow {
                let (next_lo, borrow) = prod_lo.borrowing_sub(d0, false);
                prod_lo = next_lo;
                prod_hi = prod_hi.wrapping_sub(Limb::from(borrow));
                if prod_hi > rem_hi || (prod_hi == rem_hi && prod_lo > un0) {
                    q_hat = q_hat.wrapping_sub(1);
                }
            }
        }
    }
    q_hat
}
