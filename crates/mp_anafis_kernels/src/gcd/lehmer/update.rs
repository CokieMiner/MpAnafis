//! Transactional full-operand Lehmer matrix application.
//!
//! Reference: D. H. Lehmer, "Euclid's Algorithm for Large Numbers",
//! The American Mathematical Monthly 45(4), 227-233, 1938.
//! DOI: 10.2307/2302609.

#![expect(
    unsafe_code,
    reason = "Lehmer updates use validated non-aliasing limb spans and initialize reserved destinations before committing matrix results"
)]

use core::{
    cmp::{max, min},
    mem::swap,
};

use core_anafis::Limb;

use crate::{
    arch::ArchKernels,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch};

impl Gcd {
    /// Applies one Lehmer batch with a per-call fused-kernel policy.
    ///
    /// `None` selects the single-pass stream kernel from the current operand
    /// width; `Some` forces a policy for tuning. Equal-width pairs use that
    /// policy, and unequal-width pairs use the single-pass stream kernel.
    #[expect(
        clippy::too_many_arguments,
        reason = "The dispatched Lehmer batch forwards the full transition matrix, both destinations, and the fused policy in one call."
    )]
    #[inline]
    pub fn lehmer_update_dispatched<D: GcdDispatch>(
        u: &mut ScratchBuffer,
        v: &mut ScratchBuffer,
        next_u: &mut ScratchBuffer,
        next_v: &mut ScratchBuffer,
        u0: Limb,
        v0: Limb,
        u1: Limb,
        v1: Limb,
        even: bool,
        force_fused: Option<bool>,
    ) -> bool {
        let fused = force_fused
            .unwrap_or_else(|| max(u.len(), v.len()) <= D::LEHMER_FUSED_UPDATE_MAX_LIMBS);
        if fused {
            Self::lehmer_update::<true>(u, v, next_u, next_v, u0, v0, u1, v1, even)
        } else {
            Self::lehmer_update::<false>(u, v, next_u, next_v, u0, v0, u1, v1, even)
        }
    }

    /// Applies one Lehmer transition matrix to full-precision operands in place.
    ///
    /// Outlined per mode so each kernel retains dedicated register allocation
    /// without merging fused and separate-pass frames in callers.
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "The Lehmer transition matrix requires four conventional coefficients, an even flag, and paired u/v destination names."
    )]
    pub fn lehmer_update<const FUSED_EQUAL_LENGTH: bool>(
        u: &mut ScratchBuffer,
        v: &mut ScratchBuffer,
        next_u: &mut ScratchBuffer,
        next_v: &mut ScratchBuffer,
        u0: Limb,
        v0: Limb,
        u1: Limb,
        v1: Limb,
        even: bool,
    ) -> bool {
        let u_limbs = u.as_slice();
        let v_limbs = v.as_slice();
        let max_len = max(u_limbs.len(), v_limbs.len());
        if max_len == 0 {
            next_u.clear();
            next_v.clear();
            return true;
        }
        // Every kernel path initializes all max_len output limbs before
        // reading them, so output preparation requires no zero-fill.
        let dst_u = next_u.prepare_write(max_len).as_mut_ptr().cast::<Limb>();
        let dst_v = next_v.prepare_write(max_len).as_mut_ptr().cast::<Limb>();
        let (src_a, src_b, u_pos_coeff, u_neg_coeff, v_pos_coeff, v_neg_coeff) = if even {
            (u_limbs, v_limbs, u0, v0, v1, u1)
        } else {
            (v_limbs, u_limbs, v0, u0, u1, v1)
        };

        // SAFETY: `prepare_write(max_len)` guarantees `max_len` aligned writable
        // limbs disjoint from both borrowed sources; each branch initializes
        // every destination limb before trimming and committing.
        let ok = unsafe {
            if !FUSED_EQUAL_LENGTH && u_limbs.len() == v_limbs.len() {
                sub_mul_separate_passes(
                    dst_u,
                    dst_v,
                    src_a.as_ptr(),
                    src_b.as_ptr(),
                    max_len,
                    u_pos_coeff,
                    u_neg_coeff,
                    v_pos_coeff,
                    v_neg_coeff,
                )
            } else {
                // Evaluate each output stream sequentially: each single-stream
                // pass fits cleanly in GPRs with zero stack spills while the
                // second stream hits L1 cache on the same operand slices.
                let ok_u = sub_mul_stream_unchecked(dst_u, src_a, src_b, u_pos_coeff, u_neg_coeff);
                ok_u && sub_mul_stream_unchecked(dst_v, src_b, src_a, v_pos_coeff, v_neg_coeff)
            }
        };
        if !ok {
            return false;
        }

        let mut new_u_len = max_len;
        while new_u_len > 0 {
            // SAFETY: `new_u_len` is in `1..=max_len` over initialized destinations.
            if unsafe { *dst_u.add(new_u_len.unchecked_sub(1)) } != 0 {
                break;
            }
            // SAFETY: `new_u_len > 0`.
            new_u_len = unsafe { new_u_len.unchecked_sub(1) };
        }
        let mut new_v_len = max_len;
        while new_v_len > 0 {
            // SAFETY: `new_v_len` is in `1..=max_len` over initialized destinations.
            if unsafe { *dst_v.add(new_v_len.unchecked_sub(1)) } != 0 {
                break;
            }
            // SAFETY: `new_v_len > 0`.
            new_v_len = unsafe { new_v_len.unchecked_sub(1) };
        }

        // SAFETY: both destinations are fully initialized on `ok == true` and
        // trimmed lengths are bounded by `max_len`.
        unsafe {
            next_u.commit_len(new_u_len);
            next_v.commit_len(new_v_len);
        }
        swap(u, next_u);
        swap(v, next_v);
        true
    }
}

/// Evaluates `dst = pos_src * pos_coeff - neg_src * neg_coeff` in a single
/// register-resident pass over `max(pos_src.len(), neg_src.len())` limbs.
///
/// Returns `true` iff the exact signed result lies in `[0, B^max_len)`.
/// For coefficient `c`, `carry < c` (or `0` when `c == 0`) is inductive, so
/// both carries occupy one `Limb` and the binary subtraction borrow fits with
/// `neg_carry <= B - 2`.
///
/// # Safety
///
/// `dst` must be aligned and writable for `max(pos_src.len(), neg_src.len())`
/// limbs, disjoint from both initialized source slices.
#[inline]
unsafe fn sub_mul_stream_unchecked(
    dst: *mut Limb,
    pos_src: &[Limb],
    neg_src: &[Limb],
    pos_coeff: Limb,
    neg_coeff: Limb,
) -> bool {
    let pos_len = pos_src.len();
    let neg_len = neg_src.len();
    let common = min(pos_len, neg_len);
    let mut pos_carry: Limb = 0;
    let mut neg_carry: Limb = 0;
    let mut borrow = false;

    for i in 0..common {
        // SAFETY: `i < common <= pos_len, neg_len` and `dst` covers `max_len`.
        let (p, n) = unsafe { (*pos_src.get_unchecked(i), *neg_src.get_unchecked(i)) };
        let (pos_lo, next_pos) = p.carrying_mul(pos_coeff, pos_carry);
        let (neg_lo, next_neg) = n.carrying_mul(neg_coeff, neg_carry);
        let (lo, next_borrow) = pos_lo.borrowing_sub(neg_lo, borrow);
        // SAFETY: `i < common <= max_len`.
        unsafe {
            *dst.add(i) = lo;
        }
        pos_carry = next_pos;
        neg_carry = next_neg;
        borrow = next_borrow;
    }

    if pos_len > neg_len {
        for i in common..pos_len {
            // SAFETY: `i < pos_len == max_len`.
            let p = unsafe { *pos_src.get_unchecked(i) };
            let (pos_lo, next_pos) = p.carrying_mul(pos_coeff, pos_carry);
            let (lo, next_borrow) = pos_lo.borrowing_sub(neg_carry, borrow);
            // SAFETY: `i < pos_len == max_len`.
            unsafe {
                *dst.add(i) = lo;
            }
            pos_carry = next_pos;
            neg_carry = 0;
            borrow = next_borrow;
        }
    } else if neg_len > pos_len {
        for i in common..neg_len {
            // SAFETY: `i < neg_len == max_len`.
            let n = unsafe { *neg_src.get_unchecked(i) };
            let (neg_lo, next_neg) = n.carrying_mul(neg_coeff, neg_carry);
            let (lo, next_borrow) = pos_carry.borrowing_sub(neg_lo, borrow);
            // SAFETY: `i < neg_len == max_len`.
            unsafe {
                *dst.add(i) = lo;
            }
            pos_carry = 0;
            neg_carry = next_neg;
            borrow = next_borrow;
        }
    }

    // SAFETY: `neg_carry <= neg_coeff - 1 <= B - 2` (or 0), so adding binary borrow fits Limb.
    let net_neg = unsafe { neg_carry.unchecked_add(Limb::from(borrow)) };
    pos_carry == net_neg
}

/// Evaluates both equal-width Lehmer streams using two scalar product passes
/// followed by the selected architecture `sub_mul` kernel.
///
/// # Safety
///
/// `src_a` and `src_b` hold `len` initialized limbs; `dst_u` and `dst_v` hold
/// `len` aligned writable limbs disjoint from both sources and each other.
#[expect(
    clippy::too_many_arguments,
    reason = "consumes paired source/destination pointers and four transition coefficients"
)]
#[inline]
unsafe fn sub_mul_separate_passes(
    dst_u: *mut Limb,
    dst_v: *mut Limb,
    src_a: *const Limb,
    src_b: *const Limb,
    len: usize,
    u_pos_coeff: Limb,
    u_neg_coeff: Limb,
    v_pos_coeff: Limb,
    v_neg_coeff: Limb,
) -> bool {
    let mut carry_u: Limb = 0;
    let mut carry_v: Limb = 0;
    for index in 0..len {
        // SAFETY: the caller supplies len initialized source limbs and disjoint
        // writable destinations. This loop initializes both output spans.
        unsafe {
            let (lo_u, next_u) = (*src_a.add(index)).carrying_mul(u_pos_coeff, carry_u);
            let (lo_v, next_v) = (*src_b.add(index)).carrying_mul(v_pos_coeff, carry_v);
            dst_u.add(index).write(lo_u);
            dst_v.add(index).write(lo_v);
            carry_u = next_u;
            carry_v = next_v;
        }
    }
    let sub_mul = ArchKernels::selected_sub_mul_limbs_unchecked();

    // Stream u: dst_u = src_a * u_pos_coeff - src_b * u_neg_coeff.
    // Single-step batches have u_neg_coeff == 0, skipping the O(n) pass.
    let valid_u = if u_neg_coeff == 0 {
        carry_u == 0
    } else {
        // SAFETY: src_b is valid for len reads and dst_u for len initialized,
        // nonaliasing reads/writes. The selector establishes target prerequisites.
        let (carry_neg_u, borrow_u) = unsafe { sub_mul(dst_u, src_b, len, u_neg_coeff) };
        // SAFETY: product carry <= u_neg_coeff - 1 and borrow <= 1 fit Limb.
        carry_u == unsafe { carry_neg_u.unchecked_add(borrow_u) }
    };
    if !valid_u {
        return false;
    }

    // Stream v: dst_v = src_b * v_pos_coeff - src_a * v_neg_coeff.
    if v_neg_coeff == 0 {
        carry_v == 0
    } else {
        // SAFETY: src_a is valid for len reads and dst_v for len initialized,
        // nonaliasing reads/writes; the same selected target remains valid.
        let (carry_neg_v, borrow_v) = unsafe { sub_mul(dst_v, src_a, len, v_neg_coeff) };
        // SAFETY: product carry <= v_neg_coeff - 1 and borrow <= 1 fit Limb.
        carry_v == unsafe { carry_neg_v.unchecked_add(borrow_v) }
    }
}
