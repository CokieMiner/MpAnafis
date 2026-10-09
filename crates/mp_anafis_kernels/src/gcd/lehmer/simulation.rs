//! Leading-limb extraction and quotient simulation for Lehmer reduction.

#![expect(
    unsafe_code,
    reason = "ordered leading windows establish operand indices, positive divisors, and nonoverflowing Euclidean coefficient updates"
)]

use core::{
    cmp::Ordering,
    mem::swap,
    num::NonZeroUsize,
    ops::{Div, Rem},
};

use core_anafis::{DoubleLimb, LIMB_BITS, Limb};

use crate::arch::ArchKernels;

use super::{Gcd, GcdDispatch};

impl Gcd {
    /// Dispatches Lehmer quotient simulation, selecting double-limb simulation
    /// when operands are wide and equal in length, and single-limb simulation otherwise.
    ///
    /// `on_quotient` receives the accepted prefix in execution order. Its state
    /// is speculative until the caller accepts the full-width matrix update;
    /// an empty closure compiles out of ordinary and extended GCD.
    /// The canonical operands satisfy `u >= v`, and `v` has at least two limbs.
    #[inline]
    pub fn simulate_step<D: GcdDispatch, const SMALL_QUOTIENTS: bool>(
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        force_wide: Option<bool>,
        branchless: bool,
        on_quotient: impl FnMut(Limb),
    ) -> (Limb, Limb, Limb, Limb, bool) {
        let u_len = u_limbs.len();
        let v_len = v_limbs.len();
        let use_wide = force_wide.unwrap_or(v_len >= D::WIDE_LEHMER_THRESHOLD);
        if use_wide && u_len >= 3 && u_len == v_len {
            let (u_hat, v_hat) = Self::extract_top_two_limbs(u_limbs, v_limbs);
            Self::lehmer_simulate_wide::<SMALL_QUOTIENTS>(u_hat, v_hat, on_quotient)
        } else {
            let (u_hat, v_hat) = extract_top_limb(u_limbs, v_limbs);
            if branchless {
                Self::lehmer_simulate::<true>(u_hat, v_hat, on_quotient)
            } else {
                Self::lehmer_simulate::<false>(u_hat, v_hat, on_quotient)
            }
        }
    }

    /// Extracts the two leading normalized limbs used by wide Lehmer simulation.
    ///
    /// For radix `B`, `n = u.len() >= 2`, and `s = leading_zeros(top(u))`,
    /// returns `floor(u * 2^s / B^(n-2))` and `floor(v * 2^s / B^(n-2))`.
    /// Both magnitudes are canonical, `u >= v`, and `v` has `n` or `n-1` limbs.
    /// Missing aligned words are zero. Transition coefficients remain one limb.
    #[must_use]
    #[expect(
        clippy::as_conversions,
        reason = "exact Limb-sized halves widen into DoubleLimb without loss"
    )]
    pub fn extract_top_two_limbs(u_limbs: &[Limb], v_limbs: &[Limb]) -> (DoubleLimb, DoubleLimb) {
        let len = u_limbs.len();
        let v_len = v_limbs.len();
        debug_assert!(
            len >= 2 && len.checked_sub(v_len).is_some_and(|gap| gap <= 1),
            "wide Lehmer extraction requires ordered widths differing by at most one limb"
        );
        // SAFETY: len>=2 proves u's top two words exist. v_len is len or
        // len-1, so the aligned second word exists in both spans. Canonical
        // u has a positive top word. All reads retain initialized immutable
        // borrows; the absent aligned v top is zero.
        let (top_u, next_u, top_v, next_v) = unsafe {
            let last = len.unchecked_sub(1);
            let second = len.unchecked_sub(2);
            let top_u = NonZeroUsize::new_unchecked(*u_limbs.get_unchecked(last));
            let top_v = if v_len == len {
                *v_limbs.get_unchecked(last)
            } else {
                0
            };
            (
                top_u,
                *u_limbs.get_unchecked(second),
                top_v,
                *v_limbs.get_unchecked(second),
            )
        };
        let shift = top_u.leading_zeros();
        if shift == 0 {
            // No third word contributes when the top word is normalized.
            return (
                ((top_u.get() as DoubleLimb) << LIMB_BITS) | next_u as DoubleLimb,
                ((top_v as DoubleLimb) << LIMB_BITS) | next_v as DoubleLimb,
            );
        }
        let (third_u, third_v) = if len >= 3 {
            // SAFETY: len>=3 and v_len>=len-1 prove that len-3 is an
            // initialized index in both immutable input spans.
            unsafe {
                let third = len.unchecked_sub(3);
                (*u_limbs.get_unchecked(third), *v_limbs.get_unchecked(third))
            }
        } else {
            (0, 0)
        };
        // SAFETY: the nonzero top word bounds shift below Limb::BITS. This
        // branch has shift>0, so the shared complementary shift is also in
        // [1,Limb::BITS). Each shift stays below the native word width.
        let (high_u, low_u, high_v, low_v) = unsafe {
            let lower_shift = Limb::BITS.unchecked_sub(shift);
            (
                top_u.get().unchecked_shl(shift) | next_u.unchecked_shr(lower_shift),
                next_u.unchecked_shl(shift) | third_u.unchecked_shr(lower_shift),
                top_v.unchecked_shl(shift) | next_v.unchecked_shr(lower_shift),
                next_v.unchecked_shl(shift) | third_v.unchecked_shr(lower_shift),
            )
        };
        (
            ((high_u as DoubleLimb) << LIMB_BITS) | low_u as DoubleLimb,
            ((high_v as DoubleLimb) << LIMB_BITS) | low_v as DoubleLimb,
        )
    }

    /// Simulates Lehmer steps from two ordered leading limbs (`u_hat >= v_hat`).
    ///
    /// A quotient of one uses a subtraction and addition without multiplication
    /// in both simulation phases. `SMALL_QUOTIENTS` extends the wide phase to
    /// three exact subtractions; HGCD leaves enable it to avoid division for
    /// quotients two and three.
    ///
    /// The matrix coefficients are capped at `Limb::MAX`; once a coefficient would
    /// need a wider representation, the valid prefix accumulated so far is
    /// returned and the caller can resume with the full operands.
    #[expect(
        clippy::as_conversions,
        reason = "exact Limb/DoubleLimb boundary narrowing follows proved range checks"
    )]
    #[cfg_attr(
        target_pointer_width = "32",
        expect(
            clippy::cast_possible_truncation,
            reason = "DoubleLimb (u64) is narrowed to Limb (u32) on 32-bit targets after checking <= Limb::MAX."
        )
    )]
    pub fn lehmer_simulate_wide<const SMALL_QUOTIENTS: bool>(
        mut u_hat: DoubleLimb,
        mut v_hat: DoubleLimb,
        mut on_quotient: impl FnMut(Limb),
    ) -> (Limb, Limb, Limb, Limb, bool) {
        debug_assert!(u_hat >= v_hat, "leading windows preserve operand order");
        let (mut u_0, mut v_0, mut u_1, mut v_1) = (1_usize, 0_usize, 0_usize, 1_usize);
        let mut even = true;
        let half_bits = LIMB_BITS >> 1;
        // B = T^2 with T = 2^(LIMB_BITS/2). Once both windows are below
        // B*T, discarding half a limb leaves single-limb windows. The combined
        // exponent 3*LIMB_BITS/2 is below DoubleLimb's 2*LIMB_BITS on all
        // supported widths (16, 32, 64); neither shift discards a set bit.
        let narrow_limit: DoubleLimb = (1 << LIMB_BITS) << half_bits;

        loop {
            if v_hat == 0 {
                return (u_0, v_0, u_1, v_1, even);
            }
            if (u_hat | v_hat) < narrow_limit {
                break;
            }

            // Ordered windows (`u_hat >= v_hat > 0`) guarantee `q >= 1`.
            // SAFETY: `u_hat >= v_hat` on entry and after every `(v_hat, rem)` step.
            let mut rem = unsafe { u_hat.unchecked_sub(v_hat) };
            let (q_limb, update_u, update_v) = if rem < v_hat {
                // `q == 1` (~41.5% of Euclidean steps): two native additions
                // replace two 128-bit multiplies and skip the `q > Limb::MAX` test.
                let (cand_u, ov_u) = u_0.overflowing_add(u_1);
                let (cand_v, ov_v) = v_0.overflowing_add(v_1);
                if ov_u | ov_v {
                    return (u_0, v_0, u_1, v_1, even);
                }
                (1_usize, cand_u, cand_v)
            } else {
                let mut q: DoubleLimb = 1;
                if SMALL_QUOTIENTS {
                    // SAFETY: `rem >= v_hat` in this branch.
                    rem = unsafe { rem.unchecked_sub(v_hat) };
                    q = 2;
                    if rem >= v_hat {
                        // SAFETY: branch checks `rem >= v_hat`.
                        rem = unsafe { rem.unchecked_sub(v_hat) };
                        q = 3;
                    }
                }
                if rem >= v_hat {
                    let (residual_q, residual_rem) = Self::div_rem_wide(rem, v_hat);
                    q = q.wrapping_add(residual_q);
                    rem = residual_rem;
                }
                if q > Limb::MAX as DoubleLimb {
                    return (u_0, v_0, u_1, v_1, even);
                }
                let q_limb = q as Limb;
                let (cand_u, hi_u) = q_limb.carrying_mul(u_1, u_0);
                let (cand_v, hi_v) = q_limb.carrying_mul(v_1, v_0);
                if (hi_u | hi_v) != 0 {
                    return (u_0, v_0, u_1, v_1, even);
                }
                (q_limb, cand_u, cand_v)
            };

            // For R = c*U-d*V the adverse truncation coefficient is d.
            // The divisor inherits this bound from the preceding accepted
            // remainder (and starts with adverse coefficient zero), so only
            // the newly computed remainder needs an acceptance comparison.
            let adverse = if even { update_v } else { update_u };
            if rem < adverse as DoubleLimb {
                return (u_0, v_0, u_1, v_1, even);
            }

            on_quotient(q_limb);
            (u_hat, v_hat) = (v_hat, rem);
            (u_0, u_1) = (u_1, update_u);
            (v_0, v_1) = (v_1, update_v);
            even = !even;
        }

        // Let P be the local transition after truncation. Keeping both new
        // remainders >= 2T bounds every entry of P by (B-1)/(2T) < T/2.
        // The lost half-limb contributes less than T/2 to each scaled error.
        // Before original-input truncation error, the remainders therefore
        // exceed 2B-B/2. Their nonnegative inverse matrix reconstructs the
        // initial windows, both below B^2, bounding every matrix entry below B.
        // Original-input truncation then contributes less than B/T = T. Thus
        // a simulated remainder >= 2T is strictly positive for the full input.
        // This fixed guard replaces per-step adverse-coefficient comparisons.
        // LIMB_BITS/2 + 1 < LIMB_BITS for every supported width.
        let minimum: Limb = 2 << half_bits;
        let mut narrow_u = (u_hat >> half_bits) as Limb;
        let mut narrow_v = (v_hat >> half_bits) as Limb;
        if narrow_v < minimum {
            return (u_0, v_0, u_1, v_1, even);
        }
        loop {
            // SAFETY: `narrow_u >= narrow_v >= minimum > 0` holds on entry and
            // is preserved by every `(narrow_v, rem)` transition.
            let mut rem = unsafe { narrow_u.unchecked_sub(narrow_v) };
            let (q, update_u, update_v) = if rem < narrow_v {
                if rem < minimum {
                    break;
                }
                // SAFETY: `narrow_v` and `rem >= 2T` bound every matrix entry below `B`.
                unsafe { (1_usize, u_1.unchecked_add(u_0), v_1.unchecked_add(v_0)) }
            } else {
                // SAFETY: entry and every accepted remainder preserve
                // narrow_v >= 2^(LIMB_BITS/2+1) > 0. The numerator's high
                // limb is zero, so the residual quotient fits Limb.
                let (residual_q, residual_rem) =
                    unsafe { ArchKernels::divrem_1_unchecked(rem, 0, narrow_v) };
                rem = residual_rem;
                if rem < minimum {
                    break;
                }
                // SAFETY: `narrow_v >= minimum >= 4` gives `residual_q < B/4`, so
                // `residual_q + 1` fits `Limb`, and the half-limb stopping rule
                // bounds every updated matrix entry strictly below `B`.
                unsafe {
                    let q = residual_q.unchecked_add(1);
                    (
                        q,
                        q.unchecked_mul(u_1).unchecked_add(u_0),
                        q.unchecked_mul(v_1).unchecked_add(v_0),
                    )
                }
            };
            on_quotient(q);
            (narrow_u, narrow_v) = (narrow_v, rem);
            (u_0, u_1) = (u_1, update_u);
            (v_0, v_1) = (v_1, update_v);
            even = !even;
        }
        (u_0, v_0, u_1, v_1, even)
    }

    /// Simulates an accepted quotient prefix from ordered one-limb windows.
    /// Zero divisor windows return the identity; accepted remainders bound
    /// their adverse truncation coefficient. The callback receives each quotient.
    pub fn lehmer_simulate<const BRANCHLESS: bool>(
        mut u_hat: Limb,
        v_hat: Limb,
        mut on_quotient: impl FnMut(Limb),
    ) -> (Limb, Limb, Limb, Limb, bool) {
        debug_assert!(u_hat >= v_hat, "leading windows preserve operand order");
        let mut u_0: Limb = 1;
        let mut v_0: Limb = 0;
        let mut u_1: Limb = 0;
        let mut v_1: Limb = 1;
        let mut even = true;
        let Some(mut divisor) = NonZeroUsize::new(v_hat) else {
            return (u_0, v_0, u_1, v_1, even);
        };

        // Ordered windows give q >= 1. Each accepted remainder is below
        // v_hat and at least its positive adverse coefficient, so subsequent
        // iterations retain both ordering and a nonzero divisor.
        loop {
            let denominator = divisor.get();
            // SAFETY: ordered windows preserve `u_hat >= denominator`.
            let mut rem = unsafe { u_hat.unchecked_sub(denominator) };
            let (q, update_u, update_v) = if !BRANCHLESS && rem < denominator {
                // `q == 1` fast path (~41.5% of steps): skip both multiplies.
                // SAFETY: exact Euclid on one-limb windows bounds every entry <= Limb::MAX.
                unsafe { (1_usize, u_1.unchecked_add(u_0), v_1.unchecked_add(v_0)) }
            } else {
                let mut q = if BRANCHLESS {
                    let second = Limb::from(rem >= denominator);
                    rem = rem.wrapping_sub(denominator & 0_usize.wrapping_sub(second));
                    let third = Limb::from(rem >= denominator);
                    rem = rem.wrapping_sub(denominator & 0_usize.wrapping_sub(third));
                    1_usize.wrapping_add(second).wrapping_add(third)
                } else {
                    // `!BRANCHLESS` already checked `rem >= denominator` above.
                    // SAFETY: `rem >= denominator` in this branch.
                    rem = unsafe { rem.unchecked_sub(denominator) };
                    if rem >= denominator {
                        // SAFETY: branch checks `rem >= denominator`.
                        rem = unsafe { rem.unchecked_sub(denominator) };
                        3
                    } else {
                        2
                    }
                };
                if rem >= denominator {
                    let residual_q = Div::div(rem, divisor);
                    let residual_rem = Rem::rem(rem, divisor);
                    // SAFETY: the total quotient is floor(u_hat/denominator)<=
                    // u_hat<=Limb::MAX. The partial quotients sum to that value.
                    q = unsafe { q.unchecked_add(residual_q) };
                    rem = residual_rem;
                }
                // SAFETY: this is exact Euclid on the original one-limb windows.
                // Every coefficient, including the zero-remainder row, is bounded
                // by an original window divided by their GCD, hence <= Limb::MAX.
                // Each nonnegative product is no greater than its complete sum.
                unsafe {
                    (
                        q,
                        q.unchecked_mul(u_1).unchecked_add(u_0),
                        q.unchecked_mul(v_1).unchecked_add(v_0),
                    )
                }
            };

            // The previous accepted remainder already bounds this divisor's
            // adverse coefficient. Only the new negative term needs checking.
            let adverse = if even { update_v } else { update_u };
            if rem < adverse {
                break;
            }

            on_quotient(q);
            u_hat = denominator;
            // Every orientation's adverse coefficient is positive: it starts
            // at one and follows positive-quotient Euclidean column additions.
            // SAFETY: acceptance proves rem>=adverse>=1. Carry this invariant
            // in the divisor's type instead of an assumption at each division.
            divisor = unsafe { NonZeroUsize::new_unchecked(rem) };
            u_0 = update_u;
            v_0 = update_v;

            swap(&mut u_0, &mut u_1);
            swap(&mut v_0, &mut v_1);
            even = !even;
        }

        (u_0, v_0, u_1, v_1, even)
    }
}

/// Extracts the leading normalized limb used by Lehmer simulation.
///
/// Both inputs must contain at least two limbs and `u_limbs` must not be
/// shorter than `v_limbs`.
fn extract_top_limb(u_limbs: &[Limb], v_limbs: &[Limb]) -> (Limb, Limb) {
    let u_len = u_limbs.len();
    let v_len = v_limbs.len();
    debug_assert!(v_len >= 2, "Lehmer extraction requires two divisor limbs");
    debug_assert!(u_len >= v_len, "Lehmer operands must be ordered");

    // SAFETY: the preconditions above prove both indices are in `u_limbs` and
    // the top limb of canonical `u_limbs` is nonzero (`lz < Limb::BITS`).
    let (top_u, next_u) = unsafe {
        (
            NonZeroUsize::new_unchecked(*u_limbs.get_unchecked(u_len.unchecked_sub(1))),
            *u_limbs.get_unchecked(u_len.unchecked_sub(2)),
        )
    };
    let lz = top_u.leading_zeros();
    // SAFETY: caller guarantees u_len >= v_len.
    let limb_diff = unsafe { u_len.unchecked_sub(v_len) };

    if lz == 0 {
        let v_hat = if limb_diff == 0 {
            // SAFETY: `v_len >= 2` proves the top index exists.
            unsafe { *v_limbs.get_unchecked(v_len.unchecked_sub(1)) }
        } else {
            0
        };
        return (top_u.get(), v_hat);
    }

    // SAFETY: `0 < lz < Limb::BITS`, so `complement = Limb::BITS - lz` is in `1..Limb::BITS`.
    let complement = unsafe { Limb::BITS.unchecked_sub(lz) };
    // SAFETY: both `lz` and `complement` are strictly below `Limb::BITS`.
    let u_hat = unsafe { top_u.get().unchecked_shl(lz) | next_u.unchecked_shr(complement) };
    let v_hat = match limb_diff.cmp(&1) {
        Ordering::Greater => 0,
        Ordering::Equal => {
            // SAFETY: `v_len >= 2` proves the top index exists and `complement < Limb::BITS`.
            unsafe { (*v_limbs.get_unchecked(v_len.unchecked_sub(1))).unchecked_shr(complement) }
        }
        Ordering::Less => {
            // SAFETY: `v_len >= 2` proves both indices exist and shifts are in `1..Limb::BITS`.
            unsafe {
                let top_v = *v_limbs.get_unchecked(v_len.unchecked_sub(1));
                let next_v = *v_limbs.get_unchecked(v_len.unchecked_sub(2));
                top_v.unchecked_shl(lz) | next_v.unchecked_shr(complement)
            }
        }
    };

    (u_hat, v_hat)
}
