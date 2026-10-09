//! Reusable-output division dispatch over canonical limb slices.
//!
//! [`Division`] selects the algorithm and writes caller-owned [`LimbSink`]
//! outputs using [`DivScratch`] when normalization exceeds the bounded stack
//! workspace.
//!
//! Scalar divisors, trivial quotients and powers of two precede quotient
//! truncation, Algorithm D, Burnikel-Ziegler and Newton. Operand geometry and
//! [`DivDispatch`] thresholds select the general kernel after dispatch proves
//! its bounds.

#![expect(
    unsafe_code,
    reason = "division dispatch proves normalized operand lengths before accessing scalar limbs and high suffixes"
)]

use core::{cmp::Ordering, mem::take};

use core_anafis::Limb;

use crate::{
    add::Addition,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{
    CompleteDivisionMode, DIVISION_BASECASE_QUOTIENT_MAX_LIMBS, DIVISION_STACK_LIMBS, DivDispatch,
    DivScratch, Division, DivisionAttempt, QuotientAndRemainder, QuotientOnly, RemainderOnly,
};

/// One policy for full quotient/remainder and remainder-only division.
#[derive(Clone, Copy)]
enum FullDivisionAlgorithm {
    AlgorithmD,
    Burnikel,
    Newton,
}

impl Division {
    /// Attempts Algorithm D without constructing heap-backed division scratch.
    ///
    /// Returns `NeedsScratch` when the configured dispatch or normalization size
    /// requires the reusable scratch path. The divisor is nonzero. With
    /// `CHECK_TRIVIAL = false`, the numerator must have at least as many
    /// active limbs as the divisor; the quotient may still be zero or one.
    pub fn try_algorithm_d_unscratched<
        Mode: CompleteDivisionMode,
        D: DivDispatch,
        const CHECK_TRIVIAL: bool,
    >(
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        quotient_out: &mut impl LimbSink,
        rem_out: &mut impl LimbSink,
    ) -> DivisionAttempt {
        debug_assert!(
            !v_limbs.is_empty(),
            "internal division requires a non-zero divisor"
        );
        if CHECK_TRIVIAL && Self::trivial::<Mode>(u_limbs, v_limbs, quotient_out, rem_out) {
            return DivisionAttempt::Complete;
        }
        if CHECK_TRIVIAL && Self::power_of_two::<Mode>(u_limbs, v_limbs, quotient_out, rem_out) {
            return DivisionAttempt::Complete;
        }
        // SAFETY: trivial division returned above, or CHECK_TRIVIAL=false
        // requires numerator width >= divisor width at the dispatch boundary.
        let extra = unsafe { u_limbs.len().unchecked_sub(v_limbs.len()) };
        let recursive_cutoff = if Mode::WRITE_REMAINDER {
            D::BURNIKEL_ZIEGLER_THRESHOLD
        } else if extra <= v_limbs.len() {
            D::BURNIKEL_QUOTIENT_THRESHOLD
        } else {
            D::BURNIKEL_LONG_QUOTIENT_THRESHOLD
        };
        if (v_limbs.len() >= recursive_cutoff && extra >= DIVISION_BASECASE_QUOTIENT_MAX_LIMBS)
            || (v_limbs.len() > 8 && u_limbs.len() >= DIVISION_STACK_LIMBS)
        {
            return DivisionAttempt::NeedsScratch;
        }
        Self::algorithm_d_stack::<Mode, D>(u_limbs, v_limbs, quotient_out, rem_out);
        DivisionAttempt::Complete
    }

    /// Computes `u_limbs % v_limbs` into `rem_out` without requiring a caller-owned
    /// [`DivScratch`], using stack Algorithm D when eligible and allocating scratch
    /// out of line only for wider operands.
    pub fn rem_unscratched<D: DivDispatch>(
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        rem_out: &mut impl LimbSink,
    ) {
        let mut dummy_quot = ScratchBuffer::new();
        if Self::try_algorithm_d_unscratched::<RemainderOnly, D, true>(
            u_limbs,
            v_limbs,
            &mut dummy_quot,
            rem_out,
        ) == DivisionAttempt::NeedsScratch
        {
            rem_with_fresh_scratch::<D>(u_limbs, v_limbs, rem_out);
        }
    }

    /// Computes `floor(u_limbs / v_limbs)` into `quotient_out` without requiring a
    /// caller-owned [`DivScratch`], using stack Algorithm D when eligible and
    /// allocating scratch out of line only for wider operands.
    pub fn div_unscratched<D: DivDispatch>(
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        quotient_out: &mut impl LimbSink,
    ) {
        let mut dummy_rem = ScratchBuffer::new();
        if Self::try_algorithm_d_unscratched::<QuotientOnly, D, true>(
            u_limbs,
            v_limbs,
            quotient_out,
            &mut dummy_rem,
        ) == DivisionAttempt::NeedsScratch
        {
            div_with_fresh_scratch::<D>(u_limbs, v_limbs, quotient_out);
        }
    }

    /// Computes both halves of `u_limbs / v_limbs` into caller-owned outputs,
    /// choosing the divider from the divisor length.
    pub fn div_rem_into<D: DivDispatch>(
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        quotient_out: &mut impl LimbSink,
        rem_out: &mut impl LimbSink,
        scratch: &mut DivScratch,
    ) {
        debug_assert!(
            !v_limbs.is_empty(),
            "internal division requires a non-zero divisor"
        );
        if Self::trivial::<QuotientAndRemainder>(u_limbs, v_limbs, quotient_out, rem_out) {
            return;
        }
        if Self::power_of_two::<QuotientAndRemainder>(u_limbs, v_limbs, quotient_out, rem_out) {
            return;
        }

        if v_limbs.len() == 1 {
            // SAFETY: v_limbs.len() == 1 so index 0 is valid.
            let v0 = unsafe { *v_limbs.get_unchecked(0) };
            let rem = Self::div_rem_1::<D, true>(u_limbs, v0, quotient_out);
            rem_out.set_limb(rem);
            return;
        }

        // SAFETY: rejecting the trivial cases proves num_a > den_b, hence
        // the canonical numerator has at least the divisor's limb count.
        let extra = unsafe { u_limbs.len().unchecked_sub(v_limbs.len()) };
        match full_output_algorithm::<D>(v_limbs.len(), extra) {
            FullDivisionAlgorithm::AlgorithmD => {
                Self::algorithm_d::<QuotientAndRemainder, D>(
                    u_limbs,
                    v_limbs,
                    quotient_out,
                    rem_out,
                    scratch,
                );
            }
            FullDivisionAlgorithm::Newton => {
                Self::newton::<QuotientAndRemainder, D>(
                    u_limbs,
                    v_limbs,
                    quotient_out,
                    rem_out,
                    scratch,
                );
            }
            FullDivisionAlgorithm::Burnikel => {
                Self::burnikel_ziegler::<D, true>(u_limbs, v_limbs, quotient_out, rem_out, scratch);
            }
        }
    }

    /// Computes only `u_limbs % v_limbs` using reusable division scratch.
    pub fn rem_into<D: DivDispatch>(
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        rem_out: &mut impl LimbSink,
        scratch: &mut DivScratch,
    ) {
        debug_assert!(
            !v_limbs.is_empty(),
            "internal division requires a non-zero divisor"
        );
        let mut dummy_quot = ScratchBuffer::new();
        if !Self::trivial::<RemainderOnly>(u_limbs, v_limbs, &mut dummy_quot, rem_out) {
            if Self::power_of_two::<RemainderOnly>(u_limbs, v_limbs, &mut dummy_quot, rem_out) {
                return;
            }
            // SAFETY: rejecting the trivial cases proves num_a > den_b,
            // so the canonical numerator is at least as wide as the divisor.
            let extra = unsafe { u_limbs.len().unchecked_sub(v_limbs.len()) };
            if v_limbs.len() == 1 {
                // SAFETY: v_limbs.len() == 1 so index 0 is valid.
                let v0 = unsafe { *v_limbs.get_unchecked(0) };
                let rem = Self::div_rem_1::<D, false>(u_limbs, v0, &mut dummy_quot);
                rem_out.set_limb(rem);
            } else {
                match full_output_algorithm::<D>(v_limbs.len(), extra) {
                    FullDivisionAlgorithm::AlgorithmD => {
                        Self::algorithm_d::<RemainderOnly, D>(
                            u_limbs,
                            v_limbs,
                            &mut dummy_quot,
                            rem_out,
                            scratch,
                        );
                    }
                    FullDivisionAlgorithm::Newton => Self::newton::<RemainderOnly, D>(
                        u_limbs,
                        v_limbs,
                        &mut dummy_quot,
                        rem_out,
                        scratch,
                    ),
                    FullDivisionAlgorithm::Burnikel => {
                        // Burnikel writes a temporary quotient. Newton consumes
                        // its estimate in the product buffer, so only Burnikel
                        // transfers this reusable quotient-output storage.
                        dummy_quot = take(&mut scratch.dummy_quot);
                        Self::burnikel_ziegler::<D, true>(
                            u_limbs,
                            v_limbs,
                            &mut dummy_quot,
                            rem_out,
                            scratch,
                        );
                        scratch.dummy_quot = dummy_quot;
                    }
                }
            }
        }
    }

    /// Resolves quotients that are provably `0` or `1`.
    ///
    /// Returns `false` when the operands need the tower.
    pub fn trivial<Mode: CompleteDivisionMode>(
        u_limbs: &[Limb],
        v_limbs: &[Limb],
        quotient_out: &mut impl LimbSink,
        rem_out: &mut impl LimbSink,
    ) -> bool {
        debug_assert!(!v_limbs.is_empty(), "division requires a non-zero divisor");

        if u_limbs.len() < v_limbs.len() {
            if Mode::WRITE_QUOTIENT {
                quotient_out.clear();
            }
            if Mode::WRITE_REMAINDER {
                rem_out.copy_from_limbs(u_limbs);
            }
            return true;
        }

        if u_limbs.len() == v_limbs.len() {
            let comparison = if v_limbs.len() > 1 {
                // SAFETY: both equal-length initialized slices have at least
                // two limbs, so their low limbs and high suffixes exist.
                unsafe {
                    let high =
                        Addition::cmp_limbs(u_limbs.get_unchecked(1..), v_limbs.get_unchecked(1..));
                    if high == Ordering::Equal {
                        let low_u = *u_limbs.get_unchecked(0);
                        let low_v = *v_limbs.get_unchecked(0);
                        let subtract = low_u >= low_v;
                        if Mode::WRITE_QUOTIENT {
                            quotient_out.set_limb(Limb::from(subtract));
                        }
                        if Mode::WRITE_REMAINDER {
                            if subtract {
                                // Equal high suffixes and low_u >= low_v
                                // make this the complete nonnegative residue.
                                rem_out.set_limb(low_u.unchecked_sub(low_v));
                            } else {
                                rem_out.copy_from_limbs(u_limbs);
                            }
                        }
                        return true;
                    }
                    high
                }
            } else {
                Addition::cmp_limbs(u_limbs, v_limbs)
            };
            match comparison {
                Ordering::Less => {
                    if Mode::WRITE_QUOTIENT {
                        quotient_out.clear();
                    }
                    if Mode::WRITE_REMAINDER {
                        rem_out.copy_from_limbs(u_limbs);
                    }
                    return true;
                }
                Ordering::Equal => {
                    if Mode::WRITE_QUOTIENT {
                        quotient_out.set_limb(1);
                    }
                    if Mode::WRITE_REMAINDER {
                        rem_out.clear();
                    }
                    return true;
                }
                Ordering::Greater => {
                    if Self::less_than_double(u_limbs, v_limbs) {
                        if Mode::WRITE_QUOTIENT {
                            quotient_out.set_limb(1);
                        }
                        if Mode::WRITE_REMAINDER {
                            let underflowed = Addition::sub_limbs_into(u_limbs, v_limbs, rem_out);
                            debug_assert!(
                                !underflowed,
                                "u_limbs > v_limbs guaranteed by Ordering::Greater"
                            );
                        }
                        return true;
                    }
                }
            }
        }

        false
    }
}

/// Selects the full-output tier after scalar and trivial cases are excluded.
const fn full_output_algorithm<D: DivDispatch>(
    divisor_len: usize,
    extra: usize,
) -> FullDivisionAlgorithm {
    if extra < DIVISION_BASECASE_QUOTIENT_MAX_LIMBS {
        FullDivisionAlgorithm::AlgorithmD
    } else if divisor_len >= D::NEWTON_RAPHSON_THRESHOLD {
        FullDivisionAlgorithm::Newton
    } else if divisor_len >= D::BURNIKEL_ZIEGLER_THRESHOLD {
        FullDivisionAlgorithm::Burnikel
    } else {
        FullDivisionAlgorithm::AlgorithmD
    }
}

/// Cold out-of-line remainder fallback keeping [`DivScratch`]'s stack frame and
/// drop glue out of hot callers that hit stack Algorithm D or skip division.
#[cold]
#[inline(never)]
fn rem_with_fresh_scratch<D: DivDispatch>(
    u_limbs: &[Limb],
    v_limbs: &[Limb],
    rem_out: &mut impl LimbSink,
) {
    Division::rem_into::<D>(u_limbs, v_limbs, rem_out, &mut DivScratch::default());
}

/// Cold out-of-line quotient fallback keeping [`DivScratch`]'s stack frame and
/// drop glue out of callers that hit stack Algorithm D.
#[cold]
#[inline(never)]
fn div_with_fresh_scratch<D: DivDispatch>(
    u_limbs: &[Limb],
    v_limbs: &[Limb],
    quotient_out: &mut impl LimbSink,
) {
    Division::div_into::<D, true, false>(
        u_limbs,
        v_limbs,
        quotient_out,
        &mut DivScratch::default(),
    );
}
