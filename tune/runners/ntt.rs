//! Thread-local and stateless `ntt_anafis` execution bridge for `mp_tune`.

#![cfg(not(target_pointer_width = "16"))]
#![expect(
    unsafe_code,
    reason = "Validated nonempty operand widths bound output prefixes and initialized NTT destination slices"
)]

use core::cell::RefCell;
use std::thread_local;

use alloc::boxed::Box;

use core_anafis::Limb;
use mp_anafis_kernels::{LimbOutput, LimbSink, ScratchBuffer, Widths};
use ntt_anafis::{MulPlan, MulWorkspace};

/// Upper operand limb width served by the cached thread-local `MulWorkspace`.
pub const NTT_WORKSPACE_MAX_LIMBS: usize = 65_536;

/// Combined limb-width ceiling guaranteed representable without inspecting a plan.
const NTT_FAST_ADMIT_COMBINED_LIMBS: usize = if usize::BITS >= 64 { 1 << 30 } else { 1 << 20 };

thread_local! {
    static TUNE_NTT_WORKSPACE: RefCell<Option<Box<MulWorkspace>>> = const { RefCell::new(None) };
}

/// Namespace for `ntt_anafis` admission, scratch sizing, and execution inside `mp_tune`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TuneNtt;

impl TuneNtt {
    /// Returns whether `ntt_anafis` can represent a product of `widths`.
    #[inline]
    #[must_use]
    pub fn admits(widths: Widths) -> bool {
        let combined = widths.smaller().saturating_add(widths.larger());
        combined <= NTT_FAST_ADMIT_COMBINED_LIMBS
            || MulPlan::new(widths.larger(), widths.smaller()).is_some()
    }

    /// Returns caller scratch limbs needed for `mul(len_a, len_b)` (`0` when TLS-cached).
    #[must_use]
    pub fn mul_scratch_len(len_a: usize, len_b: usize) -> Option<usize> {
        if len_a.max(len_b) <= NTT_WORKSPACE_MAX_LIMBS {
            Some(0)
        } else {
            MulPlan::new(len_a, len_b).map(|plan| plan.scratch_len())
        }
    }

    /// Returns caller scratch limbs needed for `sqr(len)` (`0` when TLS-cached).
    #[must_use]
    pub fn sqr_scratch_len(len: usize) -> Option<usize> {
        if len <= NTT_WORKSPACE_MAX_LIMBS {
            Some(0)
        } else {
            MulPlan::new(len, len).map(|plan| plan.sqr_scratch_len())
        }
    }

    /// Multiplies `a * b` into the prefix `dst[..a.len() + b.len()]`.
    pub fn mul<O: LimbOutput>(dst: &mut [O], a: &[Limb], b: &[Limb], scratch: &mut [Limb]) -> bool {
        // SAFETY: valid limb slices span <= isize::MAX bytes, so `a.len() + b.len()` fits usize.
        let output_len = unsafe { a.len().unchecked_add(b.len()) };
        // SAFETY: caller ensures `dst.len() >= output_len`.
        let prefix = unsafe { dst.get_unchecked_mut(..output_len) };
        if !O::IS_INITIALIZED {
            prefix.fill(O::from_limb(0));
        }
        // SAFETY: prefix is initialized either by fill or by `O::IS_INITIALIZED`.
        let dst_limbs = unsafe { LimbOutput::assume_init_mut(prefix) };
        if a.len().max(b.len()) <= NTT_WORKSPACE_MAX_LIMBS
            && let Some(ok) = try_cached(dst_limbs, a, b)
        {
            return ok;
        }
        run_stateless(dst_limbs, a, b, scratch, false)
    }

    /// Squares `a` into the prefix `dst[..2 * a.len()]`.
    pub fn sqr(dst: &mut [Limb], a: &[Limb], scratch: &mut [Limb]) -> bool {
        // SAFETY: valid limb slice spans <= isize::MAX bytes, so `2 * a.len()` fits usize.
        let square_len = unsafe { a.len().unchecked_mul(2) };
        // SAFETY: caller ensures `dst.len() >= square_len`.
        let dst_limbs = unsafe { dst.get_unchecked_mut(..square_len) };
        if a.len() <= NTT_WORKSPACE_MAX_LIMBS
            && let Some(ok) = try_cached(dst_limbs, a, a)
        {
            return ok;
        }
        run_stateless(dst_limbs, a, a, scratch, true)
    }

    /// Approximate work estimate `O(n log n)` for SSA planner comparison.
    #[must_use]
    pub fn work(sum: usize, num: usize, den: usize) -> usize {
        let log2 = usize::try_from(usize::BITS.saturating_sub(sum.leading_zeros())).unwrap_or(1);
        sum.saturating_mul(log2.max(1))
            .saturating_mul(num)
            .div_euclid(den)
    }
}

fn try_cached(dst: &mut [Limb], a: &[Limb], b: &[Limb]) -> Option<bool> {
    TUNE_NTT_WORKSPACE
        .try_with(|cell| {
            let mut guard = cell.try_borrow_mut().ok()?;
            let workspace = guard.get_or_insert_with(|| Box::new(MulWorkspace::new()));
            Some(workspace.mul(dst, a, b))
        })
        .ok()
        .flatten()
}

fn run_stateless(
    dst: &mut [Limb],
    a: &[Limb],
    b: &[Limb],
    scratch: &mut [Limb],
    is_square: bool,
) -> bool {
    let Some(plan) = MulPlan::new(a.len(), b.len()) else {
        return false;
    };
    let needed = if is_square {
        plan.sqr_scratch_len()
    } else {
        plan.scratch_len()
    };
    if scratch.len() >= needed {
        return plan.mul(dst, a, b, scratch);
    }
    let mut temp = ScratchBuffer::acquire(needed);
    let work = temp.prepare_zeroed(needed);
    plan.mul(dst, a, b, work)
}
