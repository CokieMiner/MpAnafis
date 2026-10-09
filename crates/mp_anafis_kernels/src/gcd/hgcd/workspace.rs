//! Recursive frame allocation and bounded thread-local workspace reuse.

#![expect(
    unsafe_code,
    reason = "materialized operand lengths bound frame counts and guard-padded frame capacities"
)]

#[cfg(feature = "std")]
use core::cell::RefCell;
#[cfg(feature = "std")]
use std::thread_local;

use alloc::{boxed::Box, vec::Vec};

use crate::{div::DivScratch, scratch::ScratchBuffer};

use super::{GcdDispatch, HgcdFrame};

/// Maximum original operand or prepared reduction length admitted to the pool.
/// Inputs above `2^18` limbs use detached storage where this bound fits usize.
/// Admission also bounds locals allocated before recursive frames are prepared.
#[cfg(feature = "std")]
pub const MAX_POOLED_HGCD_LIMBS: usize = match 1_usize.checked_shl(18) {
    Some(limit) => limit,
    None => usize::MAX,
};

/// Pre-allocated recursion frames for half-GCD descent, separated from
/// [`HgcdLocals`] so outer loops can borrow both disjointly without copying.
#[derive(Debug, Default)]
pub struct HgcdFramePool {
    /// Pre-allocated recursion frames for half-GCD descent.
    pub frames: Vec<HgcdFrame>,
    /// Widest operand length prepared so far across retained frames.
    pub max_prepared_len: usize,
}

impl HgcdFramePool {
    /// Reserves recursion frames for a materialized operand's limb count.
    /// `reduction_len` is bounded by a valid `Limb` slice length.
    pub fn prepare<D: GcdDispatch>(&mut self, reduction_len: usize) {
        let branchless = reduction_len >= D::LEHMER_BRANCHLESS_THRESHOLD;
        let mut required = 1_usize;
        let mut recursive_len = reduction_len;
        while recursive_len >= D::HGCD_BLOCK_THRESHOLD {
            // SAFETY: each iteration halves a positive usize; at most
            // usize::BITS iterations give required <= usize::BITS + 1 <= 65.
            required = unsafe { required.unchecked_add(1) };
            recursive_len >>= 1;
        }
        while self.frames.len() < required {
            self.frames.push(HgcdFrame::default());
        }
        if reduction_len <= self.max_prepared_len {
            for frame in self.frames.iter_mut().take(required) {
                frame.branchless = branchless;
            }
            return;
        }
        self.max_prepared_len = reduction_len;
        for (i, frame) in self.frames.iter_mut().take(required).enumerate() {
            frame.branchless = branchless;
            // SAFETY: reduction_len bounds a materialized Limb slice, whose
            // byte size is at most isize::MAX. With at least two bytes per
            // limb, adding four guards fits usize on every supported target.
            let frame_cap = unsafe { (reduction_len >> i).unchecked_add(4) };
            frame.ensure_capacity(frame_cap);
        }
    }
}

/// Reusable operands and division scratch for the outer GCD reduction.
#[derive(Debug, Default)]
pub struct HgcdLocals {
    /// Active larger operand buffer.
    pub u: ScratchBuffer,
    /// Active smaller operand buffer.
    pub v: ScratchBuffer,
    /// Transactional swap buffer for `u`.
    pub next_u: ScratchBuffer,
    /// Transactional swap buffer for `v`.
    pub next_v: ScratchBuffer,
    /// Scratch remainder/quotient buffer for outer reduction steps.
    pub rem: ScratchBuffer,
    /// Reusable division scratch pool.
    pub scratch: DivScratch,
}

/// Owns the outer reduction buffers and every half-GCD recursion frame.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct HgcdWorkspace {
    /// Pre-allocated recursion frame pool for half-GCD descent.
    pub pool: HgcdFramePool,
    /// Outer Lehmer / half-GCD operand and division buffers.
    pub locals: HgcdLocals,
}

impl HgcdWorkspace {
    /// Runs an operation with pooled storage, or detached storage for oversized
    /// inputs, reentry, a destroyed thread-local slot, or a build without `std`.
    ///
    /// Outlined and heap-boxed so callers below the HGCD crossover reserve zero
    /// workspace stack space, `checkout`/`checkin` transfer an 8-byte pointer
    /// instead of copying `DivScratch`, and `f` is instantiated exactly once.
    #[inline(never)]
    pub fn with_thread_local<R>(operand_len: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        #[cfg(feature = "std")]
        {
            let mut workspace = Self::checkout(operand_len);
            let result = f(&mut workspace);
            Self::checkin(operand_len, workspace);
            result
        }
        #[cfg(not(feature = "std"))]
        {
            let _ = operand_len;
            let mut workspace = Box::default();
            f(&mut workspace)
        }
    }

    /// Checks out the pooled thread-local workspace pointer, or allocates a
    /// detached workspace for oversized inputs, reentry, or destroyed TLS.
    #[cfg(feature = "std")]
    #[inline(never)]
    fn checkout(operand_len: usize) -> Box<Self> {
        if operand_len <= MAX_POOLED_HGCD_LIMBS
            && let Ok(Some(workspace)) = THREAD_HGCD_WORKSPACE
                .try_with(|slot| slot.try_borrow_mut().ok().and_then(|mut cell| cell.take()))
        {
            return workspace;
        }
        Box::default()
    }

    /// Clears transient locals and returns a bounded workspace pointer to TLS,
    /// retaining whichever workspace holds the larger prepared frame capacity.
    #[cfg(feature = "std")]
    #[inline(never)]
    fn checkin(operand_len: usize, mut workspace: Box<Self>) {
        if operand_len > MAX_POOLED_HGCD_LIMBS
            || workspace.pool.max_prepared_len > MAX_POOLED_HGCD_LIMBS
        {
            return;
        }
        workspace.locals.u.clear();
        workspace.locals.v.clear();
        workspace.locals.next_u.clear();
        workspace.locals.next_v.clear();
        workspace.locals.rem.clear();
        let Ok(()) = THREAD_HGCD_WORKSPACE.try_with(|slot| {
            if let Ok(mut pooled) = slot.try_borrow_mut()
                && pooled.as_ref().is_none_or(|current| {
                    workspace.pool.max_prepared_len >= current.pool.max_prepared_len
                })
            {
                *pooled = Some(workspace);
            }
        }) else {
            return;
        };
    }
}

#[cfg(all(feature = "std", mp_eager_thread_local))]
thread_local! {
    static THREAD_HGCD_WORKSPACE: RefCell<Option<Box<HgcdWorkspace>>> = const { RefCell::new(None) };
}

#[cfg(all(feature = "std", not(mp_eager_thread_local)))]
thread_local! {
    static THREAD_HGCD_WORKSPACE: RefCell<Option<Box<HgcdWorkspace>>> = RefCell::from(None);
}
