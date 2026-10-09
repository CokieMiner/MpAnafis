//! Multi-prime NTT execution bridge, SIMD-aware crossover selection, and bounded
//! thread-local workspace retention over `ntt_anafis`.
//!
//! `ntt_anafis` runs exact 50-bit CRT multi-prime transforms across SIMD vector
//! backends (`AVX-512 IFMA`, `AVX-512F`, `AVX2+FMA`, `NEON`, `VSX`, `VXE`,
//! `LSX`/`LASX`, `RVV`, `Wasm SIMD128`, and scalar). On untuned portable `std`
//! builds whose target uses runtime SIMD detection (`x86`/`x86_64`,
//! `loongarch64`, `s390x`), default crossovers refine once into lock-free
//! atomics; custom profiles (`tuned_thresholds.rs` / `MP_TUNING_PROFILE`),
//! static-SIMD builds, and `no_std` builds fold directly to compile-time
//! constants.

#![expect(
    unsafe_code,
    reason = "Validated product/square lengths bound destination prefixes, and LimbOutput::IS_INITIALIZED proves initialization before creating &mut [Limb]"
)]

#[cfg(feature = "std")]
use core::cell::RefCell;
#[cfg(mp_runtime_ntt_threshold)]
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(all(mp_runtime_ntt_threshold, target_arch = "loongarch64"))]
use std::arch::is_loongarch_feature_detected;
#[cfg(all(mp_runtime_ntt_threshold, target_arch = "s390x"))]
use std::arch::is_s390x_feature_detected;
#[cfg(all(
    mp_runtime_ntt_threshold,
    any(target_arch = "x86", target_arch = "x86_64")
))]
use std::arch::is_x86_feature_detected;
#[cfg(feature = "std")]
use std::thread_local;

#[cfg(feature = "std")]
use alloc::boxed::Box;

use core_anafis::Limb;
use mp_anafis_kernels::{LimbOutput, LimbSink, ScratchBuffer, Widths};
use ntt_anafis::MulPlan;
#[cfg(feature = "std")]
use ntt_anafis::MulWorkspace;

use super::{NTT_THRESHOLD, SQR_NTT_THRESHOLD};

/// Maximum per-operand limb count retained in the per-thread `MulWorkspace`.
///
/// Covers L1/L2/L3 cache-hot products up to 65,536 limbs (~9–12 MiB retained per
/// active worker thread on 64-bit) while preventing multi-million-limb shapes
/// from permanently pinning large arenas in TLS.
#[cfg(feature = "std")]
const NTT_WORKSPACE_MAX_LIMBS: usize = 65_536;

/// Combined limb width guaranteed to fit `ntt_anafis`'s prime catalog and
/// addressable scratch bounds without calling `MulPlan::new` during dispatch.
const NTT_FAST_ADMIT_COMBINED_LIMBS: usize = if usize::BITS >= 64 { 1 << 30 } else { 1 << 20 };

#[cfg(mp_runtime_ntt_threshold)]
static RUNTIME_NTT_MUL_THRESHOLD: AtomicUsize = AtomicUsize::new(0);
#[cfg(mp_runtime_ntt_threshold)]
static RUNTIME_NTT_SQR_THRESHOLD: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(feature = "std", mp_eager_thread_local))]
thread_local! {
    static NTT_MUL_WORKSPACE: RefCell<Option<Box<MulWorkspace>>> = const { RefCell::new(None) };
}

// Targets with OS-managed TLS keys initialize the workspace cell lazily.
#[cfg(all(feature = "std", not(mp_eager_thread_local)))]
thread_local! {
    static NTT_MUL_WORKSPACE: RefCell<Option<Box<MulWorkspace>>> = RefCell::from(None);
}

/// Zero-sized execution bridge for `ntt_anafis` multiplication and squaring.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NttBridge;

impl NttBridge {
    /// Active NTT multiplication crossover in limbs (`0` disables NTT).
    #[cfg(mp_runtime_ntt_threshold)]
    #[inline]
    #[must_use]
    pub fn mul_threshold() -> usize {
        if NTT_THRESHOLD == 0 {
            return 0;
        }
        let cached = RUNTIME_NTT_MUL_THRESHOLD.load(Ordering::Relaxed);
        if cached != 0 {
            cached
        } else {
            resolve_runtime_thresholds().0
        }
    }

    /// Active NTT multiplication crossover in limbs (`0` disables NTT).
    #[cfg(not(mp_runtime_ntt_threshold))]
    #[inline]
    #[must_use]
    pub const fn mul_threshold() -> usize {
        NTT_THRESHOLD
    }

    /// Active NTT squaring crossover in limbs (`0` disables NTT squaring).
    #[cfg(mp_runtime_ntt_threshold)]
    #[inline]
    #[must_use]
    pub fn sqr_threshold() -> usize {
        if SQR_NTT_THRESHOLD == 0 {
            return 0;
        }
        let cached = RUNTIME_NTT_SQR_THRESHOLD.load(Ordering::Relaxed);
        if cached != 0 {
            cached
        } else {
            resolve_runtime_thresholds().1
        }
    }

    /// Active NTT squaring crossover in limbs (`0` disables NTT squaring).
    #[cfg(not(mp_runtime_ntt_threshold))]
    #[inline]
    #[must_use]
    pub const fn sqr_threshold() -> usize {
        SQR_NTT_THRESHOLD
    }

    /// Whether `ntt_anafis` admits `widths` within prime-catalog and addressable bounds.
    ///
    /// Operands up to `NTT_FAST_ADMIT_COMBINED_LIMBS` pass in O(1) without planning;
    /// larger shapes verify exact admission via [`MulPlan::new`].
    #[inline]
    #[must_use]
    pub fn plan_admits(widths: Widths) -> bool {
        let combined = widths.smaller().saturating_add(widths.larger());
        if combined <= NTT_FAST_ADMIT_COMBINED_LIMBS {
            return true;
        }
        MulPlan::new(widths.larger(), widths.smaller()).is_some()
    }

    /// Caller-supplied scratch limbs required for one NTT multiplication.
    ///
    /// Under `std`, shapes within `NTT_WORKSPACE_MAX_LIMBS` execute in the bounded
    /// thread-local [`MulWorkspace`] and require zero caller scratch.
    #[inline]
    #[must_use]
    pub fn mul_scratch_len(len_a: usize, len_b: usize) -> Option<usize> {
        #[cfg(feature = "std")]
        if len_a.max(len_b) <= NTT_WORKSPACE_MAX_LIMBS {
            return Some(0);
        }
        MulPlan::new(len_a, len_b).map(|plan| plan.scratch_len())
    }

    /// Caller-supplied scratch limbs required for one NTT squaring.
    #[inline]
    #[must_use]
    pub fn sqr_scratch_len(len: usize) -> Option<usize> {
        #[cfg(feature = "std")]
        if len <= NTT_WORKSPACE_MAX_LIMBS {
            return Some(0);
        }
        MulPlan::new(len, len).map(|plan| plan.sqr_scratch_len())
    }

    /// Executes exact multiplication `a * b` into `dst[..a.len() + b.len()]`.
    ///
    /// Returns `false` only if `ntt_anafis` rejects the shape, leaving callers to
    /// run a safe fallback without panicking.
    #[must_use]
    pub fn mul<O: LimbOutput>(dst: &mut [O], a: &[Limb], b: &[Limb], scratch: &mut [Limb]) -> bool {
        // SAFETY: valid Rust limb slices span <= isize::MAX bytes with Limb >= 4 bytes
        // on 32-/64-bit targets, so `a.len() + b.len() <= isize::MAX < usize::MAX`.
        let output_len = unsafe { a.len().unchecked_add(b.len()) };
        debug_assert!(
            dst.len() >= output_len,
            "NTT multiplication destination shorter than product"
        );
        // SAFETY: caller established `dst.len() >= output_len`.
        let prefix = unsafe { dst.get_unchecked_mut(..output_len) };
        if !O::IS_INITIALIZED {
            prefix.fill(O::from_limb(0));
        }
        // SAFETY: when `!O::IS_INITIALIZED`, `prefix.fill` just initialized every
        // element; when `O::IS_INITIALIZED`, `LimbOutput` guarantees full initialization.
        let dst_limbs = unsafe { LimbOutput::assume_init_mut(prefix) };

        #[cfg(feature = "std")]
        if a.len().max(b.len()) <= NTT_WORKSPACE_MAX_LIMBS
            && let Some(computed) = try_cached_workspace(dst_limbs, a, b)
        {
            return computed;
        }
        run_stateless(dst_limbs, a, b, scratch, false)
    }

    /// Executes exact squaring `a * a` into `dst[..2 * a.len()]` using the single-spectrum path.
    #[must_use]
    pub fn sqr(dst: &mut [Limb], a: &[Limb], scratch: &mut [Limb]) -> bool {
        // SAFETY: valid Rust limb slice spans <= isize::MAX bytes with Limb >= 4 bytes,
        // so `2 * a.len() <= isize::MAX < usize::MAX`.
        let square_len = unsafe { a.len().unchecked_mul(2) };
        debug_assert!(
            dst.len() >= square_len,
            "NTT squaring destination shorter than square"
        );
        // SAFETY: caller established `dst.len() >= square_len`.
        let dst_limbs = unsafe { dst.get_unchecked_mut(..square_len) };

        #[cfg(feature = "std")]
        if a.len() <= NTT_WORKSPACE_MAX_LIMBS
            && let Some(computed) = try_cached_workspace(dst_limbs, a, a)
        {
            return computed;
        }
        run_stateless(dst_limbs, a, a, scratch, true)
    }

    /// Approximate `O(n log n)` structural work of one NTT product for SSA cost planning.
    #[must_use]
    pub fn product_work(len_a: usize, len_b: usize) -> usize {
        let sum = len_a.saturating_add(len_b);
        let log2 = usize::try_from(usize::BITS.saturating_sub(sum.leading_zeros())).unwrap_or(1);
        sum.saturating_mul(log2.max(1)).saturating_mul(2)
    }

    /// Approximate `O(n log n)` structural work of one NTT square for SSA cost planning.
    #[must_use]
    pub fn square_work(len: usize) -> usize {
        let double = len.saturating_mul(2);
        let log2 = usize::try_from(usize::BITS.saturating_sub(double.leading_zeros())).unwrap_or(1);
        double
            .saturating_mul(log2.max(1))
            .saturating_mul(3)
            .div_euclid(2)
    }
}

/// Executes `a * b` in the thread-local [`MulWorkspace`] without panicking on TLS teardown
/// or reentrant borrows (`None` triggers the stateless caller-scratch path).
#[cfg(feature = "std")]
fn try_cached_workspace(dst: &mut [Limb], a: &[Limb], b: &[Limb]) -> Option<bool> {
    NTT_MUL_WORKSPACE
        .try_with(|cell| {
            let mut guard = cell.try_borrow_mut().ok()?;
            let workspace = guard.get_or_insert_with(|| Box::new(MulWorkspace::new()));
            Some(workspace.mul(dst, a, b))
        })
        .ok()
        .flatten()
}

/// Stateless [`MulPlan`] execution for `no_std`, shapes above `NTT_WORKSPACE_MAX_LIMBS`,
/// or reentrant TLS fallback.
#[inline(never)]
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

/// Resolves runtime SIMD lane-width defaults once on untuned portable `std` builds.
#[cfg(mp_runtime_ntt_threshold)]
#[cold]
#[inline(never)]
fn resolve_runtime_thresholds() -> (usize, usize) {
    let (mul_64, sqr_64): (usize, usize) = detect_runtime_simd_thresholds();
    let scale = if usize::BITS == 32 { 2 } else { 1 };
    let mul = mul_64.saturating_mul(scale);
    let sqr = sqr_64.saturating_mul(scale);
    RUNTIME_NTT_MUL_THRESHOLD.store(mul, Ordering::Relaxed);
    RUNTIME_NTT_SQR_THRESHOLD.store(sqr, Ordering::Relaxed);
    (mul, sqr)
}

#[cfg(all(
    mp_runtime_ntt_threshold,
    any(target_arch = "x86", target_arch = "x86_64")
))]
fn detect_runtime_simd_thresholds() -> (usize, usize) {
    if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
    {
        (192, 224)
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        (256, 288)
    } else {
        (1_024, 1_024)
    }
}

#[cfg(all(mp_runtime_ntt_threshold, target_arch = "loongarch64"))]
fn detect_runtime_simd_thresholds() -> (usize, usize) {
    if is_loongarch_feature_detected!("lasx") {
        (256, 288)
    } else if is_loongarch_feature_detected!("lsx") {
        (448, 512)
    } else {
        (1_024, 1_024)
    }
}

#[cfg(all(mp_runtime_ntt_threshold, target_arch = "s390x"))]
fn detect_runtime_simd_thresholds() -> (usize, usize) {
    if is_s390x_feature_detected!("vector-enhancements-1") || is_s390x_feature_detected!("vector") {
        (448, 512)
    } else {
        (1_024, 1_024)
    }
}
