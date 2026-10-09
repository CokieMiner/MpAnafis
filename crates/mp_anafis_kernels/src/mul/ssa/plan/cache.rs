//! Search-local cost memoization and a single bounded thread-local plan cache.
//!
//! Global locking caches are intentionally avoided: SSA is entered only for
//! multi-thousand-limb operands where a thread-local fixed-size ring cache
//! eliminates cross-thread contention while keeping `no_std` builds completely
//! stateless. Callers whose [`super::MulDispatch`] varies thresholds disable
//! caching at compile time via `D::CACHE_SSA_PLANS = false`.

#![expect(
    unsafe_code,
    reason = "Modulo-bounded replacement cursors index fixed initialized cache arrays"
)]

#[cfg(feature = "std")]
use core::cell::RefCell;
#[cfg(feature = "std")]
use std::thread_local;

use super::SsaOperation;
#[cfg(feature = "std")]
use super::{Geometry, MulDispatch, SsaPlan};

/// Fixed storage bounds pricing stack use independently of operand width.
const COST_MEMO_SLOTS: usize = 64;
#[cfg(feature = "std")]
const PLAN_CACHE_SLOTS: usize = 64;

#[derive(Clone, Copy)]
struct CostEntry {
    bits: usize,
    depth: u32,
    operation: SsaOperation,
    cost: usize,
}

/// Search-local costs keyed by every state that affects the recurrence.
/// Eviction changes recomputation only; it never changes candidate costs.
pub struct CostMemo {
    entries: [Option<CostEntry>; COST_MEMO_SLOTS],
    next: usize,
}

impl CostMemo {
    pub const fn new() -> Self {
        Self {
            entries: [None; COST_MEMO_SLOTS],
            next: 0,
        }
    }

    pub fn get(&self, bits: usize, depth: u32, operation: SsaOperation) -> Option<usize> {
        self.entries
            .iter()
            .flatten()
            .find(|entry| {
                entry.bits == bits && entry.depth == depth && entry.operation == operation
            })
            .map(|entry| entry.cost)
    }

    pub fn insert(&mut self, bits: usize, depth: u32, operation: SsaOperation, cost: usize) {
        // SAFETY: next starts at zero and advances only modulo COST_MEMO_SLOTS.
        unsafe {
            *self.entries.get_unchecked_mut(self.next) = Some(CostEntry {
                bits,
                depth,
                operation,
                cost,
            });
        }
        // SAFETY: next < COST_MEMO_SLOTS = 64, so next + 1 fits every target.
        self.next = unsafe { self.next.unchecked_add(1) } % COST_MEMO_SLOTS;
    }
}

#[cfg(feature = "std")]
#[derive(Clone, Copy)]
struct CachedGeometry {
    modulus_bits: usize,
    operation: SsaOperation,
    geometry: Geometry,
}

#[cfg(feature = "std")]
#[derive(Clone, Copy)]
struct CachedCrtWidth {
    required_bits: usize,
    operation: SsaOperation,
    width: usize,
}

#[cfg(feature = "std")]
struct SsaPlanCache {
    geometries: [Option<CachedGeometry>; PLAN_CACHE_SLOTS],
    next_geometry: usize,
    crt_widths: [Option<CachedCrtWidth>; PLAN_CACHE_SLOTS],
    next_crt: usize,
}

#[cfg(feature = "std")]
impl SsaPlanCache {
    const fn new() -> Self {
        Self {
            geometries: [None; PLAN_CACHE_SLOTS],
            next_geometry: 0,
            crt_widths: [None; PLAN_CACHE_SLOTS],
            next_crt: 0,
        }
    }

    fn get_geometry(&self, modulus_bits: usize, operation: SsaOperation) -> Option<Geometry> {
        self.geometries
            .iter()
            .flatten()
            .find(|entry| entry.modulus_bits == modulus_bits && entry.operation == operation)
            .map(|entry| entry.geometry)
    }

    fn insert_geometry(&mut self, entry: CachedGeometry) {
        if self.geometries.iter().flatten().any(|cached| {
            cached.modulus_bits == entry.modulus_bits && cached.operation == entry.operation
        }) {
            return;
        }
        let slot = self.next_geometry;
        // SAFETY: slot < PLAN_CACHE_SLOTS = 64.
        self.next_geometry = unsafe { slot.unchecked_add(1) } % PLAN_CACHE_SLOTS;
        // SAFETY: slot < PLAN_CACHE_SLOTS == self.geometries.len().
        unsafe {
            *self.geometries.get_unchecked_mut(slot) = Some(entry);
        }
    }

    fn get_crt_width(&self, required_bits: usize, operation: SsaOperation) -> Option<usize> {
        self.crt_widths
            .iter()
            .flatten()
            .find(|entry| entry.required_bits == required_bits && entry.operation == operation)
            .map(|entry| entry.width)
    }

    fn insert_crt_width(&mut self, entry: CachedCrtWidth) {
        if self.crt_widths.iter().flatten().any(|cached| {
            cached.required_bits == entry.required_bits && cached.operation == entry.operation
        }) {
            return;
        }
        let slot = self.next_crt;
        // SAFETY: slot < PLAN_CACHE_SLOTS = 64.
        self.next_crt = unsafe { slot.unchecked_add(1) } % PLAN_CACHE_SLOTS;
        // SAFETY: slot < PLAN_CACHE_SLOTS == self.crt_widths.len().
        unsafe {
            *self.crt_widths.get_unchecked_mut(slot) = Some(entry);
        }
    }
}

#[cfg(all(feature = "std", mp_eager_thread_local))]
thread_local! {
    static SSA_PLAN_CACHE: RefCell<SsaPlanCache> = const { RefCell::new(SsaPlanCache::new()) };
}

// OS-key TLS initializes the cache cell lazily on first access.
#[cfg(all(feature = "std", not(mp_eager_thread_local)))]
thread_local! {
    static SSA_PLAN_CACHE: RefCell<SsaPlanCache> = RefCell::from(SsaPlanCache::new());
}

#[cfg(feature = "std")]
impl Geometry {
    /// Reads the thread-local geometry cache when `D::CACHE_SSA_PLANS` is enabled.
    pub fn cached<D: MulDispatch>(modulus_bits: usize, operation: SsaOperation) -> Option<Self> {
        if !D::CACHE_SSA_PLANS {
            return None;
        }
        SSA_PLAN_CACHE
            .try_with(|cache| {
                cache
                    .try_borrow()
                    .ok()?
                    .get_geometry(modulus_bits, operation)
            })
            .ok()
            .flatten()
    }

    /// Stores this deterministic geometry in the thread-local cache when enabled.
    pub fn cache<D: MulDispatch>(self, modulus_bits: usize, operation: SsaOperation) {
        if !D::CACHE_SSA_PLANS {
            return;
        }
        match SSA_PLAN_CACHE.try_with(|cache| {
            if let Ok(mut guard) = cache.try_borrow_mut() {
                guard.insert_geometry(CachedGeometry {
                    modulus_bits,
                    operation,
                    geometry: self,
                });
            }
        }) {
            Ok(()) | Err(_) => {}
        }
    }
}

#[cfg(feature = "std")]
impl SsaPlan {
    /// Reads the thread-local CRT half-width cache when `D::CACHE_SSA_PLANS` is enabled.
    pub fn cached_crt_half_width<D: MulDispatch>(
        required_bits: usize,
        operation: SsaOperation,
    ) -> Option<usize> {
        if !D::CACHE_SSA_PLANS {
            return None;
        }
        SSA_PLAN_CACHE
            .try_with(|cache| {
                cache
                    .try_borrow()
                    .ok()?
                    .get_crt_width(required_bits, operation)
            })
            .ok()
            .flatten()
    }

    /// Stores this deterministic CRT half-width in the thread-local cache.
    pub fn cache_crt_half_width<D: MulDispatch>(
        required_bits: usize,
        operation: SsaOperation,
        width: usize,
    ) {
        if !D::CACHE_SSA_PLANS {
            return;
        }
        match SSA_PLAN_CACHE.try_with(|cache| {
            if let Ok(mut guard) = cache.try_borrow_mut() {
                guard.insert_crt_width(CachedCrtWidth {
                    required_bits,
                    operation,
                    width,
                });
            }
        }) {
            Ok(()) | Err(_) => {}
        }
    }
}
