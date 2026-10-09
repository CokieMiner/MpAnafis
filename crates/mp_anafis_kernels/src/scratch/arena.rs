//! Thread-local scratch-buffer arena for reusable unsigned arithmetic storage.
//!
//! Reusable copies preserve destination allocations. Only insufficient capacity
//! enters pooled replacement, which acquires storage, copies initialized limbs,
//! and releases the old allocation through the arena's retention policy.
//! Retention limits govern released allocations; live buffers retain their capacity.

#![expect(
    unsafe_code,
    reason = "arena occupancy bounds initialized bucket access, and acquisition guarantees capacity for disjoint initialized limb copies"
)]

#[cfg(feature = "std")]
use core::cell::RefCell;
#[cfg(feature = "std")]
use core::mem::take;
#[cfg(feature = "std")]
use core::num::NonZeroUsize;
use core::{
    ops::{Deref, DerefMut},
    ptr::copy_nonoverlapping,
};
#[cfg(feature = "std")]
use std::thread_local;

use alloc::vec::Vec;

use core_anafis::Limb;

#[cfg(feature = "std")]
use super::{BucketSlot, MAX_PER_BUCKET};

/// Lowest power-of-two capacity log2 retained by the arena (`2^6 = 64` limbs).
#[cfg(feature = "std")]
const MIN_POOLED_LOG2: u32 = 6;
/// Exclusive upper capacity log2: `2^14` on 16-bit pointers and `2^21` on 32-/64-bit.
/// On 16-bit pointers, `isize::MAX / size_of::<Limb>() = 2^14 - 1` limbs.
#[cfg(feature = "std")]
const MAX_POOLED_LOG2: u32 = if usize::BITS == 16 { 14 } else { 21 };
/// Retained power-of-two buckets (`8` on 16-bit, `15` on 32-/64-bit), indexing
/// capacities from `2^MIN_POOLED_LOG2` up to `2^MAX_POOLED_LOG2`.
#[cfg(feature = "std")]
const BUCKET_COUNT: usize = if usize::BITS == 16 { 8 } else { 15 };
/// Capacities below 64 limbs are not retained by the arena.
#[cfg(feature = "std")]
const SMALL_BUFFER_DROP_THRESHOLD: usize = 1 << MIN_POOLED_LOG2;
/// Number of larger power-of-two buckets eligible for one request.
#[cfg(feature = "std")]
const POOL_LOOKAHEAD_BUCKETS: u32 = 2;
/// Minimum request width that can hit a retained bucket within lookahead (`64 >> 2 = 16`).
#[cfg(feature = "std")]
const MIN_ACQUIRE_CAPACITY: usize = SMALL_BUFFER_DROP_THRESHOLD >> POOL_LOOKAHEAD_BUCKETS;
/// Exclusive capacity limit for retained buffers: `2^14` on 16-bit pointers
/// and `2^21` on 32- and 64-bit pointers.
#[cfg(feature = "std")]
const MAX_POOLED_CAPACITY: usize = 1 << MAX_POOLED_LOG2;
/// Bitmask spanning one bucket plus `POOL_LOOKAHEAD_BUCKETS` larger successors (`0b111`).
#[cfg(feature = "std")]
const LOOKAHEAD_WINDOW_MASK: u16 = (1_u16 << (POOL_LOOKAHEAD_BUCKETS + 1)) - 1;

#[cfg(feature = "std")]
const _: () = assert!(
    BUCKET_COUNT < 16
        && (MAX_POOLED_LOG2 - MIN_POOLED_LOG2) == if usize::BITS == 16 { 8 } else { 15 },
    "retained bucket count must fit in u16 occupancy bitmask and match log2 span"
);

/// Per-thread pool of retained buckets with an occupancy bitmask for O(1) miss
/// exits and higher-bucket selection.
#[cfg(feature = "std")]
struct ThreadArena {
    buckets: [BucketSlot; BUCKET_COUNT],
    /// Bit `i` (`0 <= i < BUCKET_COUNT <= 15`) is set iff `!buckets[i].is_empty()`.
    non_empty_mask: u16,
}

#[cfg(all(feature = "std", mp_eager_thread_local))]
thread_local! {
    static THREAD_SCRATCH_ARENA: RefCell<ThreadArena> =
        const { RefCell::new(ThreadArena::new()) };
}

// Targets with OS-managed TLS keys require lazy arena initialization.
#[cfg(all(feature = "std", not(mp_eager_thread_local)))]
thread_local! {
    static THREAD_SCRATCH_ARENA: RefCell<ThreadArena> =
        RefCell::from(ThreadArena::new());
}

/// An owned limb buffer acquired from the thread-local arena when available.
///
/// Repeated copies can reuse capacity through [`Self::clone_from`].
#[derive(Debug)]
pub struct ScratchBuffer {
    vec: Vec<Limb>,
}

impl ScratchBuffer {
    /// Creates an empty scratch buffer without allocating.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self { vec: Vec::new() }
    }

    /// Acquires a buffer with at least `min_capacity` limbs from the
    /// thread-local arena.
    ///
    /// Bucketed lookup is constant-time and searches at most two larger
    /// buckets, preventing small requests from consuming massive buffers.
    /// Only capacity is pooled; the returned buffer is always empty.
    #[must_use]
    #[inline]
    pub fn acquire(min_capacity: usize) -> Self {
        #[cfg(feature = "std")]
        let vec = if (MIN_ACQUIRE_CAPACITY..MAX_POOLED_CAPACITY).contains(&min_capacity) {
            Self::acquire_vec_slow(min_capacity)
        } else {
            Vec::with_capacity(min_capacity)
        };

        #[cfg(not(feature = "std"))]
        let vec = Vec::with_capacity(min_capacity);

        Self { vec }
    }

    /// Discards the current contents and ensures capacity for at least
    /// `min_capacity` limbs, acquiring a size-matched pooled buffer when the
    /// current allocation is too small.
    ///
    /// Callers must no longer need the existing contents. This is preferable
    /// to `clear` followed by `resize` for one-shot arithmetic contexts: those
    /// contexts return large allocations to the arena on drop, and a later
    /// context must request the known capacity to retrieve them.
    pub fn reset_with_capacity(&mut self, min_capacity: usize) {
        if self.vec.capacity() < min_capacity {
            *self = Self::acquire(min_capacity);
        } else {
            self.vec.clear();
        }
    }

    /// Returns the current capacity of the internal buffer.
    #[must_use]
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.vec.capacity()
    }

    // --- Specialized Internal Routines ---

    /// Slow-path limb acquisition from the thread-local bucketed arena.
    ///
    /// Keeps TLS access, borrow checks, and bucket scans out of allocation sites.
    #[cfg(feature = "std")]
    #[inline(never)]
    fn acquire_vec_slow(min_capacity: usize) -> Vec<Limb> {
        // SAFETY: acquire validates MIN_ACQUIRE_CAPACITY = 16 <= min_capacity <
        // MAX_POOLED_CAPACITY = 2^MAX_POOLED_LOG2, so 4 <= log2 < MAX_POOLED_LOG2.
        let log2 = unsafe { NonZeroUsize::new_unchecked(min_capacity) }.ilog2();
        let cached = THREAD_SCRATCH_ARENA
            .try_with(|arena_cell| {
                let mut arena = arena_cell.try_borrow_mut().ok()?;
                arena.take(min_capacity, log2)
            })
            .ok()
            .flatten();

        if let Some(mut vec) = cached {
            vec.clear();
            if vec.capacity() < min_capacity {
                if log2 == MAX_POOLED_LOG2 - 1 {
                    vec.reserve_exact(min_capacity);
                } else {
                    vec.reserve(min_capacity);
                }
            }
            return vec;
        }

        Vec::with_capacity(min_capacity)
    }

    /// Slow-path limb buffer retention in the thread-local bucketed arena.
    ///
    /// Keeps TLS access and borrow checks out of arithmetic unwind cleanup, and
    /// drops any excess vector after releasing the `RefCell` borrow.
    #[cfg(feature = "std")]
    #[inline(never)]
    fn release_vec_slow(vec: Vec<Limb>) {
        // SAFETY: Drop validates SMALL_BUFFER_DROP_THRESHOLD = 64 <= vec.capacity()
        // < MAX_POOLED_CAPACITY = 2^MAX_POOLED_LOG2, so MIN_POOLED_LOG2 <= log2 < MAX_POOLED_LOG2.
        let log2 = unsafe { NonZeroUsize::new_unchecked(vec.capacity()) }.ilog2();
        // SAFETY: MIN_POOLED_LOG2 <= log2 < MAX_POOLED_LOG2 implies pool_idx < BUCKET_COUNT <= 15.
        let pool_idx = unsafe { log2.unchecked_sub(MIN_POOLED_LOG2) };
        let retention_limit = max_buffers_for_log2(log2);

        // TLS owners can release buffers after the arena's destructor, and
        // releases can occur while another arena borrow is active. Both are
        // valid deallocation paths; rejected vectors are returned out of the
        // borrow so deallocation never runs while the RefCell guard is held.
        let excess = THREAD_SCRATCH_ARENA
            .try_with(|arena_cell| {
                let Ok(mut arena) = arena_cell.try_borrow_mut() else {
                    return Some(vec);
                };
                #[expect(
                    clippy::as_conversions,
                    reason = "pool_idx < BUCKET_COUNT <= 15 fits usize on 16-, 32-, and 64-bit targets"
                )]
                let index = pool_idx as usize;
                // SAFETY: index < BUCKET_COUNT.
                let slot = unsafe { arena.buckets.get_unchecked_mut(index) };
                let rejected = slot.push(vec, retention_limit);
                if rejected.is_none() {
                    arena.non_empty_mask |= 1_u16.wrapping_shl(pool_idx);
                }
                rejected
            })
            .ok()
            .flatten();
        drop(excess);
    }
}

#[cfg(feature = "std")]
impl ThreadArena {
    const fn new() -> Self {
        Self {
            buckets: [const { BucketSlot::new() }; BUCKET_COUNT],
            non_empty_mask: 0,
        }
    }

    /// Selects a cached buffer from the lookahead window for `log2` and clears
    /// the bucket's occupancy bit if the extraction empties it.
    #[inline]
    fn take(&mut self, min_capacity: usize, log2: u32) -> Option<Vec<Limb>> {
        if log2 < MIN_POOLED_LOG2 {
            // Sub-threshold requests (16..64) can hit only pooled buckets 0..eligible_count,
            // where every retained buffer already has capacity >= 64 > min_capacity.
            // SAFETY: 4 <= log2 < 6 gives eligible_count in {1, 2}.
            let eligible_count = unsafe {
                log2.unchecked_add(POOL_LOOKAHEAD_BUCKETS + 1)
                    .unchecked_sub(MIN_POOLED_LOG2)
            };
            let window_mask = 1_u16.wrapping_shl(eligible_count).wrapping_sub(1);
            let available = self.non_empty_mask & window_mask;
            if available == 0 {
                return None;
            }
            return Some(self.pop_non_empty(available.trailing_zeros()));
        }

        // SAFETY: MIN_POOLED_LOG2 <= log2 < MAX_POOLED_LOG2 gives pool_idx < BUCKET_COUNT <= 15.
        let pool_idx = unsafe { log2.unchecked_sub(MIN_POOLED_LOG2) };
        let window_mask = LOOKAHEAD_WINDOW_MASK.wrapping_shl(pool_idx);
        let available = self.non_empty_mask & window_mask;
        if available == 0 {
            return None;
        }

        let start_bit = 1_u16.wrapping_shl(pool_idx);
        if (available & start_bit) != 0 {
            #[expect(
                clippy::as_conversions,
                reason = "pool_idx < BUCKET_COUNT <= 15 fits usize on 16-, 32-, and 64-bit targets"
            )]
            let index = pool_idx as usize;
            // SAFETY: index < BUCKET_COUNT.
            let slot = unsafe { self.buckets.get_unchecked_mut(index) };
            if let Some(vec) = slot.take_best_fit(min_capacity) {
                if slot.is_empty() {
                    self.non_empty_mask &= !start_bit;
                }
                return Some(vec);
            }
        }

        let higher = available & !start_bit;
        let pop_idx = if higher != 0 {
            higher.trailing_zeros()
        } else {
            // available != 0 and higher == 0 proves (available & start_bit) != 0.
            pool_idx
        };
        Some(self.pop_non_empty(pop_idx))
    }

    /// Pops from a bucket whose occupancy bit is known set and clears the bit if drained.
    #[inline]
    fn pop_non_empty(&mut self, pool_idx: u32) -> Vec<Limb> {
        #[expect(
            clippy::as_conversions,
            reason = "non_empty_mask only sets bits < BUCKET_COUNT <= 15, fitting usize on every pointer width"
        )]
        let index = pool_idx as usize;
        debug_assert!(
            index < BUCKET_COUNT && (self.non_empty_mask & 1_u16.wrapping_shl(pool_idx)) != 0,
            "pop_non_empty requires a set occupancy bit within BUCKET_COUNT"
        );
        // SAFETY: Every set bit in non_empty_mask has index < BUCKET_COUNT.
        let slot = unsafe { self.buckets.get_unchecked_mut(index) };
        // SAFETY: The bit invariant in non_empty_mask guarantees slot is non-empty.
        let vec = unsafe { slot.pop().unwrap_unchecked() };
        if slot.is_empty() {
            self.non_empty_mask &= !1_u16.wrapping_shl(pool_idx);
        }
        vec
    }
}

// ============================================================================
// Standard Trait Implementations
// ============================================================================

impl Default for ScratchBuffer {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for ScratchBuffer {
    /// Clones initialized limbs into independently owned storage with at least
    /// the source capacity, acquiring pooled storage when available.
    #[inline]
    fn clone(&self) -> Self {
        let mut new_buf = Self::acquire(self.capacity());
        let len = self.vec.len();
        // SAFETY: acquire returns an empty, exclusively owned vector with
        // capacity >= self.capacity() >= len. Its allocation is disjoint
        // from the live source, whose entire len-limb prefix is initialized.
        // Both pointers are aligned and nonnull even for len == 0.
        // Limb is usize, so bitwise duplication preserves independent Copy values.
        // Copying initializes exactly the prefix exposed by
        // set_len, eliminating an already-proved reserve check.
        unsafe {
            copy_nonoverlapping(self.vec.as_ptr(), new_buf.vec.as_mut_ptr(), len);
            new_buf.vec.set_len(len);
        }
        new_buf
    }

    /// Copies the initialized contents, reusing destination capacity or
    /// acquiring a pooled replacement when the destination is too small.
    /// Arena acquisition and release occur only on the replacement path.
    /// Unlike `clone`, this need not reproduce the source's spare capacity.
    /// Sufficient destination capacity is retained even for an empty source.
    #[inline]
    fn clone_from(&mut self, source: &Self) {
        let len = source.vec.len();
        if self.vec.capacity() < len {
            replace_with_pooled_clone(self, source);
        } else {
            // SAFETY: the capacity test reserves the complete len-limb output.
            // The shared source is initialized and cannot overlap the exclusively
            // borrowed destination. Both pointers are aligned and nonnull, even
            // for len == 0. Copying initializes the entire committed prefix;
            // shortening discards only Copy limbs, which have no destructor.
            unsafe {
                copy_nonoverlapping(source.vec.as_ptr(), self.vec.as_mut_ptr(), len);
                self.vec.set_len(len);
            }
        }
    }
}

impl Deref for ScratchBuffer {
    type Target = Vec<Limb>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.vec
    }
}

impl DerefMut for ScratchBuffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.vec
    }
}

#[cfg(feature = "std")]
impl Drop for ScratchBuffer {
    #[inline]
    fn drop(&mut self) {
        if (SMALL_BUFFER_DROP_THRESHOLD..MAX_POOLED_CAPACITY).contains(&self.vec.capacity()) {
            Self::release_vec_slow(take(&mut self.vec));
        }
    }
}

/// Replaces insufficient destination capacity through the arena.
///
/// Outlining keeps allocation and unwind cleanup outside reusable copies.
/// Assignment invokes `clone`; `clone_from` would redispatch to this same path.
#[inline(never)]
#[expect(
    clippy::assigning_clones,
    reason = "clone_from dispatches insufficient capacity here; direct assignment acquires pooled storage without recursive dispatch"
)]
fn replace_with_pooled_clone(destination: &mut ScratchBuffer, source: &ScratchBuffer) {
    *destination = source.clone();
}

/// Retains at most 16, four, or two buffers as the capacity log2 increases.
#[cfg(feature = "std")]
#[inline]
const fn max_buffers_for_log2(log2: u32) -> usize {
    match log2 {
        0..=15 => MAX_PER_BUCKET,
        16..=18 => MAX_PER_BUCKET.div_euclid(4),
        // release_vec_slow validates capacity < 2^MAX_POOLED_LOG2 <= 2^21.
        _ => MAX_PER_BUCKET.div_euclid(8),
    }
}
