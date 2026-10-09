//! Canonical unsigned limb output sink contract for slice-based kernels.

#![expect(
    unsafe_code,
    reason = "Validated scratch capacities prove disjoint limb initialization and length commits"
)]

use core::{
    mem::MaybeUninit,
    ptr::{copy_nonoverlapping, write_bytes},
};

use core_anafis::Limb;

use super::ScratchBuffer;

/// Canonical unsigned limb container writable by multi-precision kernels.
///
/// Implementations store little-endian `Limb` digits without trailing zero
/// limbs once committed (empty represents zero). Both [`ScratchBuffer`]
/// (arena-backed) and higher-level inline-or-heap integer storage implement
/// this contract directly without intermediate copies.
pub trait LimbSink {
    /// Returns the active limbs.
    #[must_use]
    fn as_limbs(&self) -> &[Limb];

    /// Returns the active limbs mutably.
    ///
    /// Callers that may zero the most-significant limb must call
    /// [`Self::normalize`] before observing canonical length.
    #[must_use]
    fn as_limbs_mut(&mut self) -> &mut [Limb];

    /// Sets the value to zero, retaining allocated capacity.
    fn clear(&mut self);

    /// Sets the value to a single limb (`0` clears to empty).
    fn set_limb(&mut self, limb: Limb);

    /// Replaces the value with a normalized copy of `limbs`.
    fn copy_from_limbs(&mut self, limbs: &[Limb]);

    /// Prepares writable storage for exactly `len` limbs, discarding any prior
    /// contents, and returns `len` uninitialized slots.
    ///
    /// Call [`Self::commit_len`] after initializing every returned slot.
    fn prepare_write(&mut self, len: usize) -> &mut [MaybeUninit<Limb>];

    /// Prepares `len` zero-initialized writable limbs and sets the active
    /// length to `len`, discarding any prior contents.
    ///
    /// Call [`Self::normalize`] before magnitude queries if the high limb may
    /// remain zero.
    fn prepare_zeroed(&mut self, len: usize) -> &mut [Limb];

    /// Commits `len` limbs initialized via [`Self::prepare_write`] without
    /// normalizing trailing zeros.
    ///
    /// # Safety
    ///
    /// `len` must not exceed the prepared length, and every slot in `0..len`
    /// must contain an initialized [`Limb`].
    unsafe fn commit_len(&mut self, len: usize);

    /// Strips trailing zero limbs while retaining allocated capacity.
    fn normalize(&mut self);

    /// Appends a high limb to the magnitude, ignoring zero when already empty.
    fn push_limb(&mut self, limb: Limb);
}

impl LimbSink for ScratchBuffer {
    #[inline]
    fn as_limbs(&self) -> &[Limb] {
        (**self).as_slice()
    }

    #[inline]
    fn as_limbs_mut(&mut self) -> &mut [Limb] {
        (**self).as_mut_slice()
    }

    #[inline]
    fn clear(&mut self) {
        (**self).clear();
    }

    #[inline]
    fn set_limb(&mut self, limb: Limb) {
        let vec = &mut **self;
        vec.clear();
        if limb != 0 {
            vec.push(limb);
        }
    }

    #[inline]
    fn copy_from_limbs(&mut self, mut limbs: &[Limb]) {
        while let Some((&0, prefix)) = limbs.split_last() {
            limbs = prefix;
        }
        let len = limbs.len();
        self.reset_with_capacity(len);
        let vec = &mut **self;
        // SAFETY: reset_with_capacity reserves `len` disjoint writable limbs;
        // both pointers are aligned and non-null.
        unsafe {
            if len > 0 {
                copy_nonoverlapping(limbs.as_ptr(), vec.as_mut_ptr(), len);
            }
            vec.set_len(len);
        }
    }

    #[inline]
    fn prepare_write(&mut self, len: usize) -> &mut [MaybeUninit<Limb>] {
        self.reset_with_capacity(len);
        let vec = &mut **self;
        // SAFETY: reset_with_capacity cleared `vec` and reserved at least `len`
        // spare limbs, so `spare_capacity_mut()` has length >= `len`.
        unsafe { vec.spare_capacity_mut().get_unchecked_mut(..len) }
    }

    #[inline]
    fn prepare_zeroed(&mut self, len: usize) -> &mut [Limb] {
        self.reset_with_capacity(len);
        let vec = &mut **self;
        // SAFETY: reset_with_capacity reserves at least `len` aligned writable
        // limbs; zero is a valid Limb pattern and initializes 0..len.
        unsafe {
            if len > 0 {
                write_bytes(vec.as_mut_ptr(), 0, len);
            }
            vec.set_len(len);
        }
        vec.as_mut_slice()
    }

    #[inline]
    unsafe fn commit_len(&mut self, len: usize) {
        let vec = &mut **self;
        debug_assert!(
            len <= vec.capacity(),
            "committed limb length must not exceed prepared capacity"
        );
        // SAFETY: caller guarantees `len <= capacity` and 0..len initialized.
        unsafe {
            vec.set_len(len);
        }
    }

    #[inline]
    fn normalize(&mut self) {
        let vec = &mut **self;
        let mut active = vec.as_slice();
        while let Some((&0, prefix)) = active.split_last() {
            active = prefix;
        }
        let len = active.len();
        // SAFETY: `len <= vec.len() <= vec.capacity()`, and Copy limbs have no destructor.
        unsafe {
            vec.set_len(len);
        }
    }

    #[inline]
    fn push_limb(&mut self, limb: Limb) {
        let vec = &mut **self;
        if limb != 0 || !vec.is_empty() {
            vec.push(limb);
        }
    }
}
