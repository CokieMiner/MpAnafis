//! Caller-owned reusable multiplication scratch workspace.

#![expect(
    unsafe_code,
    reason = "Incremental zero initialization of newly exposed scratch suffixes preserves valid Limb invariants"
)]

use core::ptr::write_bytes;

use core_anafis::Limb;

use crate::scratch::ScratchBuffer;

/// Caller-owned pooled workspace for repeated multiplication and squaring.
#[derive(Clone, Debug)]
pub struct MulScratch {
    buf: ScratchBuffer,
}

impl MulScratch {
    /// Creates an empty multiplication scratch workspace without allocating.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: ScratchBuffer::new(),
        }
    }

    /// Exposes at least `scratch_len` initialized limbs, preserving reusable storage.
    ///
    /// An already initialized prefix needs no fill; growth initializes only the
    /// newly exposed suffix before committing its length.
    #[inline]
    pub fn prepare(&mut self, scratch_len: usize) -> &mut [Limb] {
        let old_len = self.buf.len();
        if old_len < scratch_len {
            let initialized_len = if self.buf.capacity() < scratch_len {
                self.buf = ScratchBuffer::acquire(scratch_len);
                0
            } else {
                old_len
            };
            // SAFETY: acquisition returns empty storage with capacity >= scratch_len;
            // reuse retains the initialized old_len-limb prefix and sufficient capacity.
            // In either branch initialized_len < scratch_len <= capacity. The exclusive
            // buffer owns the aligned allocation; zero initializes every new Limb
            // before its length is committed.
            unsafe {
                write_bytes(
                    self.buf.as_mut_ptr().add(initialized_len),
                    0,
                    scratch_len.unchecked_sub(initialized_len),
                );
                self.buf.set_len(scratch_len);
            }
        }
        &mut self.buf
    }

    /// Returns the currently initialized scratch slice for direct workspace access.
    #[must_use]
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Limb] {
        &mut self.buf
    }
}

impl Default for MulScratch {
    fn default() -> Self {
        Self {
            buf: ScratchBuffer::acquire(0),
        }
    }
}
