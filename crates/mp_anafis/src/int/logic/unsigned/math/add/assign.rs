//! In-place addition and subtraction.

#![expect(
    unsafe_code,
    reason = "Representation bounds and reserved capacity justify raw in-place arithmetic and infallible length calculations."
)]

use core::{
    cmp::{max, min},
    ptr::copy_nonoverlapping,
    slice::from_raw_parts_mut,
};

use mp_anafis_kernels::{Addition, ArchKernels};

use super::{INLINE_LIMBS, InternalMpUint, UintRepr};

impl InternalMpUint {
    /// Adds `src` directly into `self`.
    #[inline]
    pub fn add_assign(&mut self, src: &Self) {
        let src_limbs = src.limbs();
        let src_len = src_limbs.len();
        if src_len == 0 {
            return;
        }

        if let UintRepr::Inline {
            ref mut len,
            ref mut limbs,
        } = self.repr
            && src_len <= INLINE_LIMBS
        {
            let old_dst_len = usize::from(*len);
            if old_dst_len == 0 {
                // SAFETY: `src_len <= INLINE_LIMBS` bounds both aligned non-overlapping spans.
                unsafe {
                    copy_nonoverlapping(src_limbs.as_ptr(), limbs.as_mut_ptr(), src_len);
                    *len = u8::try_from(src_len).unwrap_unchecked();
                }
                return;
            }

            let max_len = max(old_dst_len, src_len);
            let short_len = min(old_dst_len, src_len);
            let dst_ptr = limbs.as_mut_ptr();
            // SAFETY: short_len is the smaller initialized operand length. The
            // inline storage is aligned, exclusively borrowed, and disjoint
            // from the source; no newly exposed tail is read here.
            let mut carry =
                unsafe { ArchKernels::add_limbs_unchecked(dst_ptr, src_limbs.as_ptr(), short_len) };

            if src_len > old_dst_len {
                // SAFETY: this branch proves old_dst_len < src_len <= INLINE_LIMBS.
                let rem = unsafe { src_len.unchecked_sub(old_dst_len) };
                // SAFETY: old_dst_len + rem == src_len <= max_len bounds the
                // initialized source tail and inline output tail. The
                // exclusive receiver borrow makes them disjoint; every slot is written.
                unsafe {
                    carry = Addition::copy_tail_with_carry(
                        dst_ptr.add(old_dst_len),
                        src_limbs.as_ptr().add(old_dst_len),
                        rem,
                        carry,
                    );
                }
            } else if carry != 0 && old_dst_len > src_len {
                // SAFETY: this branch proves src_len < old_dst_len <= INLINE_LIMBS.
                let rem = unsafe { old_dst_len.unchecked_sub(src_len) };
                // SAFETY: src_len + rem == old_dst_len bounds this aligned,
                // initialized, exclusive destination tail; carry is binary.
                unsafe {
                    carry = Addition::propagate_carry(
                        from_raw_parts_mut(dst_ptr.add(src_len), rem),
                        carry,
                    );
                }
            }

            if carry != 0 {
                if max_len < INLINE_LIMBS {
                    // SAFETY: `max_len < INLINE_LIMBS`; `self` remains inline and the
                    // next slot and max_len + 1 <= 4 <= u8::MAX are representable.
                    unsafe {
                        *dst_ptr.add(max_len) = carry;
                        *len = u8::try_from(max_len.unchecked_add(1)).unwrap_unchecked();
                    }
                    return;
                }
                // SAFETY: all `INLINE_LIMBS` slots were initialized above.
                unsafe {
                    *len = u8::try_from(INLINE_LIMBS).unwrap_unchecked();
                }
                self.push_limb(carry);
                return;
            }

            // SAFETY: `max_len <= INLINE_LIMBS <= u8::MAX`.
            unsafe {
                *len = u8::try_from(max_len).unwrap_unchecked();
            }
            return;
        }

        add_assign_slow(self, src);
    }

    /// Subtracts `src` directly from `self`.
    ///
    /// `self` must be greater than or equal to `src`. Normalized operand order
    /// proves that the source has no more initialized limbs than the destination,
    /// so this path never grows storage or
    /// initializes a negative residue tail. The general underflow-reporting
    /// entry handles those states separately.
    #[inline]
    pub fn sub_assign(&mut self, src: &Self) {
        let source = src.limbs();
        if source.is_empty() {
            return;
        }
        let destination = self.limbs_mut();
        let mut borrow = Addition::sub_slice_in_place(destination, source);
        if borrow != 0 {
            // SAFETY: normalized self >= src proves source.len() <= destination.len().
            // The initialized, aligned tail belongs to the exclusive receiver;
            // only the source-length prefix was changed by the first kernel.
            let tail = unsafe { destination.get_unchecked_mut(source.len()..) };
            borrow = Addition::propagate_borrow(tail, borrow);
        }
        debug_assert_eq!(borrow, 0, "the subtraction precondition prevents underflow");
        self.normalize();
    }

    /// Subtracts `src` from `self` as a fixed-width residue.
    ///
    /// Returns `true` when the residue represents a negative mathematical
    /// result. Signed magnitude arithmetic consumes that state directly.
    #[inline]
    pub fn sub_assign_with_underflow(&mut self, src: &Self) -> bool {
        let src_limbs = src.limbs();
        let src_len = src_limbs.len();
        if src_len == 0 {
            return false;
        }

        if let UintRepr::Inline {
            ref mut len,
            ref mut limbs,
        } = self.repr
            && src_len <= INLINE_LIMBS
        {
            let old_dst_len = usize::from(*len);
            let max_len = max(old_dst_len, src_len);
            let short_len = min(old_dst_len, src_len);
            let dst_ptr = limbs.as_mut_ptr();
            let mut borrow = if short_len == 0 {
                0
            } else {
                // SAFETY: short_len bounds both initialized operand prefixes;
                // inline storage and the source slice are aligned and disjoint
                // under the exclusive receiver borrow. New tail slots are not read.
                unsafe { ArchKernels::sub_limbs_unchecked(dst_ptr, src_limbs.as_ptr(), short_len) }
            };

            if src_len > old_dst_len {
                // SAFETY: this branch proves old_dst_len < src_len <= INLINE_LIMBS.
                let rem = unsafe { src_len.unchecked_sub(old_dst_len) };
                // SAFETY: inline storage covers max_len = src_len <= INLINE_LIMBS.
                // The aligned writable destination tail is disjoint from the
                // initialized source tail; each covers rem limbs. Borrow is zero or one.
                unsafe {
                    borrow = Addition::negate_with_borrow(
                        dst_ptr.add(old_dst_len),
                        src_limbs.as_ptr().add(old_dst_len),
                        rem,
                        borrow,
                    );
                }
            } else if borrow != 0 && old_dst_len > src_len {
                // SAFETY: this branch proves src_len < old_dst_len <= INLINE_LIMBS.
                let rem = unsafe { old_dst_len.unchecked_sub(src_len) };
                // SAFETY: src_len + rem == old_dst_len bounds this aligned,
                // initialized, exclusive destination tail; borrow is binary.
                unsafe {
                    borrow = Addition::propagate_borrow(
                        from_raw_parts_mut(dst_ptr.add(src_len), rem),
                        borrow,
                    );
                }
            }

            let mut final_len = max_len;
            while final_len > 0 {
                // SAFETY: 0 < final_len <= max_len <= INLINE_LIMBS.
                let last = unsafe { final_len.unchecked_sub(1) };
                // SAFETY: last < max_len bounds this initialized inline limb.
                if unsafe { *dst_ptr.add(last) != 0 } {
                    break;
                }
                final_len = last;
            }
            // SAFETY: `final_len <= INLINE_LIMBS <= u8::MAX`.
            unsafe {
                *len = u8::try_from(final_len).unwrap_unchecked();
            }
            return borrow != 0;
        }

        sub_assign_with_underflow_slow(self, src)
    }
}

/// Heap-backed and inline-to-heap slow path for [`InternalMpUint::add_assign`].
#[inline(never)]
fn add_assign_slow(dst: &mut InternalMpUint, src: &InternalMpUint) {
    let src_limbs = src.limbs();
    let src_len = src_limbs.len();
    if let UintRepr::Heap(ref mut limbs) = dst.repr {
        let old_dst_len = limbs.len();
        if old_dst_len == 0 {
            limbs.extend_from_slice(src_limbs);
            return;
        }

        let max_len = max(old_dst_len, src_len);
        let capacity = limbs.capacity();
        let needs_growth = if capacity == max_len {
            // The lower columns contribute at most one carry. A high
            // column sum below B-1 proves no additional limb is possible.
            // SAFETY: both operands are nonempty; each last-limb read is
            // within its initialized, immutable span on every target.
            let (left, right) = unsafe {
                (
                    if old_dst_len == max_len {
                        *limbs.last().unwrap_unchecked()
                    } else {
                        0
                    },
                    if src_len == max_len {
                        *src_limbs.last().unwrap_unchecked()
                    } else {
                        0
                    },
                )
            };
            // left + right >= B-1 iff left >= (B-1)-right.
            left >= !right
        } else {
            capacity < max_len
        };
        if needs_growth {
            // SAFETY: max_len is the length of an existing Limb slice.
            // Its byte span is at most isize::MAX, so one additional
            // element fits usize on 16-, 32-, and 64-bit targets.
            let required_capacity = unsafe { max_len.unchecked_add(1) };
            // SAFETY: capacity < required_capacity and len <= capacity
            // prove the subtraction is defined on every pointer width.
            let additional = unsafe { required_capacity.unchecked_sub(limbs.len()) };
            limbs.reserve(additional);
        }

        let dst_ptr = limbs.as_mut_ptr();
        let short_len = min(old_dst_len, src_len);
        // SAFETY: short_len is the smaller initialized operand length.
        // Vec storage and the source slice are aligned and disjoint under
        // the exclusive receiver borrow; the kernel reads and updates only
        // the old initialized destination prefix.
        let mut carry =
            unsafe { ArchKernels::add_limbs_unchecked(dst_ptr, src_limbs.as_ptr(), short_len) };

        if src_len > old_dst_len {
            // SAFETY: this branch proves old_dst_len < src_len.
            let rem = unsafe { src_len.unchecked_sub(old_dst_len) };
            // SAFETY: the reserved destination has writable, aligned space
            // through max_len. The source tail contains rem initialized
            // limbs and cannot alias dst. This kernel initializes the
            // entire new tail without reading its previous contents.
            unsafe {
                carry = Addition::copy_tail_with_carry(
                    dst_ptr.add(old_dst_len),
                    src_limbs.as_ptr().add(old_dst_len),
                    rem,
                    carry,
                );
            }
        } else if carry != 0 && old_dst_len > src_len {
            // SAFETY: this branch proves src_len < old_dst_len.
            let rem = unsafe { old_dst_len.unchecked_sub(src_len) };
            // SAFETY: src_len + rem == old_dst_len bounds this aligned,
            // initialized, exclusive destination tail; carry is binary.
            unsafe {
                carry =
                    Addition::propagate_carry(from_raw_parts_mut(dst_ptr.add(src_len), rem), carry);
            }
        }

        let result_len = if carry != 0 {
            // SAFETY: a carry is impossible when the high-column bound
            // leaves capacity == max_len. Every other path reserves or
            // already owns at least max_len+1 slots.
            unsafe {
                *dst_ptr.add(max_len) = carry;
                max_len.unchecked_add(1)
            }
        } else {
            max_len
        };
        // SAFETY: the old prefix and growing tail are initialized; the
        // optional carry slot is written above. Capacity covers result_len.
        unsafe {
            limbs.set_len(result_len);
        }
        return;
    }

    // Inline destination with a heap-sized source (`src_len > INLINE_LIMBS`).
    if dst.limbs().is_empty() {
        dst.clone_from(src);
        return;
    }
    *dst = dst.add(src);
}

/// Heap-backed and inline-to-heap slow path for [`InternalMpUint::sub_assign_with_underflow`].
#[inline(never)]
fn sub_assign_with_underflow_slow(dst: &mut InternalMpUint, src: &InternalMpUint) -> bool {
    let src_limbs = src.limbs();
    let src_len = src_limbs.len();
    if let UintRepr::Heap(ref mut limbs) = dst.repr {
        let old_dst_len = limbs.len();
        let max_len = max(old_dst_len, src_len);
        if limbs.capacity() < max_len {
            // SAFETY: len <= capacity < max_len proves this difference
            // is positive on every pointer width. Vec checks byte capacity.
            let additional = unsafe { max_len.unchecked_sub(old_dst_len) };
            limbs.reserve(additional);
        }

        let dst_ptr = limbs.as_mut_ptr();
        let short_len = min(old_dst_len, src_len);
        let mut borrow = if short_len == 0 {
            0
        } else {
            // SAFETY: short_len bounds both initialized operand prefixes;
            // Vec and slice storage are aligned and disjoint under the
            // exclusive receiver borrow. Newly exposed slots are not read.
            unsafe { ArchKernels::sub_limbs_unchecked(dst_ptr, src_limbs.as_ptr(), short_len) }
        };

        if src_len > old_dst_len {
            // SAFETY: this branch proves old_dst_len < src_len.
            let rem = unsafe { src_len.unchecked_sub(old_dst_len) };
            // SAFETY: reservation covers max_len = src_len. The aligned
            // writable destination tail is disjoint from the initialized
            // source tail; each covers rem limbs. Borrow is zero or one.
            unsafe {
                borrow = Addition::negate_with_borrow(
                    dst_ptr.add(old_dst_len),
                    src_limbs.as_ptr().add(old_dst_len),
                    rem,
                    borrow,
                );
            }
        } else if borrow != 0 && old_dst_len > src_len {
            // SAFETY: this branch proves src_len < old_dst_len.
            let rem = unsafe { old_dst_len.unchecked_sub(src_len) };
            // SAFETY: src_len + rem == old_dst_len bounds this aligned,
            // initialized, exclusive destination tail; borrow is binary.
            unsafe {
                borrow = Addition::propagate_borrow(
                    from_raw_parts_mut(dst_ptr.add(src_len), rem),
                    borrow,
                );
            }
        }

        let mut final_len = max_len;
        while final_len > 0 {
            // SAFETY: 0 < final_len <= max_len, so the last index exists.
            let last = unsafe { final_len.unchecked_sub(1) };
            // SAFETY: last < max_len <= capacity; the old prefix and
            // write-only growing tail are initialized, aligned, and owned.
            if unsafe { *dst_ptr.add(last) != 0 } {
                break;
            }
            final_len = last;
        }
        // SAFETY: final_len <= max_len <= capacity retains only initialized limbs.
        unsafe {
            limbs.set_len(final_len);
        }
        return borrow != 0;
    }

    let old_dst_len = dst.limbs().len();
    let max_len = max(old_dst_len, src_len);
    let mut write = dst.prepare_limb_write(max_len);
    let short_len = min(old_dst_len, src_len);
    let dst_ptr = write.as_mut_ptr();
    let mut borrow = if short_len == 0 {
        0
    } else {
        // SAFETY: short_len bounds both initialized operand prefixes;
        // prepared storage and the source slice are aligned and disjoint
        // under the exclusive receiver borrow. New tail slots are not read.
        unsafe { ArchKernels::sub_limbs_unchecked(dst_ptr, src_limbs.as_ptr(), short_len) }
    };

    if src_len > old_dst_len {
        // SAFETY: this branch proves old_dst_len < src_len.
        let rem = unsafe { src_len.unchecked_sub(old_dst_len) };
        // SAFETY: preparation covers max_len = src_len. The aligned
        // writable destination tail is disjoint from the initialized
        // source tail; each covers rem limbs. Borrow is zero or one.
        unsafe {
            borrow = Addition::negate_with_borrow(
                dst_ptr.add(old_dst_len),
                src_limbs.as_ptr().add(old_dst_len),
                rem,
                borrow,
            );
        }
    } else if borrow != 0 && old_dst_len > src_len {
        // SAFETY: this branch proves src_len < old_dst_len.
        let rem = unsafe { old_dst_len.unchecked_sub(src_len) };
        // SAFETY: src_len + rem == old_dst_len bounds this aligned,
        // initialized, exclusive destination tail; borrow is binary.
        unsafe {
            borrow =
                Addition::propagate_borrow(from_raw_parts_mut(dst_ptr.add(src_len), rem), borrow);
        }
    }

    // SAFETY: the shared prefix is initialized before preparation, and
    // the write-only negation kernel initializes any newly exposed tail.
    let _initialized = unsafe { write.commit() };
    dst.normalize();
    borrow != 0
}
