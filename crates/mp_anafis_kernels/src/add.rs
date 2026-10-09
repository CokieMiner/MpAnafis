//! Limb-slice addition and subtraction primitives.
//!
//! Columns compute residues modulo the limb base and propagate binary flags.
//!
//! References:
//! - D. E. Knuth, *The Art of Computer Programming, Volume 2: Seminumerical Algorithms*,
//!   3rd ed., Addison-Wesley, 1997, Section 4.3.1, Algorithms A and S, pp. 265–268.
//! - R. P. Brent and P. Zimmermann, *Modern Computer Arithmetic*, Cambridge University
//!   Press, 2011, Section 1.2. DOI: 10.1017/CBO9780511921698.

#![expect(
    unsafe_code,
    reason = "Validated slice spans and raw-pointer contracts establish bounds, initialization, and disjointness for infallible carry and borrow kernels."
)]

use core::{cmp::Ordering, ptr::copy_nonoverlapping};

use core_anafis::Limb;

use crate::{
    arch::ArchKernels,
    scratch::{LimbSink, ScratchBuffer},
};

/// Namespace for shared addition and subtraction limb primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Addition;

impl Addition {
    /// Returns the shortest prefix length of `limbs` with no trailing zero limbs.
    #[must_use]
    #[inline]
    pub const fn normalized_len(mut limbs: &[Limb]) -> usize {
        while let Some((&0, prefix)) = limbs.split_last() {
            limbs = prefix;
        }
        limbs.len()
    }

    /// Compares little-endian limb slices as unsigned integers.
    ///
    /// Equal-length slices may contain leading zero padding. For unequal
    /// lengths, the longer slice must have a nonzero highest limb; canonical
    /// magnitudes satisfy this contract, including the empty encoding of zero.
    #[must_use]
    pub fn cmp_limbs(left: &[Limb], right: &[Limb]) -> Ordering {
        match left.len().cmp(&right.len()) {
            Ordering::Equal => {
                for (left_limb, right_limb) in left.iter().rev().zip(right.iter().rev()) {
                    let ordering = left_limb.cmp(right_limb);
                    if !ordering.is_eq() {
                        return ordering;
                    }
                }
                Ordering::Equal
            }
            ordering @ (Ordering::Less | Ordering::Greater) => {
                let longer = if ordering.is_lt() { right } else { left };
                debug_assert!(
                    longer.last().is_some_and(|&top| top != 0),
                    "unequal-width comparison requires a nonzero highest limb in the longer slice"
                );
                ordering
            }
        }
    }

    /// Returns `(whole_zero_limbs, low_bit_zeros)` for a canonical slice, or
    /// `(0, 0)` when empty.
    ///
    /// Keeping whole limbs and sub-limb bits separate avoids bit-count
    /// overflow on 16-bit targets and compares lexicographically identically
    /// to `whole_zero_limbs * Limb::BITS + low_bit_zeros`.
    #[must_use]
    #[inline]
    pub fn trailing_zero_parts(limbs: &[Limb]) -> (usize, u32) {
        for (index, &limb) in limbs.iter().enumerate() {
            if limb != 0 {
                return (index, limb.trailing_zeros());
            }
        }
        (0, 0)
    }

    /// Adds canonical `rhs` into canonical `dst` in place, reusing `dst` storage.
    pub fn add_assign_limbs(dst: &mut ScratchBuffer, rhs: &[Limb]) {
        if rhs.is_empty() {
            return;
        }
        if dst.is_empty() {
            dst.copy_from_limbs(rhs);
            return;
        }
        let dst_len = dst.len();
        let rhs_len = rhs.len();
        if dst_len >= rhs_len {
            let carry = Self::add_slice_in_place(dst.as_mut_slice(), rhs);
            if carry != 0 {
                // SAFETY: dst_len >= rhs_len bounds the initialized tail slice.
                let tail = unsafe { dst.as_mut_slice().get_unchecked_mut(rhs_len..) };
                if Self::propagate_carry(tail, 1) != 0 {
                    dst.push(1);
                }
            }
            return;
        }
        // SAFETY: rhs is a materialized Limb slice (<= isize::MAX / 2 limbs),
        // so rhs_len + 1 fits usize and rhs_len + 1 > dst_len.
        let growth = unsafe { rhs_len.unchecked_add(1).unchecked_sub(dst_len) };
        dst.reserve(growth);
        let dst_ptr = dst.as_mut_ptr();
        // SAFETY: reserve guaranteed capacity >= rhs_len + 1 > dst_len. The
        // disjoint slices cover dst_len initialized low limbs and rhs_len - dst_len
        // tail limbs; copy_tail_with_carry initializes dst[dst_len..rhs_len], and
        // the optional final limb is written before set_len exposes it.
        unsafe {
            let carry = ArchKernels::add_limbs_unchecked(dst_ptr, rhs.as_ptr(), dst_len);
            let tail_len = rhs_len.unchecked_sub(dst_len);
            let tail_carry = Self::copy_tail_with_carry(
                dst_ptr.add(dst_len),
                rhs.as_ptr().add(dst_len),
                tail_len,
                carry,
            );
            if tail_carry != 0 {
                *dst_ptr.add(rhs_len) = 1;
                dst.set_len(rhs_len.unchecked_add(1));
            } else {
                dst.set_len(rhs_len);
            }
        }
    }

    /// Subtracts canonical `rhs` from canonical `dst` in place (`dst >= rhs`)
    /// and strips trailing zero limbs.
    pub fn sub_assign_limbs(dst: &mut impl LimbSink, rhs: &[Limb]) {
        let rhs_len = rhs.len();
        debug_assert!(
            dst.as_limbs().len() >= rhs_len,
            "in-place subtraction requires dst.len() >= rhs.len()"
        );
        if rhs_len == 0 {
            return;
        }
        let borrow = Self::sub_slice_in_place(dst.as_limbs_mut(), rhs);
        if borrow != 0 {
            // SAFETY: caller invariant establishes dst.len() >= rhs_len.
            let tail = unsafe { dst.as_limbs_mut().get_unchecked_mut(rhs_len..) };
            let tail_borrow = Self::propagate_borrow(tail, 1);
            debug_assert_eq!(tail_borrow, 0, "in-place subtraction requires dst >= rhs");
        }
        dst.normalize();
    }

    /// Writes the exact sum `left + right` into `dst` without extra zeroing or copying.
    ///
    /// Both inputs must be canonical and disjoint from `dst`.
    pub fn add_limbs_into(left: &[Limb], right: &[Limb], dst: &mut impl LimbSink) {
        if left.is_empty() {
            dst.copy_from_limbs(right);
            return;
        }
        if right.is_empty() {
            dst.copy_from_limbs(left);
            return;
        }
        let (longer, shorter) = if right.len() > left.len() {
            (right, left)
        } else {
            (left, right)
        };
        let width = longer.len();
        let common = shorter.len();
        // SAFETY: materialized Limb slice has <= isize::MAX / 2 limbs, so width + 1 fits usize.
        let capacity = unsafe { width.unchecked_add(1) };
        let out = dst.prepare_write(capacity).as_mut_ptr().cast::<Limb>();
        // SAFETY: both slices are nonempty, aligned, and disjoint from `dst`;
        // `common <= width`, and every limb in `0..capacity` is written before commit.
        unsafe {
            let carry =
                ArchKernels::add_limbs_3_unchecked(out, longer.as_ptr(), shorter.as_ptr(), common);
            let tail_carry = Self::copy_tail_with_carry(
                out.add(common),
                longer.as_ptr().add(common),
                width.unchecked_sub(common),
                carry,
            );
            *out.add(width) = tail_carry;
            dst.commit_len(capacity);
        }
        dst.normalize();
    }

    /// Writes the exact difference `left - right` into `dst` and returns
    /// whether the subtraction underflowed (`left < right`).
    ///
    /// Requires `left.len() >= right.len()`, with `left` and `right` disjoint
    /// from `dst`. On zero borrow, `dst` holds the normalized difference.
    pub fn sub_limbs_into(left: &[Limb], right: &[Limb], dst: &mut impl LimbSink) -> bool {
        let left_len = left.len();
        let right_len = right.len();
        debug_assert!(
            left_len >= right_len,
            "subtraction destination requires left.len() >= right.len()"
        );
        if left_len == 0 {
            dst.clear();
            return false;
        }
        if right_len == 0 {
            dst.copy_from_limbs(left);
            return false;
        }
        let out = dst.prepare_write(left_len);
        // SAFETY: `prepare_write(left_len)` supplies `left_len` disjoint
        // writable limbs; `right_len <= left_len` bounds both active spans
        // and the remaining tail of `left_len - right_len` limbs.
        let borrow = unsafe {
            let out_ptr = out.as_mut_ptr().cast::<Limb>();
            let low_borrow = ArchKernels::sub_limbs_3_unchecked(
                out_ptr,
                left.as_ptr(),
                right.as_ptr(),
                right_len,
            );
            let tail_len = left_len.unchecked_sub(right_len);
            if tail_len == 0 {
                low_borrow
            } else {
                Self::copy_tail_with_borrow(
                    out_ptr.add(right_len),
                    left.as_ptr().add(right_len),
                    tail_len,
                    low_borrow,
                )
            }
        };
        // SAFETY: both `sub_limbs_3_unchecked` and `copy_tail_with_borrow`
        // initialized every limb in `0..left_len`.
        unsafe {
            dst.commit_len(left_len);
        }
        dst.normalize();
        borrow != 0
    }

    /// Adds `src` into `dst`, returning the carry out.
    ///
    /// The caller establishes `dst.len() >= src.len()` when sizing or
    /// partitioning the initialized destination.
    #[expect(
        clippy::inline_always,
        reason = "Inlining this helper eliminates call overhead and exposes slice invariants to the optimizer."
    )]
    #[inline(always)]
    pub fn add_slice_in_place(dst: &mut [Limb], src: &[Limb]) -> Limb {
        let src_len = src.len();
        debug_assert!(
            dst.len() >= src_len,
            "addition destination is shorter than source"
        );
        if src_len == 0 {
            return 0;
        }
        if src_len == 1 {
            // SAFETY: src_len == 1 and the caller's destination-length
            // invariant establishes an initialized element in each slice.
            unsafe {
                let (sum, carry) = (*dst.get_unchecked(0)).overflowing_add(*src.get_unchecked(0));
                *dst.get_unchecked_mut(0) = sum;
                return Limb::from(carry);
            }
        }
        // SAFETY: the caller establishes dst.len() >= src_len before entering
        // this kernel; both active spans are initialized.
        // As `dst` is `&mut [Limb]` and `src` is `&[Limb]`, the buffers are valid,
        // properly aligned, and guaranteed disjoint (non-overlapping).
        unsafe { ArchKernels::add_limbs_unchecked(dst.as_mut_ptr(), src.as_ptr(), src_len) }
    }

    /// Subtracts `src` from `dst`, returning the borrow out.
    ///
    /// The caller establishes `dst.len() >= src.len()` when sizing or
    /// partitioning the initialized destination.
    #[expect(
        clippy::inline_always,
        reason = "Inlining this helper eliminates call overhead and exposes slice invariants to the optimizer."
    )]
    #[inline(always)]
    pub fn sub_slice_in_place(dst: &mut [Limb], src: &[Limb]) -> Limb {
        let src_len = src.len();
        debug_assert!(
            dst.len() >= src_len,
            "subtraction destination is shorter than source"
        );
        if src_len == 0 {
            return 0;
        }
        if src_len == 1 {
            // SAFETY: src_len == 1 and the caller's destination-length
            // invariant establishes an initialized element in each slice.
            unsafe {
                let (diff, borrow) = (*dst.get_unchecked(0)).overflowing_sub(*src.get_unchecked(0));
                *dst.get_unchecked_mut(0) = diff;
                return Limb::from(borrow);
            }
        }
        // SAFETY: the caller establishes dst.len() >= src_len before entering
        // this kernel; both active spans are initialized.
        // As `dst` is `&mut [Limb]` and `src` is `&[Limb]`, the buffers are valid,
        // properly aligned, and guaranteed disjoint (non-overlapping).
        unsafe { ArchKernels::sub_limbs_unchecked(dst.as_mut_ptr(), src.as_ptr(), src_len) }
    }

    /// Copies `rem` limbs from `src` to `dst`, propagating an initial `carry`.
    ///
    /// Returns the remaining carry out.
    ///
    /// # Safety
    ///
    /// `src` and `dst` must be valid for reading and writing `rem` limbs,
    /// respectively, and must not point to overlapping memory regions. Both
    /// pointers remain aligned and non-null even when `rem == 0`. The incoming
    /// carry is zero or one; only limb values wrap modulo the limb base.
    #[expect(
        clippy::inline_always,
        reason = "Core carry-propagation primitive used across all addition paths"
    )]
    #[inline(always)]
    pub unsafe fn copy_tail_with_carry(
        dst: *mut Limb,
        src: *const Limb,
        rem: usize,
        carry: Limb,
    ) -> Limb {
        debug_assert!(carry <= 1, "tail copying requires a binary carry");
        if carry == 0 {
            if rem > 0 {
                // SAFETY: the caller supplies aligned, disjoint spans covering rem
                // limbs; the source is initialized and the output is writable.
                unsafe {
                    copy_nonoverlapping(src, dst, rem);
                }
            }
            return 0;
        }

        // The nonzero binary carry is one. A MAX limb writes zero and retains
        // it; any smaller limb absorbs it, leaving an unchanged suffix.
        let mut i = 0_usize;
        while i < rem {
            // SAFETY: i < rem bounds the caller's aligned initialized source.
            let limb = unsafe { *src.add(i) };
            if limb != Limb::MAX {
                // SAFETY: limb < MAX proves limb + 1 fits. The caller's aligned,
                // disjoint output covers i < rem; i + 1 <= rem fits usize.
                // After incrementing, i < rem bounds the initialized source
                // suffix and writable destination suffix of rem - i limbs.
                unsafe {
                    *dst.add(i) = limb.unchecked_add(1);
                    i = i.unchecked_add(1);
                    if i < rem {
                        copy_nonoverlapping(src.add(i), dst.add(i), rem.unchecked_sub(i));
                    }
                }
                return 0;
            }
            // SAFETY: i < rem bounds the aligned writable output, and
            // i + 1 <= rem fits usize. MAX + 1 has residue zero and carry one.
            unsafe {
                *dst.add(i) = 0;
                i = i.unchecked_add(1);
            }
        }
        1
    }

    /// Copies `rem` limbs from `src` to `dst`, propagating an initial `borrow`.
    ///
    /// Returns the remaining borrow out.
    ///
    /// # Safety
    ///
    /// `src` and `dst` must be valid for reading and writing `rem` limbs,
    /// respectively, and must not point to overlapping memory regions. Both
    /// pointers remain aligned and non-null even when `rem == 0`. The incoming
    /// borrow is zero or one; only limb values wrap modulo the limb base.
    #[expect(
        clippy::inline_always,
        reason = "Core borrow-propagation primitive used across subtraction paths"
    )]
    #[inline(always)]
    pub unsafe fn copy_tail_with_borrow(
        dst: *mut Limb,
        src: *const Limb,
        rem: usize,
        borrow: Limb,
    ) -> Limb {
        debug_assert!(borrow <= 1, "tail copying requires a binary borrow");
        if borrow == 0 {
            if rem > 0 {
                // SAFETY: the caller supplies aligned, disjoint spans covering rem
                // limbs; the source is initialized and the output is writable.
                unsafe {
                    copy_nonoverlapping(src, dst, rem);
                }
            }
            return 0;
        }

        // The nonzero binary borrow is one. A zero limb writes MAX and retains
        // it; any positive limb absorbs it, leaving an unchanged suffix.
        let mut i = 0_usize;
        while i < rem {
            // SAFETY: i < rem bounds the caller's aligned initialized source.
            let limb = unsafe { *src.add(i) };
            if limb != 0 {
                // SAFETY: limb > 0 proves limb - 1 fits. The caller's aligned,
                // disjoint output covers i < rem; i + 1 <= rem fits usize.
                // After incrementing, i < rem bounds the initialized source
                // suffix and writable destination suffix of rem - i limbs.
                unsafe {
                    *dst.add(i) = limb.unchecked_sub(1);
                    i = i.unchecked_add(1);
                    if i < rem {
                        copy_nonoverlapping(src.add(i), dst.add(i), rem.unchecked_sub(i));
                    }
                }
                return 0;
            }
            // SAFETY: i < rem bounds the aligned writable output, and
            // i + 1 <= rem fits usize. Zero - 1 has residue MAX and borrow one.
            unsafe {
                *dst.add(i) = Limb::MAX;
                i = i.unchecked_add(1);
            }
        }
        1
    }

    /// Propagates a binary carry through `limbs`, returning the carry out.
    #[expect(
        clippy::inline_always,
        reason = "Callers supply binary flags and known tail lengths; inlining exposes those predicates to eliminate redundant dispatch."
    )]
    #[inline(always)]
    pub fn propagate_carry(limbs: &mut [Limb], carry: Limb) -> Limb {
        debug_assert!(carry <= 1, "carry propagation requires a binary carry");
        if carry == 0 || limbs.is_empty() {
            return carry;
        }
        // SAFETY: the early return excludes zero and the incoming carry is
        // binary, so exactly one is propagated. The nonempty slice provides
        // initialized writable storage for its full length.
        unsafe { ArchKernels::propagate_carry_unchecked(limbs.as_mut_ptr(), limbs.len(), 1) }
    }

    /// Propagates a binary borrow through `limbs`, returning the borrow out.
    #[expect(
        clippy::inline_always,
        reason = "Callers supply binary flags and known tail lengths; inlining exposes those predicates to eliminate redundant dispatch."
    )]
    #[inline(always)]
    pub fn propagate_borrow(limbs: &mut [Limb], borrow: Limb) -> Limb {
        debug_assert!(borrow <= 1, "borrow propagation requires a binary borrow");
        if borrow == 0 || limbs.is_empty() {
            return borrow;
        }
        // SAFETY: the early return excludes zero and the incoming borrow is
        // binary, so exactly one is propagated. The nonempty slice provides
        // initialized writable storage for its full length.
        unsafe { ArchKernels::propagate_borrow_unchecked(limbs.as_mut_ptr(), limbs.len(), 1) }
    }

    /// Subtracts `src` and `borrow` from zero into `dst`.
    ///
    /// # Safety
    ///
    /// `src` contains `len` initialized limbs. `dst` is aligned and writable
    /// for `len` limbs, but need not be initialized. The spans do not overlap,
    /// remain valid throughout the call, and `borrow` is zero or one.
    #[expect(
        clippy::inline_always,
        reason = "Inlining this arithmetic loop eliminates call overhead and exposes loop invariants to optimizer branch pruning."
    )]
    #[inline(always)]
    pub unsafe fn negate_with_borrow(
        dst: *mut Limb,
        src: *const Limb,
        len: usize,
        mut borrow: Limb,
    ) -> Limb {
        debug_assert!(borrow <= 1, "negation requires a binary borrow");
        let mut i = 0_usize;
        if borrow == 0 {
            // With no incoming borrow, zero source limbs leave the borrow at
            // zero. The first nonzero limb writes -src modulo B and establishes
            // borrow = 1; no later column can clear that borrow.
            while i < len {
                // SAFETY: the caller supplies aligned, disjoint spans for len
                // limbs; i < len bounds the initialized read and output write,
                // and i + 1 <= len fits usize on every pointer width.
                let limb = unsafe {
                    let limb = *src.add(i);
                    *dst.add(i) = limb.wrapping_neg();
                    i = i.unchecked_add(1);
                    limb
                };
                if limb != 0 {
                    borrow = 1;
                    break;
                }
            }
        }

        // Here i < len implies borrow = 1: an initial one skips the first
        // loop, and an initial zero leaves it early only at a nonzero limb.
        // For 0 <= src < B, 0-src-1 is in [-B, -1], so its borrow remains one
        // and its residue is B-1-src = !src. Columns are now independent.
        while i < len {
            // SAFETY: the caller's aligned spans cover len limbs; i < len
            // bounds the initialized read and disjoint, write-only output.
            unsafe {
                *dst.add(i) = !*src.add(i);
            }
            // SAFETY: the loop has i < len, hence i + 1 <= len <= usize::MAX.
            i = unsafe { i.unchecked_add(1) };
        }
        borrow
    }
}
