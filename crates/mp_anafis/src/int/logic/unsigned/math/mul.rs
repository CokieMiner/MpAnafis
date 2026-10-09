//! Owned, destination-reusing, and in-place multiplication on [`InternalMpUint`].
//!
//! Delegates slice multiplication and squaring tiers directly to
//! `mp_anafis_kernels` through [`MpDispatch`], preserving single-guard
//! normalization and buffer reuse.

#![expect(
    unsafe_code,
    reason = "Owned multiplication reserves complete product widths before raw initialization and bounds every inline stack staging prefix"
)]

use core::{
    mem::MaybeUninit,
    ptr::{copy_nonoverlapping, eq},
    slice::{from_raw_parts, from_raw_parts_mut},
};

use alloc::{vec, vec::Vec};

use core_anafis::Limb;
use mp_anafis_kernels::{
    ArchKernels, LimbSink, MulDispatch, MulScratch, Schoolbook, ScratchBuffer, TierCeiling,
};

use super::{
    INLINE_LIMBS, InternalMpUint, KARATSUBA_THRESHOLD, MpDispatch, SQR_KARATSUBA_THRESHOLD,
    UintRepr,
};

impl InternalMpUint {
    /// Computes `self * other`.
    #[inline]
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        if eq(self, other) {
            return self.square();
        }
        let a_limbs = self.limbs();
        let b_limbs = other.limbs();
        let a_len = a_limbs.len();
        let b_len = b_limbs.len();
        if a_len == 0 || b_len == 0 {
            return Self::zero();
        }
        // SAFETY: the exact length test proves index zero exists.
        if a_len == 1 && unsafe { *a_limbs.get_unchecked(0) == 1 } {
            return other.clone();
        }
        // SAFETY: the exact length test proves index zero exists.
        if b_len == 1 && unsafe { *b_limbs.get_unchecked(0) == 1 } {
            return self.clone();
        }
        // SAFETY: each valid slice spans at most isize::MAX bytes with Limb >= 2 bytes,
        // so their combined limb count fits `usize` on 16/32/64-bit targets.
        let result_len = unsafe { a_len.unchecked_add(b_len) };
        if result_len <= INLINE_LIMBS {
            let mut result = Self::zero();
            result.write_nonzero_product(a_limbs, b_limbs);
            return result;
        }
        if a_len < KARATSUBA_THRESHOLD || b_len < KARATSUBA_THRESHOLD {
            let mut product = Vec::with_capacity(result_len);
            // SAFETY: fresh vector reserves `result_len` limbs disjoint from both
            // nonempty inputs; basecase writes all `result_len` limbs and normalized
            // factors produce `result_len` or `result_len - 1` limbs.
            return unsafe {
                initialize_basecase_product(product.as_mut_ptr(), a_limbs, b_limbs);
                let guard = *product.as_ptr().add(result_len.unchecked_sub(1));
                product.set_len(result_len.unchecked_sub(usize::from(guard == 0)));
                Self::from_limbs_normalized(product)
            };
        }
        let mut limbs = vec![0; result_len];
        multiply_nonzero_owned(a_limbs, b_limbs, &mut limbs);
        // SAFETY: `result_len >= 2`, and the product initialized every limb.
        let top_is_zero = unsafe { *limbs.get_unchecked(result_len.unchecked_sub(1)) == 0 };
        if top_is_zero {
            // SAFETY: normalized nonzero product has at least `result_len - 1` limbs.
            unsafe {
                limbs.set_len(result_len.unchecked_sub(1));
            }
        }
        Self {
            repr: UintRepr::Heap(limbs),
        }
    }

    /// Computes `self * self`.
    #[must_use]
    pub fn square(&self) -> Self {
        let a_limbs = self.limbs();
        let a_len = a_limbs.len();
        if a_len == 0 {
            return Self::zero();
        }
        // SAFETY: valid slice byte bound with Limb >= 2 bytes proves `2 * a_len <= isize::MAX`.
        let result_len = unsafe { a_len.unchecked_mul(2) };
        if result_len > INLINE_LIMBS && a_len < SQR_KARATSUBA_THRESHOLD {
            let mut limbs = Vec::with_capacity(result_len);
            // SAFETY: `a_len >= 3` reserves `2 * a_len` limbs; `sqr_basecase_unchecked`
            // initializes every limb and normalized squares have `2n` or `2n - 1 >= 5` limbs.
            return unsafe {
                ArchKernels::sqr_basecase_unchecked(limbs.as_mut_ptr(), a_limbs.as_ptr(), a_len);
                let guard = *limbs.as_ptr().add(result_len.unchecked_sub(1));
                limbs.set_len(result_len.unchecked_sub(usize::from(guard == 0)));
                Self {
                    repr: UintRepr::Heap(limbs),
                }
            };
        }
        let mut result = Self::with_capacity(result_len);
        result.write_nonzero_square(a_limbs);
        result
    }

    /// Computes `self = a * b`, reusing `self`'s existing allocation.
    #[inline]
    pub fn assign_product(&mut self, a: &Self, b: &Self) {
        if eq(a, b) {
            self.assign_square(a);
            return;
        }
        let a_limbs = a.limbs();
        let b_limbs = b.limbs();
        let a_len = a_limbs.len();
        let b_len = b_limbs.len();
        if a_len > 1 && b_len > 1 {
            self.write_nonzero_product(a_limbs, b_limbs);
            return;
        }
        if a_len == 0 || b_len == 0 {
            self.clear();
            return;
        }
        // SAFETY: the exact length test proves index zero exists.
        if a_len == 1 && unsafe { *a_limbs.get_unchecked(0) == 1 } {
            self.clone_from(b);
            return;
        }
        // SAFETY: the exact length test proves index zero exists.
        if b_len == 1 && unsafe { *b_limbs.get_unchecked(0) == 1 } {
            self.clone_from(a);
            return;
        }
        self.write_nonzero_product(a_limbs, b_limbs);
    }

    /// Computes `self = a * a`, reusing `self`'s existing allocation.
    pub fn assign_square(&mut self, a: &Self) {
        let a_limbs = a.limbs();
        if a_limbs.is_empty() {
            self.clear();
            return;
        }
        self.write_nonzero_square(a_limbs);
    }

    /// Computes `self = a * b` using a caller-owned scratch pool.
    pub fn assign_product_with_scratch(&mut self, a: &Self, b: &Self, scratch: &mut MulScratch) {
        if eq(a, b) {
            self.assign_square_with_scratch(a, scratch);
            return;
        }
        let a_limbs = a.limbs();
        let b_limbs = b.limbs();
        if a_limbs.is_empty() || b_limbs.is_empty() {
            self.clear();
            return;
        }
        // SAFETY: combined slice limb count fits `usize` across all pointer widths.
        let res_len = unsafe { a_limbs.len().unchecked_add(b_limbs.len()) };
        let mut pending = self.prepare_limb_write(res_len);
        // SAFETY: `prepare_limb_write` reserves `res_len` disjoint aligned limbs;
        // `mul_nonempty_distinct_into_uninit` initializes every limb of `output`.
        let top_is_zero = unsafe {
            let output = from_raw_parts_mut(pending.as_mut_ptr().cast(), res_len);
            let result =
                MpDispatch::mul_nonempty_distinct_into_uninit(a_limbs, b_limbs, output, scratch);
            *result.get_unchecked(res_len.unchecked_sub(1)) == 0
        };
        // SAFETY: normalized nonzero product has `res_len` or `res_len - 1` limbs.
        unsafe {
            self.set_len(res_len.unchecked_sub(usize::from(top_is_zero)));
        }
    }

    /// Computes `self = a * a` using a caller-owned scratch pool.
    pub fn assign_square_with_scratch(&mut self, a: &Self, scratch: &mut MulScratch) {
        MpDispatch::sqr_into_sink(a.limbs(), self, scratch);
    }

    /// Multiplies `self` in place by `other`.
    #[inline]
    pub fn mul_assign(&mut self, other: &Self) {
        let a_len = self.limbs().len();
        let b_len = other.limbs().len();
        if a_len == 0 || b_len == 0 {
            self.clear();
            return;
        }
        if other.is_one() {
            return;
        }
        if self.is_one() {
            self.clone_from(other);
            return;
        }
        if b_len == 1 {
            // SAFETY: `b_len == 1` proves index zero exists.
            let scalar = unsafe { *other.limbs().get_unchecked(0) };
            // SAFETY: valid slice byte bound with Limb >= 2 bytes bounds `a_len + 1`.
            let res_len = unsafe { a_len.unchecked_add(1) };
            let mut pending = self.prepare_limb_write(res_len);
            let result = pending.as_mut_ptr();
            // SAFETY: `prepare_limb_write` preserves the `a_len` prefix and reserves
            // `a_len + 1` limbs; `mul_limb_unchecked` supports exact aliasing and writes all limbs.
            unsafe {
                Schoolbook::mul_limb_unchecked(result, result, a_len, scalar);
                let guard = *result.add(res_len.unchecked_sub(1));
                self.set_len(res_len.unchecked_sub(usize::from(guard == 0)));
            }
            return;
        }
        if a_len == 1 {
            // SAFETY: `a_len == 1` proves index zero exists.
            let scalar = unsafe { *self.limbs().get_unchecked(0) };
            // SAFETY: valid slice byte bound with Limb >= 2 bytes bounds `b_len + 1`.
            let res_len = unsafe { b_len.unchecked_add(1) };
            let mut pending = self.prepare_limb_write(res_len);
            let result = pending.as_mut_ptr();
            // SAFETY: `prepare_limb_write` reserves `b_len + 1` limbs disjoint from `other`.
            unsafe {
                Schoolbook::mul_limb_unchecked(result, other.limbs().as_ptr(), b_len, scalar);
                let guard = *result.add(res_len.unchecked_sub(1));
                self.set_len(res_len.unchecked_sub(usize::from(guard == 0)));
            }
            return;
        }
        // SAFETY: combined slice limb count fits `usize` across all pointer widths.
        let res_len = unsafe { a_len.unchecked_add(b_len) };
        if a_len <= INLINE_LIMBS {
            let mut saved_a = [MaybeUninit::<Limb>::uninit(); INLINE_LIMBS];
            // SAFETY: `a_len <= INLINE_LIMBS`; stack array is disjoint from `self`.
            let slice_a = unsafe {
                copy_nonoverlapping(
                    self.limbs().as_ptr(),
                    saved_a.as_mut_ptr().cast::<Limb>(),
                    a_len,
                );
                from_raw_parts(saved_a.as_ptr().cast::<Limb>(), a_len)
            };
            let result = self.ensure_capacity_set_len_get_limbs(res_len);
            multiply_nonzero_owned(slice_a, other.limbs(), result);
        } else {
            let mut saved_a = ScratchBuffer::acquire(a_len);
            // SAFETY: `ScratchBuffer::acquire(a_len)` reserves `a_len` disjoint aligned limbs.
            unsafe {
                copy_nonoverlapping(self.limbs().as_ptr(), saved_a.as_mut_ptr(), a_len);
                saved_a.set_len(a_len);
            }
            let result = self.ensure_capacity_set_len_get_limbs(res_len);
            multiply_nonzero_owned(&saved_a, other.limbs(), result);
        }
        self.trim_product_guard(res_len);
    }

    /// Consumes both operands, reusing whichever already owns the larger heap capacity.
    #[inline]
    #[must_use]
    pub fn mul_into(mut self, mut other: Self) -> Self {
        let reuse_other = match (&self.repr, &other.repr) {
            (UintRepr::Inline { .. }, UintRepr::Inline { .. }) => false,
            (UintRepr::Inline { .. }, UintRepr::Heap(right)) => right.capacity() > INLINE_LIMBS,
            (UintRepr::Heap(left), UintRepr::Inline { .. }) => left.capacity() < INLINE_LIMBS,
            (UintRepr::Heap(left), UintRepr::Heap(right)) => right.capacity() > left.capacity(),
        };
        if reuse_other {
            other.mul_assign(&self);
            other
        } else {
            self.mul_assign(&other);
            self
        }
    }

    /// Writes the product of two nonempty normalized slices into `self`.
    #[inline]
    fn write_nonzero_product(&mut self, a_limbs: &[Limb], b_limbs: &[Limb]) {
        // SAFETY: combined slice limb count fits `usize` across all pointer widths.
        let result_len = unsafe { a_limbs.len().unchecked_add(b_limbs.len()) };
        if a_limbs.len() < KARATSUBA_THRESHOLD || b_limbs.len() < KARATSUBA_THRESHOLD {
            let mut pending = self.prepare_limb_write(result_len);
            let result = pending.as_mut_ptr();
            // SAFETY: `prepare_limb_write` reserves `result_len` disjoint limbs;
            // basecase initializes every limb and normalized product has `result_len` or `result_len - 1` limbs.
            unsafe {
                initialize_basecase_product(result, a_limbs, b_limbs);
                let guard = *result.add(result_len.unchecked_sub(1));
                self.set_len(result_len.unchecked_sub(usize::from(guard == 0)));
            }
            return;
        }
        if let Some(pending) = self.try_prepare_reused_heap_limbs(result_len) {
            let limbs = pending.initialize_suffix_with_zeroes();
            multiply_nonzero_owned(a_limbs, b_limbs, limbs);
            self.trim_product_guard(result_len);
            return;
        }
        let result = self.ensure_capacity_set_len_get_limbs(result_len);
        multiply_nonzero_owned(a_limbs, b_limbs, result);
        self.trim_product_guard(result_len);
    }

    /// Writes the square of a nonempty normalized slice into `self`.
    fn write_nonzero_square(&mut self, a_limbs: &[Limb]) {
        // SAFETY: valid slice byte bound with Limb >= 2 bytes proves `2 * a_limbs.len() <= isize::MAX`.
        let result_len = unsafe { a_limbs.len().unchecked_mul(2) };
        if a_limbs.len() < SQR_KARATSUBA_THRESHOLD {
            let mut pending = self.prepare_limb_write(result_len);
            let result = pending.as_mut_ptr();
            // SAFETY: `prepare_limb_write` reserves `2 * n` disjoint limbs;
            // `sqr_basecase_unchecked` writes every limb and normalized square has `2n` or `2n - 1` limbs.
            unsafe {
                ArchKernels::sqr_basecase_unchecked(result, a_limbs.as_ptr(), a_limbs.len());
                let guard = *result.add(result_len.unchecked_sub(1));
                self.set_len(result_len.unchecked_sub(usize::from(guard == 0)));
            }
            return;
        }
        if let Some(pending) = self.try_prepare_reused_heap_limbs(result_len) {
            let result = pending.initialize_suffix_with_zeroes();
            square_nonzero_owned(a_limbs, result);
            self.trim_product_guard(result_len);
            return;
        }
        let result = self.ensure_capacity_set_len_get_limbs(result_len);
        square_nonzero_owned(a_limbs, result);
        self.trim_product_guard(result_len);
    }

    /// Drops the single high guard limb a nonzero product or square may leave zero.
    #[inline]
    fn trim_product_guard(&mut self, result_len: usize) {
        // SAFETY: caller committed all `result_len >= 2` limbs of a nonzero product/square.
        let top_is_zero = unsafe { *self.limbs().get_unchecked(result_len.unchecked_sub(1)) == 0 };
        if top_is_zero {
            // SAFETY: normalized nonzero product/square has at least `result_len - 1 >= 1` limbs.
            unsafe {
                self.set_len(result_len.unchecked_sub(1));
            }
        }
    }
}

/// Multiplies nonempty normalized slices into `dst` using pooled thread-local scratch.
fn multiply_nonzero_owned(a: &[Limb], b: &[Limb], dst: &mut [Limb]) {
    if a.len() < KARATSUBA_THRESHOLD || b.len() < KARATSUBA_THRESHOLD {
        Schoolbook::mul_nonempty_distinct(dst, a, b);
        return;
    }
    if let Some(scratch_len) =
        MpDispatch::mul_scratch_len_default(a.len(), b.len(), TierCeiling::Full)
    {
        let mut scratch = ScratchBuffer::acquire(scratch_len);
        let work = scratch.prepare_zeroed(scratch_len);
        MpDispatch::mul(dst, a, b, work, TierCeiling::Full);
    } else {
        Schoolbook::mul_nonempty_distinct(dst, a, b);
    }
}

/// Squares a nonempty normalized slice into `dst` using pooled thread-local scratch.
fn square_nonzero_owned(a: &[Limb], dst: &mut [Limb]) {
    if a.len() < SQR_KARATSUBA_THRESHOLD {
        Schoolbook::sqr_nonempty(dst, a);
        return;
    }
    if let Some(scratch_len) = MpDispatch::sqr_scratch_len_default(a.len(), TierCeiling::Full) {
        let mut scratch = ScratchBuffer::acquire(scratch_len);
        let work = scratch.prepare_zeroed(scratch_len);
        MpDispatch::sqr(dst, a, work, TierCeiling::Full);
    } else {
        Schoolbook::sqr_nonempty(dst, a);
    }
}

/// Initializes a complete basecase product without requiring a typed output slice.
///
/// # Safety
///
/// Both inputs are nonempty and disjoint from `dst`, which is aligned and
/// writable for `a.len() + b.len()` limbs.
#[inline]
unsafe fn initialize_basecase_product(dst: *mut Limb, a: &[Limb], b: &[Limb]) {
    let (outer, inner) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    // SAFETY: nonempty `outer` has length `1` or `>= 2`; both kernels write every
    // output limb across `a.len() + b.len()` before any read.
    unsafe {
        if outer.len() == 1 {
            Schoolbook::mul_limb_unchecked(
                dst,
                inner.as_ptr(),
                inner.len(),
                *outer.get_unchecked(0),
            );
        } else {
            ArchKernels::mul_basecase_unchecked(
                dst,
                outer.as_ptr(),
                outer.len(),
                inner.as_ptr(),
                inner.len(),
            );
        }
    }
}
