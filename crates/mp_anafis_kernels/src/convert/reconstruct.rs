//! Divide-and-conquer reconstruction of validated radix chunks into [`LimbSink`].

#![expect(
    unsafe_code,
    reason = "Materialized chunk counts and cached split powers bound child slices and reserved product spans; kernels initialize every committed limb"
)]

use core::{
    mem::MaybeUninit,
    num::NonZeroUsize,
    ptr::{copy, copy_nonoverlapping, write_bytes},
    slice::from_raw_parts_mut,
};

use alloc::vec::Vec;

use core_anafis::{DoubleLimb, LIMB_BITS, Limb};

use crate::{
    add::Addition,
    modular::Modular,
    mul::MulScratch,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Convert, ConvertDispatch};

/// Stack buffer capacity for small leaf reconstructions.
const LEAF_STACK_LIMBS: usize = Modular::INLINE_LIMBS + 2;

/// Represents `value * B^low_limbs = chunk_base^exponent`, with `B = 2^LIMB_BITS`.
struct ParsePower {
    value: ScratchBuffer,
    low_limbs: usize,
    exponent: usize,
}

impl Convert {
    /// Reconstructs nonempty little-endian `chunks` (each `< chunk_base < B`)
    /// into `out` using cached binary-prefix split powers and one shared
    /// [`MulScratch`].
    pub fn reconstruct_chunks_into<D: ConvertDispatch>(
        chunks: &[Limb],
        chunk_base: Limb,
        leaf_chunks: usize,
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            !chunks.is_empty() && leaf_chunks != 0,
            "nonempty chunks and positive leaf size are required"
        );
        if chunks.len() <= leaf_chunks {
            reconstruct_leaf_into(chunks, chunk_base, out);
            return;
        }
        let mut scratch = MulScratch::default();
        let powers = build_parse_powers::<D>(chunks.len(), chunk_base, &mut scratch);
        combine_chunks_into::<D>(chunks, &powers, chunk_base, leaf_chunks, &mut scratch, out);
    }

    /// Updates a normalized `len`-limb prefix in place to `dst * mul + add`
    /// and returns the updated normalized length.
    ///
    /// # Safety
    ///
    /// `dst` must be aligned, exclusive, and writable for `len + 1` limbs. The
    /// first `len` limbs must be initialized and normalized, with `add < mul < B`.
    #[inline]
    #[expect(
        clippy::as_conversions,
        reason = "Limb widens losslessly to DoubleLimb; narrowing extracts the low native half"
    )]
    #[cfg_attr(
        target_pointer_width = "32",
        expect(
            clippy::cast_possible_truncation,
            reason = "The low half of a double limb is reduced modulo the 32-bit limb base"
        )
    )]
    pub unsafe fn mul_small_add(dst: *mut Limb, len: usize, mul: Limb, add: Limb) -> usize {
        debug_assert!(add < mul, "additive chunk must be below native radix base");
        let mut carry = add;
        for index in 0..len {
            // SAFETY: `index < len` bounds an initialized exclusive limb;
            // `x * mul + carry <= B * mul - 1` fits `DoubleLimb` with next `carry < mul`.
            unsafe {
                let product = (*dst.add(index) as DoubleLimb)
                    .unchecked_mul(mul as DoubleLimb)
                    .unchecked_add(carry as DoubleLimb);
                dst.add(index).write(product as Limb);
                carry = Limb::try_from(product >> LIMB_BITS).unwrap_unchecked();
            }
        }
        if carry == 0 {
            len
        } else {
            // SAFETY: caller reserved the guard slot at `len`; `len + 1` fits `usize`.
            unsafe {
                dst.add(len).write(carry);
                len.unchecked_add(1)
            }
        }
    }
}

/// Builds powers for successive binary prefixes of `floor(chunk_count / 2)`,
/// reusing `scratch` across all squarings.
fn build_parse_powers<D: ConvertDispatch>(
    chunk_count: usize,
    chunk_base: Limb,
    scratch: &mut MulScratch,
) -> Vec<ParsePower> {
    debug_assert!(chunk_count > 1, "recursive input contains multiple chunks");
    let midpoint = chunk_count >> 1;
    // SAFETY: `midpoint != 0` bounds bit width in `1..=usize::BITS <= 64`.
    let levels = unsafe {
        usize::try_from(usize::BITS.unchecked_sub(midpoint.leading_zeros())).unwrap_unchecked()
    };
    let mut powers = Vec::with_capacity(levels);
    let mut base_buf = ScratchBuffer::acquire(1);
    base_buf.set_limb(chunk_base);
    powers.push(ParsePower {
        value: base_buf,
        low_limbs: 0,
        exponent: 1,
    });
    // SAFETY: `midpoint != 0` proves `levels >= 1`.
    for bit in (0..unsafe { levels.unchecked_sub(1) }).rev() {
        let exponent = midpoint >> bit;
        // SAFETY: initial push and prior iterations keep `powers` nonempty.
        let last = unsafe { powers.last().unwrap_unchecked() };
        // Reserve one extra guard limb when `exponent` is odd to avoid reallocating for `mul_small_add`.
        // SAFETY: `last.value.len()` is bounded by `last.exponent < chunk_count`.
        let cap = unsafe {
            last.value
                .len()
                .unchecked_mul(2)
                .unchecked_add(usize::from((exponent & 1) != 0))
        };
        let mut value = ScratchBuffer::acquire(cap);
        D::sqr_into_sink(&last.value, &mut value, scratch);
        if (exponent & 1) != 0 {
            let len = value.len();
            value.reserve(1);
            // SAFETY: `reserve(1)` provides the writable guard at `len`; `0 < chunk_base`.
            unsafe {
                let updated_len = Convert::mul_small_add(value.as_mut_ptr(), len, chunk_base, 0);
                value.set_len(updated_len);
            }
        }
        // `v_B(last.value) == 0` and `chunk_base < B` introduce at most two trailing zero limbs.
        let stripped = value.iter().take_while(|&&limb| limb == 0).count();
        debug_assert!(
            stripped <= 2,
            "a binary-prefix step introduces at most two zero limbs"
        );
        if stripped != 0 {
            // SAFETY: `value` is nonzero, so `stripped < value.len()`; overlapping
            // whole-limb shift moves `value[stripped..]` to `0..new_len`.
            unsafe {
                let new_len = value.len().unchecked_sub(stripped);
                let ptr = value.as_mut_ptr();
                copy(ptr.add(stripped), ptr, new_len);
                value.set_len(new_len);
            }
        }
        debug_assert_ne!(
            value.first(),
            Some(&0),
            "compressed power factor is indivisible by B"
        );
        // SAFETY: whole-limb offset is strictly below `exponent < chunk_count`.
        let low_limbs = unsafe { last.low_limbs.unchecked_mul(2).unchecked_add(stripped) };
        powers.push(ParsePower {
            value,
            low_limbs,
            exponent,
        });
    }
    powers
}

/// Evaluates `upper * chunk_base^mid + lower` directly into `out`.
fn combine_chunks_into<D: ConvertDispatch>(
    chunks: &[Limb],
    powers: &[ParsePower],
    chunk_base: Limb,
    leaf_chunks: usize,
    scratch: &mut MulScratch,
    out: &mut impl LimbSink,
) {
    if chunks.len() <= leaf_chunks {
        reconstruct_leaf_into(chunks, chunk_base, out);
        return;
    }
    // SAFETY: `build_parse_powers` builds a nonempty table and children keep a nonempty prefix.
    let power = unsafe { powers.last().unwrap_unchecked() };
    let mid = power.exponent;
    debug_assert!(
        mid != 0 && mid < chunks.len(),
        "split point lies strictly inside chunk block"
    );
    let child_powers = if powers.len() > 1 {
        // SAFETY: `powers.len() > 1` bounds removing the top entry.
        unsafe { powers.get_unchecked(..powers.len().unchecked_sub(1)) }
    } else {
        powers
    };
    let mut lower = ScratchBuffer::new();
    let mut upper = ScratchBuffer::new();
    // SAFETY: `0 < mid < chunks.len()` partitions `chunks` into two nonempty slices.
    unsafe {
        combine_chunks_into::<D>(
            chunks.get_unchecked(..mid),
            child_powers,
            chunk_base,
            leaf_chunks,
            scratch,
            &mut lower,
        );
        combine_chunks_into::<D>(
            chunks.get_unchecked(mid..),
            child_powers,
            chunk_base,
            leaf_chunks,
            scratch,
            &mut upper,
        );
    }
    if upper.is_empty() {
        out.copy_from_limbs(&lower);
        return;
    }
    let upper_limbs = upper.as_slice();
    let factor = power.value.as_slice();
    let lower_limbs = lower.as_slice();
    let offset = power.low_limbs;
    // SAFETY: `upper.len() + factor.len() + offset <= chunks.len()` fits `usize`.
    let reserved = unsafe {
        upper_limbs
            .len()
            .unchecked_add(factor.len())
            .unchecked_add(offset)
    };
    debug_assert!(
        reserved <= chunks.len(),
        "radix chunks bound binary output width"
    );
    let dst = out.prepare_write(reserved).as_mut_ptr().cast::<Limb>();
    let copied = lower_limbs.len().min(offset);
    // SAFETY: `copied <= offset < reserved` bounds the disjoint low prefix;
    // guarded copy and zero-fill initialize `0..offset` without 0-byte libc calls.
    unsafe {
        if copied > 0 {
            copy_nonoverlapping(lower_limbs.as_ptr(), dst, copied);
        }
        if copied < offset {
            write_bytes(dst.add(copied), 0, offset.unchecked_sub(copied));
        }
    }
    // SAFETY: `dst.add(offset)` reserves `upper.len() + factor.len()` disjoint
    // slots initialized completely by `mul_nonempty_distinct_into_uninit`.
    let product = unsafe {
        let output: &mut [MaybeUninit<Limb>] =
            from_raw_parts_mut(dst.add(offset).cast(), reserved.unchecked_sub(offset));
        D::mul_nonempty_distinct_into_uninit(upper_limbs, factor, output, scratch)
    };
    if lower_limbs.len() > offset {
        // SAFETY: `lower < chunk_base^mid` bounds `lower[offset..].len() <= factor.len() < product.len()`.
        let tail = unsafe { lower_limbs.get_unchecked(offset..) };
        let carry = Addition::add_slice_in_place(product, tail);
        // SAFETY: `tail.len() < product.len()`.
        let escaped =
            Addition::propagate_carry(unsafe { product.get_unchecked_mut(tail.len()..) }, carry);
        debug_assert_eq!(
            escaped, 0,
            "reconstruction fits within reserved product span"
        );
    }
    // SAFETY: nonempty normalized factors yield at least two limbs with at most
    // one leading zero limb; addition cannot shorten the magnitude.
    let len =
        unsafe { reserved.unchecked_sub(usize::from(*product.last().unwrap_unchecked() == 0)) };
    // SAFETY: `0..len` is initialized and normalized inside `0..reserved`.
    unsafe {
        out.commit_len(len);
    }
}

/// Accumulates one chunk leaf into `out` with one reservation and normalized commit.
fn reconstruct_leaf_into(chunks: &[Limb], chunk_base: Limb, out: &mut impl LimbSink) {
    let mut width = chunks.len();
    while width != 0 {
        // SAFETY: `0 < width <= chunks.len()` bounds `width - 1`.
        let top = unsafe { *chunks.get_unchecked(width.unchecked_sub(1)) };
        if top != 0 {
            break;
        }
        // SAFETY: loop condition proves `width > 0`.
        width = unsafe { width.unchecked_sub(1) };
    }
    if width == 0 {
        out.clear();
        return;
    }
    // SAFETY: scan stopped at nonzero `chunks[width - 1]`.
    let top = unsafe { *chunks.get_unchecked(width.unchecked_sub(1)) };
    if width == 1 {
        out.set_limb(top);
        return;
    }
    let mut stack_limbs = [0_usize; LEAF_STACK_LIMBS];
    let small = width <= LEAF_STACK_LIMBS;
    let dst = if small {
        stack_limbs.as_mut_ptr()
    } else {
        out.prepare_write(width).as_mut_ptr().cast::<Limb>()
    };
    // SAFETY: either exclusive destination reserves at least `width >= 2` limbs.
    unsafe {
        dst.write(top);
    }
    let mut length = NonZeroUsize::MIN;
    // SAFETY: `width >= 2` bounds `..width - 1`.
    for &chunk in unsafe { chunks.get_unchecked(..width.unchecked_sub(1)) }
        .iter()
        .rev()
    {
        // SAFETY: `j` chunks fit in `<= j` limbs, leaving a guard slot before `width`.
        let updated_len = unsafe { Convert::mul_small_add(dst, length.get(), chunk_base, chunk) };
        // SAFETY: nonzero top chunk keeps every prefix positive.
        length = unsafe { NonZeroUsize::new_unchecked(updated_len) };
    }
    let len = length.get();
    if small {
        // SAFETY: `len <= width <= LEAF_STACK_LIMBS` bounds the initialized normalized prefix.
        out.copy_from_limbs(unsafe { stack_limbs.get_unchecked(..len) });
    } else {
        // SAFETY: `0..len` is initialized and normalized inside `0..width`.
        unsafe {
            out.commit_len(len);
        }
    }
}
