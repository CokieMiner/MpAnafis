//! Operand-to-coefficient splitting with fused whole-bit and half-bit pre-twists.
//!
//! Declares [`SsaCoefficients`], pairing operand splitting with
//! [`SsaCoefficients::reconstruct`] on the same namespace. Both sequential and
//! parallel executors flow through a single generic divide-and-conquer loop so
//! the chunk-extraction and twist logic has one implementation.

#![expect(
    unsafe_code,
    reason = "Checked split geometry bounds operand windows, initialized coefficient spans, disjoint worker ranges, and reduced pre-twists"
)]

use core::{num::NonZeroUsize, ops::Div};

use core_anafis::{Executor, LIMB_BITS, Limb};

use super::{RingPeriods, SsaRing};

/// Minimum limb span per child split before forking parallel splitting work.
const PARALLEL_MIN_LIMB_WORK: usize = 128;

/// Namespace for the transform's coefficient matrix: cutting an operand into it,
/// and accumulating a product back out of it.
pub struct SsaCoefficients;

/// Values derived once from a transform's coefficient layout.
#[derive(Clone, Copy)]
struct SplitLayout {
    cl: NonZeroUsize,
    chunk_bits: NonZeroUsize,
    copy_count: usize,
    mask_index: usize,
    needs_mask: bool,
    mask: Limb,
}

/// Immutable geometry and root increments for recursive range splitting.
struct SplitWork {
    layout: SplitLayout,
    bits: usize,
    step: usize,
    root: usize,
    periods: RingPeriods,
}

impl SsaCoefficients {
    /// Splits an operand and applies the pre-twist across independent ranges
    /// using existing scratch.
    ///
    /// Each source chunk is staged in one cache-hot coefficient and shifted
    /// directly into its final slot. Half-bit twist exponents live modulo `4n`,
    /// folding `sqrt(2)` factors into the same streaming pass.
    ///
    /// # Safety
    /// `matrix` contains at least `count * cl` limbs, and `scratch` is a
    /// disjoint buffer of at least two complete coefficients (plus two per
    /// active concurrent fork). `periods.half == 2 * periods.whole == 4 * inner_bits`,
    /// `cl == SsaRing::coeff_limbs(inner_bits)`, and both `count * chunk` and
    /// `src.len() * LIMB_BITS` fit `usize`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Splitting consumes the plan's typed coefficient width, chunk, and periods alongside disjoint buffers and executor"
    )]
    pub unsafe fn split_twisted_with_executor<E: Executor>(
        src: &[Limb],
        matrix: &mut [Limb],
        count: usize,
        chunk: NonZeroUsize,
        cl: NonZeroUsize,
        periods: RingPeriods,
        step: usize,
        executor: &E,
        scratch: &mut [Limb],
    ) {
        debug_assert!(
            scratch.len() >= cl.get().saturating_mul(2),
            "split scratch must hold the staging coefficient and the sqrt(2) factor"
        );
        let work = SplitWork::new(chunk, cl, periods, step, 0);
        // SAFETY: the caller validates the source's representable bit capacity.
        let active = unsafe { src.len().unchecked_mul(LIMB_BITS) }
            .div_ceil(chunk.get())
            .min(count);
        // SAFETY: active <= count and the complete count * cl matrix fits usize.
        let span = unsafe { active.unchecked_mul(cl.get()) };
        // SAFETY: span <= count * cl <= matrix.len() by the complete matrix contract.
        let (prefix, zero_tail) = unsafe { matrix.split_at_mut_unchecked(span) };
        zero_tail.fill(0);
        // SAFETY: only prefix is active; the unpaired high slice is unused.
        unsafe {
            work.run::<false, E>(src, prefix, &mut [], 0, [0, 0], executor, scratch);
        }
    }

    /// Splits an operand, applies the pre-twist, and computes the zero-high
    /// first DIF stage `(low, high) = (chunk * theta^j, low * w^j)` in one pass.
    ///
    /// Only `active` slots in each half are written; remaining physical slots
    /// are arbitrary because the sparse DIF children never read them. Returns
    /// `false` only when `count < 2`.
    ///
    /// # Safety
    /// `active <= count / 2` bounds the source polynomial support. Dimensions
    /// and complete disjoint `matrix`/`scratch` satisfy
    /// [`Self::split_twisted_with_executor`].
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused splitting binds both twist roots alongside the geometry, buffers, and executor"
    )]
    pub unsafe fn split_twisted_and_stage1_dif_with_executor<E: Executor>(
        src: &[Limb],
        matrix: &mut [Limb],
        count: usize,
        active: usize,
        chunk: NonZeroUsize,
        cl: NonZeroUsize,
        periods: RingPeriods,
        step: usize,
        root: usize,
        executor: &E,
        scratch: &mut [Limb],
    ) -> bool {
        if count < 2 {
            return false;
        }
        debug_assert!(
            scratch.len() >= cl.get().saturating_mul(2),
            "split scratch must hold the staging coefficient and the sqrt(2) factor"
        );
        let work = SplitWork::new(chunk, cl, periods, step, root);
        let half = count >> 1;
        debug_assert!(
            active <= half,
            "the declared input support fits each DIF child"
        );
        // SAFETY: these products are bounded by the checked complete matrix span.
        let (half_span, active_span) =
            unsafe { (half.unchecked_mul(cl.get()), active.unchecked_mul(cl.get())) };
        // SAFETY: half_span <= count * cl <= matrix.len(); active_span <= half_span,
        // and both exact half matrices hold the complete active prefix.
        let (low_prefix, high_prefix) = unsafe {
            let (low, high) = matrix.split_at_mut_unchecked(half_span);
            (
                low.get_unchecked_mut(..active_span),
                high.get_unchecked_mut(..active_span),
            )
        };
        // SAFETY: aligned equal active halves are disjoint; the remaining slots
        // are implicit zero and the subsequent sparse DIF never reads them.
        unsafe {
            work.run::<true, E>(src, low_prefix, high_prefix, 0, [0, 0], executor, scratch);
        }
        true
    }
}

impl SplitWork {
    fn new(
        chunk: NonZeroUsize,
        cl: NonZeroUsize,
        periods: RingPeriods,
        step: usize,
        root: usize,
    ) -> Self {
        let bits = periods.whole.get() >> 1;
        let layout = SplitLayout::new(chunk, bits, cl);
        Self {
            layout,
            bits,
            step: SsaRing::reduce_mod_period(step, periods.half),
            root: SsaRing::reduce_mod_period(root, periods.whole),
            periods,
        }
    }

    /// # Safety
    /// `low` contains complete active slots starting at absolute source chunk
    /// `first`; `high` has the identical span when `PAIRED`. Roots are reduced
    /// and `scratch` owns at least two complete coefficients.
    #[expect(
        clippy::too_many_arguments,
        reason = "A split range retains absolute chunk and twist origins with private scratch"
    )]
    unsafe fn run<const PAIRED: bool, E: Executor>(
        &self,
        src: &[Limb],
        low: &mut [Limb],
        high: &mut [Limb],
        first: usize,
        shifts: [usize; 2],
        executor: &E,
        scratch: &mut [Limb],
    ) {
        let cl = self.layout.cl;
        let count = low.len().div(cl);
        let half = count >> 1;
        // SAFETY: low holds count complete coefficients, so half * cl <= low.len().
        // The admitted ring's representable 4 * bits also bounds two guarded slots.
        let (partition_span, two_slots) =
            unsafe { (half.unchecked_mul(cl.get()), cl.get().unchecked_mul(2)) };
        if executor.budget().get() > 1
            && count >= 2
            && partition_span >= PARALLEL_MIN_LIMB_WORK
            && scratch.len() >> 1 >= two_slots
        {
            // SAFETY: partition_span is within the complete low range and, when
            // PAIRED, its equal high range. The unpaired high partition uses zero.
            let ((low_a, low_b), (high_a, high_b), (work_a, work_b)) = unsafe {
                (
                    low.split_at_mut_unchecked(partition_span),
                    high.split_at_mut_unchecked(if PAIRED { partition_span } else { 0 }),
                    scratch.split_at_mut_unchecked(scratch.len() >> 1),
                )
            };
            let right_shifts = [
                advance_reduced(shifts[0], self.step, half, self.periods.half),
                advance_reduced(shifts[1], self.root, half, self.periods.whole),
            ];
            // SAFETY: first + half stays inside the validated source chunk range.
            let right_first = unsafe { first.unchecked_add(half) };
            let ((), ()) = executor.join(
                // SAFETY: complete left ranges and two-slot arena are disjoint from right.
                || unsafe {
                    self.run::<PAIRED, E>(src, low_a, high_a, first, shifts, executor, work_a);
                },
                // SAFETY: right ranges carry absolute source indices and matching roots.
                || unsafe {
                    self.run::<PAIRED, E>(
                        src,
                        low_b,
                        high_b,
                        right_first,
                        right_shifts,
                        executor,
                        work_b,
                    );
                },
            );
            return;
        }
        // SAFETY: the range owns two complete private staging coefficients.
        let (stage, factor) = unsafe { scratch.split_at_mut_unchecked(cl.get()) };
        // SAFETY: construction proves copy_count < cl == stage.len().
        unsafe {
            stage.get_unchecked_mut(self.layout.copy_count..).fill(0);
        }
        let [mut twist, mut root] = shifts;
        let mut high_slots = high.chunks_exact_mut(cl.get());
        for (offset, low_slot) in low.chunks_exact_mut(cl.get()).enumerate() {
            // SAFETY: first + offset is in the validated active source range;
            // stage's suffix remains zero because twists only read it.
            unsafe {
                extract_chunk(src, stage, first.unchecked_add(offset), self.layout);
            }
            // SAFETY: complete disjoint stage, output, and factor slots; both
            // half-bit branches have a reduced whole shift and initialized input.
            unsafe {
                if twist & 1 == 0 {
                    SsaRing::shift_from(low_slot, stage, twist >> 1, self.bits);
                } else {
                    SsaRing::shift_sqrt2_from(low_slot, stage, twist >> 1, self.bits, factor);
                }
                if PAIRED {
                    // Equal low/high lengths provide one output for every iteration.
                    let high_slot = high_slots.next().unwrap_unchecked();
                    SsaRing::shift_from(high_slot, low_slot, root, self.bits);
                }
            }
            twist = add_reduced(twist, self.step, self.periods.half);
            if PAIRED {
                root = add_reduced(root, self.root, self.periods.whole);
            }
        }
    }
}

impl SplitLayout {
    fn new(chunk_bits: NonZeroUsize, inner_bits: usize, cl: NonZeroUsize) -> Self {
        debug_assert!(
            chunk_bits.get() < inner_bits,
            "validated transform chunks are positive and below their coefficient width"
        );
        debug_assert_eq!(
            cl.get(),
            SsaRing::coeff_limbs(inner_bits).get(),
            "the plan binds the complete coefficient width to its ring"
        );
        let chunk_remainder = chunk_bits.get().rem_euclid(LIMB_BITS);
        let has_partial_limb = chunk_remainder != 0;
        let copy_count = chunk_bits.get().div_ceil(LIMB_BITS);
        // SAFETY: chunk_bits > 0 gives copy_count > 0; chunk_bits < inner_bits
        // gives copy_count <= mod_limbs(inner_bits) < cl on both SSA widths.
        let mask_index = unsafe { copy_count.unchecked_sub(1) };
        // SAFETY: a remainder modulo LIMB_BITS is strictly smaller than LIMB_BITS.
        let mask_shift = unsafe { LIMB_BITS.unchecked_sub(chunk_remainder) };
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "mask_shift <= LIMB_BITS <= 64, so it always fits u32"
        )]
        let mask = Limb::MAX.wrapping_shr(mask_shift as u32);

        Self {
            cl,
            chunk_bits,
            copy_count,
            mask_index,
            needs_mask: has_partial_limb,
            mask,
        }
    }
}

/// Extracts one source chunk into a complete coefficient while preserving its
/// pre-zeroed suffix beyond `layout.copy_count`.
///
/// # Safety
/// `slot.len() == layout.cl`; `slot[layout.copy_count..]` is zeroed and
/// `index * layout.chunk_bits` fits `usize`.
unsafe fn extract_chunk(src: &[Limb], slot: &mut [Limb], index: usize, layout: SplitLayout) {
    // SAFETY: the caller supplies an index within the validated outer bit width.
    let bit_start = unsafe { index.unchecked_mul(layout.chunk_bits.get()) };
    let start_limb = bit_start.div_euclid(LIMB_BITS);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "bit_start modulo LIMB_BITS is at most 63 and fits u32"
    )]
    let start_bit = bit_start.rem_euclid(LIMB_BITS) as u32;

    if start_bit == 0 {
        if start_limb < src.len() {
            // SAFETY: this branch establishes start_limb < src.len().
            let available = unsafe { src.len().unchecked_sub(start_limb) }.min(layout.copy_count);
            // SAFETY: the calculated source and destination prefixes are in bounds.
            unsafe {
                slot.get_unchecked_mut(..available).copy_from_slice(
                    src.get_unchecked(start_limb..start_limb.unchecked_add(available)),
                );
            }
            if available < layout.copy_count {
                // SAFETY: available < copy_count <= layout.cl == slot.len().
                unsafe {
                    slot.get_unchecked_mut(available..layout.copy_count).fill(0);
                }
            }
        } else {
            // SAFETY: copy_count <= layout.cl == slot.len().
            unsafe {
                slot.get_unchecked_mut(..layout.copy_count).fill(0);
            }
        }
    } else {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "LIMB_BITS is at most 64 and fits u32"
        )]
        // SAFETY: this branch has 0 < start_bit < LIMB_BITS <= 64.
        let shift_up = unsafe { (LIMB_BITS as u32).unchecked_sub(start_bit) };
        let available = src.len().saturating_sub(start_limb);
        let paired = available.saturating_sub(1).min(layout.copy_count);
        for offset in 0..paired {
            // SAFETY: offset < paired <= available - 1 proves both source limbs
            // lie below src.len(), and offset < copy_count <= slot.len().
            unsafe {
                let source_index = start_limb.unchecked_add(offset);
                let low = *src.get_unchecked(source_index);
                let high = *src.get_unchecked(source_index.unchecked_add(1));
                *slot.get_unchecked_mut(offset) =
                    low.wrapping_shr(start_bit) | high.wrapping_shl(shift_up);
            }
        }
        let mut written = paired;
        if written < layout.copy_count && written < available {
            // SAFETY: written < available proves the index is below src.len(),
            // and written < copy_count <= slot.len().
            unsafe {
                let low = *src.get_unchecked(start_limb.unchecked_add(written));
                *slot.get_unchecked_mut(written) = low.wrapping_shr(start_bit);
            }
            // SAFETY: written < copy_count, so its next value <= copy_count.
            written = unsafe { written.unchecked_add(1) };
        }
        // SAFETY: written <= copy_count <= layout.cl == slot.len().
        unsafe {
            slot.get_unchecked_mut(written..layout.copy_count).fill(0);
        }
    }

    if layout.needs_mask {
        // SAFETY: needs_mask proves mask_index < layout.cl == slot.len().
        unsafe {
            *slot.get_unchecked_mut(layout.mask_index) &= layout.mask;
        }
    }
}

/// Adds two reduced exponents (`x, y < period`) modulo `period`.
const fn add_reduced(x: usize, y: usize, period: NonZeroUsize) -> usize {
    // SAFETY: y < period gives an exact positive distance. If x is below that
    // distance, x + y < period; otherwise x - distance is nonnegative.
    unsafe {
        let distance = period.get().unchecked_sub(y);
        if x >= distance {
            x.unchecked_sub(distance)
        } else {
            x.unchecked_add(y)
        }
    }
}

/// Computes `(start + count * step) mod period` without overflowing `usize`.
fn advance_reduced(start: usize, step: usize, count: usize, period: NonZeroUsize) -> usize {
    if let Some(sum) = step
        .checked_mul(count)
        .and_then(|product| start.checked_add(product))
    {
        return SsaRing::reduce_mod_period(sum, period);
    }
    let mut result = start;
    let mut remaining = count;
    let mut power = step;
    while remaining != 0 {
        if remaining & 1 != 0 {
            result = add_reduced(result, power, period);
        }
        remaining >>= 1;
        power = add_reduced(power, power, period);
    }
    result
}
