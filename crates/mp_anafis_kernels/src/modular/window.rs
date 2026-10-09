//! Sliding-window exponentiation planning over canonical exponent limb slices.
//!
//! # References
//!
//! - D. E. Knuth, *The Art of Computer Programming*, Volume 2, 3rd ed.,
//!   Addison-Wesley, 1997, Section 4.6.3 (evaluation of powers).
//! - R. P. Brent and P. Zimmermann, *Modern Computer Arithmetic*, Cambridge
//!   University Press, 2011, Section 2.6.3 (sliding windows).

#![expect(
    unsafe_code,
    reason = "Positive exponent widths and set leading bits prove exact decrements and initialized sliding-window accesses"
)]

use core::ptr::{copy_nonoverlapping, write_bytes};

use core_anafis::{LIMB_BITS, Limb};

use crate::scratch::ScratchBuffer;

use super::Modular;

/// Contiguous pooled odd-power table (`table_size * stride` limbs) shared by
/// Montgomery, Barrett, and power-of-two sliding-window ladders.
pub struct PowerTable {
    slab: ScratchBuffer,
    lengths: [usize; Modular::ODD_POWER_CAPACITY],
    stride: usize,
}

impl PowerTable {
    /// Allocates one contiguous slab for `plan.powers` residues of width at
    /// most `stride`, falling back to binary (`1` slot) if the slab size would
    /// exceed `isize::MAX` bytes.
    #[must_use]
    pub fn for_plan(plan: &mut SlidingWindowPlan, stride: usize) -> Self {
        let slab_limbs = if let Some(len) = plan.powers.checked_mul(stride).filter(|&len| {
            len.checked_mul(size_of::<Limb>())
                .is_some_and(|bytes| bytes <= isize::MAX.unsigned_abs())
        }) {
            len
        } else {
            plan.width = 1;
            plan.powers = 1;
            plan.initial = (0, 1);
            stride
        };
        Self {
            slab: ScratchBuffer::acquire(slab_limbs),
            lengths: [0; Modular::ODD_POWER_CAPACITY],
            stride,
        }
    }

    /// Writes `value` (`value.len() <= stride`) sequentially into `slot`.
    #[inline]
    pub fn write_slot(&mut self, slot: usize, value: &[Limb]) {
        debug_assert!(slot < Modular::ODD_POWER_CAPACITY, "table slot in bounds");
        debug_assert!(value.len() <= self.stride, "residue fits table stride");
        // SAFETY: `for_plan` reserved `table_size * stride` limbs; sequential
        // writes initialize `0..(slot + 1) * stride` before exposing `set_len`.
        unsafe {
            let offset = slot.unchecked_mul(self.stride);
            let dst = self.slab.as_mut_ptr().add(offset);
            copy_nonoverlapping(value.as_ptr(), dst, value.len());
            if value.len() < self.stride {
                write_bytes(
                    dst.add(value.len()),
                    0,
                    self.stride.unchecked_sub(value.len()),
                );
            }
            self.slab.set_len(offset.unchecked_add(self.stride));
            *self.lengths.get_unchecked_mut(slot) = value.len();
        }
    }

    /// Returns the stored slice at `slot`.
    ///
    /// # Safety
    ///
    /// `slot` must have been written by [`Self::write_slot`].
    #[inline]
    #[must_use]
    pub unsafe fn slot(&self, slot: usize) -> &[Limb] {
        // SAFETY: `write_slot` initialized `offset..offset + stride` and stored `len <= stride`.
        unsafe {
            let offset = slot.unchecked_mul(self.stride);
            let len = *self.lengths.get_unchecked(slot);
            self.slab.get_unchecked(offset..offset.unchecked_add(len))
        }
    }

    /// Cold fallback MSB-first binary exponentiation driver used only when `exp`'s
    /// bit count overflows `usize` (reachable only on narrow pointer widths).
    ///
    /// The caller initializes the accumulator to the base (corresponding to the
    /// implicit leading set bit of canonical nonzero `exp`), and this driver invokes
    /// `on_bit(bit_is_set)` for every subsequent bit down to bit 0.
    #[cold]
    pub fn binary_ladder(exp: &[Limb], mut on_bit: impl FnMut(bool)) {
        let mut started = false;
        for &limb in exp.iter().rev() {
            let start = if started {
                Limb::BITS
            } else {
                // SAFETY: canonical top limb is nonzero, so `leading_zeros < Limb::BITS`.
                unsafe { Limb::BITS.unchecked_sub(limb.leading_zeros()) }
            };
            for shift in (0..start).rev() {
                if started {
                    on_bit(((limb >> shift) & 1) != 0);
                } else {
                    started = true;
                }
            }
        }
    }
}

/// A positive exponent's sliding window and required odd-power prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SlidingWindowPlan {
    /// Maximum number of exponent bits in one odd window (`1..=MAX_WINDOW`).
    pub width: usize,
    /// Initialized prefix length of `a, a^3, a^5, ...`, including `a`.
    pub powers: usize,
    /// Leading odd-power index and number of exponent bits consumed.
    pub initial: (usize, usize),
}

/// Bounds odd digits and admits a width when its product estimate wins.
#[derive(Clone, Copy, Debug)]
struct WindowBound {
    powers: usize,
    population_threshold: usize,
}

/// Rows are minimum set-bit distances, columns are supported window widths.
/// Both dimensions and every odd-digit bound derive from [`Modular::MAX_WINDOW`].
const WINDOW_BOUNDS: [[WindowBound; Modular::MAX_WINDOW]; Modular::MAX_WINDOW] = window_bounds();

impl Modular {
    /// Returns the significant bit width of canonical `limbs`, or `None` if
    /// the bit count overflows `usize` (possible only for huge slices on
    /// narrow pointer widths).
    #[must_use]
    #[inline]
    pub fn significant_bits(limbs: &[Limb]) -> Option<usize> {
        let Some((&last, rest)) = limbs.split_last() else {
            return Some(0);
        };
        debug_assert_ne!(last, 0, "canonical slice has a nonzero highest limb");
        // SAFETY: `last != 0` bounds `leading_zeros < Limb::BITS <= 64`,
        // so the positive top-limb bit count fits `usize` on every target.
        let top_bits = unsafe {
            usize::try_from(Limb::BITS.unchecked_sub(last.leading_zeros())).unwrap_unchecked()
        };
        rest.len().checked_mul(LIMB_BITS)?.checked_add(top_bits)
    }

    /// Plans a window and a sufficient odd-power prefix for a positive exponent.
    ///
    /// `bits` is the positive significant bit width of `limbs`. A width needs
    /// only the odd-power prefix through its largest referenced digit. With `k`
    /// remaining windows, largest index `j`, and leading length `l`, execution
    /// performs `k + j` products and `bits - l + usize::from(j != 0)` squares.
    /// General residue engines minimize their sum over every supported width.
    ///
    /// `FIXED_WIDTH` selects the cheaper population/spacing model for scalar
    /// and inline residue engines; it bounds digits without scanning each width.
    #[expect(
        clippy::inline_always,
        reason = "Inlining population admission and const-table choices removes the out-of-line 32-byte plan return in fixed-width powers; general candidate scans stay out of line"
    )]
    #[inline(always)]
    #[must_use]
    pub fn window_plan<const FIXED_WIDTH: bool>(limbs: &[Limb], bits: usize) -> SlidingWindowPlan {
        debug_assert!(bits != 0, "window planning requires a positive exponent");
        debug_assert_eq!(
            Self::significant_bits(limbs),
            Some(bits),
            "exact exponent width"
        );
        let mut ones = 0_usize;
        for &limb in limbs {
            // SAFETY: native bit counts fit usize on all supported targets;
            // the total population is at most bits <= usize::MAX.
            ones = unsafe {
                ones.unchecked_add(usize::try_from(limb.count_ones()).unwrap_unchecked())
            };
        }
        let binary = SlidingWindowPlan {
            width: 1,
            powers: 1,
            initial: (0, 1),
        };
        // At most three set bits cannot reduce the counted square/product sum.
        if ones <= 3 {
            return binary;
        }
        let gap = minimum_spacing(limbs);
        if gap == Self::MAX_WINDOW {
            return binary;
        }
        if FIXED_WIDTH {
            let mut best = binary;
            // SAFETY: minimum_spacing returns 1..=MAX_WINDOW, and the
            // preceding branch excluded MAX_WINDOW.
            let bounds = unsafe { WINDOW_BOUNDS.get_unchecked(gap.unchecked_sub(1)) };
            for (column, bound) in bounds.iter().enumerate() {
                if ones > bound.population_threshold {
                    // SAFETY: column < MAX_WINDOW bounds the positive width.
                    best.width = unsafe { column.unchecked_add(1) };
                    best.powers = bound.powers;
                }
            }
            if best.width != 1 {
                best.initial = Self::window(limbs, bits, best.width);
            }
            return best;
        }
        general_window(limbs, bits, ones, gap)
    }

    /// Extracts the longest odd prefix of a window starting with a set bit.
    ///
    /// Returns its odd-power table index and the number of consumed bits.
    /// `limbs` is the canonical exponent; `bits` is positive, at most its
    /// significant width, and ends at a set bit; `maximum` is in `1..=6`.
    #[must_use]
    pub fn window(limbs: &[Limb], bits: usize, maximum: usize) -> (usize, usize) {
        let width = maximum.min(bits);
        // SAFETY: callers supply bits > 0 and 1 <= maximum <= 6. Thus
        // 1 <= width <= bits and width < LIMB_BITS; start addresses an
        // initialized exponent bit.
        let start = unsafe { bits.unchecked_sub(width) };
        let word = start >> LIMB_BITS.trailing_zeros();
        let offset = start & (LIMB_BITS - 1);
        // SAFETY: start < bits <= significant width bounds this read.
        let mut value = unsafe { *limbs.get_unchecked(word) } >> offset;
        // SAFETY: offset < LIMB_BITS proves a positive complement.
        let available = unsafe { LIMB_BITS.unchecked_sub(offset) };
        if width > available {
            // SAFETY: start + width = bits <= significant width and
            // width > available prove word + 1 is initialized; available < 6.
            value |= unsafe { *limbs.get_unchecked(word.unchecked_add(1)) } << available;
        }
        // SAFETY: 1 <= width <= 6 < LIMB_BITS makes the shift and subtraction exact.
        value &= unsafe { (1_usize << width).unchecked_sub(1) };
        // SAFETY: the set leading bit bounds trailing zeros below width <= 6.
        let trailing = unsafe { usize::try_from(value.trailing_zeros()).unwrap_unchecked() };
        // SAFETY: the leading bit is set, so trailing < width and trailing + 1 <= 6.
        unsafe {
            (
                value >> trailing.unchecked_add(1),
                width.unchecked_sub(trailing),
            )
        }
    }
}

/// Counts the exact square/product sum and largest referenced odd digit.
/// Kept out of line so candidate state stays outside inline admission.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "Only widened u128 work scores are added: at most two native bit counts and 32 table entries fit u128 on every supported pointer width"
)]
#[inline(never)]
fn general_window(limbs: &[Limb], bits: usize, ones: usize, gap: usize) -> SlidingWindowPlan {
    let mut best = SlidingWindowPlan {
        width: 1,
        powers: 1,
        initial: (0, 1),
    };
    // SAFETY: ones >= 4 and bits >= ones prove both positive decrements;
    // widening usize to u128 is exact on every supported pointer width.
    let mut best_work = unsafe {
        u128::try_from(bits.unchecked_sub(1)).unwrap_unchecked()
            + u128::try_from(ones.unchecked_sub(1)).unwrap_unchecked()
    };
    for width in 2..=Modular::MAX_WINDOW.min(bits) {
        if width <= gap {
            continue;
        }
        let initial = Modular::window(limbs, bits, width);
        // SAFETY: initial.0 < 2^(width - 1), width <= 6 < LIMB_BITS bounds
        // this odd digit; its population fits usize and is at most ones.
        let leading_ones =
            unsafe { usize::try_from(((initial.0 << 1) | 1).count_ones()).unwrap_unchecked() };
        // SAFETY: leading_ones <= ones and initial.1 <= bits prove decrements;
        // widened sum stays below 2^66.
        let lower_work = unsafe {
            u128::try_from(ones.unchecked_sub(leading_ones).div_ceil(width)).unwrap_unchecked()
                + u128::try_from(initial.0).unwrap_unchecked()
                + u128::try_from(bits.unchecked_sub(initial.1)).unwrap_unchecked()
                + u128::from(initial.0 != 0)
        };
        if lower_work >= best_work {
            continue;
        }
        let mut largest = initial.0;
        let mut products = 0_usize;
        // SAFETY: the leading window consumes 1..=bits bits.
        let mut remaining = unsafe { bits.unchecked_sub(initial.1) };
        loop {
            remaining = next_set_bit(limbs, remaining);
            if remaining == 0 {
                break;
            }
            let (index, consumed) = Modular::window(limbs, remaining, width);
            largest = largest.max(index);
            // SAFETY: each iteration consumes at least one distinct set bit,
            // so products + 1 <= ones - 1 <= bits - 1 and consumed <= remaining.
            unsafe {
                products = products.unchecked_add(1);
                remaining = remaining.unchecked_sub(consumed);
            }
        }
        // SAFETY: all values widen exactly; widened total stays below 2^66.
        let work = unsafe {
            u128::try_from(products).unwrap_unchecked()
                + u128::try_from(largest).unwrap_unchecked()
                + u128::try_from(bits.unchecked_sub(initial.1)).unwrap_unchecked()
                + u128::from(largest != 0)
        };
        if work < best_work {
            best_work = work;
            best = SlidingWindowPlan {
                width,
                // SAFETY: largest < ODD_POWER_CAPACITY <= 32.
                powers: unsafe { largest.unchecked_add(1) },
                initial,
            };
        }
    }
    best
}

/// Finds the minimum set-bit distance, capped at [`Modular::MAX_WINDOW`].
fn minimum_spacing(limbs: &[Limb]) -> usize {
    let mut gap = Modular::MAX_WINDOW;
    let mut previous_zeros = LIMB_BITS;
    for &limb in limbs {
        if limb == 0 {
            previous_zeros = LIMB_BITS;
            continue;
        }
        for distance in 1..gap {
            if limb & (limb >> distance) != 0 {
                gap = distance;
                break;
            }
        }
        if gap == 1 {
            return 1;
        }
        // SAFETY: bit counts are at most 64; the bridge is at most 129,
        // representable even on 16-bit targets.
        let bridge = unsafe {
            previous_zeros
                .unchecked_add(1)
                .unchecked_add(usize::try_from(limb.trailing_zeros()).unwrap_unchecked())
        };
        gap = gap.min(bridge);
        if gap == 1 {
            return 1;
        }
        // SAFETY: native bit count <= 64 fits usize.
        previous_zeros = unsafe { usize::try_from(limb.leading_zeros()).unwrap_unchecked() };
    }
    gap
}

/// Returns the significant width of the next set bit below `bits`.
fn next_set_bit(limbs: &[Limb], mut bits: usize) -> usize {
    while bits != 0 {
        // SAFETY: positive bits <= significant width bounds limb index and available bits.
        let (index, available) = unsafe {
            let position = bits.unchecked_sub(1);
            (
                position >> LIMB_BITS.trailing_zeros(),
                (position & (LIMB_BITS - 1)).unchecked_add(1),
            )
        };
        // SAFETY: 1 <= available <= LIMB_BITS bounds shift; index is in bounds.
        let digit = unsafe {
            *limbs.get_unchecked(index) & (Limb::MAX >> LIMB_BITS.unchecked_sub(available))
        };
        // SAFETY: available <= bits removes only the current limb prefix.
        let preceding = unsafe { bits.unchecked_sub(available) };
        if digit != 0 {
            // SAFETY: nonzero digit has leading_zeros < LIMB_BITS; result <= bits.
            return unsafe {
                preceding.unchecked_add(
                    LIMB_BITS
                        .unchecked_sub(usize::try_from(digit.leading_zeros()).unwrap_unchecked()),
                )
            };
        }
        bits = preceding;
    }
    0
}

/// Generates digit bounds and exact integer admission for each rational score.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "Const generation visits distances and widths 1..=6; digits fit six bits, guarded decrements are exact, and intersection numerators are at most 31*6*5 = 930"
)]
#[expect(
    clippy::indexing_slicing,
    reason = "Both const-generation indices are guarded by the corresponding array dimension; safe indexing keeps the const initializer portable"
)]
const fn window_bounds() -> [[WindowBound; Modular::MAX_WINDOW]; Modular::MAX_WINDOW] {
    let mut bounds = [[WindowBound {
        powers: 1,
        population_threshold: usize::MAX,
    }; Modular::MAX_WINDOW]; Modular::MAX_WINDOW];
    let mut populations = [[1_usize; Modular::MAX_WINDOW]; Modular::MAX_WINDOW];
    let mut row = 0;
    while row < Modular::MAX_WINDOW {
        let distance = row + 1;
        let mut column = 0;
        while column < Modular::MAX_WINDOW {
            let mut digit = 1_usize;
            let mut position = column;
            while position >= distance {
                digit |= 1 << position;
                position -= distance;
            }
            bounds[row][column].powers = (digit >> 1) + 1;
            populations[row][column] = 1 + column.div_euclid(distance);
            column += 1;
        }
        column = 1;
        while column < Modular::MAX_WINDOW {
            let population = populations[row][column];
            if population > 1 {
                let mut threshold = 0;
                let mut previous = 0;
                while previous < column {
                    let earlier_population = populations[row][previous];
                    if population == earlier_population {
                        threshold = usize::MAX;
                        break;
                    }
                    let numerator = (bounds[row][column].powers - bounds[row][previous].powers)
                        * population
                        * earlier_population;
                    let intersection = numerator.div_euclid(population - earlier_population);
                    if intersection > threshold {
                        threshold = intersection;
                    }
                    previous += 1;
                }
                bounds[row][column].population_threshold = threshold;
            }
            column += 1;
        }
        row += 1;
    }
    bounds
}
