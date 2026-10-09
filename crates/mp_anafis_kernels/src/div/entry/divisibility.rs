//! Divisibility predicates over canonical unsigned limb slices.
//!
//! Leading-limb bounds decide quotient-zero and quotient-one intervals.
//! Other equal-width operands use a modular quotient candidate; wider
//! dividends use low-to-high cancellation or the remainder tower. Cancellation
//! removes the divisor's complete power-of-two factor and uses its odd part.
//!
//! References:
//! - T. Jebelean, "An algorithm for exact division", Journal of Symbolic Computation,
//!   Vol. 15, No. 2, pp. 169–180, Feb. 1993. DOI: 10.1006/jsco.1993.1012.

#![expect(
    unsafe_code,
    reason = "exact divisibility and validated operand spans establish cancellation, shift, and quotient kernel contracts"
)]

use core::{
    cmp::Ordering,
    mem::MaybeUninit,
    num::NonZeroUsize,
    ops::Rem,
    ptr::copy_nonoverlapping,
    slice::{from_raw_parts, from_raw_parts_mut},
};

use core_anafis::Limb;

use crate::{add::Addition, arch::ArchKernels, scratch::ScratchBuffer};

use super::{DIVISION_STACK_LIMBS, DivDispatch, DivScratch, Division};

impl Division {
    /// Returns whether canonical `self_limbs` is an exact multiple of `rhs_limbs`.
    ///
    /// Division by zero follows the integer predicate convention: only zero
    /// is divisible by zero.
    #[must_use]
    pub fn is_divisible_by<D: DivDispatch>(self_limbs: &[Limb], rhs_limbs: &[Limb]) -> bool {
        if rhs_limbs.is_empty() {
            return self_limbs.is_empty();
        }
        if self_limbs.is_empty() {
            return true;
        }
        let m_orig = rhs_limbs.len();
        let n_orig = self_limbs.len();
        if n_orig < m_orig {
            return false;
        }
        if n_orig == m_orig {
            // SAFETY: both canonical operands are nonzero, so their initialized
            // slices have positive final limbs.
            let (numerator_top, divisor_top) = unsafe {
                (
                    *self_limbs.last().unwrap_unchecked(),
                    *rhs_limbs.last().unwrap_unchecked(),
                )
            };
            match numerator_top.cmp(&divisor_top) {
                Ordering::Less => return false,
                // Equal leading limbs give A < 2D; divisibility requires A=D.
                Ordering::Equal => return self_limbs == rhs_limbs,
                Ordering::Greater => {
                    // a-d<d gives A<(a+1)*B^(n-1)<=2d*B^(n-1)<=2D.
                    // Here A>D, so no exact multiple lies in this interval.
                    // SAFETY: this branch proves numerator_top > divisor_top.
                    if unsafe { numerator_top.unchecked_sub(divisor_top) } < divisor_top {
                        return false;
                    }
                }
            }
        }
        let mut a = self_limbs;
        let mut d = rhs_limbs;
        // SAFETY: both canonical operands are nonzero and have initialized low limbs.
        let (mut a_low, mut d_low) = unsafe { (*a.get_unchecked(0), *d.get_unchecked(0)) };
        if d_low == 0 {
            if a_low != 0 {
                return false;
            }
            let Some((numerator, divisor)) = remove_common_zero_limbs(a, d) else {
                return false;
            };
            a = numerator;
            d = divisor;
            // SAFETY: removing common zero limbs preserves both nonzero top
            // limbs; the remaining low divisor limb is nonzero.
            (a_low, d_low) = unsafe { (*a.get_unchecked(0), *d.get_unchecked(0)) };
        }
        let shift = d_low.trailing_zeros();
        // SAFETY: d_low != 0 gives shift < Limb::BITS, so 1<<shift is positive.
        let mask = unsafe { (1_usize << shift).unchecked_sub(1) };
        if a_low & mask != 0 {
            return false;
        }
        if d.len() == 1 {
            let odd = d_low >> shift;
            if odd == 1 {
                return true;
            }
            if a.len() == 1 {
                // SAFETY: the zero low divisor limbs were removed above.
                return unsafe { Rem::rem(a_low, NonZeroUsize::new_unchecked(d_low)) } == 0;
            }
            return is_divisible_by_odd_limb(a, odd);
        }
        if let [low, high] = d
            && shift != 0
            && high >> shift == 0
        {
            // SAFETY: the branch and nonzero low divisor give 0 < shift < Limb::BITS.
            let complement = unsafe { Limb::BITS.unchecked_sub(shift) };
            let odd = (low >> shift) | (high << complement);
            return is_divisible_by_odd_limb(a, odd);
        }
        if n_orig == m_orig {
            return is_divisible_by_equal_length(a, d, shift);
        }
        // SAFETY: narrower and equal widths returned above, so n_orig > m_orig.
        let extra = unsafe { n_orig.unchecked_sub(m_orig) };
        if d.len() >= D::DIVISION_DIVISIBLE_THRESHOLD && extra >= D::DIVISION_DIVISIBLE_THRESHOLD {
            let mut remainder = ScratchBuffer::new();
            Self::rem_into::<D>(
                self_limbs,
                rhs_limbs,
                &mut remainder,
                &mut DivScratch::default(),
            );
            return remainder.is_empty();
        }
        if shift == 0 {
            is_divisible_by_odd_slice(a, d)
        } else {
            is_divisible_by_even_slice(a, d, shift)
        }
    }
}

/// Removes common zero-word factors or rejects an insufficient dividend valuation.
/// The canonical nonzero spans satisfy `a.len() >= d.len()`.
fn remove_common_zero_limbs<'numerator, 'divisor>(
    mut a: &'numerator [Limb],
    mut d: &'divisor [Limb],
) -> Option<(&'numerator [Limb], &'divisor [Limb])> {
    while d.len() >= 4 {
        // SAFETY: d.len() >= 4 and a.len() >= d.len() prove all eight
        // immutable, initialized limb reads are within their respective spans.
        let nonzero = unsafe {
            *a.get_unchecked(0)
                | *a.get_unchecked(1)
                | *a.get_unchecked(2)
                | *a.get_unchecked(3)
                | *d.get_unchecked(0)
                | *d.get_unchecked(1)
                | *d.get_unchecked(2)
                | *d.get_unchecked(3)
        };
        if nonzero != 0 {
            break;
        }
        // SAFETY: the four low limbs exist and are zero. The canonical
        // nonzero divisor therefore has a higher limb; equal removals
        // preserve positive lengths and a.len() >= d.len().
        unsafe {
            a = a.get_unchecked(4..);
            d = d.get_unchecked(4..);
        }
    }
    loop {
        // SAFETY: equal zero-word removals preserve a.len() >= d.len() > 0.
        let (a_low, d_low) = unsafe { (*a.get_unchecked(0), *d.get_unchecked(0)) };
        if d_low != 0 {
            return Some((a, d));
        }
        if a_low != 0 {
            return None;
        }
        // SAFETY: both first limbs are zero and the nonzero divisor top
        // remains, so both suffixes are valid and nonempty.
        unsafe {
            a = a.get_unchecked(1..);
            d = d.get_unchecked(1..);
        }
    }
}

/// Tests exact divisibility of canonical equal-width operands.
///
/// The caller removes whole zero limbs and supplies `shift = v_2(d)`
/// after proving `v_2(a) >= shift`. Thus `d' = d >> shift` is odd.
/// Both operands have at least two limbs. Equal width gives `a / d < B`, where
/// `B = 2^LIMB_BITS`, so an exact quotient is one limb. Its residue is
/// uniquely recovered as `(a' mod B) * (d' mod B)^(-1) mod B`; multiplying
/// that candidate by the original divisor then decides exact equality
/// without division.
fn is_divisible_by_equal_length(a_limbs: &[Limb], d_limbs: &[Limb], shift: u32) -> bool {
    let d_len = d_limbs.len();
    let a_len = a_limbs.len();
    debug_assert!(
        a_len == d_len && d_len >= 2 && shift < Limb::BITS,
        "the predicate dispatcher supplies equal multi-limb widths and a sub-limb valuation"
    );
    // SAFETY: the dispatcher supplies equal initialized spans of at least
    // two limbs. Whole zero limbs were removed, so shift < Limb::BITS;
    // the nonzero branch has both complementary shifts strictly in range.
    let (a_prime_0, d_prime_0) = unsafe {
        let a0 = *a_limbs.get_unchecked(0);
        let d0 = *d_limbs.get_unchecked(0);
        if shift == 0 {
            (a0, d0)
        } else {
            let complement = Limb::BITS.unchecked_sub(shift);
            (
                (a0 >> shift) | (*a_limbs.get_unchecked(1) << complement),
                (d0 >> shift) | (*d_limbs.get_unchecked(1) << complement),
            )
        }
    };
    debug_assert_eq!(
        d_prime_0 & 1,
        1,
        "shifting a non-zero divisor by its 2-adic valuation produces an odd value"
    );

    let inv = Division::modular_inverse_limb(d_prime_0);
    let quotient = a_prime_0.wrapping_mul(inv);

    let mut carry = 0;
    for (idx, &d_limb) in d_limbs.iter().enumerate() {
        let (sum, next_carry) = d_limb.carrying_mul(quotient, carry);
        // SAFETY: idx < a_limbs.len() because a_len == d_len.
        if unsafe { *a_limbs.get_unchecked(idx) } != sum {
            return false;
        }
        carry = next_carry;
    }
    carry == 0
}

/// Tests divisibility for canonical `a > d` when `d` is already odd and has
/// at least two limbs.
///
/// Outlined so the fast predicates in [`Division::is_divisible_by`] do not
/// reserve the 1 KiB stack copy buffer and so odd divisors never reserve a
/// second buffer for a shifted divisor.
#[inline(never)]
fn is_divisible_by_odd_slice(a: &[Limb], d: &[Limb]) -> bool {
    debug_assert!(
        a.len() > d.len() && d.len() >= 2,
        "cancellation requires a wider dividend and a multi-limb odd divisor"
    );
    let mut a_stack = [MaybeUninit::<Limb>::uninit(); DIVISION_STACK_LIMBS];
    let mut a_heap;
    let a_ptr = if a.len() <= DIVISION_STACK_LIMBS {
        a_stack.as_mut_ptr().cast::<Limb>()
    } else {
        a_heap = ScratchBuffer::acquire(a.len());
        a_heap.as_mut_ptr()
    };
    // SAFETY: the selected stack or heap reserves a.len() limbs, disjoint
    // from the initialized immutable input. Copying initializes the complete
    // prefix before forming its mutable slice.
    unsafe {
        copy_nonoverlapping(a.as_ptr(), a_ptr, a.len());
    }
    // SAFETY: the copy initialized the reserved prefix; its unique mutable
    // borrow ends before either owning buffer is dropped.
    let numerator = unsafe { from_raw_parts_mut(a_ptr, a.len()) };
    is_divisible_by_shifted_loop(numerator, d)
}

/// Removes a sub-limb power of two into bounded stack or pooled storage.
///
/// The caller supplies canonical `a > d`, with whole zero limbs removed,
/// `0 < shift = v_2(d) < Limb::BITS`, and `v_2(a) >= shift`. The odd part of
/// `d` has at least two limbs.
#[inline(never)]
fn is_divisible_by_even_slice(a: &[Limb], d: &[Limb], shift: u32) -> bool {
    debug_assert!(
        a.len() > d.len() && d.len() >= 2 && shift > 0 && shift < Limb::BITS,
        "shifted cancellation requires a wider dividend, positive sub-limb shift, and multi-limb odd part"
    );
    let mut a_stack = [MaybeUninit::<Limb>::uninit(); DIVISION_STACK_LIMBS];
    let mut d_stack = [MaybeUninit::<Limb>::uninit(); DIVISION_STACK_LIMBS];
    let mut a_heap;
    let mut d_heap;
    let a_ptr = if a.len() <= DIVISION_STACK_LIMBS {
        a_stack.as_mut_ptr().cast::<Limb>()
    } else {
        a_heap = ScratchBuffer::acquire(a.len());
        a_heap.as_mut_ptr()
    };
    // SAFETY: both disjoint spans cover a.len() aligned limbs; the selected
    // destination is writable and need not be initialized. Here
    // 0 < shift < Limb::BITS, and the kernel initializes all a.len() limbs.
    let _ = unsafe { ArchKernels::rshift_into_unchecked(a_ptr, a.as_ptr(), a.len(), shift) };
    // SAFETY: the shift initialized the reserved prefix; its unique mutable
    // borrow ends before either owning buffer is dropped.
    let mut numerator = unsafe { from_raw_parts_mut(a_ptr, a.len()) };
    if numerator.last() == Some(&0) {
        // SAFETY: a is canonical and shift < Limb::BITS, so at most one
        // high limb becomes zero. a > d and d's odd part has two limbs.
        numerator = unsafe {
            let length = numerator.len().unchecked_sub(1);
            numerator.get_unchecked_mut(..length)
        };
    }
    let d_ptr = if d.len() <= DIVISION_STACK_LIMBS {
        d_stack.as_mut_ptr().cast::<Limb>()
    } else {
        d_heap = ScratchBuffer::acquire(d.len());
        d_heap.as_mut_ptr()
    };
    // SAFETY: d.len() aligned destination limbs are reserved in an independent
    // buffer. The nonoverlapping source is initialized and
    // 0 < shift < Limb::BITS; the shift initializes the complete prefix.
    let _ = unsafe { ArchKernels::rshift_into_unchecked(d_ptr, d.as_ptr(), d.len(), shift) };
    // SAFETY: the shift initialized this prefix, whose owner remains live and
    // unmodified throughout the cancellation call below.
    let shifted = unsafe { from_raw_parts(d_ptr, d.len()) };
    let divisor = if let Some((&0, prefix)) = shifted.split_last() {
        prefix
    } else {
        shifted
    };
    is_divisible_by_shifted_loop(numerator, divisor)
}

/// Tests exact divisibility by cancelling quotient limbs from least to most
/// significant.
///
/// The callers provide `a_len >= d_len >= 2` and an odd divisor after
/// removing the divisor's complete power-of-two factor from both operands.
/// At step `i`, `q_i = a_i * d_0^(-1) mod B` makes limb `i` exactly zero.
/// Once every possible quotient limb has been cancelled, divisibility is
/// equivalent to every unprocessed high limb and the final borrow being
/// zero.
fn is_divisible_by_shifted_loop(a_limbs: &mut [Limb], d_limbs: &[Limb]) -> bool {
    let d_len = d_limbs.len();
    let a_len = a_limbs.len();
    debug_assert!(d_len >= 2, "the single-limb divisor path runs first");
    debug_assert!(
        a_len >= d_len,
        "division requires a dividend at least as wide as the divisor"
    );
    // SAFETY: the sole caller reaches this helper only after handling
    // `d_len == 1`, so the first initialized, limb-aligned element exists.
    let divisor = unsafe { *d_limbs.get_unchecked(0) };
    debug_assert_eq!(
        divisor & 1,
        1,
        "the caller removes the divisor's complete power-of-two factor"
    );

    let inv = Division::modular_inverse_limb(divisor);
    let sub_mul = ArchKernels::selected_sub_mul_limbs_unchecked();

    // A leading limb below D's leading limb proves A < D*B^(a_len-d_len).
    // The quotient then needs only a_len-d_len cancellations. Otherwise
    // retain the possible extra digit; equal leading limbs alone do not
    // establish the strict bound on the complete high window.
    // SAFETY: both slices have length >= 2.
    let extra = unsafe {
        usize::from(*a_limbs.last().unwrap_unchecked() >= *d_limbs.last().unwrap_unchecked())
    };
    // SAFETY: d_len >= 2 and a_len bounds an allocated limb slice, so
    // a_len-d_len+extra is nonnegative and strictly below a_len.
    let digits = unsafe { a_len.unchecked_sub(d_len).unchecked_add(extra) };
    for idx in 0..digits {
        // SAFETY: idx <= a_len - d_len < a_len.
        let a_idx = unsafe { *a_limbs.get_unchecked(idx) };
        if a_idx == 0 {
            // `inv` is odd, so `a_idx == 0` iff `q_i == 0`. Multiplication by
            // zero changes neither the remaining dividend nor its borrow.
            continue;
        }
        let q_i = a_idx.wrapping_mul(inv);

        // SAFETY: `idx <= a_len - d_len` gives `idx + d_len <= a_len`, so the
        // destination suffix and source each cover `d_len` initialized,
        // limb-aligned elements. Rust's simultaneous `&mut [Limb]` and
        // `&[Limb]` inputs guarantee the regions do not alias, satisfying every
        // selected architecture backend's pointer contract.
        let (carry, borrow) =
            unsafe { sub_mul(a_limbs.as_mut_ptr().add(idx), d_limbs.as_ptr(), d_len, q_i) };
        // `q_i * d_0 = a_i (mod B)` by construction, so the processed low
        // limb is now exactly zero and never needs to be inspected again.
        debug_assert_eq!(
            // SAFETY: `idx < digits < a_len` by the loop bounds.
            unsafe { *a_limbs.get_unchecked(idx) },
            0,
            "the modular quotient digit must cancel its low limb"
        );

        // SAFETY: idx < digits <= a_len-d_len+1 gives idx+d_len <= a_len.
        let carry_idx = unsafe { idx.unchecked_add(d_len) };
        // SAFETY: q_i*d < q_i*B^d_len bounds the product carry below
        // q_i <= B-1. Adding the binary borrow therefore fits a limb.
        let current_borrow = unsafe { carry.unchecked_add(borrow) };
        if current_borrow != 0 {
            if carry_idx == a_len {
                return false;
            }
            // SAFETY: carry_idx < a_len proves the suffix is nonempty.
            let (first, tail) = unsafe {
                a_limbs
                    .get_unchecked_mut(carry_idx..)
                    .split_first_mut()
                    .unwrap_unchecked()
            };
            let (sub, underflow) = first.overflowing_sub(current_borrow);
            *first = sub;
            if underflow && Addition::propagate_borrow(tail, 1) != 0 {
                return false;
            }
        }
    }

    // Limbs `0..digits` were proved zero one at a time above. The
    // untouched suffix is the only remaining part of the exact remainder.
    // SAFETY: digits < a_len bounds the initialized suffix.
    unsafe { a_limbs.get_unchecked(digits..) }
        .iter()
        .all(|&limb| limb == 0)
}

/// Tests divisibility by an odd limb after the caller handles zero, one,
/// and single-limb dividends. No canonical modular residue is required.
///
/// After k cancellations, `A_low = Q*d - carry*B^k`, with `0 <= carry < d`.
/// Since B is invertible modulo d, the final carry is zero exactly when
/// d divides A. A final limb below d is divisible exactly when it equals
/// the incoming carry; this case needs no final product.
fn is_divisible_by_odd_limb(numerator: &[Limb], divisor: Limb) -> bool {
    debug_assert!(
        numerator.len() >= 2 && divisor > 1 && divisor & 1 == 1,
        "the dispatcher handles scalar dividends, one, and the power-of-two factor"
    );
    let inverse = Division::modular_inverse_limb(divisor);
    // SAFETY: the caller supplies at least two initialized limbs, giving a
    // final limb and a nonempty prefix for the initial cancellation.
    let (last, first, following) = unsafe {
        let (last, prefix) = numerator.split_last().unwrap_unchecked();
        (last, *prefix.get_unchecked(0), prefix.get_unchecked(1..))
    };
    // Initial carry zero gives q*d = first + carry*B with carry < divisor.
    let first_digit = first.wrapping_mul(inverse);
    let (_, mut carry) = ArchKernels::mul_limb_lo_hi(first_digit, divisor);
    for &limb in following {
        let (residue, borrow) = limb.overflowing_sub(carry);
        let digit = residue.wrapping_mul(inverse);
        let (_, high) = ArchKernels::mul_limb_lo_hi(digit, divisor);
        // high <= d-1. Equality implies residue <= B-d, whereas a
        // borrow requires residue >= B-d+1, so high+borrow < d.
        // SAFETY: the preceding bound gives high+borrow < divisor <= Limb::MAX.
        carry = unsafe { high.unchecked_add(Limb::from(borrow)) };
    }
    let last_value = *last;
    if last_value < divisor {
        // last-carry lies strictly between -divisor and divisor.
        // Its only exact multiple of the divisor is zero.
        return last_value == carry;
    }
    // SAFETY: carry < divisor <= last proves the final subtraction is exact.
    let residue = unsafe { last_value.unchecked_sub(carry) };
    let final_digit = residue.wrapping_mul(inverse);
    let (_, high) = ArchKernels::mul_limb_lo_hi(final_digit, divisor);
    high == 0
}
