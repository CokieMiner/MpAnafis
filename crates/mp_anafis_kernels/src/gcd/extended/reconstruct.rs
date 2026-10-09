//! Native-divisor cofactors from one fused product and exact-division stream.
//!
//! Reference: T. Jebelean, "An algorithm for exact division", Journal of
//! Symbolic Computation 15(2), 169-180, 1993. DOI: 10.1006/jsco.1993.1012.

#![expect(
    unsafe_code,
    reason = "exact native cofactors bound signed carries, quotient width, initialized output spans, and normalization"
)]

use core_anafis::Limb;

use crate::{add::Addition, arch::ArchKernels, div::Division, scratch::LimbSink};

use super::Gcd;

/// Small-span threshold for selecting the directly compiled right-shift backend.
const SMALL_SHIFT_LIMBS: usize = 4;

/// Native product carry stored as its low word and one sign-extension bit.
struct CoefficientProduct {
    factor: Limb,
    carry: Limb,
    negative: bool,
}

impl Gcd {
    /// Writes the exact cofactor `(head*coefficient +/- correction)/divisor`
    /// into `out`. `add_correction` selects the plus sign. The intermediate
    /// product is never materialized.
    ///
    /// # Safety
    ///
    /// `head` is normalized and has at least two limbs. The coefficient and
    /// correction are both in `1..divisor`, and the numerator is divisible by
    /// the native divisor. These bounds give a positive quotient with either
    /// `head.len()` or `head.len()-1` limbs on every supported pointer width.
    pub unsafe fn reconstruct_limb_cofactor_into(
        head: &[Limb],
        coefficient: Limb,
        correction: Limb,
        divisor: Limb,
        add_correction: bool,
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            head.len() >= 2,
            "cofactor reconstruction needs a multi-limb head"
        );
        debug_assert!(
            coefficient > 0 && coefficient < divisor,
            "coefficient must lie in 1..divisor"
        );
        debug_assert!(
            correction > 0 && correction < divisor,
            "correction must lie in 1..divisor"
        );
        if coefficient == 1 {
            if divisor.is_power_of_two() {
                // SAFETY: coefficient=1<divisor gives a power of two above
                // one, hence 0<shift<Limb::BITS. The caller supplies at least
                // two normalized limbs; exactness and 0<correction<divisor
                // select the floor for subtraction and the ceiling for addition.
                unsafe {
                    Self::reconstruct_shifted_cofactor_into(
                        head,
                        divisor.trailing_zeros(),
                        add_correction,
                        out,
                    );
                }
                return;
            }
            // SAFETY: the caller's domain is unchanged; the branch establishes
            // UNIT, which removes multiplication by one from every digit.
            unsafe {
                reconstruct::<true>(head, coefficient, correction, divisor, add_correction, out);
            }
        } else {
            // SAFETY: the caller proves exactness and the native bounds;
            // the general product stream accepts every positive coefficient.
            unsafe {
                reconstruct::<false>(head, coefficient, correction, divisor, add_correction, out);
            }
        }
    }

    /// Writes `floor(head/2^shift) + increment` into `out` for a unit cofactor.
    ///
    /// Exact `(head-g)/2^shift` gives the floor; exact `(head+g)/2^shift`
    /// gives the ceiling when `0<g<2^shift`. The source is read once into
    /// the final output, without a product or an intermediate residue.
    ///
    /// # Safety
    ///
    /// `head` is normalized with at least two limbs and
    /// `0<shift<Limb::BITS`. These bounds make the quotient positive,
    /// remove at most one top limb and fit either result in `head.len()` limbs.
    pub unsafe fn reconstruct_shifted_cofactor_into(
        head: &[Limb],
        shift: u32,
        increment: bool,
        out: &mut impl LimbSink,
    ) {
        let len = head.len();
        debug_assert!(len >= 2, "unit cofactor reconstruction needs two limbs");
        debug_assert!(
            shift > 0 && shift < Limb::BITS,
            "unit cofactor shift must be inside one limb"
        );
        let output = out.prepare_write(len).as_mut_ptr().cast::<Limb>();
        // SAFETY: prepare_write reserves len disjoint aligned writable limbs.
        // The normalized source initializes len limbs; the caller bounds the
        // shift. Both facades establish target prerequisites. All len output
        // limbs are initialized before commit_len. A positive top digit shifted
        // by less than a word removes at most one digit, leaving a positive quotient.
        unsafe {
            let _ = if len <= SMALL_SHIFT_LIMBS {
                ArchKernels::rshift_into_small_unchecked(output, head.as_ptr(), len, shift)
            } else {
                ArchKernels::rshift_into_unchecked(output, head.as_ptr(), len, shift)
            };
            let top = *output.add(len.unchecked_sub(1));
            out.commit_len(len.unchecked_sub(usize::from(top == 0)));
        }
        if increment && Addition::propagate_carry(out.as_limbs_mut(), 1) != 0 {
            out.push_limb(1);
        }
    }
}

/// Allocates one output and dispatches the invariant divisor/scale classes once.
/// The caller supplies the cofactor domain; UNIT additionally means factor=1.
#[inline(never)]
unsafe fn reconstruct<const UNIT: bool>(
    input: &[Limb],
    coefficient: Limb,
    correction: Limb,
    divisor: Limb,
    add_correction: bool,
    out: &mut impl LimbSink,
) {
    let len = input.len();
    let output = out.prepare_write(len).as_mut_ptr().cast::<Limb>();
    let shift = divisor.trailing_zeros();
    let mut product = CoefficientProduct {
        factor: coefficient,
        carry: if add_correction {
            correction
        } else {
            correction.wrapping_neg()
        },
        negative: !add_correction,
    };
    let odd = divisor >> shift;
    // SAFETY: the input is normalized with len>=2, and prepare_write owns
    // len disjoint writable limbs. The caller proves exactness and the
    // native factor/correction bounds. Each selected kernel initializes
    // all len digits; its const flags state the established divisor class.
    let top = unsafe {
        if shift == 0 {
            reconstruct_odd::<UNIT>(input, &mut product, odd, output)
        } else if !UNIT && odd == 1 {
            reconstruct_shifted::<UNIT, false>(input, &mut product, odd, shift, output)
        } else {
            reconstruct_shifted::<UNIT, true>(input, &mut product, odd, shift, output)
        }
    };
    // Let n=input.len() and B=2^Limb::BITS. The exact positive quotient is
    // <head, and q>B^(n-2)-1 follows from head>=B^(n-1), coefficient>=1,
    // correction<divisor<B. Thus at most one high zero can be removed.
    // SAFETY: both paths initialized all len limbs. len>=2 bounds the
    // subtraction; the quotient bound proves the retained top digit nonzero.
    unsafe {
        out.commit_len(len.unchecked_sub(usize::from(top == 0)));
    }
}

/// Cancels each odd-divisor digit from `t=h_i*c+C`, with `q_i=t*d^-1 mod B`.
/// `C'=(t-q_i*d)/B` lies in `[-d,c]`, so its low word and sign suffice.
/// The cofactor domain supplies exactness and an n-digit quotient; output
/// covers n disjoint, aligned, initially uninitialized digits.
unsafe fn reconstruct_odd<const UNIT: bool>(
    input: &[Limb],
    product: &mut CoefficientProduct,
    odd: Limb,
    output: *mut Limb,
) -> Limb {
    let inverse = Division::modular_inverse_limb(odd);
    // SAFETY: the cofactor domain supplies at least two initialized digits.
    let (&top, prefix) = unsafe { input.split_last().unwrap_unchecked() };
    for (index, &limb) in prefix.iter().enumerate() {
        let residue = product.absorb::<UNIT>(limb);
        let digit = residue.wrapping_mul(inverse);
        let (_, high) = ArchKernels::mul_limb_lo_hi(digit, odd);
        let (carry, borrow) = product.carry.borrowing_sub(high, false);
        product.carry = carry;
        product.negative |= borrow;
        // SAFETY: index<prefix.len()<input.len() bounds a writable digit;
        // all source reads precede this write to disjoint storage.
        unsafe {
            output.add(index).write(digit);
        }
    }
    // Exactness and q<B^n make the last carry zero. Only the low product
    // and its modular inverse product are needed for the final digit.
    let low = if UNIT {
        top
    } else {
        top.wrapping_mul(product.factor)
    };
    let digit = low.wrapping_add(product.carry).wrapping_mul(inverse);
    // SAFETY: prefix.len() is the final reserved output slot. All preceding
    // slots were initialized by the loop, so this completes the output span.
    unsafe {
        output.add(prefix.len()).write(digit);
    }
    digit
}

/// Reads product digits one ahead to divide by 2^shift before odd cancellation.
/// CANCEL=false means odd=1 and removes the cancellation products entirely.
/// Exactness, n-digit quotient bounds, disjoint spans and `0<shift<Limb::BITS`
/// are established by the cofactor dispatcher.
unsafe fn reconstruct_shifted<const UNIT: bool, const CANCEL: bool>(
    input: &[Limb],
    product: &mut CoefficientProduct,
    odd: Limb,
    shift: u32,
    output: *mut Limb,
) -> Limb {
    let inverse = if CANCEL {
        Division::modular_inverse_limb(odd)
    } else {
        0
    };
    // SAFETY: the positive shift is below Limb::BITS, and input.len()>=2.
    let (complement, (&first, following)) = unsafe {
        (
            Limb::BITS.unchecked_sub(shift),
            input.split_first().unwrap_unchecked(),
        )
    };
    let mut previous = product.absorb::<UNIT>(first);
    let mut carry = 0;
    for (index, &limb) in following.iter().enumerate() {
        let next = product.absorb::<UNIT>(limb);
        let shifted = (previous >> shift) | (next << complement);
        let digit = if CANCEL {
            let (residue, borrow) = shifted.overflowing_sub(carry);
            let digit = residue.wrapping_mul(inverse);
            let (_, high) = ArchKernels::mul_limb_lo_hi(digit, odd);
            // SAFETY: high<odd<=Limb::MAX and borrow<=1, so their sum fits.
            // Low-word cancellation further bounds the resulting carry<odd.
            carry = unsafe { high.unchecked_add(Limb::from(borrow)) };
            digit
        } else {
            shifted
        };
        // SAFETY: following.len()=input.len()-1 bounds each prefix write;
        // input and output are initialized/read-only and write-only disjoint spans.
        unsafe {
            output.add(index).write(digit);
        }
        previous = next;
    }
    // A positive top source digit cancels any -1 producer carry, so the
    // remaining product guard is nonnegative and fits one limb.
    debug_assert!(!product.negative, "the complete numerator is positive");
    let shifted = (previous >> shift) | (product.carry << complement);
    let digit = if CANCEL {
        shifted.wrapping_sub(carry).wrapping_mul(inverse)
    } else {
        shifted
    };
    // SAFETY: following.len() is the final reserved slot. Exactness and the
    // n-digit quotient bound make this modular digit the complete top digit.
    unsafe {
        output.add(following.len()).write(digit);
    }
    digit
}

impl CoefficientProduct {
    /// Adds the signed carry to one product digit and retains its high part.
    /// The carry magnitude is below B; `factor<B` bounds `high_sum<=factor<B`.
    #[inline]
    fn absorb<const UNIT: bool>(&mut self, limb: Limb) -> Limb {
        let (digit, high_sum) = if UNIT {
            let (d, c) = limb.carrying_add(self.carry, false);
            (d, Limb::from(c))
        } else {
            limb.carrying_mul(self.factor, self.carry)
        };
        let (next, negative) = high_sum.borrowing_sub(0, self.negative);
        self.carry = next;
        self.negative = negative;
        digit
    }
}
