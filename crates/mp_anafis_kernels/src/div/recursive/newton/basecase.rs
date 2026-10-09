//! Exact reciprocal seed from a complemented normalized numerator.
//!
//! For F=B^(2n)-1, floor(F/D)=B^n+floor((F-D*B^n)/D).
//! The residual numerator has n low limbs equal to B-1 and high half !D.
//! Normalization gives !D<D, so its quotient fits n limbs without a high
//! guard, an operand shift, or another normalization copy.

#![expect(
    unsafe_code,
    reason = "normalized divisors bound complemented numerator windows and the reciprocal's fixed leading-one output"
)]

use core::mem::take;

use core_anafis::Limb;

use crate::{
    arch::ArchKernels,
    scratch::{LimbSink, ScratchBuffer},
};

use super::{DivScratch, Division, PreparedDivisor, QuotientOnly};

impl Division {
    /// Returns `floor((B^(2n)-1)/D)` for a normalized nonempty `n`-limb divisor.
    pub fn reciprocal_basecase(den: &[Limb], scratch: &mut DivScratch) -> ScratchBuffer {
        let n = den.len();
        let mut quotient = take(&mut scratch.dummy_rem);
        // SAFETY: a materialized nonempty Limb slice admits one additional limb.
        let width = unsafe { n.unchecked_add(1) };
        if let &[divisor] = den {
            let out = quotient.prepare_write(2);
            // SAFETY: D>=B/2 implies !D<D; the hardware quotient fits one limb.
            // Both slots of `out` are initialized before commit_len(2).
            unsafe {
                let (inverse, _) = ArchKernels::divrem_1_unchecked(Limb::MAX, !divisor, divisor);
                let _ = out.get_unchecked_mut(0).write(inverse);
                let _ = out.get_unchecked_mut(1).write(1);
                quotient.commit_len(2);
            }
        } else if let &[low, high] = den {
            let inverse = Self::invert_pi1(high, low);
            let (q1, upper, next) = Self::udiv_qr_3by2(!high, !low, Limb::MAX, high, low, inverse);
            let (q0, _, _) = Self::udiv_qr_3by2(upper, next, Limb::MAX, high, low, inverse);
            let out = quotient.prepare_write(3);
            // SAFETY: all three slots of `out` are initialized before commit_len(3).
            unsafe {
                let _ = out.get_unchecked_mut(0).write(q0);
                let _ = out.get_unchecked_mut(1).write(q1);
                let _ = out.get_unchecked_mut(2).write(1);
                quotient.commit_len(3);
            }
        } else {
            let digits = quotient.prepare_zeroed(width);
            // SAFETY: width = n + 1 bounds the exclusive initialized output partitions.
            let (lower, leading) = unsafe { digits.split_at_mut_unchecked(n) };
            // SAFETY: leading contains exactly one initialized output limb.
            unsafe {
                *leading.get_unchecked_mut(0) = 1;
            }
            // SAFETY: n>=3 and n<=isize::MAX/size_of::<Limb>() imply 2n fits
            // usize on every pointer width. Reservation supplies that capacity.
            let numerator_len = unsafe { n.unchecked_mul(2) };
            scratch.u_norm.reset_with_capacity(numerator_len);
            // SAFETY: the reserved aligned span covers 2n limbs, disjoint
            // from den and lower. All one bits initialize its low n limbs;
            // complementing D initializes its high n before exposing the span.
            unsafe {
                let pointer = scratch.u_norm.as_mut_ptr();
                pointer.write_bytes(u8::MAX, n);
                for (index, &limb) in den.iter().enumerate() {
                    pointer.add(n.unchecked_add(index)).write(!limb);
                }
                scratch.u_norm.set_len(numerator_len);
            }
            // !D<D and !den[n-1]<den[n-1] establish the normalized short
            // kernel's high-window and guard bounds without a leading zero.
            let prepared = PreparedDivisor::new(den);
            prepared.divide_quotient::<QuotientOnly>(&mut scratch.u_norm, den, lower, 0);
        }
        quotient
    }
}
