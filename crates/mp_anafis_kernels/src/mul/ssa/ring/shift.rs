//! Multiplication by powers of two in the Fermat coefficient ring.
//!
//! In-place twiddles retain only the high digits needed for Fermat reduction.
//! Square-root twists combine the arbitrary exponent with a fixed half-ring factor.

#![expect(
    unsafe_code,
    reason = "Complete disjoint coefficients and reduced exponents bound the shift windows, saved high digits, and guard corrections"
)]

use core::{
    mem::MaybeUninit,
    ptr::{copy, copy_nonoverlapping},
    slice::from_raw_parts,
};

use core_anafis::{LIMB_BITS, Limb};

use crate::arch::ArchKernels;

use super::{SsaCarry, SsaRing};

/// Maximum coefficient width (in limbs) staged on the stack for direct
/// out-of-place shifting instead of the three-phase in-place path.
const DIRECT_SHIFT_MAX_LIMBS: usize = 16;

impl SsaRing {
    /// Computes `dst = dst * 2^reduced_shift mod (2^n + 1)` in-place without
    /// staging the whole coefficient when wide.
    ///
    /// # Safety
    /// - `mod_bits` is nonzero and `2 * mod_bits` fits in `usize`.
    /// - `dst.len() >= SsaRing::coeff_limbs(mod_bits)` and holds a
    ///   semi-normalized residue (guard <= 1).
    /// - `scratch.len() >= SsaRing::coeff_limbs(mod_bits)` and the two buffers
    ///   are disjoint.
    /// - `reduced_shift < 2 * mod_bits`.
    #[expect(
        clippy::too_many_lines,
        reason = "the fused in-place shift keeps its three phases in one coefficient sweep"
    )]
    pub unsafe fn shift_in_place(
        dst: &mut [Limb],
        reduced_shift: usize,
        mod_bits: usize,
        scratch: &mut [Limb],
    ) {
        let ml = Self::mod_limbs(mod_bits);
        // SAFETY: ml=mod_bits/LIMB_BITS, LIMB_BITS>=16, so ml+1 fits usize.
        let cl = unsafe { ml.unchecked_add(1) };
        debug_assert!(
            reduced_shift < mod_bits.saturating_mul(2),
            "reduced shift contract"
        );
        if reduced_shift == 0 {
            return;
        }
        if reduced_shift == mod_bits {
            // SAFETY: multiplication by 2^mod_bits = -1 is direct in-place negation.
            unsafe {
                Self::negate(dst, mod_bits);
            }
            return;
        }
        if cl <= DIRECT_SHIFT_MAX_LIMBS {
            let mut stack_buf = [MaybeUninit::<Limb>::uninit(); DIRECT_SHIFT_MAX_LIMBS];
            // SAFETY: cl <= DIRECT_SHIFT_MAX_LIMBS; dst has >= cl limbs and is
            // disjoint from stack_buf. Copy initializes stack_buf[..cl].
            unsafe {
                copy_nonoverlapping(dst.as_ptr(), stack_buf.as_mut_ptr().cast::<Limb>(), cl);
                let staged = from_raw_parts(stack_buf.as_ptr().cast::<Limb>(), cl);
                Self::shift_from(dst, staged, reduced_shift, mod_bits);
            }
            return;
        }

        if reduced_shift >= mod_bits {
            // Staging lets shift_from write H - L*2^s directly in two passes,
            // avoiding a separate coefficient negation after the positive shift.
            // SAFETY: dst and scratch are disjoint and cover >= cl limbs.
            unsafe {
                copy_nonoverlapping(dst.as_ptr(), scratch.as_mut_ptr(), cl);
                let staged = from_raw_parts(scratch.as_ptr(), cl);
                Self::shift_from(dst, staged, reduced_shift, mod_bits);
            }
            return;
        }

        let positive_shift = reduced_shift;
        // SAFETY: ml < cl and the caller guarantees dst has cl limbs.
        let guard = unsafe { *dst.get_unchecked(ml) };
        debug_assert!(guard <= 1, "a semi-normalized Fermat guard is at most one");

        let whole_limbs = positive_shift.div_euclid(LIMB_BITS);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "LIMB_BITS is at most 64, so the remainder fits in u32"
        )]
        let bit_shift = positive_shift.rem_euclid(LIMB_BITS) as u32;
        // SAFETY: positive_shift<mod_bits implies whole_limbs<ml and
        // ceil(positive_shift/LIMB_BITS)<=ml; all three widths are exact.
        let (high_len, high_start, low_len) = unsafe {
            let high_len = whole_limbs.unchecked_add(usize::from(bit_shift != 0));
            (
                high_len,
                ml.unchecked_sub(high_len),
                ml.unchecked_sub(whole_limbs),
            )
        };

        // Phase 1: save `H = dst >> (n - s)` before the shifted write
        // overwrites its source limbs.
        if bit_shift == 0 {
            // SAFETY: both prefixes hold high_len == whole_limbs <= ml limbs.
            unsafe { scratch.get_unchecked_mut(..whole_limbs) }
                .copy_from_slice(unsafe { dst.get_unchecked(high_start..ml) });
        } else {
            // SAFETY: the spans are disjoint, both cover high_len limbs, and
            // 0 < Limb::BITS - bit_shift < Limb::BITS.
            let _ = unsafe {
                ArchKernels::rshift_into_unchecked(
                    scratch.as_mut_ptr(),
                    dst.as_ptr().add(high_start),
                    high_len,
                    Limb::BITS.unchecked_sub(bit_shift),
                )
            };
        }

        // Phase 2: write `L << s` over the data limbs.
        if bit_shift == 0 {
            // Both spans derive from one mutable pointer so the overlapping
            // copy keeps a single valid provenance.
            let base = dst.as_mut_ptr();
            // SAFETY: whole_limbs + low_len == ml < cl <= dst.len(); spans may overlap.
            unsafe {
                copy(base.cast_const(), base.add(whole_limbs), low_len);
            }
        } else if whole_limbs >= low_len {
            let base = dst.as_mut_ptr();
            // SAFETY: dst covers ml data limbs; source [0, low_len) and
            // destination [whole_limbs, ml) do not overlap and both derive from
            // `base`; 0 < bit_shift < Limb::BITS.
            let _ = unsafe {
                ArchKernels::lshift_into_unchecked(
                    base.add(whole_limbs),
                    base.cast_const(),
                    low_len,
                    bit_shift,
                )
            };
        } else {
            // SAFETY: dst covers ml limbs, whole_limbs + low_len = ml, and
            // 0 < bit_shift < Limb::BITS.
            let _ = unsafe {
                ArchKernels::lshift_overlapping_unchecked(
                    dst.as_mut_ptr(),
                    low_len,
                    whole_limbs,
                    bit_shift,
                )
            };
        }

        // Phase 3: subtract the saved high part: `L << s - H`.
        let borrow = if bit_shift == 0 {
            // SAFETY: dst prefix and scratch prefix each contain whole_limbs limbs.
            unsafe {
                Self::neg_slice_into(
                    dst.get_unchecked_mut(..whole_limbs),
                    scratch.get_unchecked(..whole_limbs),
                )
            }
        } else {
            // SAFETY: both complete prefixes contain whole_limbs < ml elements.
            let prefix_borrow = unsafe {
                Self::neg_slice_into(
                    dst.get_unchecked_mut(..whole_limbs),
                    scratch.get_unchecked(..whole_limbs),
                )
            };
            // SAFETY: high_len = whole_limbs + 1 <= ml; final saved digit < 2^bit_shift.
            let subtrahend = unsafe {
                scratch
                    .get_unchecked(whole_limbs)
                    .unchecked_add(Limb::from(prefix_borrow))
            };
            // SAFETY: whole_limbs < ml, so this shifted seam digit is initialized.
            let seam = unsafe { dst.get_unchecked_mut(whole_limbs) };
            let (difference, escaped) = seam.overflowing_sub(subtrahend);
            *seam = difference;
            escaped
        };

        // SAFETY: high_len <= ml < dst.len().
        let escaped =
            borrow && SsaCarry::propagate_borrow(unsafe { dst.get_unchecked_mut(high_len..ml) });
        if escaped {
            // SAFETY: the wrapped n-limb subtraction borrowed once; dst has cl > ml limbs.
            unsafe {
                let _ = SsaCarry::correct_wrapped_shift_difference(dst, ml);
            }
        } else {
            // SAFETY: ml < cl <= dst.len().
            unsafe {
                *dst.get_unchecked_mut(ml) = 0;
            }
        }

        if guard != 0 {
            // SAFETY: dst is a complete coefficient and positive_shift < mod_bits.
            unsafe {
                Self::correct_guard_shift(dst, ml, cl, mod_bits, positive_shift, false);
            }
        }
    }

    /// Computes `2^reduced_shift * sqrt(2) * dst` by one arbitrary shift followed
    /// by the fixed half-ring operation `y * (2^(n/2) - 1)`.
    ///
    /// # Safety
    /// - `dst.len() >= SsaRing::coeff_limbs(mod_bits)`.
    /// - `scratch.len() >= SsaRing::coeff_limbs(mod_bits)`.
    /// - `reduced_shift < 2 * mod_bits`, `4 | mod_bits`, and `4 * mod_bits` fits in `usize`.
    pub unsafe fn shift_sqrt2(
        dst: &mut [Limb],
        reduced_shift: usize,
        mod_bits: usize,
        scratch: &mut [Limb],
    ) {
        debug_assert!(
            mod_bits.is_multiple_of(4),
            "a Fermat ring with a square root of two has a width divisible by four"
        );
        let cl = Self::coeff_limbs(mod_bits).get();
        // SAFETY: scratch contains a complete coefficient by the caller contract.
        let (staged, _) = unsafe { scratch.split_at_mut_unchecked(cl) };
        let reduced = Self::sqrt2_shift(reduced_shift, mod_bits);
        // SAFETY: staged and dst are disjoint complete coefficients; reduced < 2n.
        unsafe {
            Self::shift_from(staged, dst, reduced, mod_bits);
            Self::half_ring_sub_from(dst, staged, mod_bits);
        }
    }

    /// Writes `2^reduced_shift * sqrt(2) * src` without staging an intermediate
    /// ordinary twist in the destination.
    ///
    /// # Safety
    /// Source, destination, and scratch are disjoint complete coefficients for a
    /// nonzero limb-aligned `mod_bits`, source guard <= 1, `reduced_shift < 2 * mod_bits`,
    /// and `4 * mod_bits` fits in `usize`.
    pub unsafe fn shift_sqrt2_from(
        dst: &mut [Limb],
        src: &[Limb],
        reduced_shift: usize,
        mod_bits: usize,
        scratch: &mut [Limb],
    ) {
        let cl = Self::coeff_limbs(mod_bits).get();
        // SAFETY: scratch contains a complete coefficient by the caller contract.
        let (staged, _) = unsafe { scratch.split_at_mut_unchecked(cl) };
        let reduced = Self::sqrt2_shift(reduced_shift, mod_bits);
        // SAFETY: all three spans are disjoint complete coefficients; reduced < 2n.
        unsafe {
            Self::shift_from(staged, src, reduced, mod_bits);
            Self::half_ring_sub_from(dst, staged, mod_bits);
        }
    }

    /// Combines an already reduced whole-bit exponent with the `n/4` offset.
    fn sqrt2_shift(shift: usize, bits: usize) -> usize {
        // SAFETY: callers supply checked 4*bits; shift + bits/4 < 2bits + bits/4 < 4bits.
        let (period, combined) = unsafe { (bits.unchecked_mul(2), shift.unchecked_add(bits >> 2)) };
        debug_assert!(shift < period, "the square-root exponent is reduced");
        if combined >= period {
            // SAFETY: this branch establishes combined >= period.
            unsafe { combined.unchecked_sub(period) }
        } else {
            combined
        }
    }
}
