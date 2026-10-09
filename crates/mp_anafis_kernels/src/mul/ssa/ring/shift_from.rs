//! Out-of-place Fermat ring shift: `dst = src * 2^shift mod (2^n + 1)`.
//!
//! Exponents below `n` write `L * 2^s - H`; exponents at or above `n` write
//! `H - L * 2^s` directly in two memory passes without staging buffers.
//! The guard correction is applied once after the selected digit traversal.

#![expect(
    unsafe_code,
    reason = "Reduced exponents and complete disjoint coefficients bound the complementary shift windows and correction digits"
)]

use core_anafis::{LIMB_BITS, Limb};

use crate::arch::ArchKernels;

use super::{SsaCarry, SsaRing};

impl SsaRing {
    /// Computes `dst = src * 2^shift mod (2^n + 1)` by traversing active digits.
    ///
    /// # Safety
    /// - `dst` and `src` each have at least `SsaRing::coeff_limbs(mod_bits)` limbs.
    /// - Their active spans do not overlap.
    /// - `src` is a semi-normalized Fermat residue: its guard limb is at most one.
    /// - `reduced_shift < 2 * mod_bits` for a positive limb-aligned ring.
    pub unsafe fn shift_from(
        dst: &mut [Limb],
        src: &[Limb],
        reduced_shift: usize,
        mod_bits: usize,
    ) {
        let ml = Self::mod_limbs(mod_bits);
        // SAFETY: ml=mod_bits/LIMB_BITS with LIMB_BITS>=16, so ml+1 fits usize.
        let cl = unsafe { ml.unchecked_add(1) };
        // SAFETY: ml < cl and the caller guarantees src contains cl limbs.
        let guard = unsafe { *src.get_unchecked(ml) };
        debug_assert!(guard <= 1, "a semi-normalized Fermat guard is at most one");
        debug_assert!(
            reduced_shift < mod_bits.saturating_mul(2),
            "reduced shift contract"
        );
        if reduced_shift == 0 {
            // SAFETY: the caller guarantees both spans contain cl limbs.
            unsafe { dst.get_unchecked_mut(..cl) }
                .copy_from_slice(unsafe { src.get_unchecked(..cl) });
            return;
        }

        let negate_result = reduced_shift >= mod_bits;
        let positive_shift = if negate_result {
            // SAFETY: negate_result establishes reduced_shift >= mod_bits.
            unsafe { reduced_shift.unchecked_sub(mod_bits) }
        } else {
            reduced_shift
        };
        if positive_shift == 0 {
            // SAFETY: both spans contain cl limbs and do not overlap.
            unsafe { dst.get_unchecked_mut(..cl) }
                .copy_from_slice(unsafe { src.get_unchecked(..cl) });
            // SAFETY: dst contains the complete copied semi-normalized residue.
            unsafe {
                Self::negate(dst, mod_bits);
            }
            return;
        }

        let whole_limbs = positive_shift.div_euclid(LIMB_BITS);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "LIMB_BITS is at most 64, so the remainder fits in u32"
        )]
        let bit_shift = positive_shift.rem_euclid(LIMB_BITS) as u32;
        // SAFETY: bit_shift<Limb::BITS; positive_shift<mod_bits implies
        // whole_limbs<ml and high_len=ceil(positive_shift/LIMB_BITS)<=ml.
        let (right_shift, low_len, high_len, high_start) = unsafe {
            let high_len = whole_limbs.unchecked_add(usize::from(bit_shift != 0));
            (
                Limb::BITS.unchecked_sub(bit_shift),
                ml.unchecked_sub(whole_limbs),
                high_len,
                ml.unchecked_sub(high_len),
            )
        };

        if negate_result {
            // SAFETY: all parameters derive from the caller's validated bounds.
            unsafe {
                Self::shift_negated(
                    dst,
                    src,
                    ml,
                    whole_limbs,
                    bit_shift,
                    right_shift,
                    low_len,
                    high_len,
                    high_start,
                );
            }
        } else {
            // SAFETY: all parameters derive from the caller's validated bounds.
            unsafe {
                Self::shift_nonnegated(
                    dst,
                    src,
                    ml,
                    whole_limbs,
                    bit_shift,
                    low_len,
                    high_len,
                    high_start,
                );
            }
        }

        if guard != 0 {
            // SAFETY: dst and mod_bits are from the caller; indices are in-bounds.
            unsafe {
                Self::correct_guard_shift(dst, ml, cl, mod_bits, positive_shift, negate_result);
            }
        }
    }

    /// Corrects the shifted Fermat residue for a non-zero semi-normalized guard.
    ///
    /// A source `d + g*2^n` represents `d - g` modulo `2^n + 1`.
    /// Its shifted correction subtracts `g*2^s`, or adds it after negation.
    ///
    /// # Safety
    /// `dst` holds a complete coefficient produced by shifting an ordinary
    /// residue by `positive_shift` in a ring of `mod_bits` bits, with `ml` and
    /// `cl` matching that ring.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "positive_shift modulo LIMB_BITS is below 64 and therefore fits u32"
    )]
    pub unsafe fn correct_guard_shift(
        dst: &mut [Limb],
        ml: usize,
        cl: usize,
        mod_bits: usize,
        positive_shift: usize,
        negate_result: bool,
    ) {
        // SAFETY: the remainder is below LIMB_BITS=usize::BITS.
        let correction_bit =
            unsafe { 1_usize.unchecked_shl(positive_shift.rem_euclid(LIMB_BITS) as u32) };
        let correction_index = positive_shift.div_euclid(LIMB_BITS);
        if negate_result {
            // SAFETY: correction_index < ml < cl <= dst.len().
            let _ = SsaCarry::add_limb_in_place(
                unsafe { dst.get_unchecked_mut(correction_index..cl) },
                correction_bit,
            );
            // SAFETY: adding the one-bit guard correction produces a value
            // below 2*(2^n+1), so one canonical reduction is sufficient.
            unsafe {
                let _ = Self::normalize(dst, mod_bits);
            }
        } else {
            // SAFETY: correction_index < ml < cl <= dst.len().
            let escaped = SsaCarry::sub_limb_in_place(
                unsafe { dst.get_unchecked_mut(correction_index..cl) },
                correction_bit,
            ) != 0;
            if escaped {
                // The cl-limb wrap is corrected by adding 2^n + 1: increment
                // the complete slot, then its guard.
                // SAFETY: caller guarantees dst contains cl limbs.
                let _ = SsaCarry::propagate_carry(unsafe { dst.get_unchecked_mut(..cl) });
                // SAFETY: ml < cl <= dst.len().
                let guard_slot = unsafe { dst.get_unchecked_mut(ml) };
                *guard_slot = guard_slot.wrapping_add(1);
            }
        }
    }

    /// Writes `L * 2^s - H` modulo `2^n + 1` for `0 < s < n`.
    #[expect(
        clippy::too_many_arguments,
        reason = "standard short Fermat shift parameter naming"
    )]
    unsafe fn shift_nonnegated(
        dst: &mut [Limb],
        src: &[Limb],
        ml: usize,
        whole_limbs: usize,
        bit_shift: u32,
        low_len: usize,
        high_len: usize,
        high_start: usize,
    ) {
        let borrow = if bit_shift == 0 {
            // SAFETY: source prefix and destination suffix each contain low_len limbs.
            unsafe { dst.get_unchecked_mut(whole_limbs..ml) }
                .copy_from_slice(unsafe { src.get_unchecked(..low_len) });
            // SAFETY: dst prefix and src suffix each contain high_len == whole_limbs limbs.
            unsafe {
                Self::neg_slice_into(
                    dst.get_unchecked_mut(..whole_limbs),
                    src.get_unchecked(high_start..ml),
                )
            }
        } else {
            // SAFETY: positive_shift < mod_bits proves whole_limbs < ml.
            unsafe { dst.get_unchecked_mut(..whole_limbs) }.fill(0);
            // SAFETY: whole_limbs + low_len = ml, disjoint spans, 0 < bit_shift < Limb::BITS.
            let _ = unsafe {
                ArchKernels::lshift_into_unchecked(
                    dst.as_mut_ptr().add(whole_limbs),
                    src.as_ptr(),
                    low_len,
                    bit_shift,
                )
            };
            let kernel = ArchKernels::selected_sub_shifted_high_limbs_unchecked();
            // SAFETY: dst[..high_len] and src[high_start..ml] are disjoint complete
            // spans; 0 < bit_shift < Limb::BITS; initial borrow is zero.
            unsafe {
                kernel(
                    dst.as_mut_ptr(),
                    src.as_ptr().add(high_start),
                    high_len,
                    bit_shift,
                    0,
                ) != 0
            }
        };
        // SAFETY: high_len <= ml < dst.len().
        let final_borrow =
            borrow && SsaCarry::propagate_borrow(unsafe { dst.get_unchecked_mut(high_len..ml) });
        if final_borrow {
            // SAFETY: wrapped n-limb subtraction borrowed once; dst has cl > ml limbs.
            unsafe {
                let _ = SsaCarry::correct_wrapped_shift_difference(dst, ml);
            }
        } else {
            // SAFETY: ml < cl <= dst.len().
            unsafe {
                *dst.get_unchecked_mut(ml) = 0;
            }
        }
    }

    /// Writes `H - L * 2^s` modulo `2^n + 1` after the exponent crosses `n`.
    ///
    /// For nonzero `bit_shift`, `H` occupies `dst[0..=whole_limbs]` and `L << s`
    /// occupies `dst[whole_limbs..ml]`. They overlap at the single seam limb
    /// `whole_limbs`. Writing `H`, saving the seam digit, shifting `L << s`
    /// directly into `dst[whole_limbs..ml]`, subtracting at the seam, and
    /// two's-complementing `dst[high_len..ml]` computes `H - L * 2^s` in two
    /// memory passes with zero temporary buffers and zero pre-zeroing.
    #[expect(
        clippy::too_many_arguments,
        reason = "standard short Fermat shift parameter naming"
    )]
    unsafe fn shift_negated(
        dst: &mut [Limb],
        src: &[Limb],
        ml: usize,
        whole_limbs: usize,
        bit_shift: u32,
        right_shift: u32,
        low_len: usize,
        high_len: usize,
        high_start: usize,
    ) {
        let borrow = if bit_shift == 0 {
            // SAFETY: both ranges contain high_len == whole_limbs limbs and are disjoint.
            unsafe { dst.get_unchecked_mut(..high_len) }
                .copy_from_slice(unsafe { src.get_unchecked(high_start..ml) });
            // SAFETY: dst[whole_limbs..ml] and src[..low_len] each cover low_len limbs.
            unsafe {
                Self::neg_slice_into(
                    dst.get_unchecked_mut(whole_limbs..ml),
                    src.get_unchecked(..low_len),
                )
            }
        } else {
            // SAFETY: high_len = whole_limbs + 1 <= ml, high_start + high_len = ml,
            // spans are disjoint, and 0 < right_shift < Limb::BITS.
            let _ = unsafe {
                ArchKernels::rshift_into_unchecked(
                    dst.as_mut_ptr(),
                    src.as_ptr().add(high_start),
                    high_len,
                    right_shift,
                )
            };
            // SAFETY: whole_limbs < high_len <= ml < dst.len().
            let seam_high = unsafe { *dst.get_unchecked(whole_limbs) };
            // SAFETY: whole_limbs + low_len = ml, spans are disjoint, and
            // 0 < bit_shift < Limb::BITS. Leaves dst[..whole_limbs] untouched.
            let _ = unsafe {
                ArchKernels::lshift_into_unchecked(
                    dst.as_mut_ptr().add(whole_limbs),
                    src.as_ptr(),
                    low_len,
                    bit_shift,
                )
            };
            // SAFETY: whole_limbs < ml; seam now holds `(src[0] << bit_shift)`.
            let seam_slot = unsafe { dst.get_unchecked_mut(whole_limbs) };
            let (seam_diff, seam_borrow) = seam_high.overflowing_sub(*seam_slot);
            *seam_slot = seam_diff;
            // SAFETY: high_len = whole_limbs + 1 <= ml; upper limbs hold `L << s`
            // and must become `0 - (L << s) - seam_borrow`.
            let upper = unsafe { dst.get_unchecked_mut(high_len..ml) };
            if seam_borrow {
                for limb in upper {
                    *limb = !*limb;
                }
                true
            } else {
                Self::neg_slice_in_place(upper)
            }
        };
        if borrow {
            // SAFETY: n-limb high-minus-low subtraction borrowed once; dst has cl > ml limbs.
            unsafe {
                let _ = SsaCarry::correct_wrapped_shift_difference(dst, ml);
            }
        } else {
            // SAFETY: ml < cl <= dst.len().
            unsafe {
                *dst.get_unchecked_mut(ml) = 0;
            }
        }
    }
}
