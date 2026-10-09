//! Lehmer and recursive half-GCD drivers with native-width terminal reductions.

#![expect(
    unsafe_code,
    reason = "GCD dispatch validates scalar widths and initializes every shifted output limb before committing its write guard"
)]

use core::{
    cmp::{Ordering, min},
    mem::swap,
    num::NonZeroUsize,
    ptr::{copy_nonoverlapping, write_bytes},
};

use core_anafis::Limb;

use crate::{
    add::Addition,
    arch::ArchKernels,
    div::{DivScratch, Division},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch, HgcdLocals, HgcdWorkspace};

/// Small-span threshold for directly compiled shift backends.
const SMALL_SHIFT_LIMBS: usize = 4;

impl Gcd {
    /// Computes the greatest common divisor of canonical `left` and `right`
    /// into `out` through binary, Lehmer, and recursive half-GCD reduction.
    ///
    /// Writes zero (`[]`) when both inputs are zero.
    pub fn gcd_into<D: GcdDispatch>(left: &[Limb], right: &[Limb], out: &mut impl LimbSink) {
        match (left, right) {
            ([left_word], [right_word]) => {
                out.set_limb(Self::gcd_1(*left_word, *right_word));
            }
            ([left_low, left_high], [right_low, right_high]) => {
                let [low, high] = Self::gcd_2([*left_low, *left_high], [*right_low, *right_high]);
                if high == 0 {
                    out.set_limb(low);
                } else {
                    out.copy_from_limbs(&[low, high]);
                }
            }
            (wide @ [low, _, ..], [scalar]) | ([scalar], wide @ [low, _, ..]) => {
                let scalar_shift = scalar.trailing_zeros();
                let common_shift = low.trailing_zeros().min(scalar_shift);
                // SAFETY: a canonical one-word magnitude is positive. Removing
                // its valuation leaves a positive odd divisor; wide has >= 2 limbs.
                let divisor = unsafe { NonZeroUsize::new_unchecked(*scalar >> scalar_shift) };
                let odd_gcd = Self::gcd_odd_limb::<D>(wide, divisor);
                // SAFETY: common_shift <= scalar_shift < Limb::BITS; restoring
                // this factor divides the original scalar and fits Limb.
                out.set_limb(unsafe { odd_gcd.unchecked_shl(common_shift) });
            }
            _ => gcd_tower_into::<D>(left, right, out),
        }
    }

    /// Returns `true` when canonical `left` and `right` are coprime (`gcd == 1`).
    #[must_use]
    pub fn is_coprime<D: GcdDispatch>(left: &[Limb], right: &[Limb]) -> bool {
        if left.is_empty() {
            return right == [1];
        }
        if right.is_empty() {
            return left == [1];
        }
        if left == [1] || right == [1] {
            return true;
        }
        // SAFETY: both zero cases returned above, so both slices are nonempty.
        let (u0, v0) = unsafe { (*left.get_unchecked(0), *right.get_unchecked(0)) };
        // If both are even, gcd >= 2, so they cannot be coprime.
        if ((u0 | v0) & 1) == 0 {
            return false;
        }
        match (left, right) {
            ([u], [v]) => Self::gcd_1(*u, *v) == 1,
            ([u], wide) => {
                // SAFETY: nonzero scalar shifted by its trailing zeros is odd and positive.
                let divisor = unsafe { NonZeroUsize::new_unchecked(*u >> u.trailing_zeros()) };
                divisor.get() == 1 || Self::gcd_odd_limb::<D>(wide, divisor) == 1
            }
            (wide, [v]) => {
                // SAFETY: nonzero scalar shifted by its trailing zeros is odd and positive.
                let divisor = unsafe { NonZeroUsize::new_unchecked(*v >> v.trailing_zeros()) };
                divisor.get() == 1 || Self::gcd_odd_limb::<D>(wide, divisor) == 1
            }
            ([u_lo, u_hi], [v_lo, v_hi]) => {
                let [low, high] = Self::gcd_2([*u_lo, *u_hi], [*v_lo, *v_hi]);
                low == 1 && high == 0
            }
            _ => {
                let mut gcd = ScratchBuffer::new();
                gcd_tower_into::<D>(left, right, &mut gcd);
                gcd.as_slice() == [1]
            }
        }
    }

    /// Computes a GCD into `out` through pure Lehmer reduction.
    pub fn compute_lehmer_into<D: GcdDispatch>(
        left: &[Limb],
        right: &[Limb],
        out: &mut impl LimbSink,
    ) {
        if Self::small_gcd_into::<D>(left, right, out) {
            return;
        }

        let left_shift = Addition::trailing_zero_parts(left);
        let right_shift = Addition::trailing_zero_parts(right);
        let common_shift = min(left_shift, right_shift);
        let mut locals = HgcdLocals::default();
        Self::copy_rshifted(left, left_shift.0, left_shift.1, &mut locals.u);
        Self::copy_rshifted(right, right_shift.0, right_shift.1, &mut locals.v);

        finish_lehmer::<D>(
            &mut locals.u,
            &mut locals.v,
            &mut locals.next_u,
            &mut locals.next_v,
            &mut locals.rem,
            common_shift,
            None,
            None,
            left.len().max(right.len()) >= D::LEHMER_BRANCHLESS_THRESHOLD,
            &mut locals.scratch,
            out,
        );
    }

    /// Computes a Lehmer GCD into `out` with explicit fused-update and
    /// wide-simulation overrides for tier benchmarking and tuning.
    pub fn compute_lehmer_configured_into<D: GcdDispatch, const FUSED_EQUAL_LENGTH: bool>(
        left: &[Limb],
        right: &[Limb],
        force_wide: Option<bool>,
        out: &mut impl LimbSink,
    ) {
        if Self::small_gcd_into::<D>(left, right, out) {
            return;
        }

        let left_shift = Addition::trailing_zero_parts(left);
        let right_shift = Addition::trailing_zero_parts(right);
        let common_shift = min(left_shift, right_shift);
        let mut locals = HgcdLocals::default();
        Self::copy_rshifted(left, left_shift.0, left_shift.1, &mut locals.u);
        Self::copy_rshifted(right, right_shift.0, right_shift.1, &mut locals.v);

        finish_lehmer::<D>(
            &mut locals.u,
            &mut locals.v,
            &mut locals.next_u,
            &mut locals.next_v,
            &mut locals.rem,
            common_shift,
            force_wide,
            Some(FUSED_EQUAL_LENGTH),
            left.len().max(right.len()) >= D::LEHMER_BRANCHLESS_THRESHOLD,
            &mut locals.scratch,
            out,
        );
    }

    /// Computes half-GCD into `out` with reusable workspace and a Lehmer
    /// completion.
    ///
    /// Production (`FORCE_RECURSIVE = false`) rechecks its crossover after
    /// each reduction. A forced run (`FORCE_RECURSIVE = true`) continues
    /// recursive reduction down to `D::HGCD_BLOCK_THRESHOLD`.
    pub fn compute_half_gcd_into<D: GcdDispatch, const FORCE_RECURSIVE: bool>(
        left: &[Limb],
        right: &[Limb],
        out: &mut impl LimbSink,
        workspace: &mut HgcdWorkspace,
    ) {
        if Self::small_gcd_into::<D>(left, right, out) {
            return;
        }

        let left_shift = Addition::trailing_zero_parts(left);
        let right_shift = Addition::trailing_zero_parts(right);
        let common_shift = min(left_shift, right_shift);
        let HgcdWorkspace { pool, locals } = workspace;
        Self::copy_rshifted(left, left_shift.0, left_shift.1, &mut locals.u);
        Self::copy_rshifted(right, right_shift.0, right_shift.1, &mut locals.v);
        let recursive_minimum = if FORCE_RECURSIVE {
            D::HGCD_BLOCK_THRESHOLD
        } else {
            D::HGCD_CROSSOVER_THRESHOLD.max(D::HGCD_BLOCK_THRESHOLD)
        };

        loop {
            match Addition::cmp_limbs(&locals.u, &locals.v) {
                Ordering::Less => swap(&mut locals.u, &mut locals.v),
                Ordering::Equal => break,
                Ordering::Greater => {}
            }
            if locals.v.is_empty() || locals.v.len() < recursive_minimum {
                break;
            }

            if locals.u.len() == locals.v.len()
                && Self::hgcd_step::<D, false>(
                    &mut locals.u,
                    &mut locals.v,
                    &mut locals.scratch,
                    pool,
                    &mut 0,
                )
            {
                continue;
            }

            // Unequal widths or a rejected high window require one exact
            // quotient step. Native quotients use the vector-scalar kernel;
            // larger quotients use full division.
            if Self::fast_small_div_step(&mut locals.u, &locals.v).is_some() {
                swap(&mut locals.u, &mut locals.v);
            } else {
                Division::rem_into::<D>(&locals.u, &locals.v, &mut locals.rem, &mut locals.scratch);
                swap(&mut locals.u, &mut locals.v);
                swap(&mut locals.v, &mut locals.rem);
            }
        }

        finish_lehmer::<D>(
            &mut locals.u,
            &mut locals.v,
            &mut locals.next_u,
            &mut locals.next_v,
            &mut locals.rem,
            common_shift,
            None,
            None,
            left.len().max(right.len()) >= D::LEHMER_BRANCHLESS_THRESHOLD,
            &mut locals.scratch,
            out,
        );
        locals.u.clear();
        locals.v.clear();
        locals.next_u.clear();
        locals.next_v.clear();
        locals.rem.clear();
    }

    /// Copies the significant suffix of `src` shifted right by
    /// `(whole_limbs, bit_shift)` into `out` in a single pass.
    ///
    /// Callers pass `whole_limbs < src.len()` and `bit_shift < Limb::BITS`
    /// (typically from [`Addition::trailing_zero_parts`]). Uses SIMD-selected
    /// shift kernels when `bit_shift != 0`.
    pub fn copy_rshifted(
        src: &[Limb],
        whole_limbs: usize,
        bit_shift: u32,
        out: &mut impl LimbSink,
    ) {
        debug_assert!(
            whole_limbs < src.len() && bit_shift < Limb::BITS,
            "rshift requires a significant suffix and sub-limb bit shift"
        );
        // SAFETY: caller proves whole_limbs < src.len(), leaving a nonempty suffix.
        let significant = unsafe { src.get_unchecked(whole_limbs..) };
        if bit_shift == 0 {
            out.copy_from_limbs(significant);
            return;
        }
        let len = significant.len();
        let dst_ptr = out.prepare_write(len).as_mut_ptr().cast::<Limb>();
        // SAFETY: prepare_write reserves len disjoint writable limbs; 0 < bit_shift < Limb::BITS;
        // both shift facades initialize all len output limbs before commit_len.
        unsafe {
            let _ = if len <= SMALL_SHIFT_LIMBS {
                ArchKernels::rshift_into_small_unchecked(
                    dst_ptr,
                    significant.as_ptr(),
                    len,
                    bit_shift,
                )
            } else {
                ArchKernels::rshift_into_unchecked(dst_ptr, significant.as_ptr(), len, bit_shift)
            };
            let top = *dst_ptr.add(len.unchecked_sub(1));
            out.commit_len(len.unchecked_sub(usize::from(top == 0)));
        }
    }

    /// Writes `src << (whole_limbs * Limb::BITS + bit_shift)` directly into
    /// `out` in a single pass without an intermediate shifted copy.
    ///
    /// Requires `bit_shift < Limb::BITS` and `whole_limbs + src.len() + 1`
    /// fitting `usize` (guaranteed when `common_shift` comes from the minimum
    /// trailing-zero valuation of materialized operands).
    pub fn copy_lshifted(
        src: &[Limb],
        whole_limbs: usize,
        bit_shift: u32,
        out: &mut impl LimbSink,
    ) {
        if src.is_empty() {
            out.clear();
            return;
        }
        if whole_limbs == 0 && bit_shift == 0 {
            out.copy_from_limbs(src);
            return;
        }
        let src_len = src.len();
        if bit_shift == 0 {
            // SAFETY: restoring a common factor of materialized operands fits usize.
            let total_len = unsafe { whole_limbs.unchecked_add(src_len) };
            let dst_ptr = out.prepare_write(total_len).as_mut_ptr().cast::<Limb>();
            // SAFETY: prepare_write reserves total_len disjoint writable limbs;
            // zero-fill plus copy initializes 0..total_len before commit_len.
            unsafe {
                write_bytes(dst_ptr, 0, whole_limbs);
                copy_nonoverlapping(src.as_ptr(), dst_ptr.add(whole_limbs), src_len);
                out.commit_len(total_len);
            }
            return;
        }
        // SAFETY: restoring a common factor plus one carry guard fits usize.
        let max_len = unsafe { whole_limbs.unchecked_add(src_len).unchecked_add(1) };
        let dst_ptr = out.prepare_write(max_len).as_mut_ptr().cast::<Limb>();
        // SAFETY: prepare_write reserves max_len disjoint writable limbs;
        // zero-fill initializes 0..whole_limbs, lshift_into initializes
        // whole_limbs..whole_limbs+src_len, and carry initializes the final limb if nonzero.
        unsafe {
            write_bytes(dst_ptr, 0, whole_limbs);
            let shifted_dst = dst_ptr.add(whole_limbs);
            let carry = if src_len <= SMALL_SHIFT_LIMBS {
                ArchKernels::lshift_into_small_unchecked(
                    shifted_dst,
                    src.as_ptr(),
                    src_len,
                    bit_shift,
                )
            } else {
                ArchKernels::lshift_into_unchecked(shifted_dst, src.as_ptr(), src_len, bit_shift)
            };
            let base_len = whole_limbs.unchecked_add(src_len);
            if carry != 0 {
                *dst_ptr.add(base_len) = carry;
                out.commit_len(max_len);
            } else {
                out.commit_len(base_len);
            }
        }
    }
}

/// Dispatches multi-limb widths outside the native-width entry frame so fast
/// 1-/2-limb calls incur no workspace stack setup.
#[inline(never)]
fn gcd_tower_into<D: GcdDispatch>(left: &[Limb], right: &[Limb], out: &mut impl LimbSink) {
    if min(left.len(), right.len()) >= D::HGCD_CROSSOVER_THRESHOLD {
        HgcdWorkspace::with_thread_local(left.len().max(right.len()), |workspace| {
            Gcd::compute_half_gcd_into::<D, false>(left, right, out, workspace);
        });
    } else {
        Gcd::compute_lehmer_into::<D>(left, right, out);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "The reusable scratch buffers coordinate vector updates, quotient calculations, and remainder persistence across iterations without heap reallocation"
)]
fn finish_lehmer<D: GcdDispatch>(
    u: &mut ScratchBuffer,
    v: &mut ScratchBuffer,
    next_u: &mut ScratchBuffer,
    next_v: &mut ScratchBuffer,
    rem: &mut ScratchBuffer,
    common_shift: (usize, u32),
    force_wide: Option<bool>,
    force_fused: Option<bool>,
    branchless: bool,
    scratch: &mut DivScratch,
    out: &mut impl LimbSink,
) {
    loop {
        match Addition::cmp_limbs(u, v) {
            Ordering::Less => swap(u, v),
            Ordering::Equal => break,
            Ordering::Greater => {}
        }
        if v.is_empty() {
            break;
        }
        if v.len() <= 2 {
            // Compute the 1- or 2-limb odd GCD in registers and shift straight
            // into `out` without copying back into `u`.
            let leaf: [Limb; 2] = if v.len() == 1 && u.len() > 1 {
                // SAFETY: v.len() == 1 proves index 0 exists.
                let mut v0 = unsafe { *v.get_unchecked(0) };
                // Entry removes each operand's power of two. Unimodular
                // transitions and remainder steps preserve their odd GCD,
                // so any power of two in v cannot also divide u.
                v0 >>= v0.trailing_zeros();
                // SAFETY: zero returned above; removing trailing zeros leaves a positive divisor.
                let divisor = unsafe { NonZeroUsize::new_unchecked(v0) };
                [Gcd::gcd_odd_limb::<D>(u, divisor), 0]
            } else if u.len() <= 2 {
                Gcd::gcd_leaf_pair(u, v)
            } else {
                // SAFETY: v.len() <= 2, v is nonempty, and v.len() == 1 handled above,
                // so v has exact canonical length 2 (`v[1] != 0`) and u.len() > 2.
                let divisor = unsafe { [*v.get_unchecked(0), *v.get_unchecked(1)] };
                let rem_pair = Division::rem_2_limbs(u, divisor);
                Gcd::gcd_2(divisor, rem_pair)
            };
            let leaf_slice: &[Limb] = if leaf[1] != 0 {
                &leaf[..]
            } else if leaf[0] != 0 {
                &leaf[..1]
            } else {
                &[]
            };
            Gcd::copy_lshifted(leaf_slice, common_shift.0, common_shift.1, out);
            return;
        }

        if force_wide.is_none()
            && u.len().wrapping_sub(v.len()) <= 1
            && let Some((u0, v0, u1, v1)) = Gcd::hgcd2(u, v)
            && Gcd::lehmer_update_dispatched::<D>(
                u,
                v,
                next_u,
                next_v,
                u0,
                v0,
                u1,
                v1,
                true,
                force_fused,
            )
        {
            continue;
        }

        let (u0, v0, u1, v1, even) =
            Gcd::simulate_step::<D, false>(u, v, force_wide, branchless, |_| {});

        let is_identity = u0 == 1 && v0 == 0 && u1 == 0 && v1 == 1;
        if is_identity
            || !Gcd::lehmer_update_dispatched::<D>(
                u,
                v,
                next_u,
                next_v,
                u0,
                v0,
                u1,
                v1,
                even,
                force_fused,
            )
        {
            // Rejected simulation certifies no batch for the full pair.
            // Use an exact scalar quotient when admitted, otherwise a remainder.
            if Gcd::fast_small_div_step(u, v).is_some() {
                swap(u, v);
            } else {
                Division::rem_into::<D>(u, v, rem, scratch);
                swap(u, v);
                swap(v, rem);
            }
        }
    }

    Gcd::copy_lshifted(u, common_shift.0, common_shift.1, out);
}
