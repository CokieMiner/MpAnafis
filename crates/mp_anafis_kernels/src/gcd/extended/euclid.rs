//! Extended Euclid with retained HGCD matrices and two absolute cofactors.
//!
//! The coefficients of the original `a` attached to `(r0, r1)` are
//! `(sign*s0, -sign*s1)`, with sign negative exactly when `negative` is true.
//! A retained matrix `M` maps the new
//! remainders to the old pair, so its inverse gives
//! `s0' = m11*s0 + m01*s1`, `s1' = m10*s0 + m00*s1`.
//! Only the determinant sign changes the coefficient parity.

#![expect(
    unsafe_code,
    reason = "normalized nonzero remainders bound limb reads and scalar division; cofactor guards fit materialized slice limits"
)]

use core::{cmp::Ordering, mem::swap};

use core_anafis::Limb;

use crate::{
    add::Addition,
    arch::ArchKernels,
    div::{DivScratch, Division},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch, HgcdMatrix, HgcdWorkspace};

/// Pre-allocation threshold for cofactor scratch buffers in extended Euclid.
const COFACTOR_PREALLOC_MIN_LIMBS: usize = 4;

impl Gcd {
    /// Computes the GCD and the absolute coefficient of `a`, returning whether
    /// that coefficient is negative.
    ///
    /// Scratch persists across recursive completions. A supplied workspace is
    /// exclusively borrowed from the enclosing reduction; otherwise HGCD uses
    /// the thread-local pool after the initial width reduction.
    pub fn compute_extended_euclid_core<D: GcdDispatch>(
        a: &[Limb],
        b: &[Limb],
        scratch: &mut DivScratch,
        enclosing_workspace: Option<&mut HgcdWorkspace>,
    ) -> (ScratchBuffer, ScratchBuffer, bool) {
        let (r0, r1, mut s0, mut s1, negative) = if a.len() > b.len() && !b.is_empty() {
            // For a = q*b + r, the coefficient of a in r is one,
            // independently of q. Reduce unequal widths before creating
            // cofactor or HGCD storage; an exact multiple needs neither.
            let mut remainder = ScratchBuffer::new();
            Division::rem_into::<D>(a, b, &mut remainder, scratch);
            if remainder.is_empty() {
                let mut gcd = ScratchBuffer::new();
                gcd.copy_from_limbs(b);
                return (gcd, ScratchBuffer::new(), true);
            }
            let mut r0_buf = ScratchBuffer::new();
            r0_buf.copy_from_limbs(b);
            let mut s1_buf = ScratchBuffer::new();
            s1_buf.set_limb(1);
            (r0_buf, remainder, ScratchBuffer::new(), s1_buf, true)
        } else {
            let mut r0_buf = ScratchBuffer::new();
            r0_buf.copy_from_limbs(a);
            let mut r1_buf = ScratchBuffer::new();
            r1_buf.copy_from_limbs(b);
            let mut s0_buf = ScratchBuffer::new();
            s0_buf.set_limb(1);
            (r0_buf, r1_buf, s0_buf, ScratchBuffer::new(), false)
        };
        // b = s1*r0 + s0*r1 bounds live cofactors by b while both
        // remainders are nonzero. Two extra limbs cover scalar-product guards.
        let mut temp_b = ScratchBuffer::new();
        if b.len() > COFACTOR_PREALLOC_MIN_LIMBS {
            // SAFETY: a valid limb slice occupies at most isize::MAX bytes
            // and each limb at least two bytes; adding two fits usize.
            let capacity = unsafe { b.len().unchecked_add(2) };
            let s0_len = s0.len();
            let s1_len = s1.len();
            s0.reserve(capacity.saturating_sub(s0_len));
            s1.reserve(capacity.saturating_sub(s1_len));
            temp_b.reset_with_capacity(capacity);
        }

        // Only the reduced operand widths bound HGCD storage. Scratch from a
        // wider initial division must not enlarge the workspace pool request.
        let workspace_len = r0.len().max(r1.len());
        // Every later remainder is bounded by b. Below the recursive
        // crossover no HGCD block can run, so the coefficient loop needs
        // neither a thread-local borrow nor a transfer of pooled workspace.
        if let Some(workspace) = enclosing_workspace {
            extended_euclid_loop::<D>(r0, r1, s0, s1, temp_b, negative, scratch, Some(workspace))
        } else if b.len() >= D::EXTENDED_HGCD_CROSSOVER_THRESHOLD {
            HgcdWorkspace::with_thread_local(workspace_len, |workspace| {
                extended_euclid_loop::<D>(
                    r0,
                    r1,
                    s0,
                    s1,
                    temp_b,
                    negative,
                    scratch,
                    Some(workspace),
                )
            })
        } else {
            extended_euclid_loop::<D>(r0, r1, s0, s1, temp_b, negative, scratch, None)
        }
    }

    /// Finishes Euclid in registers and returns the surviving absolute row.
    ///
    /// Every accumulated coefficient is bounded by an original operand divided
    /// by the GCD, including the terminal zero row. Both operands fit a limb,
    /// so the complete multiply-adds below fit a limb on every pointer width.
    /// The final boolean records whether the coefficient of the original head is negative.
    #[must_use]
    pub fn extended_gcd_limb(mut head: Limb, mut tail: Limb) -> (Limb, Limb, Limb, bool) {
        let mut head_coefficient: Limb = 1;
        let mut next_head_coefficient: Limb = 0;
        let mut tail_coefficient: Limb = 0;
        let mut next_tail_coefficient: Limb = 1;
        let mut negative = false;
        while tail != 0 {
            // The borrow distinguishes an initial head<tail from the small
            // quotient intervals without treating wrapped differences as exact.
            let (difference, underflow) = head.overflowing_sub(tail);
            let (remainder, new_head, new_tail) = if !underflow && difference < tail {
                // tail <= head < 2*tail proves q=1 (~41.5% of steps) without
                // division or coefficient multiplication.
                // SAFETY: these positive coefficient sums are entries of the
                // next Euclidean row, bounded by the original limb operands/GCD.
                unsafe {
                    (
                        difference,
                        head_coefficient.unchecked_add(next_head_coefficient),
                        tail_coefficient.unchecked_add(next_tail_coefficient),
                    )
                }
            } else if !underflow
                && let (diff2, false) = difference.overflowing_sub(tail)
                && diff2 < tail
            {
                // 2*tail <= head < 3*tail proves q=2 (~17% of steps): two
                // shifts and adds replace hardware division and two multiplies.
                // SAFETY: 2*next_coeff + coeff fits Limb by the Euclidean row bound.
                unsafe {
                    (
                        diff2,
                        head_coefficient.unchecked_add(next_head_coefficient.unchecked_shl(1)),
                        tail_coefficient.unchecked_add(next_tail_coefficient.unchecked_shl(1)),
                    )
                }
            } else {
                // SAFETY: tail is nonzero and the high numerator limb is zero,
                // so the quotient fits one limb and hardware division is valid.
                let (quotient, remainder) =
                    unsafe { ArchKernels::divrem_1_unchecked(head, 0, tail) };
                // SAFETY: each complete nonnegative multiply-add is an entry
                // of the next Euclidean row, bounded by an original operand/GCD.
                // Its product and partial sums therefore also fit a native limb.
                unsafe {
                    (
                        remainder,
                        head_coefficient
                            .unchecked_add(quotient.unchecked_mul(next_head_coefficient)),
                        tail_coefficient
                            .unchecked_add(quotient.unchecked_mul(next_tail_coefficient)),
                    )
                }
            };
            head_coefficient = next_head_coefficient;
            next_head_coefficient = new_head;
            tail_coefficient = next_tail_coefficient;
            next_tail_coefficient = new_tail;
            head = tail;
            tail = remainder;
            negative = !negative;
        }
        (head, head_coefficient, tail_coefficient, negative)
    }
}

/// Outlined core extended-Euclid iteration shared by enclosed, pooled-HGCD,
/// and Lehmer-only paths so the loop is never duplicated across workspace dispatch.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "The HGCD, Lehmer, scalar-tail and exact fallback transitions share one remainder/cofactor state and reusable workspace."
)]
fn extended_euclid_loop<D: GcdDispatch>(
    mut r0: ScratchBuffer,
    mut r1: ScratchBuffer,
    mut s0: ScratchBuffer,
    mut s1: ScratchBuffer,
    mut temp_b: ScratchBuffer,
    mut negative: bool,
    scratch: &mut DivScratch,
    mut hgcd_workspace: Option<&mut HgcdWorkspace>,
) -> (ScratchBuffer, ScratchBuffer, bool) {
    let mut temp = ScratchBuffer::new();
    let mut q = ScratchBuffer::new();
    let mut next_r = ScratchBuffer::new();
    let mut next_r0 = ScratchBuffer::new();
    let mut next_r1 = ScratchBuffer::new();
    let mut block_matrix = HgcdMatrix::empty();

    while !r1.is_empty() {
        if Addition::cmp_limbs(&r0, &r1) == Ordering::Less {
            // A quotient-zero transition exchanges both rows and parity.
            swap(&mut r0, &mut r1);
            swap(&mut s0, &mut s1);
            negative = !negative;
            continue;
        }

        if r0.len() == 1 {
            // SAFETY: r0 >= r1 > 0 and r0 has one limb, hence both
            // initialized slices contain exactly one element.
            let (head, tail) = unsafe { (*r0.get_unchecked(0), *r1.get_unchecked(0)) };
            let (gcd, head_coefficient, tail_coefficient, tail_negative) =
                Gcd::extended_gcd_limb(head, tail);
            Gcd::assign_linear_combination(&mut temp, &s0, head_coefficient, &s1, tail_coefficient);
            r0.set_limb(gcd);
            return (r0, temp, negative ^ tail_negative);
        }

        let cofactor_len = s0.len().max(s1.len());
        if cofactor_len >= D::EXTENDED_GCD_COFACTOR_BATCH_MIN_LIMBS
            && r0.len() < cofactor_len.div_euclid(D::EXTENDED_GCD_COFACTOR_BATCH_RATIO)
        {
            // The measured width policy amortizes recursive completion
            // over the large cofactors. Finish the smaller problem and
            // compose only its surviving row, replacing repeated large
            // cofactor updates with two products.
            let (gcd, head_coefficient, tail_negative) = Gcd::compute_extended_euclid_core::<D>(
                &r0,
                &r1,
                scratch,
                hgcd_workspace.as_deref_mut(),
            );
            Gcd::assign_product::<D>(&mut temp_b, &r0, &head_coefficient, scratch);
            if tail_negative {
                Addition::add_assign_limbs(&mut temp_b, &gcd);
            } else {
                Addition::sub_assign_limbs(&mut temp_b, &gcd);
            }
            // |y| = (r0*|x| - sign*gcd)/r1 is exact. Keep
            // absolute coefficients throughout the internal composition.
            Division::div_exact_into::<D>(&temp_b, &r1, &mut temp, scratch);
            // Opposite signs of the two live cofactors turn the signed
            // Bezout row into a sum of absolute products. Its determinant
            // sign multiplies the parity already accumulated above.
            Gcd::assign_product::<D>(&mut temp_b, &head_coefficient, &s0, scratch);
            Gcd::assign_product::<D>(&mut next_r, &temp, &s1, scratch);
            Addition::add_assign_limbs(&mut temp_b, &next_r);
            return (gcd, temp_b, negative ^ tail_negative);
        }

        // SAFETY: the quotient-zero transition establishes r0 >= r1;
        // canonical representations therefore have ordered widths.
        let width_gap = unsafe { r0.len().unchecked_sub(r1.len()) };
        if r1.len() >= D::EXTENDED_HGCD_CROSSOVER_THRESHOLD
            && cofactor_len >= D::EXTENDED_GCD_WIDE_THRESHOLD
            && width_gap <= 1
            && let Some(workspace) = hgcd_workspace.as_deref_mut()
            && Gcd::hgcd_block_matrix::<D>(&mut r0, &mut r1, &mut block_matrix, scratch, workspace)
        {
            // The first accepted block already owns both cofactors when
            // the live row is a unit basis vector. Transfer those owners
            // instead of multiplying by zero/one and copying the entries.
            if s1.is_empty() && s0.as_slice() == [1] {
                swap(&mut s0, &mut block_matrix.m11);
                swap(&mut s1, &mut block_matrix.m10);
                negative ^= !block_matrix.positive_det;
                continue;
            }
            if s0.is_empty() && s1.as_slice() == [1] {
                swap(&mut s0, &mut block_matrix.m01);
                swap(&mut s1, &mut block_matrix.m00);
                negative ^= !block_matrix.positive_det;
                continue;
            }
            // Fuse (m11, m10) * s0 and (m01, m00) * s1 so large SSA
            // updates share the forward transform of each cofactor.
            Gcd::assign_product_pair::<D>(
                &mut next_r0,
                &mut next_r1,
                &block_matrix.m11,
                &block_matrix.m10,
                &s0,
                scratch,
            );
            Gcd::assign_product_pair::<D>(
                &mut temp,
                &mut temp_b,
                &block_matrix.m01,
                &block_matrix.m00,
                &s1,
                scratch,
            );
            Addition::add_assign_limbs(&mut next_r0, &temp);
            Addition::add_assign_limbs(&mut next_r1, &temp_b);
            swap(&mut s0, &mut next_r0);
            swap(&mut s1, &mut next_r1);
            negative ^= !block_matrix.positive_det;
            continue;
        }

        // SAFETY: the materialized r1 slice has at most isize::MAX
        // bytes and at least two bytes per limb, so len+1 fits usize.
        let two_limb_window_limit = unsafe { r1.len().unchecked_add(1) };
        if r1.len() >= 2 && r0.len() <= two_limb_window_limit {
            // A determinant-one batch keeps the coefficient parity.
            if let Some((u0, v0, u1, v1)) = Gcd::hgcd2(&r0, &r1)
                && Gcd::lehmer_update_dispatched::<D>(
                    &mut r0,
                    &mut r1,
                    &mut next_r0,
                    &mut next_r1,
                    u0,
                    v0,
                    u1,
                    v1,
                    true,
                    None,
                )
            {
                // A live unit row is the HGCD matrix column itself; skip
                // the two zero products and the one-scaling copies.
                if s1.is_empty() && s0.as_slice() == [1] {
                    s0.set_limb(u0);
                    s1.set_limb(u1);
                    continue;
                }
                if s0.is_empty() && s1.as_slice() == [1] {
                    s0.set_limb(v0);
                    s1.set_limb(v1);
                    continue;
                }
                Gcd::assign_linear_combinations(&mut temp, &mut temp_b, &s0, &s1, u0, v0, u1, v1);
                swap(&mut s0, &mut temp);
                swap(&mut s1, &mut temp_b);
                continue;
            }
            if let Some(small_q) = Gcd::fast_small_div_step(&mut r0, &r1) {
                swap(&mut r0, &mut r1);
                if !r1.is_empty() {
                    // Update the live cofactor in place (using add for q=1 and
                    // add_mul for q>1) without copying s0 through a temporary.
                    Gcd::add_scaled_assign_limbs(&mut s0, &s1, small_q);
                }
                swap(&mut s0, &mut s1);
                negative = !negative;
                continue;
            }
        }

        // A one-limb divisor and rejected simulations share this exact
        // transition. The coefficient of a zero remainder is discarded.
        Division::div_rem_into::<D>(&r0, &r1, &mut q, &mut next_r, scratch);
        swap(&mut r0, &mut r1);
        swap(&mut r1, &mut next_r);
        if !r1.is_empty() {
            Gcd::assign_product::<D>(&mut temp, &q, &s1, scratch);
            Addition::add_assign_limbs(&mut s0, &temp);
        }
        swap(&mut s0, &mut s1);
        negative = !negative;
    }
    (r0, s0, negative)
}
