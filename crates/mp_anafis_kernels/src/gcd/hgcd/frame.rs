//! One half-GCD recursion level with transactional operands and matrix storage.

#![expect(
    unsafe_code,
    reason = "normalized quotient limbs and six-bit Jacobi states bound reads, table indices, and exact boundary corrections"
)]

use core::{cmp::Ordering, mem::swap};

use crate::{
    add::Addition,
    div::{DivScratch, Division},
    scratch::{LimbSink, ScratchBuffer},
};

use super::{Gcd, GcdDispatch, HgcdMatrix};

/// Operand, quotient, product, and matrix buffers for one recursion level.
#[derive(Debug)]
pub struct HgcdFrame {
    /// Narrow simulation policy inherited from the initial reduction width.
    pub branchless: bool,
    /// Accumulated 2x2 transition matrix for this recursion level.
    pub matrix: HgcdMatrix,
    /// Scratch target for matrix updates and multiplications.
    pub next_matrix: HgcdMatrix,
    /// Active larger operand buffer.
    pub u: ScratchBuffer,
    /// Active smaller operand buffer.
    pub v: ScratchBuffer,
    /// Transactional swap buffer for `u`.
    pub next_u: ScratchBuffer,
    /// Transactional swap buffer for `v`.
    pub next_v: ScratchBuffer,
    /// Scratch quotient buffer for subdivision steps.
    pub quotient: ScratchBuffer,
    /// Scratch remainder buffer for subdivision steps.
    pub remainder: ScratchBuffer,
    /// Matrix adjustment and Bodrato-Strassen temporary `product_a`.
    pub product_a: ScratchBuffer,
    /// Matrix adjustment and Bodrato-Strassen temporary `product_b`.
    pub product_b: ScratchBuffer,
    /// Matrix adjustment and Bodrato-Strassen temporary `sum_a`.
    pub sum_a: ScratchBuffer,
    /// Matrix adjustment and Bodrato-Strassen temporary `sum_b`.
    pub sum_b: ScratchBuffer,
}

impl Default for HgcdFrame {
    fn default() -> Self {
        Self {
            branchless: false,
            matrix: HgcdMatrix::empty(),
            next_matrix: HgcdMatrix::empty(),
            u: ScratchBuffer::new(),
            v: ScratchBuffer::new(),
            next_u: ScratchBuffer::new(),
            next_v: ScratchBuffer::new(),
            quotient: ScratchBuffer::new(),
            remainder: ScratchBuffer::new(),
            product_a: ScratchBuffer::new(),
            product_b: ScratchBuffer::new(),
            sum_a: ScratchBuffer::new(),
            sum_b: ScratchBuffer::new(),
        }
    }
}

impl HgcdFrame {
    /// Applies one simulated batch or an exact subdivision to this frame.
    /// A root without a matrix consumer omits matrix bookkeeping. Jacobi
    /// state follows the full operands' residues, even in a truncated window.
    /// Both operand lengths exceed the positive `target_len`; sorting
    /// therefore leaves at least two limbs in the simulation divisor.
    pub fn reduce_step<D: GcdDispatch, const JACOBI: bool>(
        &mut self,
        target_len: usize,
        scratch: &mut DivScratch,
        track_matrix: bool,
        state: &mut usize,
    ) {
        debug_assert!(
            target_len > 0 && self.u.len() > target_len && self.v.len() > target_len,
            "HGCD reduction requires both operands above its positive boundary"
        );
        if Addition::cmp_limbs(&self.u, &self.v) == Ordering::Less {
            swap(&mut self.u, &mut self.v);
            if track_matrix {
                self.matrix.swap_columns();
            }
            if JACOBI {
                *state = ((*state & 3) << 2) | ((*state >> 2) & 3) | ((*state ^ 32) & 0x30);
            }
        }
        let mut candidate = *state;
        // HGCD2 retains windows >=3B/2 and coefficients <2B/3. At the
        // extraction scale B^(n-2)/2^s, s<Limb::BITS, each full result exceeds
        // (5B/6)*B^(n-2)/2^s > B^(n-2): at least n-1 limbs remain. Reserve
        // one limb above target_len for the final narrow boundary reduction.
        // Preserve the wide-simulation policy. Jacobi requires the quotient trace.
        let leading_batch = if JACOBI {
            None
        } else {
            // SAFETY: sorting canonical operands establishes u>=v and thus
            // u.len()>=v.len(). Both materialized widths exceed target_len.
            let (width_gap, remaining_limbs) = unsafe {
                (
                    self.u.len().unchecked_sub(self.v.len()),
                    self.u.len().unchecked_sub(target_len),
                )
            };
            if self.v.len() < D::WIDE_LEHMER_THRESHOLD && width_gap <= 1 && remaining_limbs > 1 {
                Gcd::hgcd2(&self.u, &self.v)
            } else {
                None
            }
        };
        let (u0, v0, u1, v1, even) = if let Some((u0, v0, u1, v1)) = leading_batch {
            (u0, v0, u1, v1, true)
        } else {
            Gcd::simulate_step::<D, true>(&self.u, &self.v, None, self.branchless, |q| {
                if JACOBI {
                    let index = (candidate << 2) | (q & 3);
                    // SAFETY: construction, relabeling and table outputs
                    // preserve six state bits; the quotient supplies two more.
                    candidate = usize::from(unsafe { *Gcd::JACOBI_QUOTIENT.get_unchecked(index) });
                }
            })
        };
        let identity = u0 == 1 && v0 == 0 && u1 == 0 && v1 == 1;
        if !identity
            && Gcd::lehmer_update_dispatched::<D>(
                &mut self.u,
                &mut self.v,
                &mut self.next_u,
                &mut self.next_v,
                u0,
                v0,
                u1,
                v1,
                even,
                None,
            )
        {
            if track_matrix {
                self.matrix
                    .update_small(&mut self.next_matrix, u0, v0, u1, v1, even);
            }
            if JACOBI {
                *state = candidate;
            }
            return;
        }
        self.reduce_subdiv_step::<D, JACOBI>(target_len, scratch, track_matrix, state);
    }

    /// Commits a subtraction, then divides while retaining the HGCD boundary.
    /// For a quotient crossing that boundary, q-1 and r+v preserve the exact
    /// transition. Matrix and Jacobi updates consume the corrected quotient.
    fn reduce_subdiv_step<D: GcdDispatch, const JACOBI: bool>(
        &mut self,
        target_len: usize,
        scratch: &mut DivScratch,
        track_matrix: bool,
        state: &mut usize,
    ) {
        debug_assert!(
            Addition::cmp_limbs(&self.u, &self.v) != Ordering::Less && !self.v.is_empty(),
            "subdivision requires ordered nonzero operands"
        );
        Addition::sub_assign_limbs(&mut self.u, &self.v);
        let subtraction_reaches_target = self.u.len() <= target_len;
        // (u, v) = [[1, 1], [0, 1]] * (u - v, v).
        if track_matrix {
            Addition::add_assign_limbs(&mut self.matrix.m01, &self.matrix.m00);
            Addition::add_assign_limbs(&mut self.matrix.m11, &self.matrix.m10);
        }
        if JACOBI {
            let index = (*state << 2) | 1;
            // SAFETY: six state bits and quotient one bound index below 256.
            let exchanged = usize::from(unsafe { *Gcd::JACOBI_QUOTIENT.get_unchecked(index) });
            // Undo the table's exchange: subtraction retains the operand slots.
            *state = ((exchanged & 3) << 2) | ((exchanged >> 2) & 3) | ((exchanged ^ 32) & 0x30);
        }
        match Addition::cmp_limbs(&self.u, &self.v) {
            Ordering::Equal => return,
            Ordering::Less => {
                swap(&mut self.u, &mut self.v);
                if track_matrix {
                    self.matrix.swap_columns();
                }
                if JACOBI {
                    *state = ((*state & 3) << 2) | ((*state >> 2) & 3) | ((*state ^ 32) & 0x30);
                }
            }
            Ordering::Greater => {}
        }
        if subtraction_reaches_target {
            return;
        }

        if let Some(mut q) = Gcd::fast_small_div_step(&mut self.u, &self.v) {
            if self.u.len() <= target_len {
                Addition::add_assign_limbs(&mut self.u, &self.v);
                // SAFETY: fast_small_div_step receives u >= v > 0 here, so
                // its exact quotient is at least one before boundary correction.
                q = unsafe { q.unchecked_sub(1) };
            }
            if q == 0 {
                if track_matrix {
                    self.matrix.swap_columns();
                }
                if JACOBI {
                    *state = ((*state & 3) << 2) | ((*state >> 2) & 3) | ((*state ^ 32) & 0x30);
                }
            } else {
                if track_matrix {
                    self.matrix.update_quotient_scalar(&mut self.next_matrix, q);
                }
                if JACOBI {
                    let index = (*state << 2) | (q & 3);
                    // SAFETY: six state bits and two quotient bits give index < 256.
                    *state = usize::from(unsafe { *Gcd::JACOBI_QUOTIENT.get_unchecked(index) });
                }
            }
            swap(&mut self.u, &mut self.v);
            return;
        }

        // A plain GCD root consumes only the corrected remainder. Jacobi
        // additionally needs the quotient's low two bits for its sign.
        if !track_matrix && !JACOBI {
            Division::rem_into::<D>(&self.u, &self.v, &mut self.remainder, scratch);
            if self.remainder.len() <= target_len {
                Addition::add_assign_limbs(&mut self.remainder, &self.v);
            }
            swap(&mut self.u, &mut self.v);
            swap(&mut self.v, &mut self.remainder);
            return;
        }
        Division::div_rem_into::<D>(
            &self.u,
            &self.v,
            &mut self.quotient,
            &mut self.remainder,
            scratch,
        );
        if self.remainder.len() <= target_len {
            Addition::add_assign_limbs(&mut self.remainder, &self.v);
            let borrow = Addition::propagate_borrow(self.quotient.as_mut_slice(), 1);
            debug_assert_eq!(borrow, 0, "positive quotient cannot underflow on decrement");
            self.quotient.normalize();
        }
        if self.quotient.is_empty() {
            if track_matrix {
                self.matrix.swap_columns();
            }
            if JACOBI {
                *state = ((*state & 3) << 2) | ((*state >> 2) & 3) | ((*state ^ 32) & 0x30);
            }
            swap(&mut self.u, &mut self.v);
            return;
        }
        if track_matrix {
            self.matrix
                .update_quotient::<D>(&mut self.next_matrix, &self.quotient, scratch);
        }
        if JACOBI {
            // SAFETY: zero quotients returned above; normalization proves
            // an initialized low limb and masking bounds it below four.
            let low = unsafe { *self.quotient.get_unchecked(0) } & 3;
            let index = (*state << 2) | low;
            // SAFETY: six state bits and two quotient bits give index < 256.
            *state = usize::from(unsafe { *Gcd::JACOBI_QUOTIENT.get_unchecked(index) });
        }
        swap(&mut self.u, &mut self.v);
        swap(&mut self.v, &mut self.remainder);
    }

    /// Ensures every working scratch buffer in this frame holds at least `cap`
    /// limbs of pooled arena capacity before recursion starts.
    pub fn ensure_capacity(&mut self, cap: usize) {
        self.matrix.ensure_capacity(cap);
        self.next_matrix.ensure_capacity(cap);
        for buf in [
            &mut self.u,
            &mut self.v,
            &mut self.next_u,
            &mut self.next_v,
            &mut self.product_a,
            &mut self.product_b,
            &mut self.sum_a,
            &mut self.sum_b,
            &mut self.quotient,
            &mut self.remainder,
        ] {
            if buf.capacity() < cap {
                buf.reset_with_capacity(cap);
            }
        }
    }
}
