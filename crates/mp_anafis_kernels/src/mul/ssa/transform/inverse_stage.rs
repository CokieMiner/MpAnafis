//! Radix-4 decimation-in-time stages and streaming coefficient leaves.

#![expect(
    unsafe_code,
    reason = "FFT transform kernels use unchecked access only after validated matrix and scratch proofs"
)]

use core::{num::NonZeroUsize, ptr::from_mut};

use core_anafis::{Executor, Limb};

use super::{SsaRing, SsaTransform, TransformContext};

impl SsaTransform {
    /// Computes a single radix-4 DIT pass across 4 disjoint quarters.
    ///
    /// At quarter index j, the principal inverse exponents are -j*root,
    /// -2j*root and -3j*root modulo 2n. For j>0, j*root<n/2: all three
    /// exponents are positive differences below 2n. Index zero skips the shifts.
    ///
    /// # Safety
    /// All four disjoint quarter slices contain `quarter_width` complete slots
    /// for `ctx.mod_bits`. `root_shift*(4*quarter_width)=2*ctx.mod_bits`;
    /// scratch contains a complete coefficient and `needed_out<=4*quarter_width`.
    #[expect(
        clippy::too_many_lines,
        reason = "Radix-4 DIT stage keeps prefix-only, partial, and dense butterfly paths in one driver"
    )]
    pub unsafe fn dit_radix4_stage<E: Executor>(
        quarters: [&mut [Limb]; 4],
        quarter_width: NonZeroUsize,
        root_shift: usize,
        scratch: &mut [Limb],
        needed_out: usize,
        ctx: &TransformContext<'_, E>,
    ) {
        let [q0, q1, q2, q3] = quarters;
        let cl = ctx.cl.get();
        let quarter_len = quarter_width.get();
        let period = ctx.period.get();
        let mod_bits = ctx.mod_bits;
        // SAFETY: the principal root is positive and at most period/4.
        let twiddle_step = unsafe { period.unchecked_sub(root_shift) };

        if needed_out <= quarter_len {
            if needed_out == 0 {
                return;
            }
            // The first inverse twiddle is the identity. Its sum-only
            // butterfly is evaluated once before the positive-exponent loop.
            // SAFETY: 0<needed_out<=quarter_len supplies four disjoint complete
            // first slots. Semi-normalized addition preserves their guard bound.
            unsafe {
                let first0 = q0.get_unchecked_mut(..cl);
                let first1 = q1.get_unchecked(..cl);
                let first2 = q2.get_unchecked_mut(..cl);
                let first3 = q3.get_unchecked(..cl);
                SsaRing::add_in_place(first0, first1, mod_bits);
                SsaRing::add_in_place(first2, first3, mod_bits);
                SsaRing::add_in_place(first0, first2, mod_bits);
            }
            let mut twiddle_shift = twiddle_step;
            // SAFETY: the caller contract requires at least one initialized cl-limb
            // scratch slot; the range is therefore in bounds and never empty.
            let staging = unsafe { scratch.get_unchecked_mut(..cl) };
            for i in 1..needed_out {
                // SAFETY: i < needed_out <= quarter_len ensures in-bounds for all 4 disjoint quarters.
                let (v0, v1, v2, v3) = unsafe {
                    let offset = i.unchecked_mul(cl);
                    let end = offset.unchecked_add(cl);
                    (
                        q0.get_unchecked_mut(offset..end),
                        q1.get_unchecked_mut(offset..end),
                        q2.get_unchecked_mut(offset..end),
                        q3.get_unchecked_mut(offset..end),
                    )
                };

                // SAFETY: j>=1 gives positive forward=j*root<period/4 and
                // positive reduced inverse twiddles. The three complete slots
                // are disjoint from staging. The next index<=quarter_len keeps
                // the descending inverse exponent >=3*period/4.
                unsafe {
                    let forward = period.unchecked_sub(twiddle_shift);
                    let w2 = period.unchecked_sub(forward.unchecked_mul(2));
                    let w3 = period.unchecked_sub(forward.unchecked_mul(3));
                    SsaRing::shift_from(staging, v1, w2, mod_bits);
                    SsaRing::add_in_place(v0, staging, mod_bits);
                    SsaRing::shift_from(staging, v2, twiddle_shift, mod_bits);
                    SsaRing::add_in_place(v0, staging, mod_bits);
                    SsaRing::shift_from(staging, v3, w3, mod_bits);
                    SsaRing::add_in_place(v0, staging, mod_bits);
                    twiddle_shift = twiddle_shift.unchecked_sub(root_shift);
                }
            }
            return;
        }

        // SAFETY: the imaginary-unit exponent n/2 is below the period 2n.
        let inv_i = unsafe { period.unchecked_sub(mod_bits >> 1) };

        // SAFETY: four complete quarters form the validated transform length.
        let complete_len = unsafe { quarter_len.unchecked_mul(4) };
        if needed_out >= complete_len {
            // SAFETY: quarters are disjoint, scratch has at least cl limbs.
            unsafe {
                Self::dit_radix4_dense_parallel(
                    [q0, q1, q2, q3],
                    quarter_width,
                    0,
                    twiddle_step,
                    inv_i,
                    scratch,
                    ctx,
                );
            }
            return;
        }

        // SAFETY: the caller contract requires at least one initialized cl-limb
        // scratch slot; the range is therefore in bounds and never empty.
        let staging = unsafe { scratch.get_unchecked_mut(..cl) };

        let q = quarter_len;
        // SAFETY: q<needed_out<=4*q, and the complete matrix span fits.
        // The second-quarter count is positive; both later quarter offsets fit.
        let (second_count, third_start, fourth_start) = unsafe {
            (
                needed_out.unchecked_sub(q),
                q.unchecked_mul(2),
                q.unchecked_mul(3),
            )
        };
        let third_count = needed_out.saturating_sub(third_start);
        let fourth_count = needed_out.saturating_sub(fourth_start);
        // needed_out>q establishes the first q0 and q1 outputs. At index
        // zero all three untwiddles are identities; evaluate its full
        // butterfly once before advancing to positive inverse exponents.
        // SAFETY: q is positive and all quarters contain a complete initialized
        // first coefficient disjoint from the exact staging slot.
        unsafe {
            let slots = [
                q0.get_unchecked_mut(..cl),
                q1.get_unchecked_mut(..cl),
                q2.get_unchecked_mut(..cl),
                q3.get_unchecked_mut(..cl),
            ];
            if fourth_count != 0 {
                dit_radix4_butterfly::<true, true, false, E>(slots, staging, 0, inv_i, ctx);
            } else if third_count != 0 {
                dit_radix4_butterfly::<true, false, false, E>(slots, staging, 0, inv_i, ctx);
            } else {
                dit_radix4_butterfly::<false, false, false, E>(slots, staging, 0, inv_i, ctx);
            }
        }
        let mut twiddle_shift = twiddle_step;
        for i in 1..quarter_len {
            // SAFETY: all four disjoint quarters contain quarter_len complete
            // initialized cl-limb coefficients, including the quartet at i.
            let (v0, v1, v2, v3) = unsafe {
                let offset = i.unchecked_mul(cl);
                let end = offset.unchecked_add(cl);
                (
                    q0.get_unchecked_mut(offset..end),
                    q1.get_unchecked_mut(offset..end),
                    q2.get_unchecked_mut(offset..end),
                    q3.get_unchecked_mut(offset..end),
                )
            };
            // The prefix-only branch returns for needed_out <= quarter_len;
            // every q0 slot is therefore requested throughout this loop.

            if i >= second_count {
                // Only v0 is retained; add each shifted input directly without
                // writing back discarded quarters.
                // SAFETY: i>=1 gives 0<forward<period/4, so all inverse
                // exponents are positive and reduced. Complete input slots
                // and staging are disjoint; each sum retains a guard<=1.
                unsafe {
                    let forward = period.unchecked_sub(twiddle_shift);
                    let w2 = period.unchecked_sub(forward.unchecked_mul(2));
                    let w3 = period.unchecked_sub(forward.unchecked_mul(3));
                    SsaRing::shift_from(staging, v1, w2, mod_bits);
                    SsaRing::add_in_place(v0, staging, mod_bits);
                    SsaRing::shift_from(staging, v2, twiddle_shift, mod_bits);
                    SsaRing::add_in_place(v0, staging, mod_bits);
                    SsaRing::shift_from(staging, v3, w3, mod_bits);
                    SsaRing::add_in_place(v0, staging, mod_bits);
                }
            } else {
                let slots = [v0, v1, v2, v3];
                // SAFETY: this positive inverse twiddle and four complete
                // disjoint semi-normalized inputs satisfy the butterfly contract.
                unsafe {
                    if i < fourth_count {
                        dit_radix4_butterfly::<true, true, true, E>(
                            slots,
                            staging,
                            twiddle_shift,
                            inv_i,
                            ctx,
                        );
                    } else if i < third_count {
                        dit_radix4_butterfly::<true, false, true, E>(
                            slots,
                            staging,
                            twiddle_shift,
                            inv_i,
                            ctx,
                        );
                    } else {
                        dit_radix4_butterfly::<false, false, true, E>(
                            slots,
                            staging,
                            twiddle_shift,
                            inv_i,
                            ctx,
                        );
                    }
                }
            }
            // SAFETY: advancing to i+1<=q keeps the inverse exponent>=3*period/4.
            twiddle_shift = unsafe { twiddle_shift.unchecked_sub(root_shift) };
        }
    }

    /// Recursively parallelizes the dense radix-4 DIT stage across available threads.
    ///
    /// # Safety
    /// All four pairwise-disjoint quarter slices contain `count` complete slots
    /// for `ctx.mod_bits`; the parent partition establishes count's positivity.
    /// `scratch` has at least `coeff_limbs(mod_bits)` limbs.
    /// `positive_step=2*mod_bits-twiddle_step` is the principal root;
    /// every slot belongs to its first quarter. `inv_i=3*mod_bits/2`.
    pub unsafe fn dit_radix4_dense_parallel<E: Executor>(
        quarters: [&mut [Limb]; 4],
        count: NonZeroUsize,
        start_twiddle: usize,
        twiddle_step: usize,
        inv_i: usize,
        scratch: &mut [Limb],
        ctx: &TransformContext<'_, E>,
    ) {
        let [q0, q1, q2, q3] = quarters;
        let cl = ctx.cl.get();
        let executor = ctx.executor;
        if count.get() >= 2
            && Self::should_parallelize(count.get(), cl, cl, scratch.len(), executor.budget().get())
        {
            let half = count.get() >> 1;
            // SAFETY: count>=2 gives 1<=half<count. The partition proves both
            // positive complete child widths once; recursive leaves retain them.
            let (left_count, right_count) = unsafe {
                (
                    NonZeroUsize::new_unchecked(half),
                    NonZeroUsize::new_unchecked(count.get().unchecked_sub(half)),
                )
            };
            let period = ctx.period.get();
            // SAFETY: half <= count, every quarter holds count complete slots,
            // should_parallelize proved scratch.len() >= 2 * cl, and delta < period/4.
            let (
                (q0_left, q0_right),
                (q1_left, q1_right),
                (q2_left, q2_right),
                (q3_left, q3_right),
                (scratch_left, scratch_right),
                right_twiddle,
            ) = unsafe {
                let half_matrix = half.unchecked_mul(cl);
                let delta = period.unchecked_sub(twiddle_step).unchecked_mul(half);
                let right_twiddle = if start_twiddle >= delta {
                    start_twiddle.unchecked_sub(delta)
                } else {
                    period.unchecked_sub(delta.unchecked_sub(start_twiddle))
                };
                (
                    q0.split_at_mut_unchecked(half_matrix),
                    q1.split_at_mut_unchecked(half_matrix),
                    q2.split_at_mut_unchecked(half_matrix),
                    q3.split_at_mut_unchecked(half_matrix),
                    scratch.split_at_mut_unchecked(scratch.len().div_euclid(2)),
                    right_twiddle,
                )
            };

            // SAFETY: left half matrices and left scratch are disjoint from right half.
            let ((), ()) = executor.join(
                || unsafe {
                    Self::dit_radix4_dense_parallel(
                        [q0_left, q1_left, q2_left, q3_left],
                        left_count,
                        start_twiddle,
                        twiddle_step,
                        inv_i,
                        scratch_left,
                        ctx,
                    );
                },
                || unsafe {
                    Self::dit_radix4_dense_parallel(
                        [q0_right, q1_right, q2_right, q3_right],
                        right_count,
                        right_twiddle,
                        twiddle_step,
                        inv_i,
                        scratch_right,
                        ctx,
                    );
                },
            );
        } else {
            // SAFETY: quarters are disjoint and scratch holds at least cl limbs.
            unsafe {
                Self::dit_radix4_dense_block(
                    [q0, q1, q2, q3],
                    count,
                    start_twiddle,
                    twiddle_step,
                    inv_i,
                    scratch,
                    ctx,
                );
            }
        }
    }

    /// Computes a streaming dense radix-4 DIT butterfly pass.
    ///
    /// # Safety
    /// All four pairwise-disjoint quarter slices contain exactly `count`
    /// initialized complete slots for `ctx.mod_bits`.
    /// `scratch` has at least `coeff_limbs(mod_bits)` limbs.
    /// `2*mod_bits-twiddle_step` is the principal root of the parent transform.
    /// This range lies in its first quarter, and `inv_i=3*mod_bits/2`.
    pub unsafe fn dit_radix4_dense_block<E: Executor>(
        quarters: [&mut [Limb]; 4],
        count: NonZeroUsize,
        start_twiddle: usize,
        twiddle_step: usize,
        inv_i: usize,
        scratch: &mut [Limb],
        ctx: &TransformContext<'_, E>,
    ) {
        let [q0, q1, q2, q3] = quarters;
        let cl = ctx.cl.get();
        let period = ctx.period.get();
        // SAFETY: twiddle_step = period - root, with positive root <= period / 4.
        let positive_step = unsafe { period.unchecked_sub(twiddle_step) };
        let mut twiddle_shift = start_twiddle;
        // SAFETY: caller proves scratch holds at least cl limbs.
        let staging = unsafe { scratch.get_unchecked_mut(..cl) };

        let start = if start_twiddle == 0 {
            // SAFETY: positive count gives four disjoint first slots; staging is private.
            unsafe {
                let slots = [
                    q0.get_unchecked_mut(..cl),
                    q1.get_unchecked_mut(..cl),
                    q2.get_unchecked_mut(..cl),
                    q3.get_unchecked_mut(..cl),
                ];
                dit_radix4_butterfly::<true, true, false, E>(slots, staging, 0, inv_i, ctx);
            }
            twiddle_shift = twiddle_step;
            1
        } else {
            0
        };

        for index in start..count.get() {
            // SAFETY: index < count addresses one complete cl-limb quartet;
            // peeled identity or positive start guarantees 0 < forward < period / 4.
            unsafe {
                let offset = index.unchecked_mul(cl);
                let end = offset.unchecked_add(cl);
                let slots = [
                    q0.get_unchecked_mut(offset..end),
                    q1.get_unchecked_mut(offset..end),
                    q2.get_unchecked_mut(offset..end),
                    q3.get_unchecked_mut(offset..end),
                ];
                dit_radix4_butterfly::<true, true, true, E>(
                    slots,
                    staging,
                    twiddle_shift,
                    inv_i,
                    ctx,
                );
                twiddle_shift = twiddle_shift.unchecked_sub(positive_step);
            }
        }
    }
}

/// Combines four coefficients using `i^-1 = 2^(3n/2)`.
///
/// # Safety
/// The four coefficients and staging are initialized pairwise-disjoint complete
/// `ctx.cl`-limb slots for the admitted ring; `inv_i = 3n/2`. When `TWIDDLED`,
/// `0 < period - twiddle < period / 4` is a forward principal-root exponent.
unsafe fn dit_radix4_butterfly<
    const EVEN_TAIL: bool,
    const ODD_TAIL: bool,
    const TWIDDLED: bool,
    E,
>(
    coefficients: [&mut [Limb]; 4],
    staging: &mut [Limb],
    twiddle: usize,
    inv_i: usize,
    ctx: &TransformContext<'_, E>,
) {
    let [v0, v1, v2, v3] = coefficients;
    let mod_bits = ctx.mod_bits;
    let kernel = ctx.kernel;
    if TWIDDLED {
        // SAFETY: 0 < forward < period / 4 bounds reduced inverse exponents;
        // staging is disjoint and each difference overwrites its consumed input.
        unsafe {
            let forward = ctx.period.get().unchecked_sub(twiddle);
            let w2 = ctx.period.get().unchecked_sub(forward.unchecked_mul(2));
            let w3 = ctx.period.get().unchecked_sub(forward.unchecked_mul(3));
            SsaRing::shift_from(staging, v1, w2, mod_bits);
            SsaRing::add_sub(
                v0,
                from_mut::<[Limb]>(v1),
                staging.as_ptr(),
                mod_bits,
                kernel,
            );
            SsaRing::shift_in_place(v2, twiddle, mod_bits, staging);
            SsaRing::shift_from(staging, v3, w3, mod_bits);
            SsaRing::add_sub(
                v2,
                from_mut::<[Limb]>(v3),
                staging.as_ptr(),
                mod_bits,
                kernel,
            );
        }
    } else {
        let (d1, d3) = (from_mut::<[Limb]>(v1), from_mut::<[Limb]>(v3));
        // SAFETY: disjoint complete inputs; each difference replaces its second input.
        unsafe {
            SsaRing::add_sub(v0, d1, d1.cast::<Limb>(), mod_bits, kernel);
            SsaRing::add_sub(v2, d3, d3.cast::<Limb>(), mod_bits, kernel);
        }
    }
    // SAFETY: disjoint pair sums; 0 < 3n/2 < 2n is a reduced exponent.
    unsafe {
        if EVEN_TAIL {
            let even_output = from_mut::<[Limb]>(v2);
            SsaRing::add_sub(
                v0,
                even_output,
                even_output.cast::<Limb>(),
                mod_bits,
                kernel,
            );
        } else {
            SsaRing::add_in_place(v0, v2, mod_bits);
        }
        SsaRing::shift_from(staging, v3, inv_i, mod_bits);
        if ODD_TAIL {
            SsaRing::add_sub(
                v1,
                from_mut::<[Limb]>(v3),
                staging.as_ptr(),
                mod_bits,
                kernel,
            );
        } else {
            SsaRing::add_in_place(v1, staging, mod_bits);
        }
    }
}
