//! Validated `Copy` FFT dimensions and checked `Option<usize>` workspace sizing.

#![expect(
    unsafe_code,
    reason = "Admitted transform powers and positive coefficient widths bound worker rounding and validated period construction"
)]

use core::{
    num::NonZeroUsize,
    ops::{Deref, Div},
};

use core_anafis::LIMB_BITS;

use super::{
    Geometry, InverseTwist, MulDispatch, PointwiseMulPlan, PointwiseSquarePlan,
    ReconstructionBlocks, SsaOperation, SsaPointwise, SsaRing,
};

/// Depth at which the cost model stops expanding nested rings and prices the
/// remaining product with the basecase estimate.
pub const MAX_COST_RECURSION_DEPTH: u32 = 6;

/// Positive whole-bit and half-bit periods of an admitted Fermat ring.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RingPeriods {
    pub whole: NonZeroUsize,
    pub half: NonZeroUsize,
}

/// Read-only dimensions exposed by a constructed FFT plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FftGeometry {
    pub modulus_bits: usize,
    pub transform_len: usize,
    pub chunk_bits: NonZeroUsize,
    pub inner_bits: usize,
    /// `2*inner_bits` and `4*inner_bits`, validated at plan construction.
    pub periods: RingPeriods,
    pub inner_cl: NonZeroUsize,
    /// Pre-twist step in half-bit units: `2 * inner_bits / transform_len`.
    /// Also the whole-bit transform root shift: `omega = theta^2`.
    pub twist_step_half: usize,
    pub mat_limbs: NonZeroUsize,
    pub recon_len: usize,
}

/// Validated parameter set for one recursive Fermat-ring FFT level.
///
/// Purely `Copy` and stack-allocated: zero heap allocations, zero reference
/// counting, and all workspace calculations return `Option<usize>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FftPlan {
    geometry: FftGeometry,
}

impl Deref for FftPlan {
    type Target = FftGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl FftPlan {
    /// Builds the validated plan selected by the cost model for `operation`,
    /// or `None` when matrix or period dimensions overflow `usize`.
    pub fn try_new<D: MulDispatch>(modulus_bits: usize, operation: SsaOperation) -> Option<Self> {
        let geometry = Geometry::best_for_operation::<D>(modulus_bits, operation);
        Self::from_geometry(modulus_bits, &geometry)
    }

    /// Builds the multiplication-optimal plan (`2F + I + KP`).
    pub fn new<D: MulDispatch>(modulus_bits: usize) -> Option<Self> {
        Self::try_new::<D>(modulus_bits, SsaOperation::Multiply)
    }

    /// Builds the square-optimal plan (`F + I + KS`).
    pub fn new_for_square<D: MulDispatch>(modulus_bits: usize) -> Option<Self> {
        Self::try_new::<D>(modulus_bits, SsaOperation::Square)
    }

    /// Builds the shared-product-optimal plan (`3F + 2I + 2KP`).
    pub fn new_for_pair<D: MulDispatch>(modulus_bits: usize) -> Option<Self> {
        Self::try_new::<D>(modulus_bits, SsaOperation::Pair)
    }

    /// The inverse twiddle and `1 / transform_len` scaling implied by this geometry.
    #[must_use]
    pub const fn inverse_twist(self) -> InverseTwist {
        #[expect(
            clippy::as_conversions,
            reason = "the trailing-zero count is at most 64 and fits both SSA pointer widths"
        )]
        let transform_log = self.geometry.transform_len.trailing_zeros() as usize;
        InverseTwist {
            inner_bits: self.geometry.inner_bits,
            transform_log,
            twist_step_half: self.geometry.twist_step_half,
        }
    }

    /// Scratch for the path an unforced sequential multiplication takes at this ring width.
    pub fn required_mul_scratch<D: MulDispatch>(self) -> Option<usize> {
        if self.modulus_bits <= D::SSA_BASE_MODULUS_BITS {
            SsaPointwise::fermat_basecase_scratch_len::<D>(self.modulus_bits)
        } else {
            self.transform_mul_scratch::<D>(1)
        }
    }

    /// Scratch for a product transform at `parallelism` workers.
    pub fn transform_mul_scratch<D: MulDispatch>(self, parallelism: usize) -> Option<usize> {
        let pointwise = PointwiseMulPlan::try_new::<D>(self.inner_bits)?;
        self.transform_mul_scratch_with_pointwise(parallelism, pointwise.scratch_len)
    }

    /// Sizes a multiplication transform from its precomputed pointwise leaf arena.
    pub fn transform_mul_scratch_with_pointwise(
        self,
        parallelism: usize,
        leaf_scratch: NonZeroUsize,
    ) -> Option<usize> {
        let slot_count = self.parallel_slots(parallelism);
        let matrix = self.mat_limbs.get().checked_mul(2)?;
        let twiddle = self
            .inner_cl
            .get()
            .checked_mul(slot_count)?
            .checked_mul(2)?;
        let forward = matrix.checked_add(twiddle)?;
        let pointwise =
            matrix.checked_add(self.pointwise_scratch_with_leaf(parallelism, leaf_scratch)?)?;
        let reconstruct = self
            .mat_limbs
            .get()
            .checked_add(twiddle >> 1)?
            .checked_add(self.reconstruction_scratch(parallelism)?)?;
        Some(forward.max(pointwise).max(reconstruct))
    }

    /// Scratch for a two-by-one product transform at `parallelism` workers.
    pub fn transform_mul_two_by_one_scratch<D: MulDispatch>(
        self,
        parallelism: usize,
    ) -> Option<usize> {
        let pointwise = PointwiseMulPlan::try_new::<D>(self.inner_bits)?;
        let slot_count = self.parallel_slots(parallelism);
        let matrix = self.mat_limbs.get().checked_mul(3)?;
        let twiddle = self
            .inner_cl
            .get()
            .checked_mul(slot_count)?
            .checked_mul(2)?;
        let forward = matrix.checked_add(twiddle)?;
        let pointwise_need = matrix
            .checked_add(self.pointwise_scratch_with_leaf(parallelism, pointwise.scratch_len)?)?;
        let recon = self.reconstruction_scratch(parallelism)?;
        let reconstruct = if parallelism > 1 {
            self.mat_limbs
                .get()
                .checked_mul(2)?
                .checked_add(twiddle)?
                .checked_add(recon.checked_mul(2)?)?
        } else {
            self.mat_limbs
                .get()
                .checked_mul(2)?
                .checked_add(twiddle >> 1)?
                .checked_add(recon)?
        };
        Some(forward.max(pointwise_need).max(reconstruct))
    }

    /// Scratch for the path an unforced sequential square takes at this ring width.
    pub fn required_sqr_scratch<D: MulDispatch>(self) -> Option<usize> {
        if self.modulus_bits <= D::SSA_BASE_MODULUS_BITS {
            PointwiseSquarePlan::try_new::<D>(self.modulus_bits).map(|plan| plan.scratch_len.get())
        } else {
            self.transform_sqr_scratch::<D>(1)
        }
    }

    /// Scratch for a square transform at `parallelism` workers.
    pub fn transform_sqr_scratch<D: MulDispatch>(self, parallelism: usize) -> Option<usize> {
        let pointwise = PointwiseSquarePlan::try_new::<D>(self.inner_bits)?;
        self.transform_sqr_scratch_with_pointwise(parallelism, pointwise.scratch_len)
    }

    /// Sizes a square transform from its precomputed pointwise leaf arena.
    pub fn transform_sqr_scratch_with_pointwise(
        self,
        parallelism: usize,
        leaf_scratch: NonZeroUsize,
    ) -> Option<usize> {
        let slot_count = self.parallel_slots(parallelism);
        let twiddle = self.inner_cl.get().checked_mul(slot_count)?;
        let recon_tail = twiddle.checked_add(self.reconstruction_scratch(parallelism)?)?;
        let pointwise_tail = self.pointwise_scratch_with_leaf(parallelism, leaf_scratch)?;
        self.mat_limbs
            .get()
            .checked_add(recon_tail.max(pointwise_tail))
    }

    /// Applies the executor leaf count to a single coefficient arena width.
    pub fn pointwise_scratch_with_leaf(
        self,
        parallelism: usize,
        leaf_scratch: NonZeroUsize,
    ) -> Option<usize> {
        leaf_scratch
            .get()
            .checked_mul(self.pointwise_leaf_count(parallelism).get())
    }

    /// Bounds an executor hint by the number of independent coefficients.
    pub const fn pointwise_parallelism_budget(transform_len: usize, requested: usize) -> usize {
        let request = if requested == 0 { 1 } else { requested };
        let bounded = if request > transform_len {
            transform_len
        } else {
            request
        };
        if bounded == 0 { 1 } else { bounded }
    }

    /// Admits the power-of-two leaf budget for this complete transform.
    pub fn pointwise_leaf_count(self, requested: usize) -> NonZeroUsize {
        if requested <= 1 {
            return NonZeroUsize::MIN;
        }
        let len = self.geometry.transform_len;
        // SAFETY: constructed geometries have power-of-two len >= 2 and requested >= 2.
        let workers = unsafe { NonZeroUsize::new_unchecked(len.min(requested)) };
        let quotient = len.div(workers);
        // SAFETY: workers <= len proves quotient >= 1 and ceil(len/workers) <= len.
        let leaf_len = unsafe {
            NonZeroUsize::new_unchecked(quotient.unchecked_add(usize::from(len % workers != 0)))
        };
        // SAFETY: 1 <= leaf_len <= len, so log2(leaf_len) <= log2(len) < usize::BITS.
        unsafe { NonZeroUsize::new_unchecked(len.unchecked_shr(leaf_len.ilog2())) }
    }

    /// Returns the per-operand twiddle-slot budget (at least 2, power of two).
    pub const fn parallel_slots(self, parallelism: usize) -> usize {
        let budget = Self::pointwise_parallelism_budget(self.geometry.transform_len, parallelism);
        if self.geometry.transform_len <= 1 {
            return budget;
        }
        let target = if budget < 2 { 2 } else { budget };
        // SAFETY: 2 <= target <= transform_len (a power of two in usize).
        unsafe {
            let log = usize::BITS.unchecked_sub(target.unchecked_sub(1).leading_zeros());
            1_usize.unchecked_shl(log)
        }
    }

    /// Sizes serial reconstruction or disjoint parallel blocks and carry merging.
    pub fn reconstruction_scratch(self, parallelism: usize) -> Option<usize> {
        let Some(blocks) = ReconstructionBlocks::new(
            self.transform_len,
            self.transform_len,
            self.chunk_bits,
            self.inner_bits,
            parallelism,
        ) else {
            return Some(self.recon_len);
        };
        let outer = SsaRing::coeff_limbs(self.modulus_bits).get();
        let block_need = outer
            .checked_add(self.inner_cl.get())?
            .checked_add(1)?
            .checked_add(blocks.scratch_len()?)?;
        Some(block_need.max(self.recon_len))
    }

    /// Expands a validated geometry into a checked plan, returning `None` on overflow.
    fn from_geometry(modulus_bits: usize, geometry: &Geometry) -> Option<Self> {
        let cl = SsaRing::coeff_limbs(modulus_bits);
        let inner_cl = SsaRing::coeff_limbs(geometry.inner_bits);
        let half = geometry.inner_bits.checked_mul(4)?;
        // SAFETY: geometry supplies inner_bits >= LIMB_BITS > 0.
        let periods = unsafe {
            RingPeriods {
                whole: NonZeroUsize::new_unchecked(half >> 1),
                half: NonZeroUsize::new_unchecked(half),
            }
        };
        let mat_limbs = NonZeroUsize::new(geometry.transform_len.checked_mul(inner_cl.get())?)?;
        let recon_len = geometry
            .transform_len
            .checked_sub(1)?
            .checked_mul(geometry.chunk_bits.get())?
            .div_euclid(LIMB_BITS)
            .checked_add(inner_cl.get())?
            .checked_add(1)?
            .max(cl.get());
        Some(Self {
            geometry: FftGeometry {
                modulus_bits,
                transform_len: geometry.transform_len,
                chunk_bits: geometry.chunk_bits,
                inner_bits: geometry.inner_bits,
                periods,
                inner_cl,
                twist_step_half: geometry.twist_step_half,
                mat_limbs,
                recon_len,
            },
        })
    }
}
