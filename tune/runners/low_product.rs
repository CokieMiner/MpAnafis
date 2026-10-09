//! Low-product multiplication runners for crossover measurement.

#![expect(
    unsafe_code,
    reason = "Preparation binds initialized operand prefixes, disjoint writable output, and the selected kernel's complete scratch layout"
)]

use core::{
    num::NonZeroUsize,
    ptr::{copy_nonoverlapping, eq},
};

use core_anafis::Limb;
#[cfg(feature = "rayon")]
use core_anafis::{Budgeted, Executor};
use mp_anafis_kernels::{LowProduct, MulDispatch, MulScratch, Schoolbook, TierCeiling};

use super::{TuneDispatch, with_budgeted_executor};

/// Root low-product algorithm measured by [`LowProductRunner`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum LowProductAlgorithm {
    /// Triangular schoolbook basecase low product.
    Schoolbook,
    /// One Mulders root split with the production crossover for its children.
    Mulders,
    /// Full multiplication truncated to the low `len` limbs.
    Full,
}

/// Borrowed, shape-validated low-product call used inside timed loops.
#[derive(Debug)]
pub struct PreparedLowProduct<'runner, 'buffers> {
    scratch: &'runner mut [Limb],
    dst: &'buffers mut [Limb],
    a: &'buffers [Limb],
    b: &'buffers [Limb],
    kernel: LowProductKernel,
    parallelism: NonZeroUsize,
}

/// Retained algorithm, operand width, and scratch for low-product comparisons.
#[derive(Debug)]
pub struct LowProductRunner {
    schedule: LowProductSchedule,
    len: usize,
    scratch: MulScratch,
    parallelism: NonZeroUsize,
}

#[derive(Clone, Copy, Debug)]
enum LowProductSchedule {
    Schoolbook,
    Mulders { small_len: usize },
    Full { product_len: usize },
}

#[derive(Clone, Copy, Debug)]
enum LowProductKernel {
    Schoolbook,
    Mulders { small_len: usize },
    Product { product_len: usize },
    Square { product_len: usize },
}

impl LowProductRunner {
    /// Allocates the selected algorithm's scratch for the operand width.
    ///
    /// # Panics
    ///
    /// Panics if `len` is zero or scratch sizing overflows `usize`.
    #[must_use]
    pub fn new(algorithm: LowProductAlgorithm, len: usize) -> Self {
        assert!(len != 0, "low product operand width must be nonzero");
        #[cfg(feature = "rayon")]
        let parallelism = if algorithm != LowProductAlgorithm::Schoolbook
            && (TuneDispatch::mul_is_transform(len, len) || TuneDispatch::sqr_is_transform(len))
        {
            Budgeted::resolve(Executor::budget)
        } else {
            NonZeroUsize::MIN
        };
        #[cfg(not(feature = "rayon"))]
        let parallelism = NonZeroUsize::MIN;
        let (schedule, scratch_len) = match algorithm {
            LowProductAlgorithm::Schoolbook => (LowProductSchedule::Schoolbook, 0),
            LowProductAlgorithm::Mulders if len < 4 => (LowProductSchedule::Schoolbook, 0),
            LowProductAlgorithm::Mulders => {
                let small_len = TuneDispatch::mulders_small_len::<2>(len);
                (
                    LowProductSchedule::Mulders { small_len },
                    LowProduct::mulders_scratch_len::<TuneDispatch>(
                        len,
                        small_len,
                        parallelism.get(),
                    )
                    .expect("mulders scratch width fits usize"),
                )
            }
            LowProductAlgorithm::Full => {
                let product_len = len.checked_mul(2).expect("low product width fits");
                let mul_len =
                    TuneDispatch::mul_scratch_len(len, len, TierCeiling::Full, parallelism.get())
                        .expect("full product scratch fits");
                let sqr_len =
                    TuneDispatch::sqr_scratch_len(len, TierCeiling::Full, parallelism.get())
                        .expect("full square scratch fits");
                (
                    LowProductSchedule::Full { product_len },
                    product_len
                        .checked_add(mul_len.max(sqr_len))
                        .expect("scratch width fits"),
                )
            }
        };
        let mut scratch = MulScratch::default();
        let _ = scratch.prepare(scratch_len);
        Self {
            schedule,
            len,
            scratch,
            parallelism,
        }
    }

    /// Binds the low `len` input limbs, output prefix, and preallocated scratch.
    ///
    /// # Panics
    ///
    /// Panics if an operand or destination width is smaller than the configured length.
    pub fn prepare<'runner, 'buffers>(
        &'runner mut self,
        dst: &'buffers mut [Limb],
        a: &'buffers [Limb],
        b: &'buffers [Limb],
    ) -> PreparedLowProduct<'runner, 'buffers> {
        assert!(a.len() >= self.len, "left operand too short");
        assert!(b.len() >= self.len, "right operand too short");
        assert!(dst.len() >= self.len, "destination too short");
        let (destination, _) = dst.split_at_mut(self.len);
        let (left, _) = a.split_at(self.len);
        let (right, _) = b.split_at(self.len);
        let kernel = match self.schedule {
            LowProductSchedule::Schoolbook => LowProductKernel::Schoolbook,
            LowProductSchedule::Mulders { small_len } => LowProductKernel::Mulders { small_len },
            LowProductSchedule::Full { product_len } => {
                if eq(left.as_ptr(), right.as_ptr()) {
                    LowProductKernel::Square { product_len }
                } else {
                    LowProductKernel::Product { product_len }
                }
            }
        };
        PreparedLowProduct {
            scratch: self.scratch.as_mut_slice(),
            dst: destination,
            a: left,
            b: right,
            kernel,
            parallelism: self.parallelism,
        }
    }

    /// Prepares and executes one low-product call.
    pub fn run(&mut self, dst: &mut [Limb], a: &[Limb], b: &[Limb]) {
        let mut prepared = self.prepare(dst, a, b);
        prepared.run();
    }
}

impl PreparedLowProduct<'_, '_> {
    /// Executes the prepared low product with retained operands and scratch.
    #[inline]
    pub fn run(&mut self) {
        let len = self.dst.len();
        match self.kernel {
            LowProductKernel::Schoolbook => {
                // SAFETY: preparation binds three len-limb spans with `len > 0`
                // and exclusive destination disjoint from both shared operands.
                unsafe {
                    Schoolbook::mullo_basecase_unchecked(
                        self.dst.as_mut_ptr(),
                        self.a.as_ptr(),
                        self.b.as_ptr(),
                        len,
                    );
                }
            }
            LowProductKernel::Mulders { small_len } => {
                with_budgeted_executor(self.parallelism, |executor| {
                    // SAFETY: `len >= 4` gives `0 < small_len <= len / 2` and construction
                    // sized initialized scratch for this split and executor budget.
                    unsafe {
                        LowProduct::mulders_at_split::<TuneDispatch>(
                            self.dst,
                            self.a,
                            self.b,
                            len,
                            small_len,
                            self.scratch,
                            executor,
                        );
                    }
                });
            }
            LowProductKernel::Product { product_len } => {
                // SAFETY: construction reserved `product_len = 2 * len` plus mul scratch.
                let (full_product, full_work) =
                    unsafe { self.scratch.split_at_mut_unchecked(product_len) };
                with_budgeted_executor(self.parallelism, |executor| {
                    TuneDispatch::mul_with_executor(
                        full_product,
                        self.a,
                        self.b,
                        full_work,
                        TierCeiling::Full,
                        executor,
                    );
                });
                // SAFETY: `full_product` has `2 * len` initialized limbs disjoint from `dst`.
                unsafe {
                    copy_nonoverlapping(full_product.as_ptr(), self.dst.as_mut_ptr(), len);
                }
            }
            LowProductKernel::Square { product_len } => {
                // SAFETY: construction reserved `product_len = 2 * len` plus sqr scratch.
                let (full_product, full_work) =
                    unsafe { self.scratch.split_at_mut_unchecked(product_len) };
                with_budgeted_executor(self.parallelism, |executor| {
                    TuneDispatch::sqr_with_executor(
                        full_product,
                        self.a,
                        full_work,
                        TierCeiling::Full,
                        executor,
                    );
                });
                // SAFETY: `full_product` has `2 * len` initialized limbs disjoint from `dst`.
                unsafe {
                    copy_nonoverlapping(full_product.as_ptr(), self.dst.as_mut_ptr(), len);
                }
            }
        }
    }
}
