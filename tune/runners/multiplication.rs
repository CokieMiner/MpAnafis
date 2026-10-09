//! Forced multiplication runners with shape-bound calls and reusable scratch.

#[cfg(not(target_pointer_width = "16"))]
use core::num::NonZeroUsize;

use core_anafis::Limb;
#[cfg(all(feature = "rayon", not(target_pointer_width = "16")))]
use core_anafis::{Budgeted, Executor};
use mp_anafis_kernels::{
    Karatsuba, MulDispatch, Schoolbook, ScratchBuffer, TierCeiling, Toom3, Toom4, Toom6, Toom8,
};
#[cfg(not(target_pointer_width = "16"))]
use mp_anafis_kernels::{Ssa, SsaMultiplicationPlan, TransformChoice};
#[cfg(not(target_pointer_width = "16"))]
use ntt_anafis::MulPlan;

use super::TuneDispatch;
#[cfg(not(target_pointer_width = "16"))]
use super::{TuneNtt, with_budgeted_executor};

/// Root multiplication tier measured by [`MultiplicationRunner`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MultiplicationAlgorithm {
    /// Configured production dispatcher (`TuneDispatch`).
    Production,
    /// Quadratic schoolbook multiplication.
    Schoolbook,
    /// One forced Karatsuba level with normal child dispatch.
    Karatsuba,
    /// One forced Toom-Cook 3 level with normal child dispatch.
    ToomCook3,
    /// One forced Toom-Cook 4 level with normal child dispatch.
    ToomCook4,
    /// One forced Toom-Cook 6/6.5 level with normal child dispatch.
    ToomCook6,
    /// One forced Toom-Cook 8.5 level with normal child dispatch.
    ToomCook85,
    /// Exact multi-prime CRT NTT via `ntt_anafis`.
    #[cfg(not(target_pointer_width = "16"))]
    Ntt,
    /// Schönhage-Strassen multiplication using production planning.
    #[cfg(not(target_pointer_width = "16"))]
    SsaProduction,
}

/// Borrowed, shape-validated multiplication call used inside timed loops.
#[derive(Debug)]
pub struct PreparedMultiplication<'runner, 'buffers> {
    runner: &'runner mut MultiplicationRunner,
    dst: &'buffers mut [Limb],
    a: &'buffers [Limb],
    b: &'buffers [Limb],
}

/// Retained algorithm, operand widths, and scratch for multiplication comparisons.
#[derive(Debug)]
pub struct MultiplicationRunner {
    algorithm: MultiplicationAlgorithm,
    len_a: usize,
    len_b: usize,
    destination_len: usize,
    #[cfg(not(target_pointer_width = "16"))]
    executor_parallelism: NonZeroUsize,
    scratch: ScratchBuffer,
}

impl MultiplicationRunner {
    /// Allocates the selected algorithm's scratch for the operand widths.
    ///
    /// # Panics
    ///
    /// Panics if either operand width is zero, their sum overflows `usize`, or
    /// the selected transform cannot represent the requested product width.
    #[must_use]
    pub fn new(algorithm: MultiplicationAlgorithm, len_a: usize, len_b: usize) -> Self {
        assert!(
            len_a != 0 && len_b != 0,
            "multiplication tuner operands must be nonzero-width"
        );
        let destination_len = len_a
            .checked_add(len_b)
            .expect("multiplication tuner product width overflows usize");
        #[cfg(not(target_pointer_width = "16"))]
        if algorithm == MultiplicationAlgorithm::Ntt {
            assert!(
                MulPlan::new(len_a, len_b).is_some(),
                "NTT cannot represent the requested tuning shape"
            );
        } else if algorithm == MultiplicationAlgorithm::SsaProduction {
            assert!(
                Ssa::admits_mul::<TuneDispatch>(len_a, len_b),
                "SSA cannot represent the requested tuning shape"
            );
        }
        #[cfg(all(feature = "rayon", not(target_pointer_width = "16")))]
        let executor_parallelism = if matches!(
            algorithm,
            MultiplicationAlgorithm::Production | MultiplicationAlgorithm::SsaProduction
        ) {
            Budgeted::resolve(Executor::budget)
        } else {
            NonZeroUsize::MIN
        };
        #[cfg(all(not(feature = "rayon"), not(target_pointer_width = "16")))]
        let executor_parallelism = NonZeroUsize::MIN;
        let scratch_len = match algorithm {
            MultiplicationAlgorithm::Production => {
                TuneDispatch::mul_scratch_len_default(len_a, len_b, TierCeiling::Full)
                    .expect("production scratch width fits usize")
            }
            MultiplicationAlgorithm::Schoolbook => 0,
            MultiplicationAlgorithm::Karatsuba => {
                Karatsuba::mul_scratch_len::<TuneDispatch>(len_a, len_b)
                    .expect("karatsuba scratch width fits usize")
            }
            MultiplicationAlgorithm::ToomCook3 => {
                Toom3::mul_scratch_len::<TuneDispatch>(len_a, len_b)
                    .expect("toom3 scratch width fits usize")
            }
            MultiplicationAlgorithm::ToomCook4 => {
                Toom4::mul_scratch_len::<TuneDispatch>(len_a, len_b)
                    .expect("toom4 scratch width fits usize")
            }
            MultiplicationAlgorithm::ToomCook6 => {
                Toom6::mul_scratch_len::<TuneDispatch>(len_a, len_b)
                    .expect("toom6 scratch width fits usize")
            }
            MultiplicationAlgorithm::ToomCook85 => {
                Toom8::mul_scratch_len::<TuneDispatch>(len_a, len_b)
                    .expect("toom8 scratch width fits usize")
            }
            #[cfg(not(target_pointer_width = "16"))]
            MultiplicationAlgorithm::Ntt => {
                TuneNtt::mul_scratch_len(len_a, len_b).expect("ntt scratch width fits usize")
            }
            #[cfg(not(target_pointer_width = "16"))]
            MultiplicationAlgorithm::SsaProduction => Ssa::mul_scratch_len_for_parallelism::<
                TuneDispatch,
            >(
                len_a, len_b, executor_parallelism.get()
            )
            .expect("ssa scratch width fits usize"),
        };
        let mut scratch = ScratchBuffer::acquire(scratch_len);
        scratch.resize(scratch_len, 0);
        Self {
            algorithm,
            len_a,
            len_b,
            destination_len,
            #[cfg(not(target_pointer_width = "16"))]
            executor_parallelism,
            scratch,
        }
    }

    /// Prepares an exact borrowed call for repeated runs with reusable scratch.
    ///
    /// # Panics
    ///
    /// Panics if an operand or destination width differs from construction.
    pub fn prepare<'runner, 'buffers>(
        &'runner mut self,
        dst: &'buffers mut [Limb],
        a: &'buffers [Limb],
        b: &'buffers [Limb],
    ) -> PreparedMultiplication<'runner, 'buffers> {
        assert_eq!(a.len(), self.len_a, "left tuner operand width changed");
        assert_eq!(b.len(), self.len_b, "right tuner operand width changed");
        assert_eq!(
            dst.len(),
            self.destination_len,
            "tuner destination width changed"
        );
        PreparedMultiplication {
            runner: self,
            dst,
            a,
            b,
        }
    }

    /// Prepares and executes one multiplication call.
    pub fn run(&mut self, dst: &mut [Limb], a: &[Limb], b: &[Limb]) {
        let mut prepared = self.prepare(dst, a, b);
        prepared.run();
    }
}

impl PreparedMultiplication<'_, '_> {
    /// Executes the prepared multiplication with retained operands and scratch.
    #[expect(
        unsafe_code,
        reason = "Prepared calls establish exact destination width, scratch capacity, and executor contracts for SSA execution"
    )]
    #[inline]
    pub fn run(&mut self) {
        let runner = &mut *self.runner;
        match runner.algorithm {
            MultiplicationAlgorithm::Production => {
                TuneDispatch::mul(
                    self.dst,
                    self.a,
                    self.b,
                    &mut runner.scratch,
                    TierCeiling::Full,
                );
            }
            MultiplicationAlgorithm::Schoolbook => Schoolbook::mul(self.dst, self.a, self.b),
            MultiplicationAlgorithm::Karatsuba => {
                Karatsuba::mul::<TuneDispatch>(self.dst, self.a, self.b, &mut runner.scratch);
            }
            MultiplicationAlgorithm::ToomCook3 => {
                Toom3::mul::<TuneDispatch>(self.dst, self.a, self.b, &mut runner.scratch);
            }
            MultiplicationAlgorithm::ToomCook4 => {
                Toom4::mul::<TuneDispatch>(self.dst, self.a, self.b, &mut runner.scratch);
            }
            MultiplicationAlgorithm::ToomCook6 => {
                Toom6::mul::<TuneDispatch>(self.dst, self.a, self.b, &mut runner.scratch);
            }
            MultiplicationAlgorithm::ToomCook85 => {
                Toom8::mul::<TuneDispatch>(self.dst, self.a, self.b, &mut runner.scratch);
            }
            #[cfg(not(target_pointer_width = "16"))]
            MultiplicationAlgorithm::Ntt => {
                let computed = TuneNtt::mul(self.dst, self.a, self.b, &mut runner.scratch);
                debug_assert!(computed, "validated NTT product plan must run");
            }
            #[cfg(not(target_pointer_width = "16"))]
            MultiplicationAlgorithm::SsaProduction => {
                let parallelism = runner.executor_parallelism;
                let plan = SsaMultiplicationPlan::try_new::<TuneDispatch>(
                    self.a,
                    self.b,
                    TransformChoice::PLANNED,
                    parallelism,
                )
                .expect("validated SSA tuning shape must produce a product plan");
                if runner.scratch.len() < plan.scratch_len() {
                    runner.scratch.reset_with_capacity(plan.scratch_len());
                    runner.scratch.resize(plan.scratch_len(), 0);
                }
                with_budgeted_executor(parallelism, |executor| {
                    // SAFETY: `plan` matches validated operands, destination, scratch, and budget.
                    unsafe {
                        plan.run_with_scratch::<TuneDispatch, _>(
                            self.dst,
                            &mut runner.scratch,
                            executor,
                        );
                    }
                });
            }
        }
    }
}
