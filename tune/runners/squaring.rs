//! Forced squaring runners with shape-bound calls and reusable scratch.

#[cfg(not(target_pointer_width = "16"))]
use core::num::NonZeroUsize;

use core_anafis::Limb;
#[cfg(all(feature = "rayon", not(target_pointer_width = "16")))]
use core_anafis::{Budgeted, Executor};
use mp_anafis_kernels::{
    Karatsuba, MulDispatch, Schoolbook, ScratchBuffer, TierCeiling, Toom3, Toom4, Toom6, Toom8,
};
#[cfg(not(target_pointer_width = "16"))]
use mp_anafis_kernels::{Ssa, SsaSquaringPlan, TransformChoice};
#[cfg(not(target_pointer_width = "16"))]
use ntt_anafis::MulPlan;

use super::TuneDispatch;
#[cfg(not(target_pointer_width = "16"))]
use super::{TuneNtt, with_budgeted_executor};

/// Root squaring tier measured by [`SquaringRunner`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SquaringAlgorithm {
    /// Configured production dispatcher (`TuneDispatch`).
    Production,
    /// Quadratic schoolbook squaring.
    Schoolbook,
    /// One forced Karatsuba square level with normal child dispatch.
    Karatsuba,
    /// One forced Toom-Cook 3 square level with normal child dispatch.
    ToomCook3,
    /// One forced Toom-Cook 4 square level with normal child dispatch.
    ToomCook4,
    /// One forced Toom-Cook 6 square level with normal child dispatch.
    ToomCook6,
    /// One forced Toom-Cook 8/8.5 square level with normal child dispatch.
    ToomCook85,
    /// Exact multi-prime CRT NTT via `ntt_anafis`.
    #[cfg(not(target_pointer_width = "16"))]
    Ntt,
    /// Schönhage-Strassen squaring with a forced transform geometry.
    #[cfg(not(target_pointer_width = "16"))]
    SsaForced,
    /// Single full-width Fermat square, measured independently of CRT squares.
    #[cfg(not(target_pointer_width = "16"))]
    SsaDirectFermat,
    /// Schönhage-Strassen squaring using production planning.
    #[cfg(not(target_pointer_width = "16"))]
    SsaProduction,
}

/// Borrowed, shape-validated squaring call used inside timed loops.
#[derive(Debug)]
pub struct PreparedSquaring<'runner, 'buffers> {
    runner: &'runner mut SquaringRunner,
    dst: &'buffers mut [Limb],
    a: &'buffers [Limb],
    kernel: PreparedSquareKernel<'buffers>,
}

#[cfg(target_pointer_width = "16")]
type PreparedSquareKernel<'buffers> = SquaringAlgorithm;

#[cfg(not(target_pointer_width = "16"))]
#[derive(Debug)]
enum PreparedSquareKernel<'buffers> {
    Production,
    Schoolbook,
    Karatsuba,
    ToomCook3,
    ToomCook4,
    ToomCook6,
    ToomCook85,
    Ntt,
    Ssa(SsaSquaringPlan<'buffers>),
    SsaProduction(TransformChoice),
}

/// Retained algorithm, operand width, and scratch for squaring comparisons.
#[derive(Debug)]
pub struct SquaringRunner {
    algorithm: SquaringAlgorithm,
    len: usize,
    destination_len: usize,
    #[cfg(not(target_pointer_width = "16"))]
    executor_parallelism: NonZeroUsize,
    scratch: ScratchBuffer,
}

impl SquaringRunner {
    /// Allocates the selected algorithm's scratch for the operand width.
    ///
    /// # Panics
    ///
    /// Panics if the operand width is zero, doubling it overflows `usize`, or
    /// the selected transform cannot represent the requested square width.
    #[must_use]
    pub fn new(algorithm: SquaringAlgorithm, len: usize) -> Self {
        assert!(len != 0, "squaring tuner operand must be nonzero-width");
        let destination_len = len
            .checked_mul(2)
            .expect("squaring tuner product width overflows usize");
        #[cfg(not(target_pointer_width = "16"))]
        match algorithm {
            SquaringAlgorithm::Ntt => {
                assert!(
                    MulPlan::new(len, len).is_some(),
                    "NTT cannot represent the requested tuning width"
                );
            }
            SquaringAlgorithm::SsaForced
            | SquaringAlgorithm::SsaDirectFermat
            | SquaringAlgorithm::SsaProduction => {
                assert!(
                    Ssa::admits_sqr::<TuneDispatch>(len),
                    "SSA cannot represent the requested tuning width"
                );
            }
            SquaringAlgorithm::Production
            | SquaringAlgorithm::Schoolbook
            | SquaringAlgorithm::Karatsuba
            | SquaringAlgorithm::ToomCook3
            | SquaringAlgorithm::ToomCook4
            | SquaringAlgorithm::ToomCook6
            | SquaringAlgorithm::ToomCook85 => {}
        }
        #[cfg(all(feature = "rayon", not(target_pointer_width = "16")))]
        let executor_parallelism = match algorithm {
            SquaringAlgorithm::Production
            | SquaringAlgorithm::SsaForced
            | SquaringAlgorithm::SsaDirectFermat
            | SquaringAlgorithm::SsaProduction => Budgeted::resolve(Executor::budget),
            SquaringAlgorithm::Schoolbook
            | SquaringAlgorithm::Karatsuba
            | SquaringAlgorithm::ToomCook3
            | SquaringAlgorithm::ToomCook4
            | SquaringAlgorithm::ToomCook6
            | SquaringAlgorithm::ToomCook85
            | SquaringAlgorithm::Ntt => NonZeroUsize::MIN,
        };
        #[cfg(all(not(feature = "rayon"), not(target_pointer_width = "16")))]
        let executor_parallelism = NonZeroUsize::MIN;
        let scratch_len = match algorithm {
            SquaringAlgorithm::Production => {
                TuneDispatch::sqr_scratch_len_default(len, TierCeiling::Full)
                    .expect("production square scratch fits usize")
            }
            SquaringAlgorithm::Schoolbook => 0,
            SquaringAlgorithm::Karatsuba => Karatsuba::sqr_scratch_len::<TuneDispatch>(len)
                .expect("karatsuba square scratch fits usize"),
            SquaringAlgorithm::ToomCook3 => Toom3::sqr_scratch_len::<TuneDispatch>(len)
                .expect("toom3 square scratch fits usize"),
            SquaringAlgorithm::ToomCook4 => Toom4::sqr_scratch_len::<TuneDispatch>(len)
                .expect("toom4 square scratch fits usize"),
            SquaringAlgorithm::ToomCook6 => Toom6::sqr_scratch_len::<TuneDispatch>(len)
                .expect("toom6 square scratch fits usize"),
            SquaringAlgorithm::ToomCook85 => Toom8::sqr_scratch_len::<TuneDispatch>(len)
                .expect("toom8 square scratch fits usize"),
            #[cfg(not(target_pointer_width = "16"))]
            SquaringAlgorithm::Ntt => {
                TuneNtt::sqr_scratch_len(len).expect("ntt square scratch fits usize")
            }
            #[cfg(not(target_pointer_width = "16"))]
            SquaringAlgorithm::SsaForced
            | SquaringAlgorithm::SsaDirectFermat
            | SquaringAlgorithm::SsaProduction => Ssa::sqr_scratch_len_for_parallelism::<
                TuneDispatch,
            >(len, executor_parallelism.get())
            .expect("ssa square scratch fits usize"),
        };
        let mut scratch = ScratchBuffer::acquire(scratch_len);
        scratch.resize(scratch_len, 0);
        Self {
            algorithm,
            len,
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
    /// Panics if an operand or destination width differs from construction, or
    /// an SSA plan cannot be prepared from the supplied operand.
    pub fn prepare<'runner, 'buffers>(
        &'runner mut self,
        dst: &'buffers mut [Limb],
        a: &'buffers [Limb],
    ) -> PreparedSquaring<'runner, 'buffers> {
        assert_eq!(a.len(), self.len, "tuner operand width changed");
        assert_eq!(
            dst.len(),
            self.destination_len,
            "tuner destination width changed"
        );
        let kernel = match self.algorithm {
            SquaringAlgorithm::Production => PreparedSquareKernel::Production,
            SquaringAlgorithm::Schoolbook => PreparedSquareKernel::Schoolbook,
            SquaringAlgorithm::Karatsuba => PreparedSquareKernel::Karatsuba,
            SquaringAlgorithm::ToomCook3 => PreparedSquareKernel::ToomCook3,
            SquaringAlgorithm::ToomCook4 => PreparedSquareKernel::ToomCook4,
            SquaringAlgorithm::ToomCook6 => PreparedSquareKernel::ToomCook6,
            SquaringAlgorithm::ToomCook85 => PreparedSquareKernel::ToomCook85,
            #[cfg(not(target_pointer_width = "16"))]
            SquaringAlgorithm::Ntt => PreparedSquareKernel::Ntt,
            #[cfg(not(target_pointer_width = "16"))]
            SquaringAlgorithm::SsaProduction => {
                PreparedSquareKernel::SsaProduction(TransformChoice::PLANNED)
            }
            #[cfg(not(target_pointer_width = "16"))]
            SquaringAlgorithm::SsaForced | SquaringAlgorithm::SsaDirectFermat => {
                let choice = if matches!(self.algorithm, SquaringAlgorithm::SsaDirectFermat) {
                    TransformChoice::FORCED_DIRECT_FERMAT
                } else {
                    TransformChoice::FORCED
                };
                let plan = SsaSquaringPlan::try_new::<TuneDispatch>(
                    a,
                    choice,
                    self.executor_parallelism.get(),
                )
                .expect("validated SSA tuning shape must produce a square plan");
                if self.scratch.len() < plan.scratch_len() {
                    self.scratch.reset_with_capacity(plan.scratch_len());
                    self.scratch.resize(plan.scratch_len(), 0);
                }
                PreparedSquareKernel::Ssa(plan)
            }
        };
        PreparedSquaring {
            runner: self,
            dst,
            a,
            kernel,
        }
    }

    /// Prepares and executes one squaring call.
    pub fn run(&mut self, dst: &mut [Limb], a: &[Limb]) {
        let mut prepared = self.prepare(dst, a);
        prepared.run();
    }
}

impl PreparedSquaring<'_, '_> {
    /// Executes the prepared square with retained operands and scratch.
    #[expect(
        unsafe_code,
        reason = "Preparation binds an exact square width and sufficient scratch to immutable input and exclusive output borrows"
    )]
    #[inline]
    pub fn run(&mut self) {
        // SAFETY: prepare proves `dst.len() == 2 * a.len()` and sizes scratch.
        unsafe {
            self.runner.run_kernel(self.dst, self.a, &self.kernel);
        }
    }
}

impl SquaringRunner {
    #[expect(
        unsafe_code,
        reason = "Prepared calls establish buffer, scratch, and executor contracts required by SSA execution"
    )]
    unsafe fn run_kernel(
        &mut self,
        dst: &mut [Limb],
        a: &[Limb],
        kernel: &PreparedSquareKernel<'_>,
    ) {
        match kernel {
            PreparedSquareKernel::Production => {
                TuneDispatch::sqr(dst, a, &mut self.scratch, TierCeiling::Full);
            }
            PreparedSquareKernel::Schoolbook => Schoolbook::sqr(dst, a),
            PreparedSquareKernel::Karatsuba => {
                Karatsuba::sqr::<TuneDispatch>(dst, a, &mut self.scratch);
            }
            PreparedSquareKernel::ToomCook3 => {
                Toom3::sqr::<TuneDispatch>(dst, a, &mut self.scratch);
            }
            PreparedSquareKernel::ToomCook4 => {
                Toom4::sqr::<TuneDispatch>(dst, a, &mut self.scratch);
            }
            PreparedSquareKernel::ToomCook6 => {
                Toom6::sqr::<TuneDispatch>(dst, a, &mut self.scratch);
            }
            PreparedSquareKernel::ToomCook85 => {
                Toom8::sqr::<TuneDispatch>(dst, a, &mut self.scratch);
            }
            #[cfg(not(target_pointer_width = "16"))]
            PreparedSquareKernel::Ntt => {
                let computed = TuneNtt::sqr(dst, a, &mut self.scratch);
                debug_assert!(computed, "validated NTT square plan must run");
            }
            #[cfg(not(target_pointer_width = "16"))]
            PreparedSquareKernel::Ssa(plan) => {
                let parallelism = self.executor_parallelism;
                with_budgeted_executor(parallelism, |executor| {
                    // SAFETY: `prepare` validated exact destination, plan, and scratch capacity.
                    unsafe {
                        plan.run_with_scratch::<TuneDispatch, _>(dst, &mut self.scratch, executor);
                    }
                });
            }
            #[cfg(not(target_pointer_width = "16"))]
            PreparedSquareKernel::SsaProduction(choice) => {
                let parallelism = self.executor_parallelism;
                let plan = SsaSquaringPlan::try_new::<TuneDispatch>(a, *choice, parallelism.get())
                    .expect("validated SSA square shape must produce a plan");
                if self.scratch.len() < plan.scratch_len() {
                    self.scratch.reset_with_capacity(plan.scratch_len());
                    self.scratch.resize(plan.scratch_len(), 0);
                }
                with_budgeted_executor(parallelism, |executor| {
                    // SAFETY: `plan` matches validated operand, destination, scratch, and budget.
                    unsafe {
                        plan.run_with_scratch::<TuneDispatch, _>(dst, &mut self.scratch, executor);
                    }
                });
            }
        }
    }
}
