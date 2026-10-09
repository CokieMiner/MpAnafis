//! One-shot x86-64 CPU dispatch for complete schoolbook multiplication.
//!
//! ADX+BMI2 delegates directly to [`mul_basecase_adx_bmi2`]; BMI2 uses paired
//! `mulx` rows; the baseline uses paired `mulq` rows. CPU selection occurs once
//! per complete product.

use std::sync::OnceLock;

use core_anafis::Limb;

use super::{
    X86Backend, add_mul_2_limbs_bmi2_backend, add_mul_2_limbs_vanilla_backend,
    add_mul_limbs_bmi2_backend, add_mul_limbs_vanilla_backend, mul_2_limbs_bmi2_backend,
    mul_2_limbs_vanilla_backend, mul_2x2_portable_unchecked, mul_3x3_portable_unchecked,
    mul_4x4_adx, mul_4x4_portable_unchecked, mul_8x8_adx, mul_8x8_portable_unchecked,
    mul_basecase_adx_bmi2, mul_basecase_ifma, selected_x86_backend, selected_x86_ifma,
};

type BasecaseFn = unsafe fn(*mut Limb, *const Limb, usize, *const Limb, usize);
type FixedBasecaseFn = unsafe fn(*mut Limb, *const Limb, *const Limb);

static KERNEL: OnceLock<BasecaseFn> = OnceLock::new();
static MUL_4_KERNEL: OnceLock<FixedBasecaseFn> = OnceLock::new();
static MUL_8_KERNEL: OnceLock<FixedBasecaseFn> = OnceLock::new();

/// Dispatches once and writes the complete schoolbook product.
///
/// # Safety
///
/// Aligned initialized inputs cover `len_a >= 2` and `len_b > 0` limbs.
/// The aligned exclusive destination covers `len_a + len_b` writable limbs,
/// which may be uninitialized, and does not overlap either input. The length
/// sum fits `usize`; all byte spans fit `isize::MAX`. Read-only inputs may alias.
#[inline]
pub unsafe fn mul_basecase_unchecked(
    dst: *mut Limb,
    a: *const Limb,
    len_a: usize,
    b: *const Limb,
    len_b: usize,
) {
    debug_assert!(len_a >= 2, "basecase outer operand needs two limbs");
    debug_assert!(len_b > 0, "basecase inner operand must be nonempty");
    if len_a == 2 && len_b == 2 {
        // SAFETY: this branch fixes both aligned inputs at two limbs and the
        // disjoint write-only destination at four limbs; no CPU features are needed.
        unsafe {
            mul_2x2_portable_unchecked(dst, a, b);
        }
        return;
    }
    if len_a == 3 && len_b == 3 {
        // SAFETY: this branch fixes both aligned inputs at three limbs and the
        // disjoint write-only destination at six limbs; no CPU features are needed.
        unsafe {
            mul_3x3_portable_unchecked(dst, a, b);
        }
        return;
    }
    if len_a == 4 && len_b == 4 {
        // SAFETY: both initialized inputs have four limbs and the disjoint
        // write-only destination has eight. The cached selector proves ADX/BMI2.
        unsafe {
            mul_4x4_unchecked(dst, a, b);
        }
        return;
    }
    if len_a == 8 && len_b == 8 {
        // SAFETY: both initialized inputs have eight limbs and the disjoint
        // write-only destination has sixteen. The cached selector proves ADX/BMI2.
        unsafe {
            mul_8x8_unchecked(dst, a, b);
        }
        return;
    }
    let kernel = *KERNEL.get_or_init(select_kernel);
    // SAFETY: the caller supplies aligned initialized inputs, a disjoint
    // exclusive destination, and representable spans; selection proves CPU features.
    unsafe { kernel(dst, a, len_a, b, len_b) }
}

/// Dispatches to the selected four-by-four product kernel.
///
/// # Safety
/// Aligned inputs cover four initialized limbs each; the disjoint exclusive
/// aligned destination covers eight writable limbs, which may be uninitialized.
#[inline]
pub unsafe fn mul_4x4_unchecked(dst: *mut Limb, a: *const Limb, b: *const Limb) {
    let kernel = *MUL_4_KERNEL.get_or_init(select_mul_4_kernel);
    // SAFETY: the caller supplies both aligned inputs and the disjoint eight-limb
    // destination. The cached selector proves any ADX/BMI2 requirement.
    unsafe { kernel(dst, a, b) }
}

/// Dispatches to the selected eight-by-eight product kernel.
///
/// # Safety
/// Aligned inputs cover eight initialized limbs each; the disjoint exclusive
/// aligned destination covers sixteen writable limbs, which may be uninitialized.
#[inline]
pub unsafe fn mul_8x8_unchecked(dst: *mut Limb, a: *const Limb, b: *const Limb) {
    let kernel = *MUL_8_KERNEL.get_or_init(select_mul_8_kernel);
    // SAFETY: the caller supplies both aligned inputs and the disjoint sixteen-limb
    // destination. The cached selector proves any ADX/BMI2 requirement.
    unsafe { kernel(dst, a, b) }
}

fn select_kernel() -> BasecaseFn {
    match selected_x86_backend() {
        X86Backend::AdxBmi2 if selected_x86_ifma() => mul_basecase_ifma,
        X86Backend::AdxBmi2 => mul_basecase_adx_bmi2,
        X86Backend::Bmi2 => mul_basecase_bmi2,
        X86Backend::Adx | X86Backend::Baseline => mul_basecase_fallback,
    }
}

fn select_mul_4_kernel() -> FixedBasecaseFn {
    match selected_x86_backend() {
        X86Backend::AdxBmi2 => mul_4x4_adx,
        X86Backend::Adx | X86Backend::Bmi2 | X86Backend::Baseline => mul_4x4_portable_unchecked,
    }
}

fn select_mul_8_kernel() -> FixedBasecaseFn {
    match selected_x86_backend() {
        X86Backend::AdxBmi2 => mul_8x8_adx,
        X86Backend::Adx | X86Backend::Bmi2 | X86Backend::Baseline => mul_8x8_portable_unchecked,
    }
}

/// Paired-row basecase using the given two-row, paired, and single-row
/// multiply-add backends. Used for the BMI2 and vanilla fallback paths.
macro_rules! define_paired_row_basecase {
    ($name:ident, $mul_two:ident, $add_mul_two:ident, $add_mul_one:ident) => {
        unsafe fn $name(
            dst: *mut Limb,
            a: *const Limb,
            len_a: usize,
            b: *const Limb,
            len_b: usize,
        ) {
            // SAFETY: len_a >= 2 and the caller guarantees complete disjoint
            // spans. Two rows run when len_a - index >= 2; setting dst[index+len_b]
            // to zero bounds the two-row sum below B^(len_b+2).
            unsafe {
                $mul_two(dst, b, len_b, *a, *a.add(1));
                let mut index = 2_usize;
                while len_a.unchecked_sub(index) >= 2 {
                    let carry_index0 = index.unchecked_add(len_b);
                    let carry_index1 = carry_index0.unchecked_add(1);
                    *dst.add(carry_index0) = 0;
                    let (carry0, carry1) = $add_mul_two(
                        dst.add(index),
                        b,
                        len_b,
                        *a.add(index),
                        *a.add(index.unchecked_add(1)),
                    );
                    let existing = *dst.add(carry_index0);
                    let (sum, overflow) = existing.overflowing_add(carry0);
                    *dst.add(carry_index0) = sum;
                    *dst.add(carry_index1) = carry1.unchecked_add(Limb::from(overflow));
                    index = index.unchecked_add(2);
                }
                if index < len_a {
                    let carry = $add_mul_one(dst.add(index), b, len_b, *a.add(index));
                    *dst.add(index.unchecked_add(len_b)) = carry;
                }
            }
        }
    };
}

define_paired_row_basecase!(
    mul_basecase_bmi2,
    mul_2_limbs_bmi2_backend,
    add_mul_2_limbs_bmi2_backend,
    add_mul_limbs_bmi2_backend
);
define_paired_row_basecase!(
    mul_basecase_fallback,
    mul_2_limbs_vanilla_backend,
    add_mul_2_limbs_vanilla_backend,
    add_mul_limbs_vanilla_backend
);
