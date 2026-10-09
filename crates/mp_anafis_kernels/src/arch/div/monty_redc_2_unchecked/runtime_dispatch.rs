//! Runtime CPU-feature dispatch for `monty_redc_2_step_unchecked` on `x86_64`.

use std::sync::OnceLock;

use super::{
    MontyRedc2Kernel, X86Backend, adx_kernel, bmi2_kernel, fallback_kernel, selected_x86_backend,
};

static KERNEL: OnceLock<MontyRedc2Kernel> = OnceLock::new();

fn select_kernel() -> MontyRedc2Kernel {
    match selected_x86_backend() {
        X86Backend::AdxBmi2 => adx_kernel,
        X86Backend::Bmi2 => bmi2_kernel,
        X86Backend::Adx | X86Backend::Baseline => fallback_kernel,
    }
}

#[inline]
pub fn selected_kernel() -> MontyRedc2Kernel {
    *KERNEL.get_or_init(select_kernel)
}
