//! Overlap-safe left shift from a limb prefix into the same or a higher suffix.
//!
//! This is the one-pass primitive used when an SSA coefficient's whole-limb
//! displacement makes its source and destination overlap. Backends traverse
//! from high limbs to low limbs, so every source is consumed before a higher
//! destination store can overwrite it.

#![expect(
    unsafe_code,
    reason = "Raw overlapping spans and SIMD intrinsics require unsafe operations"
)]

select_arch_kernel! {
    function: lshift_overlapping_unchecked;
    kernel: LshiftOverlappingKernel;
    selector: selected_lshift_overlapping_kernel;
    surface: selector;
    backends: [
        aarch64 => all(not(miri), target_arch = "aarch64", target_pointer_width = "64", target_feature = "neon"),
        wasm32_simd128 => all(not(miri), target_arch = "wasm32", target_pointer_width = "32", target_feature = "simd128"),
    ];
    x86_64: [sse2, avx2, avx512];
    powerpc64: [];
    special_coverage: [
        all(target_arch = "x86_64", target_pointer_width = "64"),
    ];
}

#[cfg(test)]
mod tests;
