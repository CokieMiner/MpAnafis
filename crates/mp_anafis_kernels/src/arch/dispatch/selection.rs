//! Declarative architecture-kernel availability, x86 feature policies, and provider dispatch.

/// Emits paired-row component surfaces only when direct basecase composition
/// is built. Runtime-dispatched x86-64 builds select those components once as
/// part of the complete basecase operation instead.
macro_rules! with_direct_basecase_components {
    ($($item:item)*) => {
        $(
            #[cfg(not(all(
                feature = "std",
                not(miri),
                target_arch = "x86_64",
                target_pointer_width = "64",
                not(all(target_feature = "adx", target_feature = "bmi2"))
            )))]
            $item
        )*
    };
}

/// Declares backend availability, feature policy, and selected entry points for
/// one architecture kernel module.
///
/// Ordinary backends pair a module name with their availability predicate; the
/// `x86_64` and `powerpc64` policies control feature-tiered dispatch and derive
/// the fallback predicate from the same coverage list.
macro_rules! select_arch_kernel {
    // -------------------------------------------------------------------------
    // Public entry surfaces: direct, selector, selectable, provider, composite
    // -------------------------------------------------------------------------
    (
        function: $function:ident;
        surface: direct;
        backends: [$($backend:ident => $availability:meta),* $(,)?];
        x86_64: $x86_policy:tt;
        powerpc64: $power_policy:tt;
        special_coverage: [$($special_coverage:meta),* $(,)?];
    ) => {
        $(select_arch_kernel!(@direct_backend $function, $backend, $availability);)*
        select_arch_kernel!(
            @direct_x86 $function,
            $x86_policy,
            any(miri, not(any($($availability,)* $($special_coverage),*)))
        );
        select_arch_kernel!(@direct_powerpc64 $function, $power_policy);
        select_arch_kernel!(
            @direct_fallback $function,
            any(miri, not(any($($availability,)* $($special_coverage),*))),
            $x86_policy
        );
        pub use selected::$function;
    };
    (
        function: $function:ident;
        kernel: $kernel:ident;
        selector: $selector:ident;
        $(small_selector: $small_selector:ident;)?
        surface: selector;
        backends: [$($backend:ident => $availability:meta),* $(,)?];
        x86_64: $x86_policy:tt;
        powerpc64: $power_policy:tt;
        special_coverage: [$($special_coverage:meta),* $(,)?];
    ) => {
        use super::$kernel;
        $(select_arch_kernel!(@backend $function, $kernel, $selector, $backend, $availability);)*
        select_arch_kernel!(@powerpc64 $function, $kernel, $selector, $power_policy);
        select_arch_kernel! {
            @x86_selector
            function: $function;
            kernel: $kernel;
            selector: $selector;
            small_selector: [$($small_selector)?];
            policy: $x86_policy;
            generic: any(miri, not(any($($availability,)* $($special_coverage),*)));
        }
        pub use selected::$selector;
        select_arch_kernel!(@small_kernel_surface $kernel, $selector, [$($small_selector)?]);
    };
    (
        function: $function:ident;
        kernel: $kernel:ident;
        selector: $selector:ident;
        surface: selectable;
        backends: [$($backend:ident => $availability:meta),* $(,)?];
        x86_64: $x86_policy:tt;
        powerpc64: $power_policy:tt;
        special_coverage: [$($special_coverage:meta),* $(,)?];
    ) => {
        $(select_arch_kernel!(@backend $function, $kernel, $selector, $backend, $availability);)*
        select_arch_kernel!(@x86_selectable $function, $kernel, $selector, $x86_policy);
        select_arch_kernel!(@powerpc64 $function, $kernel, $selector, $power_policy);
        select_arch_kernel!(
            @backend $function, $kernel, $selector, fallback,
            any(miri, not(any($($availability,)* $($special_coverage),*)))
        );
        select_arch_kernel!(@kernel_import $kernel, $x86_policy);
        select_arch_kernel!(@surface $function, $selector, $x86_policy);
    };
    (
        function: $function:ident;
        kernel: $kernel:ident;
        selector: $selector:ident;
        surface: provider;
        backends: [$($backend:ident => $availability:meta),* $(,)?];
        x86_64: $x86_policy:tt;
        powerpc64: $power_policy:tt;
        special_coverage: [$($special_coverage:meta),* $(,)?];
        runtime_backends: [$($runtime_alias:ident => $runtime_backend:ident),* $(,)?];
    ) => {
        select_arch_kernel! {
            function: $function;
            kernel: $kernel;
            selector: $selector;
            surface: selectable;
            backends: [$($backend => $availability),*];
            x86_64: $x86_policy;
            powerpc64: $power_policy;
            special_coverage: [$($special_coverage),*];
        }
        $(
            select_arch_kernel!(@x86_runtime_arith {
                pub use self::$runtime_backend::$function as $runtime_alias;
            });
        )*
    };
    (
        function: $function:ident;
        surface: composite;
        x86_64: [bmi2, adx_bmi2];
    ) => {
        #[cfg(not(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            target_feature = "adx", target_feature = "bmi2",
            not(all(target_feature = "avx512ifma", target_feature = "avx512f"))
        )))]
        use super::ArchKernels;
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            any(
                all(target_feature = "adx", target_feature = "bmi2", target_feature = "avx512ifma", target_feature = "avx512f"),
                all(feature = "std", not(all(target_feature = "adx", target_feature = "bmi2")))
            )
        ))]
        use super::{IFMA_MAX_LIMBS, IFMA_MUL_MIN_LIMBS, mul_block_ifma};
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
        ))]
        use super::{add_mul_limbs_adx_backend, mul_2_limbs_bmi2_backend};
        select_arch_kernel!(@x86_runtime_arith {
            use super::{
                X86Backend, add_mul_2_limbs_bmi2_backend, add_mul_2_limbs_vanilla_backend,
                add_mul_limbs_bmi2_backend, add_mul_limbs_vanilla_backend, mul_2_limbs_vanilla_backend,
                selected_x86_backend, selected_x86_ifma,
            };
        });

        mod portable;
        select_arch_kernel!(@when not(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
        )) {
            mod direct;
            pub use direct::$function;
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "aarch64", target_pointer_width = "64") {
            mod aarch64;
            pub use aarch64::{mul_4x4_unchecked, mul_8x8_unchecked};
        });
        select_arch_kernel!(@when not(any(
            all(
                not(miri), target_arch = "x86_64", target_pointer_width = "64",
                any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
            ),
            all(not(miri), target_arch = "aarch64", target_pointer_width = "64")
        )) {
            pub use portable::{
                mul_4x4_portable_unchecked as mul_4x4_unchecked,
                mul_8x8_portable_unchecked as mul_8x8_unchecked,
            };
        });
        select_arch_kernel!(@x86_runtime_arith {
            mod runtime_dispatch;
            pub use runtime_dispatch::{$function, mul_4x4_unchecked, mul_8x8_unchecked};
        });
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))
        ))]
        mod x86_64_adx;
        pub use portable::{mul_2x2_portable_unchecked, mul_3x3_portable_unchecked};
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            target_feature = "adx", target_feature = "bmi2"
        ))]
        pub use x86_64_adx::{
            $function,
            mul_4x4_adx_unchecked as mul_4x4_unchecked,
            mul_8x8_adx_unchecked as mul_8x8_unchecked,
        };
    };
    (
        function: $function:ident;
        surface: composite;
        x86_64: [adx_bmi2, bmi2];
    ) => {
        use super::ArchKernels;
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            any(
                all(target_feature = "adx", target_feature = "bmi2", target_feature = "avx512ifma", target_feature = "avx512f"),
                all(feature = "std", not(target_feature = "bmi2"))
            )
        ))]
        use super::{IFMA_MAX_LIMBS, IFMA_SQR_MIN_LIMBS, mul_block_ifma, sqr_block_ifma};
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            any(all(target_feature = "adx", target_feature = "bmi2"), all(feature = "std", not(target_feature = "bmi2")))
        ))]
        use super::add_mul_limbs_adx_backend;
        #[cfg(all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = "bmi2")))]
        use super::{X86Backend, selected_x86_backend, selected_x86_ifma};

        #[cfg(not(all(not(miri), target_arch = "aarch64", target_pointer_width = "64")))]
        mod direct;
        #[cfg(all(not(miri), target_arch = "aarch64", target_pointer_width = "64"))]
        mod aarch64;
        #[cfg(all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = "bmi2")))]
        mod runtime_dispatch;
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            any(all(target_feature = "adx", target_feature = "bmi2"), all(feature = "std", not(target_feature = "bmi2")))
        ))]
        mod x86_64_adx;
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            not(all(target_feature = "adx", target_feature = "bmi2")),
            any(feature = "std", target_feature = "bmi2")
        ))]
        mod x86_64_bmi2;

        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = "bmi2") {
            mod selected;
            pub use direct::$function as small_square;
            pub use selected::$function;
        });
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            target_feature = "bmi2", target_feature = "adx",
            target_feature = "avx512ifma", target_feature = "avx512f"
        ))]
        pub use x86_64_adx::sqr_basecase_ifma as large_square;
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            target_feature = "bmi2", target_feature = "adx",
            not(all(target_feature = "avx512ifma", target_feature = "avx512f"))
        ))]
        pub use x86_64_adx::$function as large_square;
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            target_feature = "bmi2", not(target_feature = "adx")
        ))]
        pub use x86_64_bmi2::$function as large_square;
        #[cfg(all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = "bmi2")))]
        pub use runtime_dispatch::$function;
        #[cfg(all(not(miri), target_arch = "aarch64", target_pointer_width = "64"))]
        pub use aarch64::$function;
        #[cfg(not(any(
            all(
                not(miri), target_arch = "x86_64", target_pointer_width = "64",
                any(target_feature = "bmi2", feature = "std")
            ),
            all(not(miri), target_arch = "aarch64", target_pointer_width = "64")
        )))]
        pub use direct::$function;
    };

    // -------------------------------------------------------------------------
    // Shared gating & `mod selected` emitters
    // -------------------------------------------------------------------------
    (@when $availability:meta { $($item:item)* }) => {
        $(#[cfg($availability)] $item)*
    };
    (@x86_runtime_arith { $($item:item)* }) => {
        select_arch_kernel!(@when all(
            feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64",
            not(all(target_feature = "adx", target_feature = "bmi2"))
        ) { $($item)* });
    };
    (@direct_selected $function:ident, $backend:ident) => {
        pub use $backend::$function as backend_function;
        mod selected {
            pub use super::backend_function as $function;
        }
    };
    (@const_selected $function:ident, $kernel:ident, $selector:ident, $backend:ident) => {
        use $backend::$function as backend_function;
        mod selected {
            use super::{$kernel, backend_function};

            #[inline]
            pub const fn $selector() -> $kernel {
                backend_function
            }
        }
    };
    (@runtime_selected $kernel:ident, $selector:ident) => {
        use runtime_dispatch::selected_kernel;
        mod selected {
            use super::$kernel;

            #[inline]
            pub fn $selector() -> $kernel {
                super::selected_kernel()
            }
        }
    };
    (@direct_backend $function:ident, $backend:ident, $availability:meta) => {
        select_arch_kernel!(@when $availability {
            mod $backend;
            select_arch_kernel!(@direct_selected $function, $backend);
        });
    };
    (@backend $function:ident, $kernel:ident, $selector:ident, $backend:ident, $availability:meta) => {
        select_arch_kernel!(@when $availability {
            mod $backend;
            pub use $backend::$function as backend_function;
            mod selected {
                use super::$kernel;
                pub use super::backend_function as $function;

                #[inline]
                pub const fn $selector() -> $kernel {
                    $function
                }
            }
        });
    };

    // -------------------------------------------------------------------------
    // Direct & PowerPC64 policies
    // -------------------------------------------------------------------------
    (@direct_fallback $function:ident, $availability:meta, [adx]) => {};
    (@direct_fallback $function:ident, $availability:meta, $other:tt) => {
        select_arch_kernel!(@direct_backend $function, fallback, $availability);
    };
    (@direct_x86 $function:ident, [baseline], $generic:meta) => {
        select_arch_kernel!(@direct_backend $function, x86_64, all(not(miri), target_arch = "x86_64", target_pointer_width = "64"));
    };
    (@direct_x86 $function:ident, [adx], $generic:meta) => {
        select_arch_kernel!(@when any($generic, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = "adx"))) {
            mod fallback;
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", any(feature = "std", target_feature = "adx")) {
            mod x86_64_adx;
        });
        select_arch_kernel!(@when all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = "adx")) {
            mod runtime_dispatch;
            use super::{X86Backend, selected_x86_backend};
            select_arch_kernel!(@direct_selected $function, runtime_dispatch);
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = "adx") {
            select_arch_kernel!(@direct_selected $function, x86_64_adx);
        });
        select_arch_kernel!(@when any($generic, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(feature = "std"), not(target_feature = "adx"))) {
            select_arch_kernel!(@direct_selected $function, fallback);
        });
    };
    (@direct_x86 $function:ident, [], $generic:meta) => {};

    (@direct_powerpc64 $function:ident, [baseline]) => {
        select_arch_kernel!(@direct_backend $function, powerpc64, all(not(miri), target_arch = "powerpc64"));
    };
    (@direct_powerpc64 $function:ident, [power8, power9]) => {
        select_arch_kernel!(@direct_backend $function, powerpc64_p9, all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"));
        select_arch_kernel!(@direct_backend $function, powerpc64, all(not(miri), target_arch = "powerpc64", not(target_feature = "power9-vector")));
    };
    (@direct_powerpc64 $function:ident, []) => {};

    (@powerpc64 $function:ident, $kernel:ident, $selector:ident, [baseline]) => {
        select_arch_kernel!(@backend $function, $kernel, $selector, powerpc64, all(not(miri), target_arch = "powerpc64"));
    };
    (@powerpc64 $function:ident, $kernel:ident, $selector:ident, [power8, power9]) => {
        select_arch_kernel!(@backend $function, $kernel, $selector, powerpc64_p9, all(not(miri), target_arch = "powerpc64", target_feature = "power9-vector"));
        select_arch_kernel!(@backend $function, $kernel, $selector, powerpc64, all(not(miri), target_arch = "powerpc64", not(target_feature = "power9-vector")));
    };
    (@powerpc64 $function:ident, $kernel:ident, $selector:ident, []) => {};

    // -------------------------------------------------------------------------
    // Selectable x86-64 arithmetic policies
    // -------------------------------------------------------------------------
    (@x86_selectable $function:ident, $kernel:ident, $selector:ident, [baseline]) => {
        select_arch_kernel!(@backend $function, $kernel, $selector, x86_64, all(not(miri), target_arch = "x86_64", target_pointer_width = "64"));
    };
    (@x86_selectable $function:ident, $kernel:ident, $selector:ident, [bmi2, adx_bmi2]) => {
        select_arch_kernel!(@backend $function, $kernel, $selector, x86_64_adx, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = "adx", target_feature = "bmi2"));
        select_arch_kernel!(@backend $function, $kernel, $selector, x86_64_bmi2, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = "bmi2", not(target_feature = "adx"), not(feature = "std")));
        select_arch_kernel!(@backend $function, $kernel, $selector, x86_64, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = "bmi2"), not(feature = "std")));
        select_arch_kernel!(@x86_runtime_arith {
            mod x86_64;
            mod x86_64_adx;
            mod x86_64_bmi2;
            mod runtime_dispatch;
            use super::{X86Backend, selected_x86_backend};
            pub use runtime_dispatch::$function as backend_function;
            use runtime_dispatch::selected_kernel;
            mod selected {
                use super::$kernel;
                pub use super::backend_function as $function;

                #[inline]
                pub fn $selector() -> $kernel {
                    super::selected_kernel()
                }
            }
        });
    };
    (@x86_selectable $function:ident, $kernel:ident, $selector:ident, [bmi2]) => {
        select_arch_kernel!(@backend $function, $kernel, $selector, x86_64_bmi2, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = "bmi2", any(target_feature = "adx", not(feature = "std"))));
        select_arch_kernel!(@backend $function, $kernel, $selector, x86_64, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = "bmi2"), not(feature = "std")));
        select_arch_kernel!(@x86_runtime_arith {
            mod x86_64;
            mod x86_64_bmi2;
        });
    };
    (@x86_selectable $function:ident, $kernel:ident, $selector:ident, []) => {};

    // -------------------------------------------------------------------------
    // Selector-only x86-64 policies (SIMD shifts, butterflies, Montgomery)
    // -------------------------------------------------------------------------
    (@x86_selector function: $function:ident; kernel: $kernel:ident; selector: $selector:ident; small_selector: []; policy: [fallback, adx]; generic: $generic:meta;) => {
        select_arch_kernel!(@x86_single $function, $kernel, $selector, x86_64_adx, "adx", $generic);
    };
    (@x86_selector function: $function:ident; kernel: $kernel:ident; selector: $selector:ident; small_selector: []; policy: [fallback, bmi2]; generic: $generic:meta;) => {
        select_arch_kernel!(@x86_single $function, $kernel, $selector, x86_64_bmi2, "bmi2", $generic);
    };
    (@x86_selector function: $function:ident; kernel: $kernel:ident; selector: $selector:ident; small_selector: []; policy: [fallback, adx_bmi2]; generic: $generic:meta;) => {
        #[cfg(any(
            $generic,
            all(not(miri), target_arch = "x86_64", target_pointer_width = "64",
                not(all(target_feature = "adx", target_feature = "bmi2")))
        ))]
        mod fallback;
        #[cfg(all(not(miri), target_arch = "x86_64", target_pointer_width = "64", any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))))]
        mod x86_64_adx;
        select_arch_kernel!(@x86_runtime_arith {
            mod runtime_dispatch;
            use super::{X86Backend, selected_x86_backend};
            pub use self::{fallback::$function as fallback_kernel, x86_64_adx::$function as adx_kernel};
            select_arch_kernel!(@runtime_selected $kernel, $selector);
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = "adx", target_feature = "bmi2") {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, x86_64_adx);
        });
        select_arch_kernel!(@when any($generic, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(feature = "std"), not(all(target_feature = "adx", target_feature = "bmi2")))) {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, fallback);
        });
    };
    (@x86_selector function: $function:ident; kernel: $kernel:ident; selector: $selector:ident; small_selector: []; policy: [fallback, bmi2, adx_bmi2]; generic: $generic:meta;) => {
        #[cfg(any(
            $generic,
            all(not(miri), target_arch = "x86_64", target_pointer_width = "64",
                any(all(feature = "std", not(all(target_feature = "adx", target_feature = "bmi2"))),
                    all(not(feature = "std"), not(target_feature = "bmi2"))))
        ))]
        mod fallback;
        #[cfg(all(not(miri), target_arch = "x86_64", target_pointer_width = "64", any(feature = "std", all(target_feature = "adx", target_feature = "bmi2"))))]
        mod x86_64_adx;
        #[cfg(all(
            not(miri), target_arch = "x86_64", target_pointer_width = "64",
            not(all(target_feature = "adx", target_feature = "bmi2")),
            any(feature = "std", target_feature = "bmi2")
        ))]
        mod x86_64_bmi2;
        select_arch_kernel!(@x86_runtime_arith {
            mod runtime_dispatch;
            use super::{X86Backend, selected_x86_backend};
            pub use self::{fallback::$function as fallback_kernel, x86_64_adx::$function as adx_kernel, x86_64_bmi2::$function as bmi2_kernel};
            select_arch_kernel!(@runtime_selected $kernel, $selector);
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = "adx", target_feature = "bmi2") {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, x86_64_adx);
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(feature = "std"), target_feature = "bmi2", not(target_feature = "adx")) {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, x86_64_bmi2);
        });
        select_arch_kernel!(@when any($generic, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(feature = "std"), not(target_feature = "bmi2"))) {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, fallback);
        });
    };
    (@x86_selector function: $function:ident; kernel: $kernel:ident; selector: $selector:ident; small_selector: []; policy: [sse2, avx2]; generic: $generic:meta;) => {
        select_arch_kernel!(@x86_simd $function, $kernel, $selector, [], $generic, any());
    };
    (@x86_selector function: $function:ident; kernel: $kernel:ident; selector: $selector:ident; small_selector: []; policy: [sse2, avx2, avx512]; generic: $generic:meta;) => {
        select_arch_kernel!(@x86_avx512_mod $function);
        select_arch_kernel!(@x86_simd $function, $kernel, $selector, [], $generic, target_feature = "avx512f");
    };
    (@x86_selector function: $function:ident; kernel: $kernel:ident; selector: $selector:ident; small_selector: [$small_selector:ident]; policy: [sse2, avx2, avx512, small]; generic: $generic:meta;) => {
        select_arch_kernel!(@x86_avx512_mod $function);
        select_arch_kernel!(@x86_simd $function, $kernel, $selector, [$small_selector], $generic, target_feature = "avx512f");
    };
    (@x86_avx512_mod $function:ident) => {
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", any(feature = "std", target_feature = "avx512f")) {
            mod x86_64_avx512;
            #[cfg(feature = "std")]
            pub use x86_64_avx512::$function as avx512_kernel;
        });
    };
    (@x86_simd $function:ident, $kernel:ident, $selector:ident, $small:tt, $generic:meta, $native_avx512:meta) => {
        #[cfg($generic)]
        mod fallback;
        #[cfg(all(not(miri), target_arch = "x86_64", target_pointer_width = "64", any(feature = "std", not(target_feature = "avx2"))))]
        mod x86_64;
        #[cfg(all(not(miri), target_arch = "x86_64", target_pointer_width = "64", any(feature = "std", all(target_feature = "avx2", not($native_avx512)))))]
        mod x86_64_avx2;
        select_arch_kernel!(@when all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64") {
            mod runtime_dispatch;
            use super::{X86SimdTier, selected_x86_simd_tier};
            pub use self::{x86_64::$function as sse2_kernel, x86_64_avx2::$function as avx2_kernel};
            use runtime_dispatch::selected_kernel;
            select_arch_kernel!(@small_fn $small, $function);
            mod selected {
                use super::$kernel;
                select_arch_kernel!(@small_accessor $small, $kernel);

                #[inline]
                pub fn $selector() -> $kernel {
                    super::selected_kernel()
                }
            }
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", $native_avx512, not(feature = "std")) {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, x86_64_avx512);
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = "avx2", not($native_avx512), not(feature = "std")) {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, x86_64_avx2);
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(feature = "std"), not(target_feature = "avx2")) {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, x86_64);
        });
        select_arch_kernel!(@when $generic {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, fallback);
        });
    };
    (@x86_single $function:ident, $kernel:ident, $selector:ident, $backend:ident, $feature:literal, $generic:meta) => {
        #[cfg(any($generic, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = $feature))))]
        mod fallback;
        #[cfg(all(not(miri), target_arch = "x86_64", target_pointer_width = "64", any(feature = "std", target_feature = $feature)))]
        mod $backend;
        select_arch_kernel!(@when all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64", not(target_feature = $feature)) {
            mod runtime_dispatch;
            use super::{X86Backend, selected_x86_backend};
            select_arch_kernel!(@runtime_selected $kernel, $selector);
        });
        select_arch_kernel!(@when all(not(miri), target_arch = "x86_64", target_pointer_width = "64", target_feature = $feature) {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, $backend);
        });
        select_arch_kernel!(@when any($generic, all(not(miri), target_arch = "x86_64", target_pointer_width = "64", not(feature = "std"), not(target_feature = $feature))) {
            select_arch_kernel!(@const_selected $function, $kernel, $selector, fallback);
        });
    };

    // -------------------------------------------------------------------------
    // Small-kernel and surface-export helpers
    // -------------------------------------------------------------------------
    (@small_fn [$small_selector:ident], $function:ident) => {
        use x86_64::$function as small_function;
    };
    (@small_fn [], $function:ident) => {};
    (@small_accessor [$small_selector:ident], $kernel:ident) => {
        use super::small_function;

        #[inline]
        pub const fn $small_selector() -> $kernel {
            small_function
        }
    };
    (@small_accessor [], $kernel:ident) => {};
    (@small_kernel_surface $kernel:ident, $selector:ident, [$small_selector:ident]) => {
        #[cfg(all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64"))]
        pub use selected::$small_selector;
        #[cfg(not(all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64")))]
        mod selected_small {
            use super::{$kernel, $selector};

            #[inline]
            pub const fn $small_selector() -> $kernel {
                $selector()
            }
        }
        #[cfg(not(all(feature = "std", not(miri), target_arch = "x86_64", target_pointer_width = "64")))]
        pub use selected_small::$small_selector;
    };
    (@small_kernel_surface $kernel:ident, $selector:ident, []) => {};
    (@kernel_import $kernel:ident, [bmi2]) => {
        with_direct_basecase_components! {
            use super::$kernel;
        }
    };
    (@kernel_import $kernel:ident, $other:tt) => {
        use super::$kernel;
    };
    (@surface $function:ident, $selector:ident, [bmi2]) => {
        with_direct_basecase_components! {
            pub use selected::$selector;
        }
    };
    (@surface $function:ident, $selector:ident, $other:tt) => {
        pub use selected::$function;
        pub use selected::$selector;
    };
}
