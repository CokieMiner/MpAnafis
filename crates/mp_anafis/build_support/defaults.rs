//! Built-in tier crossover defaults calibrated by target ISA and SIMD width.

use super::TuningProfile;

impl TuningProfile {
    /// Resolves the built-in default for a target architecture, pointer width,
    /// static target features, and byte endianness.
    #[must_use]
    pub fn for_target(
        target_arch: &str,
        pointer_width: &str,
        target_features: &str,
        target_endian: &str,
    ) -> Self {
        let mut profile = Self::portable();
        let has = |name: &str| target_features.split(',').any(|feature| feature == name);

        // Static x86-64 AVX-512 IFMA uses the 91-limb single-block `vpmadd52`
        // basecase, shifting Karatsuba to 92 limbs and NTT to 384/434 limbs.
        if target_arch == "x86_64"
            && pointer_width == "64"
            && has("avx512ifma")
            && has("avx512f")
            && has("avx2")
            && has("fma")
        {
            profile.karatsuba = 92;
            profile.toom_cook_3 = 644;
            profile.toom_cook_4 = 644;
            profile.toom_cook_6 = 644;
            profile.toom_cook_85 = 823;
            profile.ntt = 384;

            profile.sqr_karatsuba = 92;
            profile.sqr_toom_cook_3 = 732;
            profile.sqr_toom_cook_4 = 732;
            profile.sqr_toom_cook_6 = 732;
            profile.sqr_toom_cook_85 = 2_048;
            profile.sqr_ntt = 434;
            return profile;
        }

        let (ntt, sqr_ntt) =
            ntt_defaults(target_arch, pointer_width, target_features, target_endian);
        profile.ntt = ntt;
        profile.sqr_ntt = sqr_ntt;
        profile
    }

    /// Built-in portable crossover thresholds for generic non-IFMA CPUs,
    /// grouped by arithmetic family.
    #[must_use]
    pub const fn portable() -> Self {
        Self {
            // Multiplication tower, in limbs.
            karatsuba: 20,
            toom_cook_3: 112,
            toom_cook_4: 224,
            toom_cook_6: 512,
            toom_cook_85: 900,
            ntt: 1_024,
            ssa: 2_560,
            mul_mod_bnm1: 0,

            // Squaring tower, in limbs.
            sqr_karatsuba: 28,
            sqr_toom_cook_3: 144,
            sqr_toom_cook_4: 280,
            sqr_toom_cook_6: 640,
            sqr_toom_cook_85: 1_280,
            sqr_ntt: 1_024,
            sqr_ssa: 2_560,

            // Low-product crossovers, in limbs.
            low_product_recursive: 32,
            low_product_full: 0,

            // Division crossovers, in limbs.
            burnikel_ziegler: 64,
            newton_raphson: 1_200,

            // Modular exponentiation crossover, in modulus limbs.
            montgomery_pow_mod: 512,

            // GCD crossovers, in limbs.
            hgcd_crossover: 512,
            extended_hgcd_crossover: 256,

            // Decimal conversion crossovers (limbs for formatting, chunks for parsing).
            radix_format_decimal_recursive: 16,
            radix_parse_decimal_recursive: 76,
        }
    }
}

/// Calibrates default `(NTT_THRESHOLD, SQR_NTT_THRESHOLD)` by SIMD `f64` lane width.
///
/// Matches the vector backends selected by `ntt_anafis` on portable/non-IFMA
/// basecases:
/// - 8 lanes (512-bit: AVX-512F, RVV-512): `(192, 224)` 64-bit limbs
/// - 4 lanes (256-bit: AVX2+FMA, LASX, RVV-256): `(256, 288)` 64-bit limbs
/// - 2 lanes (128-bit: NEON, VSX, VXE/Zvector, LSX, RVV-128, Wasm SIMD128): `(448, 512)`
/// - 1 lane (scalar fallback): `(1_024, 1_024)`
///
/// Scales by `2x` on 32-bit targets where one limb carries 32 bits.
fn ntt_defaults(
    target_arch: &str,
    pointer_width: &str,
    target_features: &str,
    target_endian: &str,
) -> (usize, usize) {
    let has = |name: &str| target_features.split(',').any(|feature| feature == name);
    let (mul_64, sqr_64): (usize, usize) = match target_arch {
        "x86" | "x86_64" => {
            if has("avx512f") && has("avx2") && has("fma") {
                (192, 224)
            } else if has("avx2") && has("fma") {
                (256, 288)
            } else {
                (1_024, 1_024)
            }
        }
        "aarch64" if has("neon") => (448, 512),
        "powerpc64" if has("vsx") || target_endian == "little" => (448, 512),
        "s390x" if has("vector-enhancements-1") || has("vector") => (448, 512),
        "loongarch64" => {
            if has("lasx") {
                (256, 288)
            } else if has("lsx") {
                (448, 512)
            } else {
                (1_024, 1_024)
            }
        }
        "riscv64" if has("v") => {
            if has("zvl512b") {
                (192, 224)
            } else if has("zvl256b") {
                (256, 288)
            } else {
                (448, 512)
            }
        }
        "wasm32" if has("simd128") => (448, 512),
        _ => (1_024, 1_024),
    };
    if pointer_width == "32" {
        (mul_64.saturating_mul(2), sqr_64.saturating_mul(2))
    } else {
        (mul_64, sqr_64)
    }
}
