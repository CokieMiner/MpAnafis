//! One field-to-constant registry for genuine tier crossover thresholds.

use super::TuningProfile;

/// Identity and typed accessors of one tuned crossover threshold.
#[derive(Clone, Copy, Debug)]
pub struct Parameter {
    /// Stable generated Rust constant name.
    pub name: &'static str,
    /// Reads the registered profile field.
    pub get: fn(TuningProfile) -> usize,
    /// Writes the registered profile field.
    pub set: fn(&mut TuningProfile, usize),
    /// Excludes transform-only constants from 16-bit library builds.
    pub wide_only: bool,
}

macro_rules! parameters {
    ($($field:ident => $constant:ident, $wide_only:literal;)+) => {
        impl Parameter {
            $(
                #[doc = concat!("Typed access to `TuningProfile::", stringify!($field), "`.")]
                pub const $constant: Self = Self {
                    name: stringify!($constant),
                    get: |profile| profile.$field,
                    set: |profile, value| profile.$field = value,
                    wide_only: $wide_only,
                };
            )+
            /// Complete profile declaration order, including target exclusions.
            pub const ALL: &'static [Self] = &[$(Self::$constant,)+];
        }
    };
}

parameters! {
    karatsuba => KARATSUBA_THRESHOLD, false;
    toom_cook_3 => TOOM_COOK_THRESHOLD, false;
    toom_cook_4 => TOOM_COOK_4_THRESHOLD, false;
    toom_cook_6 => TOOM_COOK_6_THRESHOLD, false;
    toom_cook_85 => TOOM_COOK_85_THRESHOLD, false;
    ntt => NTT_THRESHOLD, true;
    ssa => SSA_THRESHOLD, true;
    mul_mod_bnm1 => MUL_MOD_BNM1_THRESHOLD, true;
    sqr_karatsuba => SQR_KARATSUBA_THRESHOLD, false;
    sqr_toom_cook_3 => SQR_TOOM_COOK_THRESHOLD, false;
    sqr_toom_cook_4 => SQR_TOOM_COOK_4_THRESHOLD, false;
    sqr_toom_cook_6 => SQR_TOOM_COOK_6_THRESHOLD, false;
    sqr_toom_cook_85 => SQR_TOOM_COOK_85_THRESHOLD, false;
    sqr_ntt => SQR_NTT_THRESHOLD, true;
    sqr_ssa => SQR_SSA_THRESHOLD, true;
    low_product_recursive => LOW_PRODUCT_RECURSIVE_THRESHOLD, false;
    low_product_full => LOW_PRODUCT_FULL_THRESHOLD, false;
    burnikel_ziegler => BURNIKEL_ZIEGLER_THRESHOLD, false;
    newton_raphson => NEWTON_RAPHSON_THRESHOLD, false;
    montgomery_pow_mod => MONTGOMERY_POW_MOD_THRESHOLD, false;
    hgcd_crossover => HGCD_CROSSOVER_THRESHOLD, false;
    extended_hgcd_crossover => EXTENDED_HGCD_CROSSOVER_THRESHOLD, false;
    radix_format_decimal_recursive => RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD, false;
    radix_parse_decimal_recursive => RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD, false;
}
