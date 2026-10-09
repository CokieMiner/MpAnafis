//! Typed tuning-profile schema and semantic validation for tier crossovers.

use super::Validation;

/// Complete integer crossover profile consumed by generated builds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TuningProfile {
    /// Basecase-to-Karatsuba multiplication crossover in limbs.
    pub karatsuba: usize,
    /// Karatsuba-to-Toom-Cook-3 multiplication crossover in limbs.
    pub toom_cook_3: usize,
    /// Toom-Cook-3 to Toom-Cook-4 multiplication crossover in limbs.
    pub toom_cook_4: usize,
    /// Entry width for Toom-6 multiplication in limbs.
    pub toom_cook_6: usize,
    /// Entry width for Toom-8.5 multiplication in limbs.
    pub toom_cook_85: usize,
    /// Multi-prime NTT multiplication crossover in limbs; zero disables it.
    pub ntt: usize,
    /// Schönhage-Strassen multiplication crossover in limbs; zero disables it.
    pub ssa: usize,
    /// Minimum requested modulus width for cyclic products modulo `B^n - 1`; zero disables it.
    pub mul_mod_bnm1: usize,
    /// Basecase-to-Karatsuba squaring crossover in limbs.
    pub sqr_karatsuba: usize,
    /// Karatsuba-to-Toom-Cook-3 squaring crossover in limbs.
    pub sqr_toom_cook_3: usize,
    /// Toom-Cook-3 to Toom-Cook-4 squaring crossover in limbs.
    pub sqr_toom_cook_4: usize,
    /// Entry width for Toom-6 squaring in limbs.
    pub sqr_toom_cook_6: usize,
    /// Entry width for Toom-8.5 squaring in limbs.
    pub sqr_toom_cook_85: usize,
    /// Multi-prime NTT squaring crossover in limbs; zero disables it.
    pub sqr_ntt: usize,
    /// Schönhage-Strassen squaring crossover in limbs; zero disables it.
    pub sqr_ssa: usize,
    /// Triangular-to-recursive low-product crossover in limbs.
    pub low_product_recursive: usize,
    /// Recursive low-product to full-multiplication crossover in limbs; zero disables it.
    pub low_product_full: usize,
    /// Basecase-to-Burnikel-Ziegler division crossover in limbs.
    pub burnikel_ziegler: usize,
    /// Burnikel-Ziegler to Newton-Raphson division crossover in limbs.
    pub newton_raphson: usize,
    /// Modular exponentiation crossover between Montgomery and Barrett, in modulus limbs.
    pub montgomery_pow_mod: usize,
    /// Lehmer-to-half-GCD production crossover in limbs.
    pub hgcd_crossover: usize,
    /// Retained-matrix half-GCD crossover for extended Euclid, in limbs.
    pub extended_hgcd_crossover: usize,
    /// Recursion cutoff for decimal string formatting, in limbs.
    pub radix_format_decimal_recursive: usize,
    /// Decimal parsing entry width, in limb-sized radix chunks.
    pub radix_parse_decimal_recursive: usize,
}

impl TuningProfile {
    /// Validates ordering and positivity contracts across all tier crossovers.
    ///
    /// # Errors
    /// Returns a static diagnostic describing the violated contract.
    pub fn validate(self) -> Result<(), &'static str> {
        let mul_chain = [
            self.karatsuba,
            self.toom_cook_3,
            self.toom_cook_4,
            self.toom_cook_6,
            self.toom_cook_85,
        ];
        if !Validation::valid_threshold_chain(&mul_chain) {
            return Err("multiplication threshold chain must be positive and nondecreasing");
        }
        if !Validation::valid_ntt_crossover(self.ntt, self.karatsuba) {
            return Err("NTT multiplication threshold must be zero or at least Karatsuba");
        }
        if !Validation::valid_ssa_crossover(self.ssa, self.ntt, self.toom_cook_85, &mul_chain) {
            return Err("SSA multiplication threshold must be zero or above the active lower tier");
        }
        let sqr_chain = [
            self.sqr_karatsuba,
            self.sqr_toom_cook_3,
            self.sqr_toom_cook_4,
            self.sqr_toom_cook_6,
            self.sqr_toom_cook_85,
        ];
        if !Validation::valid_threshold_chain(&sqr_chain) {
            return Err("squaring threshold chain must be positive and nondecreasing");
        }
        if !Validation::valid_ntt_crossover(self.sqr_ntt, self.sqr_karatsuba) {
            return Err("NTT squaring threshold must be zero or at least Karatsuba");
        }
        if !Validation::valid_ssa_crossover(
            self.sqr_ssa,
            self.sqr_ntt,
            self.sqr_toom_cook_85,
            &sqr_chain,
        ) {
            return Err("SSA squaring threshold must be zero or above the active lower tier");
        }
        if self.mul_mod_bnm1 != 0 && !Validation::valid_finite(self.mul_mod_bnm1) {
            return Err("MUL_MOD_BNM1_THRESHOLD must be zero or finite");
        }
        if !Validation::valid_finite(self.low_product_recursive) {
            return Err("LOW_PRODUCT_RECURSIVE_THRESHOLD must be finite");
        }
        if !Validation::valid_optional_crossover(self.low_product_full, self.low_product_recursive)
        {
            return Err("LOW_PRODUCT_FULL_THRESHOLD must be zero or exceed recursive low product");
        }
        if !Validation::valid_threshold_chain(&[self.burnikel_ziegler, self.newton_raphson]) {
            return Err("division threshold chain must be positive and nondecreasing");
        }
        if !Validation::valid_finite(self.montgomery_pow_mod)
            || !Validation::valid_finite(self.hgcd_crossover)
            || !Validation::valid_finite(self.extended_hgcd_crossover)
            || !Validation::valid_finite(self.radix_format_decimal_recursive)
            || !Validation::valid_finite(self.radix_parse_decimal_recursive)
        {
            return Err("algorithm crossovers must be positive and finite");
        }
        Ok(())
    }
}
