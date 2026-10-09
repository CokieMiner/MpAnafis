//! End-to-end production validation catalog exercising public `mp_anafis::MpUint` APIs.
//!
//! Includes both crossover-neighborhood widths and unbalanced/even holdout shapes
//! excluded from search so installation checks guard against isolated regressions.

use core::{hint::black_box, ops::Range};

use mp_anafis::MpUint;
use mp_tune::{ParsingAlgorithm, ParsingRunner};

use super::{HASH_A, HASH_B, InterleavedMeasure, Operands};

const MUL_BALANCED: [usize; 9] = [16, 20, 64, 192, 256, 512, 1_024, 2_048, 4_096];
const MUL_UNBALANCED: [(usize, usize); 4] = [(128, 32), (384, 96), (1_024, 128), (2_048, 256)];
const SQR_BALANCED: [usize; 8] = [16, 32, 128, 224, 384, 768, 2_048, 4_096];
const DIV_SHAPES: [(usize, usize); 6] = [
    (64, 32),
    (128, 64),
    (512, 256),
    (1_024, 512),
    (4_096, 2_048),
    (1_024, 128),
];
const POW_MOD_WIDTHS: [(usize, bool); 6] = [
    (32, true),
    (64, true),
    (128, true),
    (192, true),
    (256, true),
    (128, false),
];
const GCD_SHAPES: [(usize, usize); 6] = [
    (32, 32),
    (128, 128),
    (256, 256),
    (512, 512),
    (1_024, 1_024),
    (512, 128),
];
const XGCD_WIDTHS: [usize; 5] = [32, 64, 128, 256, 512];
const FORMAT_WIDTHS: [usize; 5] = [16, 48, 64, 256, 1_024];
const PARSE_CHUNKS: [usize; 5] = [64, 192, 320, 512, 1_024];

/// Static catalog metadata describing cell counts, family slices, and weights.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductionCatalog;

/// Executes every public production & holdout validation cell and emits `MP_ANAFIS_PRODUCTION=`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductionWorker;

impl ProductionCatalog {
    /// Family names and contiguous cell index ranges matching [`ProductionWorker::run`].
    #[must_use]
    pub fn families() -> Vec<(&'static str, Range<usize>)> {
        let counts = [
            ("mul_balanced", MUL_BALANCED.len()),
            ("mul_unbalanced", MUL_UNBALANCED.len()),
            ("sqr_balanced", SQR_BALANCED.len()),
            ("div_rem", DIV_SHAPES.len()),
            ("pow_mod", POW_MOD_WIDTHS.len()),
            ("gcd", GCD_SHAPES.len()),
            ("extended_gcd", XGCD_WIDTHS.len()),
            ("format_dec", FORMAT_WIDTHS.len()),
            ("parse_dec", PARSE_CHUNKS.len()),
        ];
        let mut cursor = 0_usize;
        let mut out = Vec::with_capacity(counts.len());
        for (name, len) in counts {
            let end = cursor.checked_add(len).expect("catalog size fits usize");
            out.push((name, cursor..end));
            cursor = end;
        }
        out
    }

    /// Equal per-cell weights across the entire production validation catalog.
    #[must_use]
    pub fn weights() -> Vec<u32> {
        let total = Self::families().last().map_or(0, |(_, range)| range.end);
        vec![1; total]
    }
}

impl ProductionWorker {
    /// Times every production cell with 3 inner samples and prints `MP_ANAFIS_PRODUCTION=...`.
    ///
    /// # Errors
    /// Returns an error if any public `MpUint` sanity check fails.
    pub fn run() -> Result<(), String> {
        let mut cells = Vec::with_capacity(ProductionCatalog::weights().len());
        time_mul_and_div(&mut cells)?;
        time_theory_and_convert(&mut cells)?;
        let line = cells
            .iter()
            .map(|&ps| ps.max(1).to_string())
            .collect::<Vec<_>>()
            .join(",");
        println!("MP_ANAFIS_PRODUCTION={line}");
        Ok(())
    }
}

fn time_mul_and_div(cells: &mut Vec<u128>) -> Result<(), String> {
    let zero = MpUint::from(0_u8);
    for &len in &MUL_BALANCED {
        let a = Operands::mp_uint(len, HASH_A);
        let b = Operands::mp_uint(len, HASH_B);
        if a.checked_mul(&b).is_none_or(|p| p == zero) {
            return Err(format!("production mul produced zero at {len} limbs"));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || drop(black_box(black_box(&a).checked_mul(black_box(&b)))),
            scale_iters(len, 400),
            3,
        ));
    }

    for &(len_a, len_b) in &MUL_UNBALANCED {
        let a = Operands::mp_uint(len_a, HASH_A);
        let b = Operands::mp_uint(len_b, HASH_B);
        if a.checked_mul(&b).is_none_or(|p| p == zero) {
            return Err(format!(
                "unbalanced mul produced zero at ({len_a}, {len_b})"
            ));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || drop(black_box(black_box(&a).checked_mul(black_box(&b)))),
            scale_iters(len_a, 300),
            3,
        ));
    }

    for &len in &SQR_BALANCED {
        let a = Operands::mp_uint(len, HASH_A);
        if a.checked_mul(&a).is_none_or(|p| p == zero) {
            return Err(format!("production sqr produced zero at {len} limbs"));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || drop(black_box(black_box(&a).checked_mul(black_box(&a)))),
            scale_iters(len, 400),
            3,
        ));
    }

    for &(num_len, den_len) in &DIV_SHAPES {
        let num = Operands::mp_uint(num_len, HASH_A);
        let den = Operands::mp_uint(den_len, HASH_B);
        let (q, r) = num
            .div_rem(&den)
            .ok_or_else(|| format!("div_rem failed at ({num_len}, {den_len})"))?;
        let reconstructed = q.checked_mul(&den).and_then(|p| p.checked_add(&r));
        if reconstructed.as_ref() != Some(&num) {
            return Err(format!("div_rem identity failed at ({num_len}, {den_len})"));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || drop(black_box(black_box(&num).div_rem(black_box(&den)))),
            scale_iters(num_len, 200),
            3,
        ));
    }
    Ok(())
}

fn time_theory_and_convert(cells: &mut Vec<u128>) -> Result<(), String> {
    let zero = MpUint::from(0_u8);
    for &(len, odd) in &POW_MOD_WIDTHS {
        let mod_limbs = if odd {
            Operands::odd_modulus(len, HASH_B)
        } else {
            Operands::even_modulus(len, HASH_B)
        };
        let modulus = Operands::mp_uint_from_limbs(&mod_limbs);
        let base = Operands::mp_uint(len.saturating_sub(1).max(1), HASH_A);
        let exp = Operands::mp_uint(len, HASH_A.wrapping_add(HASH_B));
        let res = base
            .pow_mod(&exp, &modulus)
            .ok_or_else(|| format!("pow_mod failed at {len} limbs"))?;
        if res >= modulus {
            return Err(format!("pow_mod result out of range at {len} limbs"));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || {
                drop(black_box(
                    black_box(&base).pow_mod(black_box(&exp), black_box(&modulus)),
                ));
            },
            1,
            3,
        ));
    }

    for &(len_a, len_b) in &GCD_SHAPES {
        let a = Operands::mp_uint(len_a, HASH_A);
        let b = Operands::mp_uint(len_b, HASH_B);
        if a.gcd(&b) == zero {
            return Err(format!("gcd produced zero at ({len_a}, {len_b})"));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || drop(black_box(black_box(&a).gcd(black_box(&b)))),
            scale_iters(len_a, 10),
            3,
        ));
    }

    for &len in &XGCD_WIDTHS {
        let a = Operands::mp_uint(len, HASH_A);
        let b = Operands::mp_uint(len, HASH_B);
        let (g, _, _) = a
            .extended_gcd(&b)
            .ok_or_else(|| format!("extended_gcd failed at {len} limbs"))?;
        if g == zero {
            return Err(format!("extended_gcd produced zero at {len} limbs"));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || drop(black_box(black_box(&a).extended_gcd(black_box(&b)))),
            1,
            3,
        ));
    }

    for &len in &FORMAT_WIDTHS {
        let a = Operands::mp_uint(len, HASH_A);
        if a.to_string().is_empty() {
            return Err(format!(
                "decimal format produced empty string at {len} limbs"
            ));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || drop(black_box(black_box(&a).to_string())),
            scale_iters(len, 100),
            3,
        ));
    }

    for &chunks in &PARSE_CHUNKS {
        let fixture = ParsingRunner::new(ParsingAlgorithm::Production, chunks, 10);
        let input = fixture.input().to_owned();
        let parsed = MpUint::from_str_radix(&input, 10)
            .map_err(|error| format!("parse_dec failed at {chunks} chunks: {error:?}"))?;
        if parsed == zero {
            return Err(format!("parse_dec produced zero at {chunks} chunks"));
        }
        cells.push(InterleavedMeasure::median_batch_samples(
            || drop(black_box(MpUint::from_str_radix(black_box(&input), 10))),
            scale_iters(chunks, 100),
            3,
        ));
    }
    Ok(())
}

fn scale_iters(size: usize, base: u32) -> u32 {
    if size >= 2_048 {
        2
    } else if size >= 512 {
        base.div_euclid(20).max(4)
    } else if size >= 128 {
        base.div_euclid(4).max(10)
    } else {
        base.max(10)
    }
}
