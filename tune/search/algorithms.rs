//! Sustained paired crossover searches for division, modular pow, GCD, and decimal conversion.

use mp_anafis_kernels::ConvertDispatch;
use mp_tune::TuneDispatch;

use super::{CrossoverRequest, TuneSession};

const BURNIKEL_SIZES: [usize; 11] = [16, 24, 32, 40, 48, 64, 80, 96, 128, 192, 256];
const NEWTON_SIZES: [usize; 11] = [
    256, 384, 512, 768, 1_024, 1_536, 2_048, 3_072, 4_096, 6_144, 8_192,
];
const POW_MOD_SIZES: [usize; 14] = [
    32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 256, 384, 512,
];
const HGCD_SIZES: [usize; 11] = [48, 64, 96, 128, 192, 256, 384, 512, 768, 1_024, 1_536];
const EXTENDED_HGCD_SIZES: [usize; 10] = [24, 32, 48, 64, 96, 128, 192, 256, 384, 512];
const FORMAT_DEC_SIZES: [usize; 15] = [
    8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128, 192, 256, 384, 512,
];
const PARSE_DEC_SIZES: [usize; 13] = [
    36, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512, 768, 1_024,
];

/// Tuning drivers for non-tower algorithm crossovers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AlgorithmTuner;

impl AlgorithmTuner {
    /// Tunes `BURNIKEL_ZIEGLER_THRESHOLD` and `NEWTON_RAPHSON_THRESHOLD`.
    pub fn division(session: &mut TuneSession) {
        println!("\nDivision crossovers (Algorithm D -> Burnikel-Ziegler -> Newton-Raphson)");
        let bz_scoring = session.profile;
        let bz_req = CrossoverRequest {
            family: "div",
            baseline: "alg_d",
            candidate: "burnikel",
            start: BURNIKEL_SIZES[0],
            sizes: &BURNIKEL_SIZES,
            tag: "Algorithm D -> Burnikel-Ziegler",
            iterations: 1,
        };
        match session.search_crossover(&bz_scoring, bz_req) {
            Ok(Some(crossover)) => {
                session.profile.burnikel_ziegler = crossover;
                session.record("BURNIKEL_ZIEGLER_THRESHOLD", crossover.to_string());
            }
            Ok(None) => {
                let retained = session.profile.burnikel_ziegler;
                session.record("BURNIKEL_ZIEGLER_THRESHOLD", format!("retained {retained}"));
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record("BURNIKEL_ZIEGLER_THRESHOLD", format!("failed: {error}"));
                return;
            }
        }

        let nr_scoring = session.profile;
        let nr_req = CrossoverRequest {
            family: "div",
            baseline: "burnikel",
            candidate: "newton",
            start: session.profile.burnikel_ziegler.max(NEWTON_SIZES[0]),
            sizes: &NEWTON_SIZES,
            tag: "Burnikel-Ziegler -> Newton-Raphson",
            iterations: 1,
        };
        match session.search_crossover(&nr_scoring, nr_req) {
            Ok(Some(crossover)) => {
                session.profile.newton_raphson = crossover.max(session.profile.burnikel_ziegler);
                session.record(
                    "NEWTON_RAPHSON_THRESHOLD",
                    session.profile.newton_raphson.to_string(),
                );
            }
            Ok(None) => {
                session.profile.newton_raphson = session
                    .profile
                    .newton_raphson
                    .max(session.profile.burnikel_ziegler);
                let retained = session.profile.newton_raphson;
                session.record("NEWTON_RAPHSON_THRESHOLD", format!("retained {retained}"));
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record("NEWTON_RAPHSON_THRESHOLD", format!("failed: {error}"));
            }
        }
    }

    /// Tunes `MONTGOMERY_POW_MOD_THRESHOLD` (Montgomery -> Barrett modular exponentiation).
    pub fn modular_pow(session: &mut TuneSession) {
        println!("\nModular exponentiation crossover (Montgomery -> Barrett)");
        let scoring = session.profile;
        let request = CrossoverRequest {
            family: "pow",
            baseline: "montgomery",
            candidate: "barrett",
            start: POW_MOD_SIZES[0],
            sizes: &POW_MOD_SIZES,
            tag: "Montgomery -> Barrett pow_mod",
            iterations: 1,
        };
        match session.search_crossover(&scoring, request) {
            Ok(Some(crossover)) => {
                session.profile.montgomery_pow_mod = crossover;
                session.record("MONTGOMERY_POW_MOD_THRESHOLD", crossover.to_string());
            }
            Ok(None) => {
                let retained = session.profile.montgomery_pow_mod;
                session.record(
                    "MONTGOMERY_POW_MOD_THRESHOLD",
                    format!("retained {retained}"),
                );
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record("MONTGOMERY_POW_MOD_THRESHOLD", format!("failed: {error}"));
            }
        }
    }

    /// Tunes `HGCD_CROSSOVER_THRESHOLD` and `EXTENDED_HGCD_CROSSOVER_THRESHOLD`.
    pub fn gcd(session: &mut TuneSession) {
        println!("\nGCD crossovers (Lehmer -> Half-GCD)");
        let gcd_scoring = session.profile;
        let gcd_req = CrossoverRequest {
            family: "gcd",
            baseline: "lehmer",
            candidate: "hgcd",
            start: HGCD_SIZES[0],
            sizes: &HGCD_SIZES,
            tag: "Lehmer -> Half-GCD",
            iterations: 1,
        };
        match session.search_crossover(&gcd_scoring, gcd_req) {
            Ok(Some(crossover)) => {
                session.profile.hgcd_crossover = crossover;
                session.record("HGCD_CROSSOVER_THRESHOLD", crossover.to_string());
            }
            Ok(None) => {
                let retained = session.profile.hgcd_crossover;
                session.record("HGCD_CROSSOVER_THRESHOLD", format!("retained {retained}"));
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record("HGCD_CROSSOVER_THRESHOLD", format!("failed: {error}"));
                return;
            }
        }

        let xgcd_scoring = session.profile;
        let xgcd_req = CrossoverRequest {
            family: "xgcd",
            baseline: "lehmer",
            candidate: "hgcd",
            start: EXTENDED_HGCD_SIZES[0],
            sizes: &EXTENDED_HGCD_SIZES,
            tag: "Extended Lehmer -> Extended Half-GCD",
            iterations: 1,
        };
        match session.search_crossover(&xgcd_scoring, xgcd_req) {
            Ok(Some(crossover)) => {
                session.profile.extended_hgcd_crossover = crossover;
                session.record("EXTENDED_HGCD_CROSSOVER_THRESHOLD", crossover.to_string());
            }
            Ok(None) => {
                let retained = session.profile.extended_hgcd_crossover;
                session.record(
                    "EXTENDED_HGCD_CROSSOVER_THRESHOLD",
                    format!("retained {retained}"),
                );
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record(
                    "EXTENDED_HGCD_CROSSOVER_THRESHOLD",
                    format!("failed: {error}"),
                );
            }
        }
    }

    /// Tunes `RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD` and `RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD`.
    pub fn conversion(session: &mut TuneSession) {
        println!("\nDecimal conversion crossovers (formatting and parsing)");
        let fmt_scoring = session.profile;
        let fmt_req = CrossoverRequest {
            family: "fmt",
            baseline: "schoolbook",
            candidate: "recursive",
            start: FORMAT_DEC_SIZES[0],
            sizes: &FORMAT_DEC_SIZES,
            tag: "Schoolbook -> Recursive decimal format",
            iterations: 1,
        };
        match session.search_crossover(&fmt_scoring, fmt_req) {
            Ok(Some(crossover)) => {
                session.profile.radix_format_decimal_recursive = crossover;
                session.record(
                    "RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD",
                    crossover.to_string(),
                );
            }
            Ok(None) => {
                let retained = session.profile.radix_format_decimal_recursive;
                session.record(
                    "RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD",
                    format!("retained {retained}"),
                );
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record(
                    "RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD",
                    format!("failed: {error}"),
                );
                return;
            }
        }

        let parse_scoring = session.profile;
        let parse_start = TuneDispatch::RADIX_PARSE_LEAF_CHUNKS.saturating_add(1);
        let parse_req = CrossoverRequest {
            family: "parse",
            baseline: "schoolbook",
            candidate: "recursive",
            start: parse_start,
            sizes: &PARSE_DEC_SIZES,
            tag: "Schoolbook -> Recursive decimal parse",
            iterations: 1,
        };
        match session.search_crossover(&parse_scoring, parse_req) {
            Ok(Some(crossover)) => {
                session.profile.radix_parse_decimal_recursive = crossover.max(parse_start);
                session.record(
                    "RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD",
                    session.profile.radix_parse_decimal_recursive.to_string(),
                );
            }
            Ok(None) => {
                let retained = session.profile.radix_parse_decimal_recursive;
                session.record(
                    "RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD",
                    format!("retained {retained}"),
                );
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record(
                    "RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD",
                    format!("failed: {error}"),
                );
            }
        }
    }
}
