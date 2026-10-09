//! Unified in-process paired A/B/B/A crossover worker for all 10 kernel families.

use core::hint::black_box;

use mp_anafis_kernels::GcdDispatch;
#[cfg(not(target_pointer_width = "16"))]
use mp_tune::{CyclicProductAlgorithm, CyclicProductRunner};
use mp_tune::{
    DivisionAlgorithm, DivisionRunner, ExtendedGcdAlgorithm, ExtendedGcdRunner,
    FormattingAlgorithm, FormattingRunner, GcdAlgorithm, GcdRunner, LowProductAlgorithm,
    LowProductRunner, ModularPowAlgorithm, ModularPowRunner, MultiplicationAlgorithm,
    MultiplicationRunner, ParsingAlgorithm, ParsingRunner, SquaringAlgorithm, SquaringRunner,
    TuneDispatch,
};

use super::{CrossoverMeasure, HASH_A, HASH_B, InterleavedMeasure, Operands, ProbeQuality};

/// Parsed wire specification for `--pair=<family>:<base>:<cand>:<len>:<quality>:<iters>:<conf_bits>:<max_ratio>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParsedPair<'spec> {
    pub family: &'spec str,
    pub baseline: &'spec str,
    pub candidate: &'spec str,
    pub len: usize,
    pub quality: ProbeQuality,
    pub iterations: u32,
    pub confidence_bits: u32,
    pub maximum_ratio: u128,
}

/// Namespace executing verified symmetric paired comparisons for `--pair=...`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PairWorker;

impl PairWorker {
    /// Parses a colon-separated `--pair` specification.
    ///
    /// # Errors
    /// Returns a diagnostic if any field is missing or fails validation.
    pub fn parse_spec(spec: &str) -> Result<ParsedPair<'_>, String> {
        let parts: Vec<&str> = spec.split(':').collect();
        if parts.len() != 8 {
            return Err(format!(
                "expected 8 colon-separated pair fields, got '{spec}'"
            ));
        }
        let family = *parts.first().ok_or("missing family")?;
        let baseline = *parts.get(1).ok_or("missing baseline")?;
        let candidate = *parts.get(2).ok_or("missing candidate")?;
        let len = parts
            .get(3)
            .ok_or("missing len")?
            .parse::<usize>()
            .map_err(|error| format!("invalid len: {error}"))?;
        let quality = match *parts.get(4).ok_or("missing quality")? {
            "coarse" => ProbeQuality::Coarse,
            "precise" => ProbeQuality::Precise,
            other => return Err(format!("invalid probe quality '{other}'")),
        };
        let iterations = parts
            .get(5)
            .ok_or("missing iterations")?
            .parse::<u32>()
            .map_err(|error| format!("invalid iterations: {error}"))?;
        let confidence_bits = parts
            .get(6)
            .ok_or("missing confidence_bits")?
            .parse::<u32>()
            .map_err(|error| format!("invalid confidence_bits: {error}"))?;
        let maximum_ratio = parts
            .get(7)
            .ok_or("missing maximum_ratio")?
            .parse::<u128>()
            .map_err(|error| format!("invalid maximum_ratio: {error}"))?;
        if len == 0 || iterations == 0 {
            return Err("pair len and iterations must be positive".to_owned());
        }
        Ok(ParsedPair {
            family,
            baseline,
            candidate,
            len,
            quality,
            iterations,
            confidence_bits,
            maximum_ratio,
        })
    }

    /// Executes the requested pair comparison and prints `MP_ANAFIS_PAIR_RESULT=...`.
    ///
    /// # Errors
    /// Returns an error on malformed specs, unknown algorithm names, or result mismatch.
    pub fn run(spec: &str) -> Result<(), String> {
        let parsed = Self::parse_spec(spec)?;
        let (base_ns, cand_ns, upper_ppm) = match parsed.family {
            "mul" => run_mul(parsed)?,
            "sqr" => run_sqr(parsed)?,
            "low" => run_low(parsed)?,
            #[cfg(not(target_pointer_width = "16"))]
            "cyclic" => run_cyclic(parsed)?,
            "div" => run_div(parsed)?,
            "pow" => run_pow(parsed)?,
            "gcd" => run_gcd(parsed)?,
            "xgcd" => run_xgcd(parsed)?,
            "fmt" => run_fmt(parsed)?,
            "parse" => run_parse(parsed)?,
            other => return Err(format!("unsupported pair family '{other}'")),
        };
        println!(
            "MP_ANAFIS_PAIR_RESULT={},{},{}",
            base_ns.max(1),
            cand_ns.max(1),
            upper_ppm.max(1)
        );
        Ok(())
    }
}

fn measure_pair(
    parsed: ParsedPair<'_>,
    batch: u32,
    baseline: impl FnMut(),
    candidate: impl FnMut(),
) -> (u128, u128, u128) {
    let (base_time, cand_time, upper) = InterleavedMeasure::paired_batches(
        baseline,
        candidate,
        parsed.quality.batch(batch),
        parsed.quality.samples(),
        parsed.confidence_bits,
        parsed.maximum_ratio,
    );
    (base_time.as_nanos(), cand_time.as_nanos(), upper)
}

fn parse_mul_algorithm(name: &str) -> Result<MultiplicationAlgorithm, String> {
    match name {
        "production" => Ok(MultiplicationAlgorithm::Production),
        "schoolbook" => Ok(MultiplicationAlgorithm::Schoolbook),
        "karatsuba" => Ok(MultiplicationAlgorithm::Karatsuba),
        "toom3" => Ok(MultiplicationAlgorithm::ToomCook3),
        "toom4" => Ok(MultiplicationAlgorithm::ToomCook4),
        "toom6" => Ok(MultiplicationAlgorithm::ToomCook6),
        "toom85" => Ok(MultiplicationAlgorithm::ToomCook85),
        #[cfg(not(target_pointer_width = "16"))]
        "ntt" => Ok(MultiplicationAlgorithm::Ntt),
        #[cfg(not(target_pointer_width = "16"))]
        "ssa" => Ok(MultiplicationAlgorithm::SsaProduction),
        other => Err(format!("unknown mul algorithm '{other}'")),
    }
}

fn parse_sqr_algorithm(name: &str) -> Result<SquaringAlgorithm, String> {
    match name {
        "production" => Ok(SquaringAlgorithm::Production),
        "schoolbook" => Ok(SquaringAlgorithm::Schoolbook),
        "karatsuba" => Ok(SquaringAlgorithm::Karatsuba),
        "toom3" => Ok(SquaringAlgorithm::ToomCook3),
        "toom4" => Ok(SquaringAlgorithm::ToomCook4),
        "toom6" => Ok(SquaringAlgorithm::ToomCook6),
        "toom85" => Ok(SquaringAlgorithm::ToomCook85),
        #[cfg(not(target_pointer_width = "16"))]
        "ntt" => Ok(SquaringAlgorithm::Ntt),
        #[cfg(not(target_pointer_width = "16"))]
        "ssa" => Ok(SquaringAlgorithm::SsaProduction),
        other => Err(format!("unknown sqr algorithm '{other}'")),
    }
}

fn run_mul(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let base_algo = parse_mul_algorithm(parsed.baseline)?;
    let cand_algo = parse_mul_algorithm(parsed.candidate)?;
    let a = Operands::limbs(parsed.len, HASH_A);
    let b = Operands::limbs(parsed.len, HASH_B);
    let out_len = parsed.len.checked_mul(2).ok_or("product length overflow")?;
    let mut dst_base = vec![0; out_len];
    let mut dst_cand = vec![0; out_len];
    let mut base_runner = MultiplicationRunner::new(base_algo, parsed.len, parsed.len);
    let mut cand_runner = MultiplicationRunner::new(cand_algo, parsed.len, parsed.len);
    base_runner.run(&mut dst_base, &a, &b);
    cand_runner.run(&mut dst_cand, &a, &b);
    if dst_base != dst_cand {
        return Err(format!(
            "mul mismatch ({} vs {}) at {} limbs",
            parsed.baseline, parsed.candidate, parsed.len
        ));
    }
    let mut base_call = base_runner.prepare(&mut dst_base, &a, &b);
    let mut cand_call = cand_runner.prepare(&mut dst_cand, &a, &b);
    let batch = CrossoverMeasure::balanced_batch(parsed.iterations, parsed.len);
    Ok(measure_pair(
        parsed,
        batch,
        || black_box(&mut base_call).run(),
        || black_box(&mut cand_call).run(),
    ))
}

fn run_sqr(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let base_algo = parse_sqr_algorithm(parsed.baseline)?;
    let cand_algo = parse_sqr_algorithm(parsed.candidate)?;
    let a = Operands::limbs(parsed.len, HASH_A);
    let out_len = parsed.len.checked_mul(2).ok_or("square length overflow")?;
    let mut dst_base = vec![0; out_len];
    let mut dst_cand = vec![0; out_len];
    let mut base_runner = SquaringRunner::new(base_algo, parsed.len);
    let mut cand_runner = SquaringRunner::new(cand_algo, parsed.len);
    base_runner.run(&mut dst_base, &a);
    cand_runner.run(&mut dst_cand, &a);
    if dst_base != dst_cand {
        return Err(format!(
            "sqr mismatch ({} vs {}) at {} limbs",
            parsed.baseline, parsed.candidate, parsed.len
        ));
    }
    let mut base_call = base_runner.prepare(&mut dst_base, &a);
    let mut cand_call = cand_runner.prepare(&mut dst_cand, &a);
    let batch = CrossoverMeasure::balanced_batch(parsed.iterations, parsed.len);
    Ok(measure_pair(
        parsed,
        batch,
        || black_box(&mut base_call).run(),
        || black_box(&mut cand_call).run(),
    ))
}

fn run_low(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let parse_algo = |name: &str| match name {
        "schoolbook" => Ok(LowProductAlgorithm::Schoolbook),
        "mulders" => Ok(LowProductAlgorithm::Mulders),
        "full" => Ok(LowProductAlgorithm::Full),
        other => Err(format!("unknown low algorithm '{other}'")),
    };
    let base_algo = parse_algo(parsed.baseline)?;
    let cand_algo = parse_algo(parsed.candidate)?;
    let a = Operands::limbs(parsed.len, HASH_A);
    let b = Operands::limbs(parsed.len, HASH_B);
    let mut dst_base = vec![0; parsed.len];
    let mut dst_cand = vec![0; parsed.len];
    let mut base_runner = LowProductRunner::new(base_algo, parsed.len);
    let mut cand_runner = LowProductRunner::new(cand_algo, parsed.len);
    base_runner.run(&mut dst_base, &a, &b);
    cand_runner.run(&mut dst_cand, &a, &b);
    if dst_base != dst_cand {
        return Err(format!(
            "low product mismatch ({} vs {}) at {} limbs",
            parsed.baseline, parsed.candidate, parsed.len
        ));
    }
    let mut base_call = base_runner.prepare(&mut dst_base, &a, &b);
    let mut cand_call = cand_runner.prepare(&mut dst_cand, &a, &b);
    let batch = CrossoverMeasure::balanced_batch(parsed.iterations, parsed.len);
    Ok(measure_pair(
        parsed,
        batch,
        || black_box(&mut base_call).run(),
        || black_box(&mut cand_call).run(),
    ))
}

#[cfg(not(target_pointer_width = "16"))]
fn run_cyclic(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let parse_algo = |name: &str| match name {
        "full" => Ok(CyclicProductAlgorithm::Full),
        "cyclic" => Ok(CyclicProductAlgorithm::Cyclic),
        "production" => Ok(CyclicProductAlgorithm::Production),
        other => Err(format!("unknown cyclic algorithm '{other}'")),
    };
    let base_algo = parse_algo(parsed.baseline)?;
    let cand_algo = parse_algo(parsed.candidate)?;
    let a = Operands::limbs(parsed.len, HASH_A);
    let b = Operands::limbs(parsed.len, HASH_B);
    let mut base_runner = CyclicProductRunner::new(&a, &b, parsed.len);
    let mut cand_runner = CyclicProductRunner::new(&a, &b, parsed.len);
    let normalize_zero = |slice: &[usize]| -> Vec<usize> {
        if slice.iter().all(|&word| word == usize::MAX) {
            vec![0; slice.len()]
        } else {
            slice.to_vec()
        }
    };
    if normalize_zero(base_runner.run(base_algo)) != normalize_zero(cand_runner.run(cand_algo)) {
        return Err(format!(
            "cyclic product mismatch ({} vs {}) at {} limbs",
            parsed.baseline, parsed.candidate, parsed.len
        ));
    }
    let batch = CrossoverMeasure::balanced_batch(parsed.iterations, parsed.len);
    Ok(measure_pair(
        parsed,
        batch,
        || {
            let _ = black_box(base_runner.run(base_algo));
        },
        || {
            let _ = black_box(cand_runner.run(cand_algo));
        },
    ))
}

fn run_div(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let parse_algo = |name: &str| match name {
        "alg_d" => Ok(DivisionAlgorithm::<true>::AlgorithmD),
        "burnikel" => Ok(DivisionAlgorithm::<true>::BurnikelZiegler),
        "newton" => Ok(DivisionAlgorithm::<true>::NewtonRaphson),
        "production" => Ok(DivisionAlgorithm::<true>::Production),
        other => Err(format!("unknown div algorithm '{other}'")),
    };
    let base_algo = parse_algo(parsed.baseline)?;
    let cand_algo = parse_algo(parsed.candidate)?;
    let num_len = parsed
        .len
        .checked_mul(2)
        .ok_or("dividend length overflow")?;
    let num = Operands::limbs(num_len, HASH_A);
    let den = Operands::limbs(parsed.len, HASH_B);
    let mut base_runner = DivisionRunner::new(&num, &den);
    let mut cand_runner = DivisionRunner::new(&num, &den);
    base_runner.run(base_algo);
    cand_runner.run(cand_algo);
    if base_runner.quotient_limbs() != cand_runner.quotient_limbs()
        || base_runner.remainder_limbs() != cand_runner.remainder_limbs()
    {
        return Err(format!(
            "division mismatch ({} vs {}) at {} divisor limbs",
            parsed.baseline, parsed.candidate, parsed.len
        ));
    }
    let batch = CrossoverMeasure::balanced_batch(parsed.iterations, parsed.len);
    Ok(measure_pair(
        parsed,
        batch,
        || {
            base_runner.run(base_algo);
            let _ = black_box(base_runner.quotient_limbs());
        },
        || {
            cand_runner.run(cand_algo);
            let _ = black_box(cand_runner.quotient_limbs());
        },
    ))
}

fn run_pow(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let parse_algo = |name: &str| match name {
        "montgomery" => Ok(ModularPowAlgorithm::Montgomery),
        "barrett" => Ok(ModularPowAlgorithm::Barrett),
        "production" => Ok(ModularPowAlgorithm::Production),
        other => Err(format!("unknown pow algorithm '{other}'")),
    };
    let base_algo = parse_algo(parsed.baseline)?;
    let cand_algo = parse_algo(parsed.candidate)?;
    let modulus = Operands::odd_modulus(parsed.len, HASH_B);
    let mut base = Operands::limbs(parsed.len, HASH_A);
    if let Some(top) = base.last_mut() {
        *top >>= 1;
    }
    let exp = Operands::limbs(parsed.len, HASH_A.wrapping_add(HASH_B));
    let mut base_runner = ModularPowRunner::new(&base, &exp, &modulus);
    let mut cand_runner = ModularPowRunner::new(&base, &exp, &modulus);
    if base_runner.run(base_algo) != cand_runner.run(cand_algo) {
        return Err(format!(
            "pow_mod mismatch ({} vs {}) at {} limbs",
            parsed.baseline, parsed.candidate, parsed.len
        ));
    }
    Ok(measure_pair(
        parsed,
        parsed.iterations.max(1),
        || drop(black_box(base_runner.run(base_algo))),
        || drop(black_box(cand_runner.run(cand_algo))),
    ))
}

fn run_gcd(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let parse_algo = |name: &str| match name {
        "lehmer" => Ok(GcdAlgorithm::Lehmer),
        "hgcd" => Ok(GcdAlgorithm::HalfGcd),
        "production" => Ok(GcdAlgorithm::Production),
        other => Err(format!("unknown gcd algorithm '{other}'")),
    };
    let base_algo = parse_algo(parsed.baseline)?;
    let cand_algo = parse_algo(parsed.candidate)?;
    let pairs = Operands::limb_pairs(4, parsed.len, parsed.len);
    let mut base_runners: Vec<_> = pairs.iter().map(|(a, b)| GcdRunner::new(a, b)).collect();
    let mut cand_runners: Vec<_> = pairs.iter().map(|(a, b)| GcdRunner::new(a, b)).collect();
    for (b_run, c_run) in base_runners.iter_mut().zip(&mut cand_runners) {
        if b_run.run(base_algo) != c_run.run(cand_algo) {
            return Err(format!(
                "gcd mismatch ({} vs {}) at {} limbs",
                parsed.baseline, parsed.candidate, parsed.len
            ));
        }
    }
    Ok(measure_pair(
        parsed,
        parsed.iterations.max(1),
        || {
            for runner in &mut base_runners {
                drop(black_box(runner.run(base_algo)));
            }
        },
        || {
            for runner in &mut cand_runners {
                drop(black_box(runner.run(cand_algo)));
            }
        },
    ))
}

fn run_xgcd(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let parse_algo = |name: &str| match name {
        "lehmer" => Ok(ExtendedGcdAlgorithm::Lehmer),
        "hgcd" => Ok(ExtendedGcdAlgorithm::HalfGcd),
        "production" => Ok(ExtendedGcdAlgorithm::Production),
        other => Err(format!("unknown xgcd algorithm '{other}'")),
    };
    let base_algo = parse_algo(parsed.baseline)?;
    let cand_algo = parse_algo(parsed.candidate)?;
    let operand_len = parsed
        .len
        .checked_add(TuneDispatch::EXTENDED_GCD_WIDE_THRESHOLD)
        .ok_or("xgcd operand length overflow")?;
    let pairs = Operands::limb_pairs(4, operand_len, operand_len);
    let mut base_runners: Vec<_> = pairs
        .iter()
        .map(|(a, b)| ExtendedGcdRunner::new(a, b))
        .collect();
    let mut cand_runners: Vec<_> = pairs
        .iter()
        .map(|(a, b)| ExtendedGcdRunner::new(a, b))
        .collect();
    for ((a, b), (b_run, c_run)) in pairs
        .iter()
        .zip(base_runners.iter_mut().zip(&mut cand_runners))
    {
        let b_pos = b_run.run(base_algo);
        let c_pos = c_run.run(cand_algo);
        let lhs = Operands::mp_uint_from_limbs(a);
        let rhs = Operands::mp_uint_from_limbs(b);
        let verify_bezout = |x_pos: bool, run: &ExtendedGcdRunner| -> bool {
            let g = Operands::mp_uint_from_limbs(run.gcd_limbs());
            let x = Operands::mp_uint_from_limbs(run.x_limbs());
            let y = Operands::mp_uint_from_limbs(run.y_limbs());
            let (left_term, right_term) = (lhs.checked_mul(&x), rhs.checked_mul(&y));
            if x_pos {
                left_term.is_some() && left_term == right_term.and_then(|prod| prod.checked_add(&g))
            } else {
                right_term.is_some()
                    && right_term == left_term.and_then(|prod| prod.checked_add(&g))
            }
        };
        if b_run.gcd_limbs() != c_run.gcd_limbs()
            || !verify_bezout(b_pos, b_run)
            || !verify_bezout(c_pos, c_run)
        {
            return Err(format!(
                "xgcd mismatch ({} vs {}) at {} active limbs",
                parsed.baseline, parsed.candidate, parsed.len
            ));
        }
    }
    Ok(measure_pair(
        parsed,
        parsed.iterations.max(1),
        || {
            for runner in &mut base_runners {
                let _ = black_box(runner.run(base_algo));
            }
        },
        || {
            for runner in &mut cand_runners {
                let _ = black_box(runner.run(cand_algo));
            }
        },
    ))
}

fn run_fmt(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let parse_algo = |name: &str| match name {
        "schoolbook" => Ok(FormattingAlgorithm::Schoolbook),
        "recursive" => Ok(FormattingAlgorithm::Recursive),
        other => Err(format!("unknown fmt algorithm '{other}'")),
    };
    let base_algo = parse_algo(parsed.baseline)?;
    let cand_algo = parse_algo(parsed.candidate)?;
    let mut base_runner = FormattingRunner::new(base_algo, parsed.len, 10);
    let mut cand_runner = FormattingRunner::new(cand_algo, parsed.len, 10);
    if base_runner.output() != cand_runner.output() {
        return Err(format!(
            "decimal format mismatch ({} vs {}) at {} limbs",
            parsed.baseline, parsed.candidate, parsed.len
        ));
    }
    let batch = CrossoverMeasure::balanced_batch(parsed.iterations, parsed.len);
    Ok(measure_pair(
        parsed,
        batch,
        || black_box(&mut base_runner).run(),
        || black_box(&mut cand_runner).run(),
    ))
}

fn run_parse(parsed: ParsedPair<'_>) -> Result<(u128, u128, u128), String> {
    let parse_algo = |name: &str| match name {
        "schoolbook" => Ok(ParsingAlgorithm::Schoolbook),
        "recursive" => Ok(ParsingAlgorithm::Recursive),
        "production" => Ok(ParsingAlgorithm::Production),
        other => Err(format!("unknown parse algorithm '{other}'")),
    };
    let base_algo = parse_algo(parsed.baseline)?;
    let cand_algo = parse_algo(parsed.candidate)?;
    let base_runner = ParsingRunner::new(base_algo, parsed.len, 10);
    let cand_runner = ParsingRunner::new(cand_algo, parsed.len, 10);
    if !base_runner.verify() || !cand_runner.verify() || base_runner.run() != cand_runner.run() {
        return Err(format!(
            "decimal parse mismatch ({} vs {}) at {} chunks",
            parsed.baseline, parsed.candidate, parsed.len
        ));
    }
    let batch = CrossoverMeasure::balanced_batch(parsed.iterations, parsed.len);
    Ok(measure_pair(
        parsed,
        batch,
        || drop(black_box(base_runner.run())),
        || drop(black_box(cand_runner.run())),
    ))
}
