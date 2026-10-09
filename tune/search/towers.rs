//! Multiplication, squaring, transform (NTT/SSA), cyclic-product, and low-product crossovers.

use core::cmp::max;

use super::{CrossoverRequest, Parameter, TuneSession, TuningProfile};

const ITERATIONS: u32 = 1;
const MAX_TOWER_PASSES: usize = 4;
const CONVERGENCE_TOLERANCE: usize = 8;

const KARATSUBA_SIZES: [usize; 17] = [
    8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192,
];
const TOOM3_SIZES: [usize; 16] = [
    24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320,
];
const TOOM4_SIZES: [usize; 16] = [
    64, 80, 96, 112, 128, 160, 192, 208, 224, 256, 288, 320, 384, 512, 640, 768,
];
const TOOM6_SIZES: [usize; 14] = [
    256, 384, 512, 640, 768, 896, 1_024, 1_280, 1_536, 1_792, 2_048, 2_560, 3_072, 4_096,
];
const TOOM85_SIZES: [usize; 14] = [
    768, 1_024, 1_280, 1_536, 1_792, 2_048, 2_560, 3_072, 3_584, 4_096, 5_120, 6_144, 7_168, 8_192,
];
#[cfg(not(target_pointer_width = "16"))]
const NTT_SIZES: [usize; 18] = [
    64, 96, 128, 160, 192, 224, 256, 320, 384, 512, 640, 768, 1_024, 1_280, 1_536, 2_048, 3_072,
    4_096,
];
#[cfg(not(target_pointer_width = "16"))]
const SSA_SIZES: [usize; 10] = [
    1_024, 1_536, 2_048, 3_072, 4_096, 6_144, 8_192, 12_288, 16_384, 32_768,
];
#[cfg(not(target_pointer_width = "16"))]
const CYCLIC_SIZES: [usize; 11] = [
    512, 768, 1_024, 1_536, 2_048, 3_072, 4_096, 6_144, 8_192, 12_288, 16_384,
];
const LOW_RECURSIVE_SIZES: [usize; 9] = [24, 32, 40, 48, 64, 80, 96, 128, 160];
const LOW_FULL_SIZES: [usize; 10] = [128, 160, 192, 256, 320, 384, 448, 512, 768, 1_024];

#[derive(Clone, Copy, Debug)]
struct Candidate {
    name: &'static str,
    sizes: &'static [usize],
    min_next_start: usize,
}

const LOWER_CANDIDATES: [Candidate; 3] = [
    Candidate {
        name: "karatsuba",
        sizes: &KARATSUBA_SIZES,
        min_next_start: 16,
    },
    Candidate {
        name: "toom3",
        sizes: &TOOM3_SIZES,
        min_next_start: 32,
    },
    Candidate {
        name: "toom4",
        sizes: &TOOM4_SIZES,
        min_next_start: 128,
    },
];

const ALL_CONVENTIONAL_CANDIDATES: [Candidate; 5] = [
    LOWER_CANDIDATES[0],
    LOWER_CANDIDATES[1],
    LOWER_CANDIDATES[2],
    Candidate {
        name: "toom6",
        sizes: &TOOM6_SIZES,
        min_next_start: 256,
    },
    Candidate {
        name: "toom85",
        sizes: &TOOM85_SIZES,
        min_next_start: 512,
    },
];

const MUL_FIELDS: [Parameter; 5] = [
    Parameter::KARATSUBA_THRESHOLD,
    Parameter::TOOM_COOK_THRESHOLD,
    Parameter::TOOM_COOK_4_THRESHOLD,
    Parameter::TOOM_COOK_6_THRESHOLD,
    Parameter::TOOM_COOK_85_THRESHOLD,
];

const SQR_FIELDS: [Parameter; 5] = [
    Parameter::SQR_KARATSUBA_THRESHOLD,
    Parameter::SQR_TOOM_COOK_THRESHOLD,
    Parameter::SQR_TOOM_COOK_4_THRESHOLD,
    Parameter::SQR_TOOM_COOK_6_THRESHOLD,
    Parameter::SQR_TOOM_COOK_85_THRESHOLD,
];

/// Tuning drivers for multiplication, squaring, transforms, cyclic, and low products.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TowerTuner;

impl TowerTuner {
    /// Tunes multiplication & squaring conventional towers, NTT, and SSA.
    pub fn mul_and_transforms(session: &mut TuneSession) {
        tune_family_tower_and_transforms(session, true);
        tune_family_tower_and_transforms(session, false);
    }

    /// Tunes `MUL_MOD_BNM1_THRESHOLD` (full product + fold vs cyclic CRT transform).
    pub fn cyclic_product(session: &mut TuneSession) {
        println!("\nCyclic product transition (Full -> Cyclic)");
        #[cfg(not(target_pointer_width = "16"))]
        {
            let scoring = session.profile;
            let request = CrossoverRequest {
                family: "cyclic",
                baseline: "full",
                candidate: "cyclic",
                start: CYCLIC_SIZES[0],
                sizes: &CYCLIC_SIZES,
                tag: "Full -> Cyclic mul_mod_bnm1",
                iterations: ITERATIONS,
            };
            match session.search_crossover(&scoring, request) {
                Ok(Some(crossover)) => {
                    session.profile.mul_mod_bnm1 = crossover;
                    session.record("MUL_MOD_BNM1_THRESHOLD", crossover.to_string());
                }
                Ok(None) => {
                    session.profile.mul_mod_bnm1 = 0;
                    session.record(
                        "MUL_MOD_BNM1_THRESHOLD",
                        "0 (disabled; full product faster)",
                    );
                }
                Err(error) => {
                    session.harness.reject(&error);
                    session.record("MUL_MOD_BNM1_THRESHOLD", format!("failed: {error}"));
                }
            }
        }
        #[cfg(target_pointer_width = "16")]
        session.record("MUL_MOD_BNM1_THRESHOLD", "unavailable on 16-bit targets");
    }

    /// Tunes `LOW_PRODUCT_RECURSIVE_THRESHOLD` and `LOW_PRODUCT_FULL_THRESHOLD`.
    pub fn low_product(session: &mut TuneSession) {
        println!("\nLow product tiers");
        let rec_scoring = session.profile;
        let rec_req = CrossoverRequest {
            family: "low",
            baseline: "schoolbook",
            candidate: "mulders",
            start: LOW_RECURSIVE_SIZES[0],
            sizes: &LOW_RECURSIVE_SIZES,
            tag: "Schoolbook -> Mulders low product",
            iterations: ITERATIONS,
        };
        match session.search_crossover(&rec_scoring, rec_req) {
            Ok(Some(crossover)) => {
                session.profile.low_product_recursive = crossover;
                session.record("LOW_PRODUCT_RECURSIVE_THRESHOLD", crossover.to_string());
            }
            Ok(None) => {
                let retained = session.profile.low_product_recursive;
                session.record(
                    "LOW_PRODUCT_RECURSIVE_THRESHOLD",
                    format!("retained {retained}"),
                );
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record(
                    "LOW_PRODUCT_RECURSIVE_THRESHOLD",
                    format!("failed: {error}"),
                );
                return;
            }
        }

        let full_scoring = session.profile;
        let full_req = CrossoverRequest {
            family: "low",
            baseline: "mulders",
            candidate: "full",
            start: session.profile.low_product_recursive.saturating_add(1),
            sizes: &LOW_FULL_SIZES,
            tag: "Mulders -> Full low product",
            iterations: ITERATIONS,
        };
        match session.search_crossover(&full_scoring, full_req) {
            Ok(Some(crossover)) => {
                session.profile.low_product_full = crossover;
                session.record("LOW_PRODUCT_FULL_THRESHOLD", crossover.to_string());
            }
            Ok(None) => {
                session.profile.low_product_full = 0;
                session.record("LOW_PRODUCT_FULL_THRESHOLD", "0 (disabled; Mulders faster)");
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record("LOW_PRODUCT_FULL_THRESHOLD", format!("failed: {error}"));
            }
        }
    }
}

fn tune_family_tower_and_transforms(session: &mut TuneSession, is_mul: bool) {
    let (family, heading, fields, reconcile): (
        &str,
        &str,
        &[Parameter; 5],
        fn(&mut TuningProfile),
    ) = if is_mul {
        (
            "mul",
            "Multiplication",
            &MUL_FIELDS,
            reconcile_multiplication_gates,
        )
    } else {
        ("sqr", "Squaring", &SQR_FIELDS, reconcile_squaring_gates)
    };
    println!("\n{heading} tiers");

    #[cfg(target_pointer_width = "16")]
    {
        tune_conventional_tower(
            session,
            family,
            &ALL_CONVENTIONAL_CANDIDATES,
            fields,
            is_mul,
            reconcile,
        );
        return;
    }

    #[cfg(not(target_pointer_width = "16"))]
    {
        tune_conventional_tower(
            session,
            family,
            &LOWER_CANDIDATES,
            fields,
            is_mul,
            reconcile,
        );
        let Some(ntt_cross) = tune_ntt(session, is_mul) else {
            return;
        };
        if ntt_cross == 0 || ntt_cross > 256 {
            tune_conventional_tower(
                session,
                family,
                &ALL_CONVENTIONAL_CANDIDATES,
                fields,
                is_mul,
                reconcile,
            );
            let _ = tune_ntt(session, is_mul);
        } else {
            if is_mul {
                session.profile.toom_cook_6 = usize::MAX - 1;
                session.profile.toom_cook_85 = usize::MAX - 1;
            } else {
                session.profile.sqr_toom_cook_6 = usize::MAX - 1;
                session.profile.sqr_toom_cook_85 = usize::MAX - 1;
            }
            reconcile(&mut session.profile);
            if let Some(tail) = fields.get(3..) {
                record_parameters(session, tail);
            }
        }
        tune_ssa(session, is_mul, reconcile);
    }
}

fn tune_conventional_tower(
    session: &mut TuneSession,
    family: &str,
    candidates: &[Candidate],
    fields: &[Parameter; 5],
    is_mul: bool,
    reconcile: fn(&mut TuningProfile),
) {
    let mut previous = Vec::new();
    for pass in 1..=MAX_TOWER_PASSES {
        if pass > 1 {
            println!("\n  Fixed-point pass {pass}");
        }
        let mut scoring = session.profile;
        if is_mul {
            scoring.ntt = 0;
            scoring.ssa = 0;
        } else {
            scoring.sqr_ntt = 0;
            scoring.sqr_ssa = 0;
        }
        let original = session.profile;
        let Some(thresholds) = walk_tower_pass(session, &scoring, family, candidates) else {
            session.profile = original;
            return;
        };
        for (parameter, &value) in fields.iter().zip(&thresholds) {
            (parameter.set)(&mut session.profile, value);
        }
        reconcile(&mut session.profile);
        if converged(&previous, &thresholds) {
            println!("  {family} tower converged after {pass} pass(es)");
            if let Some(active) = fields.get(..candidates.len()) {
                record_parameters(session, active);
            }
            return;
        }
        previous = thresholds;
    }
    if let Some(active) = fields.get(..candidates.len()) {
        record_parameters(session, active);
    }
}

fn walk_tower_pass(
    session: &mut TuneSession,
    scoring: &TuningProfile,
    family: &str,
    candidates: &[Candidate],
) -> Option<Vec<usize>> {
    let mut thresholds = vec![usize::MAX - 1; candidates.len()];
    let mut stack: Vec<(Option<usize>, &str, usize)> = vec![(None, "schoolbook", 8)];
    let mut index = 0;
    while let Some(cand) = candidates.get(index) {
        let (reign_idx, reign_name, reign_start) = *stack.last()?;
        let tag = format!("{reign_name} -> {} ({family})", cand.name);
        let request = CrossoverRequest {
            family,
            baseline: reign_name,
            candidate: cand.name,
            start: max(reign_start, cand.min_next_start),
            sizes: cand.sizes,
            tag: &tag,
            iterations: ITERATIONS,
        };
        match session.search_crossover(scoring, request) {
            Ok(Some(cross)) => {
                if let Some(prev_idx) = reign_idx
                    && cross <= reign_start
                {
                    println!("  Tower rollback: {tag} superseded previous tier at {cross} limbs");
                    if let Some(slot) = thresholds.get_mut(prev_idx) {
                        *slot = usize::MAX - 1;
                    }
                    let _ = stack.pop();
                    continue;
                }
                if let Some(slot) = thresholds.get_mut(index) {
                    *slot = cross;
                }
                stack.push((Some(index), cand.name, cross));
            }
            Ok(None) => {
                session.record(
                    tag,
                    "no confirmed crossover in measured range; tier shadowed",
                );
            }
            Err(error) => {
                session.harness.reject(&error);
                session.record(tag, format!("failed: {error}"));
                return None;
            }
        }
        index = index.saturating_add(1);
    }
    let mut next_measured = None;
    for threshold in thresholds.iter_mut().rev() {
        if *threshold == usize::MAX - 1 {
            if let Some(next) = next_measured {
                *threshold = next;
            }
        } else {
            next_measured = Some(*threshold);
        }
    }
    Some(thresholds)
}

#[cfg(not(target_pointer_width = "16"))]
fn tune_ntt(session: &mut TuneSession, is_mul: bool) -> Option<usize> {
    let (family, ntt_name, karatsuba) = if is_mul {
        ("mul", "NTT_THRESHOLD", session.profile.karatsuba)
    } else {
        ("sqr", "SQR_NTT_THRESHOLD", session.profile.sqr_karatsuba)
    };
    let mut conv_profile = session.profile;
    if is_mul {
        conv_profile.ntt = 0;
        conv_profile.ssa = 0;
    } else {
        conv_profile.sqr_ntt = 0;
        conv_profile.sqr_ssa = 0;
    }
    let tag = format!("Conventional -> NTT ({family})");
    let request = CrossoverRequest {
        family,
        baseline: "production",
        candidate: "ntt",
        start: karatsuba,
        sizes: &NTT_SIZES,
        tag: &tag,
        iterations: ITERATIONS,
    };
    match session.search_crossover(&conv_profile, request) {
        Ok(Some(cross)) => {
            if is_mul {
                session.profile.ntt = cross;
            } else {
                session.profile.sqr_ntt = cross;
            }
            session.record(ntt_name, cross.to_string());
            Some(cross)
        }
        Ok(None) => {
            if is_mul {
                session.profile.ntt = 0;
            } else {
                session.profile.sqr_ntt = 0;
            }
            session.record(ntt_name, "0 (disabled; conventional tower faster)");
            Some(0)
        }
        Err(error) => {
            session.harness.reject(&error);
            session.record(ntt_name, format!("failed: {error}"));
            None
        }
    }
}

#[cfg(not(target_pointer_width = "16"))]
fn tune_ssa(session: &mut TuneSession, is_mul: bool, reconcile: fn(&mut TuningProfile)) {
    let (family, ssa_name) = if is_mul {
        ("mul", "SSA_THRESHOLD")
    } else {
        ("sqr", "SQR_SSA_THRESHOLD")
    };
    let mut base_profile = session.profile;
    // SSA is strictly the non-NTT fallback tier; always compare against the
    // conventional Toom tower with NTT disabled in the baseline.
    if is_mul {
        base_profile.ntt = 0;
        base_profile.ssa = 0;
    } else {
        base_profile.sqr_ntt = 0;
        base_profile.sqr_ssa = 0;
    }
    let tag = format!("Conventional -> SSA ({family})");
    let request = CrossoverRequest {
        family,
        baseline: "production",
        candidate: "ssa",
        start: SSA_SIZES[0],
        sizes: &SSA_SIZES,
        tag: &tag,
        iterations: ITERATIONS,
    };
    match session.search_crossover(&base_profile, request) {
        Ok(Some(cross)) => {
            if is_mul {
                session.profile.ssa = cross;
            } else {
                session.profile.sqr_ssa = cross;
            }
            reconcile(&mut session.profile);
            session.record(ssa_name, cross.to_string());
        }
        Ok(None) => {
            if is_mul {
                session.profile.ssa = 0;
            } else {
                session.profile.sqr_ssa = 0;
            }
            session.record(
                ssa_name,
                "0 (disabled; lower tier faster across measured range)",
            );
        }
        Err(error) => {
            session.harness.reject(&error);
            session.record(ssa_name, format!("failed: {error}"));
        }
    }
}

/// Clamps multiplication tiers to nondecreasing order and preserves `validate()` invariants.
pub fn reconcile_multiplication_gates(profile: &mut TuningProfile) {
    profile.toom_cook_3 = profile.toom_cook_3.max(profile.karatsuba);
    profile.toom_cook_4 = profile.toom_cook_4.max(profile.toom_cook_3);
    profile.toom_cook_6 = profile.toom_cook_6.max(profile.toom_cook_4);
    profile.toom_cook_85 = profile.toom_cook_85.max(profile.toom_cook_6);
    if profile.ntt != 0 {
        profile.ntt = profile.ntt.max(profile.karatsuba);
    }
    if profile.ssa != 0 && profile.ntt == 0 {
        for slot in [
            &mut profile.toom_cook_85,
            &mut profile.toom_cook_6,
            &mut profile.toom_cook_4,
            &mut profile.toom_cook_3,
        ] {
            if *slot >= profile.ssa {
                *slot = usize::MAX - 1;
            }
        }
    }
}

/// Clamps squaring tiers to nondecreasing order and preserves `validate()` invariants.
pub fn reconcile_squaring_gates(profile: &mut TuningProfile) {
    profile.sqr_toom_cook_3 = profile.sqr_toom_cook_3.max(profile.sqr_karatsuba);
    profile.sqr_toom_cook_4 = profile.sqr_toom_cook_4.max(profile.sqr_toom_cook_3);
    profile.sqr_toom_cook_6 = profile.sqr_toom_cook_6.max(profile.sqr_toom_cook_4);
    profile.sqr_toom_cook_85 = profile.sqr_toom_cook_85.max(profile.sqr_toom_cook_6);
    if profile.sqr_ntt != 0 {
        profile.sqr_ntt = profile.sqr_ntt.max(profile.sqr_karatsuba);
    }
    if profile.sqr_ssa != 0 && profile.sqr_ntt == 0 {
        for slot in [
            &mut profile.sqr_toom_cook_85,
            &mut profile.sqr_toom_cook_6,
            &mut profile.sqr_toom_cook_4,
            &mut profile.sqr_toom_cook_3,
        ] {
            if *slot >= profile.sqr_ssa {
                *slot = usize::MAX - 1;
            }
        }
    }
}

fn converged(previous: &[usize], current: &[usize]) -> bool {
    !previous.is_empty()
        && previous.len() == current.len()
        && previous
            .iter()
            .zip(current)
            .all(|(&prev, &cur)| prev.abs_diff(cur) <= CONVERGENCE_TOLERANCE)
}

fn record_parameters(session: &mut TuneSession, fields: &[Parameter]) {
    for parameter in fields {
        session.record(parameter.name, (parameter.get)(session.profile).to_string());
    }
}
