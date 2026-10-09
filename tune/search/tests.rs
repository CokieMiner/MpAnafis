//! Unit tests for CLI mode parsing, gate reconciliation, and validation rules.

use super::{
    Mode, ProductionCatalog, SCORE_SCALE, TuningProfile, Validation,
    towers::{reconcile_multiplication_gates, reconcile_squaring_gates},
    validation::{
        VALIDATION_AGGREGATE_TOLERANCE_PPM, VALIDATION_CELL_TOLERANCE_PPM,
        VALIDATION_FAMILY_TOLERANCE_PPM,
    },
};

#[test]
fn cli_modes_parse_valid_and_reject_conflicting_flags() {
    assert_eq!(Mode::parse(&[]), Ok(Mode::All));
    assert_eq!(Mode::parse(&["--help".to_owned()]), Ok(Mode::Help));
    assert_eq!(Mode::parse(&["--mul-only".to_owned()]), Ok(Mode::MulOnly));
    assert_eq!(Mode::parse(&["--div-only".to_owned()]), Ok(Mode::DivOnly));
    assert_eq!(
        Mode::parse(&["--modular-only".to_owned()]),
        Ok(Mode::ModularOnly)
    );
    assert_eq!(Mode::parse(&["--gcd-only".to_owned()]), Ok(Mode::GcdOnly));
    assert_eq!(
        Mode::parse(&["--convert-only".to_owned()]),
        Ok(Mode::ConvertOnly)
    );
    assert_eq!(
        Mode::parse(&["--validate-only".to_owned()]),
        Ok(Mode::ValidateOnly)
    );
    assert_eq!(Mode::parse(&["--check".to_owned()]), Ok(Mode::Check));
    assert_eq!(
        Mode::parse(&["--profile-for".to_owned(), "aarch64".to_owned()]),
        Ok(Mode::ProfileFor("aarch64".to_owned()))
    );
    assert_eq!(
        Mode::parse(&["--profile-for=riscv64".to_owned()]),
        Ok(Mode::ProfileFor("riscv64".to_owned()))
    );
    assert_eq!(
        Mode::parse(&["--pair=mul:a:b:16:coarse:10:0:990000".to_owned()]),
        Ok(Mode::Pair("mul:a:b:16:coarse:10:0:990000".to_owned()))
    );
    assert!(Mode::parse(&["--mul-only".to_owned(), "--gcd-only".to_owned()]).is_err());
    assert!(Mode::parse(&["--unknown".to_owned()]).is_err());
    assert!(Mode::parse(&["--profile-for=".to_owned()]).is_err());
}

#[test]
fn gate_reconciliation_preserves_valid_profile_invariants() {
    let mut profile = TuningProfile::portable();
    profile.karatsuba = 30;
    profile.toom_cook_3 = 20;
    profile.ntt = 16;
    profile.ssa = 0;
    reconcile_multiplication_gates(&mut profile);
    assert_eq!(profile.toom_cook_3, 30);
    assert_eq!(profile.ntt, 30);

    profile.sqr_karatsuba = 40;
    profile.sqr_toom_cook_3 = 20;
    profile.sqr_ntt = 0;
    profile.sqr_ssa = 400;
    reconcile_squaring_gates(&mut profile);
    assert_eq!(profile.sqr_toom_cook_3, 40);
    assert_eq!(profile.sqr_toom_cook_6, usize::MAX - 1);
    assert_eq!(profile.sqr_toom_cook_85, usize::MAX - 1);
    assert_eq!(profile.validate(), Ok(()));
}

#[test]
fn production_validation_rule_matches_catalog_and_limits() {
    let rule = Validation::production_rule();
    let families = ProductionCatalog::families();
    assert_eq!(rule.scores.len(), families.len() + 1);
    assert_eq!(
        rule.scores.first().expect("aggregate score").maximum,
        SCORE_SCALE + VALIDATION_AGGREGATE_TOLERANCE_PPM
    );
    for limit in rule.scores.get(1..).expect("family scores") {
        assert_eq!(limit.maximum, SCORE_SCALE + VALIDATION_FAMILY_TOLERANCE_PPM);
    }
    assert_eq!(
        rule.cell_maximum,
        SCORE_SCALE + VALIDATION_CELL_TOLERANCE_PPM
    );
}
