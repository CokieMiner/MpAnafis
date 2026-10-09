//! Unit tests for executable message parsing and weighted relative scoring.

use std::path::PathBuf;

use super::{CandidateHarness, Executables, SCORE_SCALE};

#[test]
fn parses_cargo_executable_json_message() {
    let stdout = concat!(
        "{\"reason\":\"compiler-artifact\",\"executable\":null}\n",
        "{\"reason\":\"compiler-artifact\",\"executable\":\"/tmp/build/mp-tune\"}\n",
        "{\"reason\":\"build-finished\",\"success\":true}\n"
    );
    assert_eq!(
        Executables::cargo_executable(stdout),
        Some(PathBuf::from("/tmp/build/mp-tune"))
    );
    assert_eq!(
        Executables::cargo_executable("{\"executable\":null}\n"),
        None
    );
}

#[test]
fn parses_unique_positive_measurement_lines() {
    assert_eq!(
        Executables::parse_measurements("noise\nMP_OUT=10,20,30\n", "MP_OUT="),
        Some(vec![10, 20, 30])
    );
    assert_eq!(
        Executables::parse_measurements("MP_OUT=10,0,30\n", "MP_OUT="),
        None
    );
    assert_eq!(
        Executables::parse_measurements("MP_OUT=10\nMP_OUT=20\n", "MP_OUT="),
        None
    );
}

#[test]
fn weighted_relative_score_is_exact_and_conservative() {
    assert_eq!(
        CandidateHarness::relative_score(&[100, 200], &[100, 200], &[1, 1]),
        SCORE_SCALE
    );
    assert_eq!(
        CandidateHarness::relative_score(&[90, 200], &[100, 200], &[1, 1]),
        950_000
    );
    assert_eq!(
        CandidateHarness::relative_score(&[100, 200], &[100, 200], &[0, 0]),
        SCORE_SCALE
    );
    assert_eq!(
        CandidateHarness::relative_score(&[0, 200], &[100, 200], &[1, 1]),
        u128::MAX
    );
}
