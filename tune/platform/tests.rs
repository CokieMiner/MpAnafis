//! Tests for single-CPU affinity parsing and host hygiene probes.

use super::Platform;

#[test]
fn parses_single_cpu_affinity_and_rejects_multi_cpu_masks() {
    assert_eq!(Platform::parse_single_allowed_cpu("2\n"), Ok(2));
    assert_eq!(Platform::parse_single_allowed_cpu("4-4"), Ok(4));
    for invalid in ["0-3", "0,2", "bad", ""] {
        assert!(
            Platform::parse_single_allowed_cpu(invalid).is_err(),
            "should reject multi-CPU or malformed mask '{invalid}'"
        );
    }
}

#[test]
fn host_hygiene_probes_are_total() {
    assert_ne!(Platform::cpu_model(), "");
    assert_ne!(Platform::today(), "");
    if let Some(warning) = Platform::frequency_stability_warning() {
        assert_ne!(warning, "");
    }
}
