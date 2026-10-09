//! Context-identity and atomic report persistence tests.

use std::{
    env::temp_dir,
    fs::{create_dir_all, read_to_string, remove_dir_all, write},
    io::ErrorKind,
    process,
    time::{SystemTime, UNIX_EPOCH},
};

use super::{MeasurementContext, ReportStore, TuningProfile};

#[test]
fn fnv1a_matches_reference_vectors() {
    assert_eq!(MeasurementContext::fnv1a(b""), 0xCBF2_9CE4_8422_2325);
    assert_eq!(MeasurementContext::fnv1a(b"a"), 0xAF63_DC4C_8601_EC8C);
}

#[test]
fn machine_dir_sanitizes_cpu_name() {
    let dir = ReportStore::machine_dir("AMD Ryzen 9 7950X (16 cores)");
    let rendered = dir.to_string_lossy();
    assert!(
        rendered.contains("AMD_Ryzen_9_7950X_16_cores_"),
        "{rendered}"
    );
    assert!(
        !rendered.contains('(') && !rendered.contains(' '),
        "{rendered}"
    );
}

#[test]
fn measurement_context_key_is_stable_and_single_line() {
    let context = MeasurementContext {
        cpu: "test|cpu".to_owned(),
        target: "arch=x86_64".to_owned(),
        compiler: "rustc 1.96\ncommit".to_owned(),
        flags: "RUSTFLAGS=-C opt".to_owned(),
        executor: "sequential;workers=1".to_owned(),
    };
    let key = context.key();
    assert_eq!(key, context.key());
    assert!(key.contains("\\|"));
    assert!(key.contains("\\n"));
    assert!(!key.contains('\n'));
}

#[test]
fn report_strings_escape_control_characters() {
    assert_eq!(
        ReportStore::json_string("profile\n\t\u{07}\\\""),
        "\"profile\\n\\t\\u0007\\\\\\\"\""
    );
}

#[test]
fn report_publication_preserves_decisions_and_profile_source() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let directory = temp_dir().join(format!("mp-tune-report-{}-{nonce}", process::id()));
    let path = directory.join("report.json");
    let profile = TuningProfile::portable();
    let decisions = [("knob\n\"".to_owned(), "accepted\t\\".to_owned())];
    ReportStore::write_report(&path, "CPU\n\"", "2026-12-16", &profile, &decisions)
        .expect("complete report");
    let report = read_to_string(&path).expect("published report");
    assert!(report.starts_with("{\"cpu\":\"CPU\\n\\\"\",\"date\":\"2026-12-16\""));
    assert!(report.contains("\"knob\":\"knob\\n\\\"\",\"outcome\":\"accepted\\t\\\\\""));
    assert!(report.contains(&ReportStore::json_string(
        &profile.render("// Final tuned profile")
    )));
    assert!(report.ends_with("}\n"));
    assert!(!path.with_extension("tmp").exists());
    remove_dir_all(directory).expect("test cleanup");
}

#[test]
fn report_collision_preserves_other_temporary_file() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let directory = temp_dir().join(format!(
        "mp-tune-report-collision-{}-{nonce}",
        process::id()
    ));
    create_dir_all(&directory).expect("test directory");
    let path = directory.join("report.json");
    let temporary = path.with_extension("tmp");
    write(&temporary, "other writer").expect("blocking temporary file");
    assert_eq!(
        ReportStore::write_report(&path, "test", "test", &TuningProfile::portable(), &[])
            .expect_err("exclusive temporary ownership")
            .kind(),
        ErrorKind::AlreadyExists,
    );
    assert_eq!(
        read_to_string(temporary).expect("preserved temporary"),
        "other writer"
    );
    assert!(!path.exists());
    remove_dir_all(directory).expect("test cleanup");
}

#[test]
fn workspace_context_hash_is_stable() {
    let first = MeasurementContext::workspace_hash().expect("readable workspace");
    assert_eq!(MeasurementContext::workspace_hash(), Some(first));
}
