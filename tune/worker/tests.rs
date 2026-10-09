//! Unit tests for pair wire parsing, operand determinism, and production catalog shape.

use super::{HASH_A, Operands, PairWorker, ProbeQuality, ProductionCatalog};

#[test]
fn parses_valid_and_rejects_malformed_pair_specs() {
    let parsed = PairWorker::parse_spec("mul:karatsuba:toom3:64:precise:5000:19:990000")
        .expect("valid pair spec");
    assert_eq!(parsed.family, "mul");
    assert_eq!(parsed.baseline, "karatsuba");
    assert_eq!(parsed.candidate, "toom3");
    assert_eq!(parsed.len, 64);
    assert_eq!(parsed.quality, ProbeQuality::Precise);
    assert_eq!(parsed.iterations, 5000);
    assert_eq!(parsed.confidence_bits, 19);
    assert_eq!(parsed.maximum_ratio, 990_000);

    for bad in [
        "mul:a:b:16:coarse:10:0",
        "mul:a:b:0:coarse:10:0:990000",
        "mul:a:b:16:bad:10:0:990000",
        "mul:a:b:16:coarse:0:0:990000",
    ] {
        assert!(PairWorker::parse_spec(bad).is_err(), "should reject {bad}");
    }
}

#[test]
fn operand_generators_preserve_parity_and_msb() {
    let odd = Operands::odd_modulus(8, HASH_A);
    assert_eq!(odd.len(), 8);
    assert_eq!(odd.first().copied().unwrap_or(0) & 1, 1);
    assert_ne!(odd.last().copied().unwrap_or(0), 0);

    let even = Operands::even_modulus(8, HASH_A);
    assert_eq!(even.first().copied().unwrap_or(1) & 1, 0);
}

#[test]
fn production_catalog_families_partition_weights_contiguously() {
    let families = ProductionCatalog::families();
    let weights = ProductionCatalog::weights();
    assert_ne!(families.len(), 0);
    let mut cursor = 0;
    for (_, range) in families {
        assert_eq!(range.start, cursor);
        assert!(range.end > range.start);
        cursor = range.end;
    }
    assert_eq!(cursor, weights.len());
}

#[test]
fn xgcd_pair_accepts_complementary_bezout_representatives() {
    let spec = "xgcd:lehmer:hgcd:110:coarse:1:0:992500";
    PairWorker::run(spec).expect("complementary Bezout pairs at 110 active limbs must verify");
}
