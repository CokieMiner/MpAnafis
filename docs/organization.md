# MpAnafis Repository Organization

This guide maps the workspace crates, benchmarks, tools, and documentation.
[AGENTS.md](../AGENTS.md) defines the maintenance rules.

## Repository layout

```text
crates/
  mp_anafis_kernels/       pure slice-based leaf kernels and algorithm tiers
  mp_anafis/               public MpUint/MpInt API, errors, precision, and tier dispatch (`ntt_anafis` + `mp_anafis_kernels`)
tune/                      non-published auto-tuner (`mp-tune`) measuring `mp_anafis_kernels` and `ntt_anafis` tiers
benches/                   non-published benchmark crate (`public_api`, `kernels`)
fuzz/                      independent cargo-fuzz workspace
tools/                     Python and shell developer tooling (source audits, benchmark driver, assembly analyzer, arch checks)
docs/                      specifications and kernel matrix
.github/workflows/         CI configuration
target/                    ignored build and working artifacts
```

## Crate layout

```text
crates/mp_anafis_kernels/src/
  lib.rs                   kernel crate exports
  add.rs                   slice-based limb addition/subtraction helpers
  scratch/                 thread-local power-of-two scratch buffer arena
  arch/
    dispatch/              target-selection macros, cached x86-64 detection, signatures
    facade/                architecture-neutral ArchKernels namespace
    add/                   addition, subtraction, butterflies, carry/borrow propagation
    mul/                   row mul/sub-mul, AVX-512 IFMA, and complete basecase kernels
    shift/                 SIMD/scalar shifts and shifted-high subtraction
    div/                   single-limb division and Montgomery reduction step
    tests/                 shared architecture contract tests
  mul/                     crossover multiplication tiers (Schoolbook -> Karatsuba -> Toom -> SSA)
  div/                     division tiers
  gcd/                     GCD / HGCD tiers
  modular/                 Montgomery / Barrett reduction tiers
  convert/                 radix conversion tiers

crates/mp_anafis/src/
  lib.rs                   public API exports and feature gates
  error/                   public error and parse-error types
  int/
    api/                   MpUint/MpInt types, precision context, methods, traits
    logic/                 precision policy, signed/unsigned arithmetic, MpDispatch
    tests/                 public integer API tests
```

## Tooling & Documentation

| Location | Responsibility |
| :--- | :--- |
| `tune/` | Top-level non-published auto-tuner (`mp-tune`) measuring `mp_anafis_kernels` and `ntt_anafis` tiers directly. |
| `tools/audit.py`, `tools/audit/` | Unified structure, visibility, import, lint-attribute, and Python tool auditor. |
| `tools/bench.py`, `tools/benchmark/` | Benchmark planning, CPU-pinned execution, reports/plots, and curve export. |
| `tools/asm_analyzer.py`, `tools/asm_analyzer/` | Multi-arch assembly extraction, `llvm-mca`/OSACA modeling, and hazard checks. |
| `tools/check_all_archs.sh` | Cross-target Clippy and assembly verification. |
| `docs/int/spec.md` | Integer design specification and precision semantics. |
| `docs/int/api-inventory.md` | Current public integer surface. |
| `docs/int/kernel-matrix.md` | Low-level kernel contracts, ISA matrix, and dispatch rules. |
