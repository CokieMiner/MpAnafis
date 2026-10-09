# Public API Benchmarks

Divan suite measuring `MpUint` and `MpInt` public methods, allocation behavior,
and precision policies symmetrically against Rug/GMP and optional FLINT.

## Layout

```text
int/{signed,unsigned}/
  arithmetic/{operators,helpers,policies}
  bitwise/{operators,inspection,shifts,manipulation,single_bit}
  comparison
  conversion/{strings,bytes,primitives}
  division/{quotient,rounding,predicates,shapes}
  modular
  theory/{common_divisors,roots,primality,special}
  sign  (signed only)
int/support/   templates, verification, deterministic inputs, Rug/FLINT adapters
```

## Engines & Gating

Each benchmark module registers `mp` and, where equivalent, `rug` (GMP) and
`flint`.

- **FLINT** is gated on `--features flint` (Linux x86-64, 64-bit pointers) and
  covers core multiplication/square assignment, division/divisibility,
  GCD/extended GCD/LCM/coprimality, modular inverse, Jacobi, roots, perfect
  squares, and Euler's totient (which GMP omits).
- **Parallelism:** Mp and FLINT honor the active Rayon worker budget (`1` worker
  without `--features rayon`); GMP stays serial. Each engine runs independently
  on the same pinned CPUs with identical inputs.
- **Standalone Mp:** `mp` cases build and run even on targets without Rug/FLINT.

## Shared Templates (`int/support/templates.rs`)

- `paired_bench!`: immutable prepared batch, untimed cross-engine verification,
  then identical black-boxed batch loops.
- `paired_assign!`: preallocated reusable destination on each side overwritten
  per operand pair (allocation outside timing).
- `paired_mutate!`: fresh clone outside each timed step before mutating in place
  (e.g. `abs_assign`).

```rust,ignore
paired_bench!(add, ADDITIVE,
    mp: mp_uint_pairs => |(a, b): &(MpUint, MpUint)| a + b,
    rug: rug_uint_pairs => |(a, b): &(Integer, Integer)| Integer::from(a + b),
);
```

Inputs are deterministic batches (usually 10 pairs or 1 prepared value) split
into equal-width baselines, **geometric shapes** (asymmetric widths, exact
multiples, maximal remainders), and **algebraic scenarios** (near-equal pairs,
shared factors, trailing zeros, structured factorizations). Input setup,
cloning, and result verification stay outside timing.

## Comparison Contracts

Composed references include all work needed to match the public contract:

- **Widening/carrying & signed bytes:** bounded two's-complement splits and
  minimal signed byte encodings match on both sides.
- **Floats & bit reversal:** composed from GMP export/import with ties-to-even
  rounding (overflow -> `None`) and byte bit reversal.
- **Extended GCD:** unsigned checks verify `gcd`, bounds, and congruences (not a
  single representative); FLINT also compares canonical Bézout reduction.
- **Montgomery & signed modular ops:** `montgomery_mul` includes domain setup
  and radix inversion (`a*b*R^-1 mod m`); signed `pow_mod` follows the public
  magnitude contract.
- **Borrowed selections & hashes:** `min`/`max`/`clamp` return borrowed values
  without cloning in timed loops; hash checks verify equal-value consistency
  within each library.
- **Primality & totient:** compare classifications/values while retaining each
  library's witness and factorization policies.

For forced algorithm tiers see [benches/kernels/README.md](../kernels/README.md).
For A/B/B/A planning, CPU pinning, reports, and curve publication see
[tools/benchmark/README.md](../../tools/benchmark/README.md). Keep raw outputs
under ignored `target/bench-results/`.

## Verification

```sh
python3 tools/bench.py check --source-only
python3 tools/audit.py
cargo clippy -p mp_anafis_bench --bench public_api --features rayon,flint -- -D warnings
python3 tools/bench.py check --features rayon,flint --require-comparison
cargo test -p mp_anafis_bench --test benchmark_references --features rayon,flint
```
