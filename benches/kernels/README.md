# Kernel Arithmetic Benchmarks

Divan suite measuring `mp_anafis_kernels` and `ntt_anafis` multiplication and
squaring directly through `mp_tune` runners (no crate-level tuning feature).
Separates full production dispatch from forced algorithm tiers. For public
`MpUint`/`MpInt` methods see [benches/public_api/README.md](../public_api/README.md).

## Layout & Groups

```text
main.rs             platform gates and Divan entry point
compare/            production.rs, unbalanced.rs, flint.rs (Linux + flint)
crossovers/         multiply.rs, square.rs (forced tiers + GMP references)
shared/             operands, GMP references, untimed validation, labels, ladders
```

| Group | Inputs | Measured operation |
| :--- | :--- | :--- |
| `compare::production` | Equal limb counts | Mp production tower (reusable buffers), GMP `mpn_mul_n`, FLINT product. |
| `compare::unbalanced` | Asymmetric + balanced limb pairs | Mp production tower (reusable buffers), GMP `mpn_mul`, FLINT product. |
| `crossovers::multiply` | Per-tier equal limb ladders | Forced schoolbook, Karatsuba, Toom-3/4/6/8.5, NTT (`ntt_anafis`), and SSA. |
| `crossovers::square` | Shared + NTT limb ladders | Dispatched square, forced NTT / SSA / direct Fermat, and GMP `mpn_sqr`. |

## Measurement Rules

- **Units:** all arguments count **64-bit limbs** (e.g. `256-limbs/1-workers`,
  `400x100-limbs/1-workers`, or bare limb counts for crossovers).
- **Inputs & verification:** deterministic operands with the top bit set. Every
  case runs one untimed cross-engine check (`Mp <-> GMP`, `FLINT -> GMP`) and
  warmup before timing; one iteration computes one product or square.
- **Buffers & planning:** output and numeric scratch buffers are preallocated
  and reused. Production rows include dispatch and plan construction inside
  timing; forced rows select their root tier before timing (recursive children
  use normal dispatch). GMP/FLINT internal allocations remain inside their calls.
- **Workers:** Mp and parallel FLINT rows use `RAYON_NUM_THREADS` (or `1`
  without `--features rayon`); GMP and serial FLINT always use `1` worker.
- **Sampling:** default Divan settings except `_huge` rows (`3` samples × `1`
  iteration, up to 33.5M limbs balanced / 4.2M limbs rectangular).

## Platforms & Commands

Crossover rows require 64-bit x86 (with GMP); `compare::*` additionally requires
Linux and `--features flint`.

```sh
cargo clippy -p mp_anafis_bench --bench kernels --features rayon,flint -- -D warnings
cargo bench -p mp_anafis_bench --bench kernels --features rayon,flint --no-run
RAYON_NUM_THREADS=1 cargo bench -p mp_anafis_bench --bench kernels \
  --features rayon,flint -- --list
RAYON_NUM_THREADS=1 cargo bench -p mp_anafis_bench --bench kernels \
  --features rayon,flint -- --test \
  '^kernels::compare::production::(mp|gmp_serial|flint_serial)::256-limbs/1-workers$'
```

Keep raw captures under `target/bench-results/`, follow the CPU pinning and
A/B/B/A rules in [tools/benchmark/README.md](../../tools/benchmark/README.md),
and render tables/plots with:

```sh
python3 tools/bench.py report target/bench-results/kernels-capture.txt \
  --suite kernels --output target/bench-results/kernels-report
```
