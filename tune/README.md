# Hardware autotuner (`mp-tune`)

`mp-tune` measures `mp_anafis_kernels` and `ntt_anafis` algorithm tiers directly
and installs validated hardware crossover profiles for all 24 parameters defined
in [`build_support/`](../crates/mp_anafis/build_support/). Measured operations
and units are listed in [coverage.md](coverage.md).

## Execution

Pin tuning to one idle logical CPU with a stable frequency governor:

```sh
taskset -c 2 cargo run --release --bin mp-tune
```

Single-CPU runs reject multi-CPU affinity masks on Linux and require
`RAYON_NUM_THREADS` to be unset or `1` when built with `--features rayon`.

## Modes

Modes are mutually exclusive and follow Cargo's `--` separator:

| Mode | Operation |
| :--- | :--- |
| No mode | Complete 24-crossover tuning, end-to-end production validation, and atomic installation. |
| `--mul-only` | Multiplication & squaring towers, NTT/SSA transforms, cyclic product, and low products. |
| `--div-only` | Burnikel-Ziegler and Newton-Raphson division crossovers. |
| `--modular-only` | Montgomery-to-Barrett modular exponentiation crossover. |
| `--gcd-only` | Ordinary and extended Half-GCD crossovers. |
| `--convert-only` | Decimal formatting and parsing recursion crossovers. |
| `--validate-only` | Run end-to-end production validation on `MP_TUNING_START` and install if accepted. |
| `--check` | Verify worker compilation, numerical agreement, and measurement protocols. |
| `--profile-for <arch>` | Install a built-in target profile without measurement. |

`MP_TUNING_START` selects an optional starting profile; otherwise search starts
from the built-in target defaults. Partial modes preserve the candidate and
report under `target/tune/` without installing a local override.

```sh
MP_TUNING_START=/absolute/path/candidate.rs taskset -c 2 \
  cargo run --release --bin mp-tune -- --gcd-only
```

## Source organization

| Module | Responsibility |
| :--- | :--- |
| [`lib.rs`](lib.rs), [`runners/`](runners/) | Pure-slice kernel runners (`mp_anafis_kernels` + `ntt_anafis`) shared with `benches/kernels`. |
| [`main.rs`](main.rs), [`search/`](search/) | CLI parsing, session orchestration, 24-crossover searches, and end-to-end validation. |
| [`measure/`](measure/) | Batch calibration, symmetric A/B/B/A + B/A/A/B sampling, sustained crossover search, and exact Pascal order-statistic bounds. |
| [`harness/`](harness/) | Frozen per-profile candidate builds and paired worker execution. |
| [`worker/`](worker/) | Deterministic operands, unified `--pair` crossover worker, and public `MpUint` production/holdout catalog. |
| [`platform/`](platform/) | CPU model, Linux single-CPU affinity validation, and frequency hygiene warnings. |
| [`store/`](store/) | Workspace context hash, JSON reports, and atomic profile publication. |

## Search order & statistical rigor

Search proceeds strictly in arithmetic dependency order:

1. Multiplication & squaring towers (`KARATSUBA` → `TOOM_COOK_4`, then `NTT`; `TOOM_COOK_6` / `TOOM_COOK_85` tuned whenever `NTT` is disabled or crosses above `256` limbs; then `SSA`) and cyclic product (`MUL_MOD_BNM1_THRESHOLD`).
2. Low products (`LOW_PRODUCT_RECURSIVE_THRESHOLD`, `LOW_PRODUCT_FULL_THRESHOLD`).
3. Division (`BURNIKEL_ZIEGLER_THRESHOLD`, `NEWTON_RAPHSON_THRESHOLD`).
4. Modular exponentiation (`MONTGOMERY_POW_MOD_THRESHOLD`).
5. GCD (`HGCD_CROSSOVER_THRESHOLD`, `EXTENDED_HGCD_CROSSOVER_THRESHOLD`).
6. Decimal conversion (`RADIX_FORMAT_DECIMAL_RECURSIVE_THRESHOLD`, `RADIX_PARSE_DECIMAL_RECURSIVE_THRESHOLD`).
7. End-to-end production validation (`candidate` vs built-in defaults across 9 public `MpUint` families including unbalanced and even-modulus holdout cells).

Every crossover uses coarse bisection screening followed by fresh A/B/B/A and
B/A/A/B confirmation over a `±4` integer neighborhood and tail guards, with
exact integer Pascal order-statistic bounds (session FWER union bound `< 0.001`).
Installation requires production validation within `0.5%` aggregate, `1.5%` per
family, and `3.0%` per cell, an unchanged workspace source/flags context hash,
and a valid parser round-trip.

## Profiles and artifacts

`crates/mp_anafis/build.rs` selects the first available complete profile:

1. `MP_TUNING_PROFILE` (environment override).
2. Local untracked `crates/mp_anafis/src/int/tuned_thresholds.rs`.
3. Built-in target defaults from `crates/mp_anafis/build_support/`.

Artifacts (frozen worker binaries, raw captures, JSON reports, and any rejected
candidates) are written under gitignored `target/tune/`.
