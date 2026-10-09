# Continuous integration

[ci.yml](ci.yml) runs on pushes and pull requests to `main` and `master`, and on
manual dispatch. It validates both workspace crates (`mp_anafis_kernels` and
`mp_anafis`), tools, benchmarks, and fuzz harnesses.

| Job | Scope |
| :--- | :--- |
| `quality` | Rust formatting (`workspace` + `fuzz`), `tools/audit.py`, nightly Clippy (`no_std` + `--all-features`) |
| `tools` | `actionlint`, `shellcheck tools/check_all_archs.sh`, `bench.py check --source-only`, `asm_analyzer.py` (`check` + x86_64 hazard sweep) |
| `msrv` | Workspace + `num-traits` compilation with Rust 1.96.0 |
| `host_check` | Workspace compilation on Windows and macOS |
| `test` | Native workspace tests, doctests, fuzz harness clippy/tests, FLINT 3.6.0 + benchmark checks |
| `fuzz_smoke` | Both fuzz targets (`int_ops`, `math_ops`) for 60 seconds each |
| `test_x86_backends` | Tests with every host-supported x86 backend (`ifma`, `adx`, `bmi2`, `avx2`, `avx512`, `vanilla`) |
| `check_archs` | Full target and feature matrix in [tools/check_all_archs.sh](../../tools/check_all_archs.sh) |
| `test_cross` | Tests on thirteen Linux targets (`cross` incl. POWER9 + native QEMU Tier-3 targets) |
| `miri` | Interpreter tests partitioned across `mp_anafis_kernels` and `mp_anafis` (`no_std` and `std`) |

The [workspace action](../actions/workspace/action.yml) prepares the Cargo
workspace and the `core_anafis` and `ntt_anafis` dependencies of every job.

Linux jobs use Ubuntu 24.04 with `persist-credentials: false` and committed
lockfiles (`fuzz/Cargo.lock` for the independent fuzz workspace). Downloaded
Actionlint, FLINT, and cross-compiler archives have pinned versions and SHA-256
verification.

[fuzz.yml](fuzz.yml) runs `int_ops` and `math_ops` weekly (Sunday 01:17 UTC), on
manual dispatch, and when invoked by CI (`fuzz_smoke`).

Local checks:

```sh
actionlint
shellcheck tools/check_all_archs.sh
python3 -B tools/audit.py
cargo +1.96.0 check --locked -p mp_anafis_kernels -p mp_anafis -p mp_tune --lib --all-features
```
