# MpAnafis

`MpAnafis` is a multi-precision integer workspace in Rust built on [`core_anafis`](https://github.com/CokieMiner/CoreAnaFis) for native `usize` limb types (`Limb`, `DoubleLimb`, `LIMB_BITS`, `LIMB_BYTES`) and parallel execution (`Executor`, `Sequential`, `Rayon`, `Budgeted`), and [`ntt_anafis`](https://github.com/CokieMiner/NTTAnaFis) for exact 50-bit CRT multi-prime number-theoretic transforms.

**Priorities, in order:** mathematical correctness and invariants, memory safety, portability across 16-/32-/64-bit targets, execution efficiency, and idiomatic Rust ergonomics.
Speed never excuses an unproved invariant, and a proved invariant must not introduce avoidable allocation or branching.

## Layout

| Path | Holds |
| :--- | :--- |
| `crates/mp_anafis_kernels/` | Publishable crate of pure slice-based (`&[Limb]` / `&mut [Limb]`) leaf kernels and crossover algorithm tiers (`arch/`, `add.rs`, `scratch/`, `mul/`, `div/`, `gcd/`, `modular/`, `convert/`). Zero high-level types, errors, precision policies, or tuned thresholds. |
| `crates/mp_anafis/` | Publishable crate exposing `MpUint`, `MpInt`, errors (`src/error/`), integer implementation (`src/int/{api, logic, types}`), build-time 24-threshold profile (`build.rs`, `build_support/`), and tier dispatch (`MpDispatch` + `ntt_anafis` bridge). |
| `tune/` | Non-published top-level auto-tuner (`mp-tune`) measuring `mp_anafis_kernels` and `ntt_anafis` tiers directly to generate `crates/mp_anafis/src/int/tuned_thresholds.rs`. |
| `benches/` | Non-published benchmark crate (`public_api` with optional `feature = "flint"`, and `kernels`). See [benches/public_api/README.md](benches/public_api/README.md). |
| `fuzz/` | Independent cargo-fuzz workspace targeting `mp_anafis`. |
| `tools/` | Python and shell developer scripts: source audits (`tools/audit/`), benchmark driver (`tools/bench.py`, documented in [tools/benchmark/README.md](tools/benchmark/README.md)), assembly analyzer (`tools/asm_analyzer/`), and cross-arch check (`tools/check_all_archs.sh`). |
| `docs/` | Architecture map ([docs/organization.md](docs/organization.md)), specifications, kernel matrix, and published benchmark curves. |

No crate or manifest may define a `_internal-tune` feature. Tuning uses `mp_anafis_kernels` and `ntt_anafis` directly; FLINT benchmark comparisons use `feature = "flint"` in `benches/`.

## Invariants

| Rule | Contract |
| :--- | :--- |
| **Canonical zero** | `InternalMpUint` represents zero as an empty limb slice; nonzero magnitudes end in a nonzero most-significant limb. `InternalMpInt` normalizes zero to positive (`abs.is_zero() ==> is_positive == true`); `-0` is invalid. |
| **Inline capacity** | Fixed at `INLINE_LIMBS = 4` across all pointer widths, transitioning to heap buffers on overflow. |
| **Transactional rollback** | Under `BoundedPrecision`, mutating operations (`add_assign`, `sub_assign`, etc.) must not expose unvalidated intermediate residues if a bounded panic occurs; validate before mutating or compute in scratch. |
| **Assignment precision** | `assign_*` and compound assignments preserve destination precision; failure preserves both destination value and precision. |
| **One check** | Validate preconditions once at public and dispatch boundaries. Flow: `Validate once -> Dispatch once -> Establish invariants -> Execute infallible kernel -> Primitive leaf operations`. Internal hot-path kernels are infallible. |
| **Dispatch separation** | Recursive tiers in `mp_anafis_kernels` delegate subproblems through zero-sized dispatch traits (`MulDispatch`, `DivDispatch`, `GcdDispatch`, `ModularDispatch`, `ConvertDispatch`). Empirical crossover thresholds live exclusively in `mp_anafis` (`build.rs` / `build_support/`). Mathematical minimum sizes and safety bounds remain explicit in `mp_anafis_kernels`. |
| **State preservation** | Division-by-zero handling and algorithm fallbacks (tier rejection, scratch fallback, exact fallback) are valid states and must not be eliminated without mathematical proof. |
| **Arithmetic & portability** | Buffer sizing and index calculations use checked arithmetic; wrapping arithmetic is restricted to proved modular reductions or bounded ring indices. Slices, shifts, offsets, and capacities behave identically across 16-, 32-, and 64-bit targets; primitive casts carry range proofs covering all pointer widths. |
| **Buffer reuse** | Commutative operations (`Add`, `Mul`, bitwise) may swap operands to reuse larger pre-allocated buffers. Non-commutative operations (`Sub`, `Div`, `Rem`) may swap only when proved to avoid a heap allocation or reallocation (`rhs_len > self_len` alone is insufficient). Compare inline storage statically (`INLINE_LIMBS = 4`); reserve dynamic capacity comparisons for heap buffers. |

## Code Rules

- **Unsafe:** every `unsafe` block requires an immediately preceding `// SAFETY:` comment stating the actual proof (bounds, initialization, aliasing, alignment, lifetimes, capacity, target prerequisites) rather than a generic checklist. `unwrap_unchecked()` requires a local proof citing the upstream invariant and a justified hot-path benefit; do not add `unsafe` when safe code has equivalent cost.
- **Lint attributes:** every `allow` or `expect` carries an explicit descriptive `reason = "..."` at the narrowest useful scope. Never suppress `dead_code` or misplaced `cfg` gates instead of fixing them. Placeholder stubs (`todo!()`, `unimplemented!()`) and dead branches are forbidden.
- **Direct cross-crate imports:** import items from other crates (`core_anafis`, `mp_anafis_kernels`, `ntt_anafis`) directly in the file that uses them — never route or re-export external crate items through `mod.rs`. `mod.rs` handles intra-crate plumbing only.
- **Module registries (`mod.rs`):** zero code (no structs, enums, functions, constants, or traits). Strict item order: `//!` docs, inner attributes, `use super::{...}`, `mod ...;`, `pub use ...;`, and optional final `#[cfg(test)] mod tests;`. The architecture-only `select_arch_kernel!` macro is permitted solely in `arch/` registries.
- **Intra-crate facades:** parent and sibling imports use `super::Thing` (never `super::sibling::Thing`). Cross-subsystem imports use facades (`crate::<subsystem>::Thing`). Opaque public types (`src/int/api/types.rs`) own private fields and declare implementation children under `types/`.
- **Visibility:** keep local items private and shared items plain `pub` inside sealed modules, controlling public exports strictly through `lib.rs` and module facade `pub use` reexports. Never use `pub mod`, `pub(crate)`, `pub(super)`, or `pub(in ...)`.
- **Import grouping:** apply identically to production and test files, separated by blank lines in order: `core`/`std`, `alloc`, external crates, `crate::`, `super::`, `self::`/child, following rustfmt ordering within each group.
- **No inline paths:** import items with `use`; write inline module paths (`core::...`, `alloc::...`, `std::...`, `super::...`) only inside macros.
- **Cfg placement:** CPU-feature and architecture backend selection lives in `mp_anafis_kernels::arch` (with one explicitly scoped audit exception in `crates/mp_anafis/src/int/logic/unsigned/math/dispatch/ntt.rs` for untuned runtime SIMD-lane calibration of `ntt_anafis` crossovers). Pointer-width constraints and Cargo feature gates sit at module/API boundaries without redundant scattering.
- **No small helpers:** avoid functions under ~5 lines of logic and pass-through wrappers unless required by a trait, public API, private-field boundary, or isolated proof site. Group cohesive static routines on zero-sized namespace structs (`Addition`, `Division`, `Gcd`) and scratch/state on workspace structs (`ScratchBuffer`, `HgcdWorkspace`).
- **Source order (Data Cascade):** follow downward execution order: declarations -> primary driver/entry -> workspace partitioning (`split_at_mut`) -> chronological algorithm stages (forward -> recursive/pointwise -> inverse/reconstruction) -> internal helpers -> infallible leaves.
- **File sizing:** keep production files focused and normally <= 500 lines (`arch/` backends exempt). Never split or pad a file solely to hit a line target.
- **Docs & comments:** direct, simple, descriptive, scientific, and concise. Document mathematical identities, limb widths, carry/borrow bounds, guard bits, preconditions, errors, and panics. No historical narratives or commented-out code.
- **Tests:** strict separation in `tests.rs` or `tests/` beside the module; production `mod.rs` may only declare the final `#[cfg(test)] mod tests;` with zero test-only imports or reexports. Cover edge widths, aliasing, and crossover boundaries (below, at, and above).
- **Direct editing & scope:** edit Rust sources directly (no bulk regex/rewrite scripts), stay scoped to the task, and keep stable public APIs unchanged without explicit justification.

## Performance & Benchmarks

Optimize strictly in order:
1. **Mathematical work reduction** — identities, symmetry, bounds, shared subexpressions, computing only required limbs.
2. **Algorithmic complexity & data flow** — finite-size counts, scratch/workspace reuse, eliminating redundant passes, copies, and allocations.
3. **Generated-code review** — inspect MIR, optimized LLVM IR, and emitted assembly on the target profile/features for branches, bounds checks, spills, dependency chains, and vectorization. Express reductions explicitly in source.
4. **Empirical validation** — measure with reusable buffers, identical operands, isolated shapes, CPU pinning, and A/B/B/A ordering below, at, and above crossovers. Unchecked indexing, forced inlining, and branchless rewrites require an identified work reduction.

Benchmark placement:
- Keep executable benchmarks in `benches/public_api/` (measuring applicable Rug/GMP and FLINT equivalents symmetrically) and `benches/kernels/`.
- Use `tools/bench.py` for plans, execution, reports, and publishing; place raw runs under ignored `target/bench-results/` and curated multi-size curves under `docs/int/benchmarks/<suite>/<record-name>/` without overwriting retained records.

## Verification

Run checks matching the scope of the change, with zero findings:

```sh
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo check -p mp_anafis_kernels -p mp_anafis --no-default-features
cargo test --workspace --all-features
python3 tools/audit.py
```

When benchmarks or tooling change:

```sh
python3 tools/bench.py check --source-only
cargo clippy -p mp_anafis_bench --bench public_api --features "rayon,flint" -- -D warnings
cargo bench -p mp_anafis_bench --bench public_api --features "rayon,flint" --no-run
```
