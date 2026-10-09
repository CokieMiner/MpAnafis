# Integer Fuzzing

Independent `cargo-fuzz` workspace running two libFuzzer targets backed by a
shared differential harness against Rug/GMP (plus an independent finite-domain
coprime counter for Euler's totient).

| Target | Type | Coverage |
| :--- | :--- | :--- |
| `math_ops` | `MpUint` | All 159 stable inherent methods, unsigned conversions, traits |
| `int_ops` | `MpInt` | All 169 stable inherent methods, signed conversions, traits |

The [API inventory](../docs/int/api-inventory.md) defines the covered public
surface. Precision metadata, scoped/global contexts, parse diagnostics, and
optional `num-traits` are also checked; low-level `mp_anafis_kernels` slices and
`tune/` runners are outside this workspace.

## Layout

```text
fuzz_targets/          libFuzzer entrypoints (`math_ops`, `int_ops`)
src/
  lib.rs               registry and shared reference reexports
  input.rs             7-byte control header and 3-operand payload decoder
  policy.rs            bounded intervals, wrapping, saturation, error models
  {bit_,theory_,}reference.rs   GMP and independent mathematical oracles
  {signed,unsigned}/   11 category drivers, dispatch table, operand setup
  tests/               native unit, rollback, inventory, Miri, and wide fixtures
```

Generated `corpus/`, `artifacts/`, `coverage/`, and `target/` directories are
ignored; preserve confirmed defects as regular regression tests.

## Input Encoding & Limits

Each fuzz input begins with 7 control bytes followed by 3 big-endian magnitude
slices (left, right, modulus/carry; empty = zero):

| Byte | Meaning |
| :--- | :--- |
| 0 | Category modulo 11 |
| 1 | Operation modulo category case count (58 total selectors per target) |
| 2 | Flags: `0x80`/`0x40` operand signs, `0x01`/`0x02`/`0x04` unlimited flags, `0x20` carry/modulus sign or bit |
| 3–4 | Little-endian scalar parameter |
| 5–6 | Left and right byte-share splits (scaled by 255) |

| Cat | Cases | Operations |
| ---: | ---: | :--- |
| 0 | 6 | Unlimited arithmetic, quotient/remainder, fused assignment, midpoint |
| 1 | 3 | Truncated, Euclidean, floor, ceiling division, divisibility |
| 2 | 5 | Bitwise AND/OR/XOR, shifts, `mul_2exp`/`div_2exp` |
| 3 | 5 | Radices 2–36, byte encodings, primitive/float exports, invalid parsing |
| 4 | 10 | GCD/LCM, extended GCD, roots, powers, primality/search, Jacobi, totient/factorial |
| 5 | 7 | Modular add/sub/mul/pow/inverse/reduction/Montgomery |
| 6 | 6 | Checked, try, wrapping, saturating, overflowing, strict arithmetic & left shifts |
| 7 | 3 | Widening/carrying products, mixed precision, exact word reconstruction |
| 8 | 4 | Bit scans/counts/edits/ranges, predicates, ordering, width transforms |
| 9 | 4 | Constructors, capacity, precision metadata, contexts, destination assignment |
| 10 | 5 | Ownership operators, primitive conversions, iterators, formatting, `num-traits` |

Campaign inputs bound per-input work (bounded widths `1..=512`/`256` bits,
`pow` `0..=15`, `pow_mod` exp `< 256`, root degree `0..=10`, factorial `0..=128`,
totient `< 1024`, prime search 16-bit, configurable MR `<= 512` bits / `<= 64`
bases). Dedicated native tests in `src/tests/` retain wide prime, GCD, modular,
and 32 KiB radix fixtures.

## Permitted Differences from GMP

- **Extended GCD:** checks `gcd` and Bézout/modular congruences rather than
  GMP's specific cofactor tuple.
- **Capacity:** checks capacity fits used/requested limbs without fixing
  allocator growth or shrink retention.
- **Wide primality (`> u64::MAX`):** probable-prime policies may differ from
  GMP; fixtures verify exact `u64`, fixed-base MR, published Mersenne primes,
  and square rejection.
- **Totient:** positive inputs may return `None` when factorization stops; any
  `Some` must match the independent coprime count.
- **Debug & Hash:** `Debug` is checked as non-fixed diagnostics; `Hash` checks
  equal-value consistency within each type.

## Verification & Campaigns

From the repository root (campaigns require nightly, `cargo-fuzz`, and GMP build
tools for `rug`):

```sh
cargo fmt --manifest-path fuzz/Cargo.toml --check
cargo test --locked --manifest-path fuzz/Cargo.toml --lib
cargo test --locked --manifest-path fuzz/Cargo.toml --lib --all-features
cargo clippy --locked --manifest-path fuzz/Cargo.toml --all-targets --all-features -- -D warnings
cargo +nightly miri test --manifest-path fuzz/Cargo.toml --lib --features std
cargo +nightly fuzz build --all-features
cargo +nightly fuzz run math_ops --all-features -- -max_total_time=60 -max_len=1024
cargo +nightly fuzz run int_ops --all-features -- -max_total_time=60 -max_len=1024
```

Replay a saved artifact with
`cargo +nightly fuzz run <target> <artifact-path> --all-features`. Campaigns
only call panicking methods when preconditions hold; expected panics, rollback,
and subprocess-isolated global precision are checked by native tests. Miri skips
GMP, filesystem inventory, and subprocess tests. See
[.github/workflows/fuzz.yml](../.github/workflows/fuzz.yml) for CI schedules.
