# Project documentation

This directory contains design specifications, API inventories, implementation
references, and measured performance records.

## Layout

- [organization.md](organization.md): current repository map, source boundaries,
  tests, benchmarks, tooling, and result placement.
- [int/spec.md](int/spec.md): integer design contracts, with implemented behavior
  distinguished from planned requirements.
- [int/api-inventory.md](int/api-inventory.md): present public integer surface.
- [int/kernel-matrix.md](int/kernel-matrix.md): architecture dispatch and kernels.

Rust source and Rustdoc remain in source directories. Executable benchmarks
remain under `benches/`; working data belongs under ignored `target/`.
Documentation records are exported through the
[benchmark driver](../tools/benchmark/README.md).
