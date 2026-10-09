# Assembly Analyzer (`tools/asm_analyzer`)

Lightweight compiler-emitted assembly analyzer for `mp_anafis_kernels` kernels
across all 13 target ISA families (`x86_64`, `x86_32`, `aarch64`, `arm32`,
`ppc64`, `ppc32`, `s390x`, `riscv64`, `riscv32`, `mips64`, `mips32`,
`loongarch64`, `loongarch32`). Extracts real assembly from inline `asm!` files
and full `--emit=asm` release crate builds (including AVX-512 IFMA and SIMD
intrinsics), checks well-documented microarchitectural hazards, and feeds
dominant inner loops to `llvm-mca -bottleneck-analysis` and `osaca`.

## Detected Performance Hazards

| Tag | Scope | Hardware Issue |
| :--- | :--- | :--- |
| `STACK_PROBE` | All ISAs | Stack frame `>= 4096 B` triggers guard-page probing. |
| `LOOP_SPILLS` | All ISAs | Fixed-offset scalar stack accesses inside hot inner loops (excludes indexed SIMD stack buffers). |
| `DIV_IN_LOOP` | All ISAs | Hardware integer divide inside a loop instead of reciprocal multiplication. |
| `PANIC_PATH` | All ISAs | Calls to Rust panic/bounds-check/unwrap handlers in hot kernels. |
| `GATHER_SCATTER` | x86 AVX2/512 | `vpgather*` / `vpscatter*` high-latency / GDS-mitigated instructions. |
| `AVX_SSE_TRANSITION` | x86 | Legacy non-VEX SSE mixed with VEX/EVEX instructions without `vzeroupper`. |
| `MICROCODED_LOOP` | x86 | Slow microcoded `loop`/`loope`/`loopne` instead of `dec`/`jnz`. |
| `RMW_CARRY_CHAIN` | x86 | Memory-destination `adc`/`sbb` coupling load latency into the serial `CF` chain. |
| `ADX_FLAG_CLOBBER` | x86 ADX | Mixing `add`/`adc`/`sub`/`sbb` inside active `adcx`/`adox` dual-carry chains. |
| `FLAGS_STACK_SAVE` | x86 | `pushf`/`popf`/`sahf`/`lahf` flag materialization inside a loop. |
| `CARRY_MATERIALIZE_IN_LOOP` | x86 | `setcc` carry materialization inside an `adc`/`sbb` loop. |
| `FALSE_DEP_BITSCAN` | x86 | `popcnt`/`lzcnt`/`tzcnt`/`bsf`/`bsr` into a different destination without prior `xor` zeroing. |
| `AARCH64_LATE_WRITEBACK` | AArch64 | Non-postinc load `[base]` + late post-increment store `[base], #imm` causing loop-carried AGU stalls. |

## Usage

```sh
# Probe installed backends and supported CPU models
python3 tools/asm_analyzer.py check

# Analyze a single inline-asm kernel file (.rs or .s) with per-loop breakdown
python3 tools/asm_analyzer.py analyze crates/mp_anafis_kernels/src/arch/mul/add_mul_limbs_unchecked/x86_64_adx.rs --cpu znver5 --loops

# Inspect compiled release symbols (IFMA, ADX, SIMD, Rust) + MCA + loop list
python3 tools/asm_analyzer.py symbols --filter "x86_64_ifma::" --mca --loops --cpu znver5

# Fast multi-arch hazard audit across all inline-asm kernels (13 ISAs)
python3 tools/asm_analyzer.py sweep --hazards-only

# Sweep one or more ISA families (e.g. aarch64, loongarch64, ppc64)
python3 tools/asm_analyzer.py sweep --family aarch64,ppc64 --markdown

# Compare two kernel variants side by side
python3 tools/asm_analyzer.py diff \
  crates/mp_anafis_kernels/src/arch/mul/add_mul_limbs_unchecked/x86_64.rs \
  crates/mp_anafis_kernels/src/arch/mul/add_mul_limbs_unchecked/x86_64_adx.rs \
  --cpu znver5

# Hardware PMU counters via Linux perf stat
python3 tools/asm_analyzer.py pmu -- cargo test --release -p mp_anafis_kernels
```

## Modules

| File | Responsibility |
| :--- | :--- |
| `targets.py` | CPU specs (`znver2..5`, Intel, AArch64, POWER, s390x, RISC-V) and source-to-target mapping. |
| `extract.py` | Real `rustc` inline-`asm!` extraction and `cargo rustc --emit=asm` symbol extraction + demangling. |
| `inspect_asm.py` | CFG natural-loop selection, MCA sanitization, and real codegen hazard checks. |
| `backends.py` | `llvm-mca` (`-bottleneck-analysis`), `osaca`, and `perf stat` drivers/parsers. |
| `report.py` | Terminal, Markdown, and JSON renderers. |
| `cli.py` | Unified subcommand CLI (`check`, `analyze`, `symbols`, `sweep`, `diff`, `pmu`). |
