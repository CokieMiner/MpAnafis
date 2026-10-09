# Benchmark Driver (`tools/benchmark`)

Single CLI (`python3 tools/bench.py`) for symmetric `public_api` benchmark
discovery, A/B/B/A planning, CPU-pinned execution, reporting/plotting, and
validated curve publication (also supports `kernels` captures).

## Usage

```sh
# Audit Rust benchmark declarations without compiling
python3 tools/bench.py check --source-only

# Build, discover, and validate registered cases (add `flint` for FLINT comparisons)
python3 tools/bench.py check --features rayon,flint --require-comparison

# Plan and execute isolated A/B/B/A runs into ignored target/bench-results/
python3 tools/bench.py plan --case 'int::unsigned::arithmetic::operators::add' \
  --arg 256 --arg 1024 --rounds 3 \
  --output target/bench-results/add-plan.json --script target/bench-results/run-add.sh \
  --results target/bench-results/add-results

python3 tools/bench.py run --plan target/bench-results/add-plan.json \
  --output target/bench-results/add-results --plot

# Rebuild tables/plots from measurements or kernel captures
python3 tools/bench.py report target/bench-results/add-results/measurements.json \
  --output target/bench-results/add-report --plot

python3 tools/bench.py report target/bench-results/kernels.txt \
  --suite kernels --output target/bench-results/kernels-report --plot

# Export validated size-sweep curves + checksum manifest
python3 tools/bench.py publish target/bench-results/add-results \
  --name add-review --description 'Measured question, units, and conditions.'
```

## Modules

| File | Responsibility |
| :--- | :--- |
| `schema.py` | Benchmark/Measurement models, repository output-path bounds, and Divan tree parser. |
| `planning.py` | Glob catalog selection, paired A/B/B/A execution plans, plan validation, and Rust symmetry audit. |
| `runner.py` | Cargo `mp_anafis_bench` build discovery and isolated process-group execution with CPU pinning. |
| `report.py` | JSON/CSV/Markdown aggregation, size-sweep selection, explicit comparison curves, and figure rendering. |
| `publish.py` | Raw-capture verification, A/B/B/A evidence validation, and atomic record export. |
| `cli.py` | Unified subcommand CLI (`list`, `check`, `plan`, `run`, `report`, `publish`). |
