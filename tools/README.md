# Development Tools

| Entry point | Responsibility | Guide |
| :--- | :--- | :--- |
| `audit.py` | Unified source, import, visibility, lint, and tooling auditor (`all`, `structure`, `imports`, `allows`). | [Audits](audit/README.md) |
| `bench.py` | Benchmark plans, execution, reports, and retained records. | [Benchmark driver](benchmark/README.md) |
| `asm_analyzer.py` | Emitted assembly extraction, analysis, and measured schedule comparisons. | [Assembly analysis](asm_analyzer/README.md) |
| `api_inventory.py` | Public API inventory from rustdoc JSON. | [API inventory](api_inventory/README.md) |
| `check_all_archs.sh` | Cross-target Clippy and assembly code generation. | [CI](../.github/workflows/README.md) |
| `../tune/` | Arithmetic crossover auto-tuner (`mp-tune`). | [Tuner](../tune/README.md) |

```sh
python3 tools/audit.py
```
