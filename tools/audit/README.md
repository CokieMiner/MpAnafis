# Source and Tool Audits

One unified CLI (`tools/audit.py`) enforces all workspace structure, visibility,
import, lint-attribute, and Python tooling rules from `AGENTS.md`:

```sh
python3 tools/audit.py                  # Full audit (structure + imports + tools + bench source)
python3 tools/audit.py structure        # Structure, visibility, registry purity, lint reasons
python3 tools/audit.py imports          # Import grouping, facade boundaries, direct cross-crate imports
python3 tools/audit.py allows           # Inventory and validate #[allow]/#[expect] attributes
python3 tools/audit.py --json           # Structured JSON output
```

## Modules

| File | Responsibility |
| :--- | :--- |
| `scanner.py` | Workspace source discovery, Cargo dependency roots, and offset-preserving Rust scanner. |
| `structure.py` | Visibility ban (`pub(crate)`/`pub(super)`/`pub(in ...)`), registry purity, lint reasons, arch `cfg` confinement, and Python tool checks. |
| `imports.py` | Import grouping/spacing/ordering, single-level `super::`, direct cross-crate imports, inline path checks, and comparator crate isolation. |
| `cli.py` | Unified command-line driver for `all`, `structure`, `imports`, and `allows`. |
