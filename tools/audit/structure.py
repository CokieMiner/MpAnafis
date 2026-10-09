"""Rust structure, visibility, lint-attribute, and Python tooling checks."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

from .scanner import (
    Finding,
    ROOT,
    attributes,
    cfg_requires_test,
    clean_rust_code,
    crate_src_root,
    is_arch_path,
    is_test_path,
    lint_attributes,
    rust_source_paths,
    top_level_items,
)

COHESION_LINE_LIMIT = 500
FORBIDDEN_VISIBILITY_RE = re.compile(r"\bpub\s*\(\s*(?:crate\s*\)|super\s*\)|in\b[^)]*\))")
PUBLIC_MOD_RE = re.compile(r"\bpub\s+mod\b")
PLACEHOLDER_RE = re.compile(r"\b(?:todo|unimplemented)\s*!\s*\(")
PRIVATE_LIB_USE_RE = re.compile(r"^\s*use\s+")
ARCH_DETECTION_RE = re.compile(r"\bis_[A-Za-z0-9_]+_feature_detected\s*!")


@dataclass(frozen=True)
class SizeReview:
    path: str
    lines: int


@dataclass(frozen=True)
class AllowEntry:
    kind: str
    path: str
    line: int
    lints: tuple[str, ...]
    in_test: bool


def lint_findings(text: str, path: str, cleaned: str | None = None) -> list[Finding]:
    """Require nonempty literal reasons on `allow`/`expect` and reject `dead_code` suppression."""
    findings: list[Finding] = []
    for attr in lint_attributes(text, cleaned):
        line = text.count("\n", 0, attr.start) + 1
        if not attr.reason or not attr.reason.strip():
            findings.append(Finding(
                f"{attr.kind}_without_reason", path, line,
                "allow and expect attributes require a nonempty literal reason, including cfg_attr branches",
            ))
        if "dead_code" in attr.lints:
            findings.append(Finding(
                "dead_code_suppression", path, line,
                "gate the item, imports, and reexports for the configurations that use it",
            ))
    return findings


def structural_findings(text: str, path: str, *, registry: bool, test_file: bool) -> list[Finding]:
    """Validate visibility, registry purity, test separation, lint attributes, and arch cfg isolation."""
    findings: list[Finding] = []
    def add(kind: str, offset: int, detail: str) -> None:
        findings.append(Finding(kind, path, text.count("\n", 0, offset) + 1, detail))

    cleaned = clean_rust_code(text, scrub_attributes=False)
    try:
        attrs = attributes(text, cleaned)
        items = top_level_items(text, cleaned)
        findings.extend(lint_findings(text, path, cleaned))
    except ValueError as error:
        add("unparsed_rust_structure", 0, str(error))
        return findings

    for match in FORBIDDEN_VISIBILITY_RE.finditer(cleaned):
        add("forbidden_visibility", match.start(), f"{match.group(0)}: use private items or plain pub inside sealed modules")
    for match in PUBLIC_MOD_RE.finditer(cleaned):
        add("public_module_declaration", match.start(), "never use `pub mod`: declare private `mod` and re-export items explicitly via `pub use`")

    if not test_file:
        for match in PLACEHOLDER_RE.finditer(cleaned):
            add("placeholder_in_production", match.start(), match.group(0))
        for attr in attrs:
            if re.fullmatch(r"(?:test|(?:\w+::)+test)(?:\s*\(.*\))?", attr.code, re.DOTALL):
                add("test_in_production_file", attr.start, "test functions belong in tests.rs or tests/")

    if registry:
        stage = 0
        for item in items:
            is_test_mod = item.kind == "mod" and (item.name == "tests" or item.name.endswith("_tests"))
            test_gate = any(cfg_requires_test(a.code) for a in item.attributes)
            if test_gate and not (is_test_mod and item.name == "tests"):
                add("test_item_in_module_registry", item.start, "only the final #[cfg(test)] mod tests; may be test-gated in a registry")
            if is_test_mod:
                if not test_gate:
                    add("test_module_without_test_gate", item.start, "test module must be gated by #[cfg(test)]")
                current = 4
            elif item.kind == "use":
                if re.match(r"pub\b", item.header):
                    current = 3
                else:
                    body = re.sub(r"^use\s+", "", item.header).strip()
                    current = 0 if body.startswith("super::") else 2
            elif item.kind in {"mod", "extern crate"}:
                current = 1
            elif item.kind == "macro_invocation" and re.match(r"select_arch_kernel!\s*(?:\(|\[|$)", item.header.strip()) and is_arch_path(path):
                current = 1
            else:
                add("implementation_in_module_registry", item.start, item.header)
                continue
            if current < stage:
                add("module_registry_order", item.start, "required order: use super::, mod, private child bindings, pub use, #[cfg(test)] mod tests")
            stage = max(stage, current)
            if item.kind == "mod" and not text[item.start:item.end].rstrip().endswith(";"):
                add("inline_module_in_registry", item.start, "module registries declare external modules only")

    if not test_file:
        src_root = crate_src_root(path)
        is_crate_lib_root = path.endswith("/src/lib.rs") or path == "src/lib.rs"
        # Scoped exception: dispatch/ntt.rs calibrates untuned runtime NTT crossover thresholds
        # by active SIMD f64 lane width without leaking NTT details into mp_anafis_kernels::arch.
        is_ntt_bridge = path == "crates/mp_anafis/src/int/logic/unsigned/math/dispatch/ntt.rs"
        if src_root and not is_arch_path(path) and not is_crate_lib_root and not is_ntt_bridge:
            for attr in attrs:
                if re.search(r"\btarget_(?:arch|feature)\b", attr.code):
                    add("architecture_selection_outside_arch", attr.start, "ISA and CPU-feature selection belongs in arch/")
            for match in ARCH_DETECTION_RE.finditer(cleaned):
                add("architecture_selection_outside_arch", match.start(), "CPU-feature detection belongs in arch/")
        for item in items:
            if item.kind == "mod" and item.name == "tests" and not registry:
                add("test_module_outside_registry", item.start, "declare tests only as the final item of mod.rs or lib.rs")
            if item.kind == "mod" and any(cfg_requires_test(a.code) for a in item.attributes):
                if cleaned[item.start:item.end].rstrip().endswith("}"):
                    add("inline_test_module", item.start, "test implementations must reside in separate files")
    return findings


def collect_structure_findings(*, root: Path = ROOT, deny_oversized: bool = False) -> tuple[list[Finding], list[SizeReview]]:
    """Run structural, visibility, lint, and file-size checks across all workspace Rust sources."""
    findings: list[Finding] = []
    oversized: list[SizeReview] = []
    for path in rust_source_paths(root):
        rel = path.relative_to(root).as_posix()
        rel_parts = path.relative_to(root).parts
        is_benchmark_only = (
            "benches" in rel_parts and "tests" not in rel_parts and path.stem != "tests"
        )
        test_file = is_test_path(path) and not is_benchmark_only
        text = path.read_text(encoding="utf-8")
        findings.extend(structural_findings(
            text, rel,
            registry=path.name in {"mod.rs", "lib.rs"} and not test_file,
            test_file=test_file,
        ))
        if path.name == "lib.rs":
            cleaned = clean_rust_code(text, scrub_attributes=False)
            for lineno, line in enumerate(cleaned.splitlines(), 1):
                if PRIVATE_LIB_USE_RE.match(line):
                    findings.append(Finding("private_import_in_library_facade", rel, lineno, line.strip()))
        line_count = len(text.splitlines())
        if line_count > COHESION_LINE_LIMIT and not test_file and not is_arch_path(rel):
            oversized.append(SizeReview(rel, line_count))
            if deny_oversized:
                findings.append(Finding("oversized_source_file", rel, 1, f"{line_count} lines exceeds the {COHESION_LINE_LIMIT}-line cohesion target"))
    return findings, oversized


def collect_allow_entries(
    *,
    root: Path = ROOT,
    production_only: bool = False,
    test_only: bool = False,
    lint_filter: str | None = None,
    mode: str = "clippy",
) -> tuple[list[AllowEntry], list[Finding]]:
    """Inventory and validate every `allow` / `expect` attribute across workspace Rust sources."""
    wanted = {lint_filter, f"clippy::{lint_filter}"} if lint_filter and "::" not in lint_filter else ({lint_filter} if lint_filter else None)
    entries: list[AllowEntry] = []
    findings: list[Finding] = []
    for path in rust_source_paths(root, production_only=production_only):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        cleaned = clean_rust_code(text, scrub_attributes=False)
        findings.extend(lint_findings(text, rel, cleaned))
        in_test = is_test_path(path)
        if (production_only and in_test) or (test_only and not in_test):
            continue
        for attr in lint_attributes(text, cleaned):
            lints = attr.lints
            if mode == "clippy":
                lints = tuple(name for name in lints if name.startswith("clippy::"))
            elif mode == "non_clippy":
                lints = tuple(name for name in lints if not name.startswith("clippy::"))
            if wanted is not None:
                lints = tuple(name for name in lints if name in wanted)
            if lints:
                prefix = "inner #!" if attr.inner else "outer #"
                entries.append(AllowEntry(f"{prefix}[{attr.kind}]", rel, text.count("\n", 0, attr.start) + 1, lints, in_test))
    return entries, findings


def tool_source_findings(text: str, path: str) -> list[Finding]:
    """Validate Python syntax, pure `__init__.py` facades, explicit imports, and test separation."""
    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError as error:
        return [Finding("invalid_python_source", path, error.lineno or 1, error.msg)]
    findings: list[Finding] = []
    test_file = "tests" in Path(path).parts
    if Path(path).name == "__init__.py" and not test_file:
        for node in tree.body:
            is_doc = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
            is_all = (
                isinstance(node, ast.Assign)
                and all(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
                and isinstance(node.value, (ast.List, ast.Tuple))
                and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.value.elts)
            )
            if not (is_doc or is_all or isinstance(node, (ast.Import, ast.ImportFrom))):
                findings.append(Finding("implementation_in_python_facade", path, node.lineno, "__init__.py contains only docs, imports, and __all__"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
            findings.append(Finding("python_wildcard_import", path, node.lineno, "name imported symbols explicitly"))
        if not test_file:
            is_case = isinstance(node, ast.ClassDef) and any(ast.unparse(b).rsplit(".", 1)[-1] == "TestCase" for b in node.bases)
            if is_case or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")):
                findings.append(Finding("python_test_in_production", path, node.lineno, "tests belong under tests/"))
    return findings


def tool_tree_findings(root: Path = ROOT) -> list[Finding]:
    """Check maintained Python tooling under `tools/` (excluding `tune/` and capture `data/`)."""
    findings: list[Finding] = []
    tools_dir = root / "tools"
    if not tools_dir.is_dir():
        return findings
    for path in sorted(tools_dir.rglob("*.py")):
        rel = path.relative_to(root)
        if {"tune", "tuner", "data", "__pycache__"}.intersection(rel.parts):
            continue
        findings.extend(tool_source_findings(path.read_text(encoding="utf-8"), rel.as_posix()))
    return findings
