"""Rust import grouping, direct cross-crate imports, facade boundaries, and inline path checks."""

from __future__ import annotations

import re
from pathlib import Path

from .scanner import (
    Finding,
    ROOT,
    cargo_dependency_roots,
    clean_rust_code,
    crate_src_root,
    is_arch_path,
    is_test_path,
    rust_source_paths,
    split_top_level,
    top_level_items,
)

IMPORT_GROUPS = ("standard", "alloc", "external", "crate", "super", "local")
COMPARISON_CRATES = frozenset({
    "rug", "gmp_mpfr_sys", "num_bigint", "ibig", "dashu", "dashu_int",
    "malachite", "malachite_nz", "crypto_bigint", "flint_sys",
})
RUST_PRIMITIVES = frozenset({
    "f32", "f64", "i8", "i16", "i32", "i64", "i128", "isize",
    "u8", "u16", "u32", "u64", "u128", "usize", "str", "bool", "char",
})
WHITELISTED_INLINE_PATHS = frozenset({"alloc::vec", "array::from_fn"})
ARCH_WIRING_FILES = frozenset({
    "backend_providers.rs", "kernel_selection.rs", "kernels.rs",
    "runtime_dispatch.rs", "x86_selectors.rs",
})
QUALIFIED_PATH_RE = re.compile(r"((?:\$crate|[A-Za-z_][A-Za-z0-9_]*)(?:::[A-Za-z_][A-Za-z0-9_]*)+)")
CODE_ITEM_KINDS = frozenset({"const", "static", "fn", "struct", "enum", "union", "trait", "impl", "type"})


def expand_use_tree(tree: str) -> list[tuple[str, str | None]]:
    """Expand a Rust `use` tree into `(path, alias)` pairs."""
    tree = tree.strip()
    if tree.startswith("{") and tree.endswith("}"):
        out: list[tuple[str, str | None]] = []
        for piece in split_top_level(tree[1:-1]):
            out.extend(expand_use_tree(piece))
        return out

    depth = 0
    group_start = -1
    for idx, ch in enumerate(tree):
        if ch == "{":
            if depth == 0:
                group_start = idx
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and group_start != -1:
                prefix = tree[:group_start].rstrip(":").strip()
                group = tree[group_start + 1:idx]
                suffix = tree[idx + 1:].strip().lstrip(":")
                out = []
                for piece in split_top_level(group):
                    for part, alias in expand_use_tree(piece):
                        combined = prefix if part == "self" else f"{prefix}::{part}"
                        if suffix:
                            combined = f"{combined}::{suffix}"
                        out.append((combined, alias))
                return out

    parts = re.split(r"\s+as\s+", tree, maxsplit=1)
    return [(parts[0].strip(), parts[1].strip() if len(parts) == 2 else None)]


def import_target_group(raw_target: str, external_roots: set[str]) -> int:
    root = raw_target.lstrip(":").split("::", 1)[0].split("{", 1)[0].strip()
    if root in {"core", "std"}:
        return 0
    if root == "alloc":
        return 1
    if root in external_roots:
        return 2
    if root == "crate":
        return 3
    if root == "super":
        return 4
    return 5


def import_sort_key(source: str) -> tuple[tuple[int, str | int], ...]:
    """Rustfmt-compatible natural sort key with path keywords first."""
    key: list[tuple[int, str | int]] = []
    for segment in source.split("::"):
        key.append((-1, {"self": -3, "super": -2, "crate": -1}.get(segment, 0)))
        key.extend(
            (1, int(part)) if part.isdigit() else (0, part)
            for part in re.split(r"(\d+)", segment) if part
        )
    return tuple(key)


def comparison_dependency_findings(text: str, path: str, cleaned: str | None = None) -> list[Finding]:
    """Restrict external integer comparators to `benches/` and `fuzz/`."""
    if path.startswith(("benches/", "fuzz/")):
        return []
    code = clean_rust_code(text) if cleaned is None else cleaned
    roots = "|".join(sorted(COMPARISON_CRATES))
    pattern = re.compile(rf"\b({roots})\s*::|\bextern\s+crate\s+({roots})\b")
    hits = {
        (code.count("\n", 0, m.start()) + 1, m.group(1) or m.group(2))
        for m in pattern.finditer(code)
    }
    for decl in re.finditer(r"\buse\s+([^;]+);", code):
        for target, _alias in expand_use_tree(decl.group(1)):
            root = target.lstrip(":").split("::", 1)[0]
            if root in COMPARISON_CRATES:
                offset = code.find(root, decl.start(), decl.end())
                hits.add((code.count("\n", 0, offset) + 1, root))
    return [Finding("comparison_dependency_outside_bench_or_fuzz", path, line, root) for line, root in sorted(hits)]


def project_import_violation(
    raw_target: str,
    *,
    rel_path: str,
    plumbing_file: bool,
    local_modules: set[str],
    external_roots: set[str],
) -> str | None:
    """Enforce single-level `super::`, cross-subsystem `crate::<subsys>::Item`, and facade boundaries."""
    parts = [p for p in raw_target.split("::") if p]
    if not parts or parts[0] in external_roots:
        return None
    if parts[0] == "crate":
        if len(parts) != 3:
            return "deep_project_import"
        src_root = crate_src_root(rel_path)
        if src_root:
            sub = rel_path[len(src_root) + 1:].split("/", 1)[0].removesuffix(".rs")
            if sub == parts[1]:
                return "self_referential_crate_import"
        return None
    if is_arch_path(rel_path) and Path(rel_path).name in ARCH_WIRING_FILES:
        return None
    if len(parts) == 2 and parts[0] in local_modules:
        return None
    if plumbing_file:
        if parts[0] == "super":
            return None if len(parts) == 2 else "non_parent_plumbing_import"
        if parts[0] == "self":
            return None if len(parts) <= 3 else "deep_project_import"
        return None if len(parts) <= 2 else "deep_project_import"
    if parts[0] != "super" or len(parts) != 2:
        return "non_parent_implementation_import"
    return None


def analyze_file_imports(text: str, rel_path: str, external_roots: set[str]) -> list[Finding]:
    """Audit all import rules on a single Rust source file."""
    findings: list[Finding] = []
    def add(kind: str, offset: int, detail: str) -> None:
        findings.append(Finding(kind, rel_path, text.count("\n", 0, offset) + 1, detail))

    cleaned_attrs = clean_rust_code(text, scrub_attributes=False)
    cleaned_code = clean_rust_code(text, scrub_attributes=True)
    findings.extend(comparison_dependency_findings(text, rel_path, cleaned_code))

    for match in re.finditer(r";[^\n]*\buse\s+", cleaned_code):
        add("multiple_imports_on_line", match.start(), "each use declaration occupies its own line")

    try:
        items = top_level_items(text, cleaned_attrs)
    except ValueError as error:
        add("unparsed_import_structure", 0, str(error))
        return findings

    test_file = is_test_path(rel_path)
    filename = Path(rel_path).name
    is_mod_rs = filename == "mod.rs"
    is_registry = filename in {"mod.rs", "lib.rs"}
    prod_library = not test_file and crate_src_root(rel_path) is not None
    local_modules = {
        item.name for item in items
        if item.kind == "mod" and item.name and item.name != "tests" and not item.name.endswith("_tests")
    }
    raw_lines = text.splitlines()

    private_uses: list[tuple[int, int, str, int]] = []
    public_uses: list[tuple[int, str]] = []
    last_mod_offset = -1
    seen_code = False
    seen_entries: set[tuple[str, str | None, tuple[str, ...], bool]] = set()
    prev_grouped: tuple[str, str, bool] | None = None

    for item in items:
        if item.kind == "mod" and item.name != "tests" and not item.name.endswith("_tests"):
            last_mod_offset = max(last_mod_offset, item.start)
        elif item.kind in CODE_ITEM_KINDS:
            seen_code = True

        if item.kind != "use":
            continue

        is_pub = bool(re.match(r"pub\b", item.header))
        decl = re.sub(r"^(?:pub\s*(?:\([^)]*\))?\s+)?use\s+", "", item.header).strip()
        entries = expand_use_tree(decl)
        groups = {import_target_group(target, external_roots) for target, _ in entries}
        start_line = text.count("\n", 0, item.start) + 1
        end_line = text.count("\n", 0, item.end) + 1
        cfg_key = tuple(
            a.raw.strip() for a in item.attributes if re.match(r"cfg(?:_attr)?\s*\(", a.code)
        )

        if not test_file and not is_pub and seen_code:
            add("use_not_at_top", item.start, "imports must appear in the module header")

        if is_pub:
            public_uses.append((item.start, decl))
        else:
            if len(groups) > 1:
                names = ", ".join(IMPORT_GROUPS[g] for g in sorted(groups))
                add("mixed_import_groups", item.start, f"use tree mixes groups ({names})")
            private_uses.append((start_line, end_line, decl, min(groups)))

        # Duplicate entries (within one tree and across identical cfg/visibility).
        local_seen: set[tuple[str, str | None]] = set()
        for target, alias in entries:
            if (target, alias) in local_seen:
                add("duplicate_import_in_tree", item.start, target)
            local_seen.add((target, alias))
            key = (target, alias, cfg_key, is_pub)
            if key in seen_entries:
                add("duplicate_import", item.start, target)
            seen_entries.add(key)

            # Universal rules (production AND tests): no multi-level super::super.
            if target.startswith("super::super"):
                add("deep_relative_import", item.start, target)

            # Direct cross-crate imports: mod.rs handles intra-crate plumbing only.
            if is_mod_rs and not test_file:
                root = target.lstrip(":").split("::", 1)[0]
                if root in external_roots:
                    add("external_import_in_registry", item.start, f"{target}: import external crates directly in the file that uses them")

            if not prod_library:
                continue

            if not (is_pub and target == "thresholds::*") and "$" not in decl and (target == "*" or target.endswith("::*")):
                add("wildcard_import", item.start, target)

            if (
                alias and alias != "_" and not is_pub and not is_mod_rs
                and (alias, target) != ("FmtResult", "core::fmt::Result")
            ):
                if not re.search(rf"\b{re.escape(alias)}\b", cleaned_attrs[item.end:]):
                    add("unused_alias_import", item.start, f"{alias} -> {target}")

            violation = project_import_violation(
                target,
                rel_path=rel_path,
                plumbing_file=filename in {"mod.rs", "lib.rs", "main.rs"},
                local_modules=local_modules,
                external_roots=external_roots,
            )
            if violation is not None:
                add(violation, item.start, target)

        # Grouped prefix ordering across consecutive statements with the same root.
        prefix = decl.split("{", 1)[0].rstrip(":").strip()
        group_root = prefix.split("::", 1)[0]
        if prev_grouped is not None:
            old_root, old_prefix, old_pub = prev_grouped
            same_branch = prefix.startswith(old_prefix + "::") or old_prefix.startswith(prefix + "::")
            if is_pub == old_pub and group_root == old_root and prefix != old_prefix and not same_branch:
                if import_sort_key(prefix) < import_sort_key(old_prefix):
                    add("grouped_import_path_order", item.start, f"{prefix} must precede {old_prefix}")
        prev_grouped = (group_root, prefix, is_pub)

    # Private import group order, spacing, and sorting (both production and tests).
    prev_priv: tuple[int, int, str, int] | None = None
    for current in private_uses:
        line, end_line, source, group = current
        if prev_priv is not None:
            _prev_line, prev_end, prev_source, prev_group = prev_priv
            if group < prev_group:
                findings.append(Finding(
                    "import_group_order", rel_path, line,
                    f"{source} must precede {prev_source}; expected core/std -> alloc -> external -> crate -> super -> local",
                ))
            elif group == prev_group and "{" not in source and "{" not in prev_source:
                if import_sort_key(source) < import_sort_key(prev_source):
                    findings.append(Finding("import_path_order", rel_path, line, f"{source} must sort before {prev_source}"))
            between = raw_lines[prev_end:line - 1]
            has_mod = any(re.match(r"^\s*(?:pub\s+)?mod\s+", ln) for ln in between)
            blanks = sum(not ln.strip() for ln in between)
            expected = 1 if group != prev_group else 0
            if not has_mod and blanks != expected:
                findings.append(Finding(
                    "import_group_spacing", rel_path, line,
                    f"{IMPORT_GROUPS[group]} follows {IMPORT_GROUPS[prev_group]} with {blanks} blank line(s); expected {expected}",
                ))
        prev_priv = current

    # Re-export ordering in registries.
    if is_registry and public_uses:
        prev_pub: str | None = None
        for offset, source in public_uses:
            if offset < last_mod_offset:
                add("reexport_before_module_declarations", offset, f"{source} must follow all mod declarations")
            if prev_pub is not None and "{" not in source and "{" not in prev_pub:
                if import_sort_key(source.split("::", 1)[0]) < import_sort_key(prev_pub.split("::", 1)[0]):
                    add("reexport_path_order", offset, f"{source} must sort before {prev_pub}")
            prev_pub = source
        first_pub_line = text.count("\n", 0, public_uses[0][0]) + 1
        for line, _end_line, source, _group in private_uses:
            if line > first_pub_line:
                findings.append(Finding("private_import_after_reexport", rel_path, line, f"{source} must precede pub use"))

    # Inline qualified module paths outside macro_rules! definitions (production library code).
    if prod_library:
        for item in items:
            if item.kind in {"use", "mod", "extern crate", "macro_rules"}:
                continue
            segment = cleaned_code[item.start:item.end]
            for match in QUALIFIED_PATH_RE.finditer(segment):
                cand = match.group(1)
                parts = cand.split("::")
                if any(seg.startswith("__") for seg in parts) or "::{" in cand:
                    continue
                if len(parts) == 2:
                    head = parts[0]
                    if head not in {"crate", "super", "self"} and (head[0].isupper() or head in RUST_PRIMITIVES):
                        continue
                    if cand in WHITELISTED_INLINE_PATHS:
                        continue
                # Skip turbofish on a plain identifier (`foo::<T>` won't match QUALIFIED_PATH_RE unless followed by `::`).
                if re.match(r"^[A-Za-z_][A-Za-z0-9_]*::<", cand):
                    continue
                add("inline_qualified_path", item.start + match.start(), cand)

    return findings


def collect_import_findings(*, root: Path = ROOT) -> list[Finding]:
    """Audit imports across every workspace Rust source file."""
    external_roots = cargo_dependency_roots(root)
    findings: list[Finding] = []
    for path in rust_source_paths(root):
        rel = path.relative_to(root).as_posix()
        findings.extend(analyze_file_imports(path.read_text(encoding="utf-8"), rel, external_roots))
    return sorted(set(findings), key=lambda f: (f.path, f.line, f.kind, f.detail))
