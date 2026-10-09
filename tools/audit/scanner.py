"""Position-preserving Rust scanner and workspace source discovery."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_PATH_PARTS = frozenset({"tests", "benches", "fuzz", "fuzz_targets"})
ARCH_PREFIXES = ("crates/mp_anafis_kernels/src/arch/", "src/arch/")
NON_PROD_DIRS = ("benches", "examples", "tests", "fuzz/src", "fuzz/fuzz_targets", "tune", "build_support")


@dataclass(frozen=True)
class Finding:
    kind: str
    path: str
    line: int
    detail: str


@dataclass(frozen=True)
class Attribute:
    start: int
    end: int
    inner: bool
    code: str
    raw: str


@dataclass(frozen=True)
class Item:
    start: int
    end: int
    kind: str
    name: str
    header: str
    attributes: tuple[Attribute, ...]


@dataclass(frozen=True)
class LintAttribute:
    kind: str
    start: int
    inner: bool
    lints: tuple[str, ...]
    reason: str | None


def rust_source_paths(root: Path = ROOT, *, production_only: bool = False) -> list[Path]:
    """Find maintained workspace Rust sources while ignoring `.working/` and `target/`."""
    paths: set[Path] = set()
    crate_roots = [path for path in (root / "crates").iterdir() if path.is_dir()] if (root / "crates").is_dir() else []

    for src_dir in [root / "src", *(crate / "src" for crate in crate_roots)]:
        if src_dir.is_dir():
            paths.update(src_dir.rglob("*.rs"))

    if not production_only:
        extra_dirs = [*(root / rel for rel in NON_PROD_DIRS)]
        for crate in crate_roots:
            extra_dirs.extend(crate / sub for sub in ("build_support", "examples", "tests"))
            if (crate / "build.rs").is_file():
                paths.add(crate / "build.rs")
        if (root / "build.rs").is_file():
            paths.add(root / "build.rs")
        for directory in extra_dirs:
            if directory.is_dir():
                paths.update(directory.rglob("*.rs"))

    return sorted(
        path for path in paths
        if not {".working", "target"}.intersection(path.relative_to(root).parts)
    )


def cargo_dependency_roots(root: Path = ROOT) -> set[str]:
    """Collect crate names declared across workspace and member Cargo manifests."""
    manifests = [
        root / "Cargo.toml",
        root / "tune/Cargo.toml",
        root / "benches/Cargo.toml",
        root / "fuzz/Cargo.toml",
    ]
    if (root / "crates").is_dir():
        manifests.extend(crate / "Cargo.toml" for crate in (root / "crates").iterdir() if crate.is_dir())

    deps: set[str] = {"core", "std", "alloc"}
    for manifest in manifests:
        if not manifest.is_file():
            continue
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        lib_name = data.get("lib", {}).get("name") or data.get("package", {}).get("name")
        if lib_name:
            deps.add(lib_name.replace("-", "_"))
        for table in ("dependencies", "dev-dependencies", "build-dependencies"):
            deps.update(name.replace("-", "_") for name in data.get(table, {}))
        for name in data.get("workspace", {}).get("dependencies", {}):
            deps.add(name.replace("-", "_"))
        for target in data.get("target", {}).values():
            for table in ("dependencies", "dev-dependencies", "build-dependencies"):
                deps.update(name.replace("-", "_") for name in target.get(table, {}))
    return deps


def crate_src_root(rel_path: str) -> str | None:
    """Return the crate source prefix owning `rel_path`, if it is a library or tuner crate."""
    parts = rel_path.replace("\\", "/").split("/")
    if len(parts) >= 3 and parts[0] == "crates" and parts[2] == "src":
        return "/".join(parts[:3])
    if parts and parts[0] == "tune":
        return "tune/src" if len(parts) >= 2 and parts[1] == "src" else "tune"
    if parts and parts[0] == "src":
        return "src"
    return None


def is_arch_path(rel_path: str) -> bool:
    return rel_path.replace("\\", "/").startswith(ARCH_PREFIXES)


def is_test_path(path: Path | str) -> bool:
    obj = path if isinstance(path, Path) else Path(path)
    return (
        any(part in TEST_PATH_PARTS for part in obj.parts)
        or obj.stem == "tests"
        or obj.stem.endswith("_tests")
    )


def clean_rust_code(text: str, *, scrub_attributes: bool = True) -> str:
    """Mask comments, string/char literals, and optionally attributes while preserving offsets."""
    out: list[str] = []
    i = 0
    n = len(text)
    state = "code"
    block_depth = 0
    raw_hashes = 0

    while i < n:
        if state == "code":
            if text.startswith("//", i):
                state = "line"
                out.extend("  ")
                i += 2
            elif text.startswith("/*", i):
                state = "block"
                block_depth = 1
                out.extend("  ")
                i += 2
            elif text[i] == "r":
                cursor = i + 1
                while cursor < n and text[cursor] == "#":
                    cursor += 1
                if cursor < n and text[cursor] == '"':
                    state = "raw"
                    raw_hashes = cursor - i - 1
                    out.extend(" " * (cursor - i + 1))
                    i = cursor + 1
                else:
                    out.append(text[i])
                    i += 1
            elif text[i] == '"':
                state = "string"
                out.append(" ")
                i += 1
            elif text[i] == "'" and i + 1 < n and (
                text[i + 1] == "\\" or (i + 2 < n and text[i + 2] == "'")
            ):
                state = "char"
                out.append(" ")
                i += 1
            else:
                out.append(text[i])
                i += 1
        elif state == "line":
            ch = text[i]
            out.append("\n" if ch == "\n" else " ")
            if ch == "\n":
                state = "code"
            i += 1
        elif state == "block":
            if text.startswith("/*", i):
                block_depth += 1
                out.extend("  ")
                i += 2
            elif text.startswith("*/", i):
                block_depth -= 1
                out.extend("  ")
                i += 2
                if block_depth == 0:
                    state = "code"
            else:
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
        elif state in {"string", "char"}:
            term = '"' if state == "string" else "'"
            if text[i] == "\\" and i + 1 < n:
                out.extend("\n" if ch == "\n" else " " for ch in text[i:i + 2])
                i += 2
            else:
                ch = text[i]
                out.append("\n" if ch == "\n" else " ")
                i += 1
                if ch == term:
                    state = "code"
        else:
            term = '"' + "#" * raw_hashes
            if text.startswith(term, i):
                out.extend(" " * len(term))
                i += len(term)
                state = "code"
            else:
                out.append("\n" if text[i] == "\n" else " ")
                i += 1

    cleaned = "".join(out)
    if not scrub_attributes:
        return cleaned

    masked: list[str] = []
    i = 0
    depth = 0
    while i < n:
        if depth == 0:
            if cleaned.startswith("#![", i):
                depth = 1
                masked.extend("   ")
                i += 3
            elif cleaned.startswith("#[", i):
                depth = 1
                masked.extend("  ")
                i += 2
            else:
                masked.append(cleaned[i])
                i += 1
        else:
            ch = cleaned[i]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            masked.append("\n" if ch == "\n" else " ")
            i += 1
    return "".join(masked)


def matching_delimiter(text: str, opening: int, left: str, right: str) -> int | None:
    """Return the offset of the matching closing delimiter in cleaned code."""
    depth = 0
    for offset in range(opening, len(text)):
        ch = text[offset]
        if ch == left:
            depth += 1
        elif ch == right:
            depth -= 1
            if depth == 0:
                return offset
    return None


def split_top_level(text: str, delimiter: str = ",") -> list[str]:
    """Split `text` at `delimiter` outside nested `()`, `[]`, and `{}`."""
    items: list[str] = []
    current: list[str] = []
    depths = {"(": 0, "[": 0, "{": 0}
    closing = {")": "(", "]": "[", "}": "{"}
    for ch in text:
        if ch in depths:
            depths[ch] += 1
        elif ch in closing:
            depths[closing[ch]] -= 1
        if ch == delimiter and not any(depths.values()):
            piece = "".join(current).strip()
            if piece:
                items.append(piece)
            current = []
        else:
            current.append(ch)
    tail = "".join(current).strip()
    if tail:
        items.append(tail)
    return items


def attributes(text: str, cleaned: str | None = None) -> list[Attribute]:
    """Parse inner and outer Rust attributes with exact source offsets."""
    code = clean_rust_code(text, scrub_attributes=False) if cleaned is None else cleaned
    result: list[Attribute] = []
    cursor = 0
    pattern = re.compile(r"#\s*(!?)\s*\[")
    while match := pattern.search(code, cursor):
        opening = match.end() - 1
        closing = matching_delimiter(code, opening, "[", "]")
        if closing is None:
            raise ValueError(f"unclosed attribute at offset {match.start()}")
        result.append(Attribute(
            match.start(), closing + 1, bool(match[1]),
            code[opening + 1:closing].strip(), text[opening + 1:closing],
        ))
        cursor = closing + 1
    return result


def top_level_items(text: str, cleaned: str | None = None) -> list[Item]:
    """Parse top-level Rust items with their attached outer attributes."""
    code = clean_rust_code(text, scrub_attributes=False) if cleaned is None else cleaned
    attr_map = {attr.start: attr for attr in attributes(text, code)}
    result: list[Item] = []
    pending: list[Attribute] = []
    cursor = 0
    while cursor < len(code):
        if code[cursor].isspace() or code[cursor] == ";":
            cursor += 1
            continue
        if cursor in attr_map:
            attr = attr_map[cursor]
            if not attr.inner:
                pending.append(attr)
            cursor = attr.end
            continue
        start = cursor
        prefix = re.match(r"(?:pub\s*(?:\([^)]*\)\s*)?)?\s*(use|mod|extern\s+crate)\b", code[cursor:])
        is_use = bool(prefix and prefix[1] in {"use", "extern crate"})
        while cursor < len(code):
            ch = code[cursor]
            if ch in "([":
                closing = matching_delimiter(code, cursor, ch, ")" if ch == "(" else "]")
                if closing is None:
                    raise ValueError(f"unclosed delimiter at offset {cursor}")
                cursor = closing + 1
            elif ch == "{" and not is_use:
                closing = matching_delimiter(code, cursor, "{", "}")
                if closing is None:
                    raise ValueError(f"unclosed item body at offset {cursor}")
                header = code[start:cursor].strip()
                cursor = closing + 1
                break
            elif ch == ";":
                header = code[start:cursor].strip()
                cursor += 1
                break
            else:
                cursor += 1
        else:
            raise ValueError(f"unterminated Rust item at offset {start}")

        decl = re.search(
            r"\b(extern\s+crate|use|mod|fn|impl|struct|enum|union|trait|type|static|const|macro_rules|macro)\b(?:\s+([A-Za-z_]\w*))?",
            header,
        )
        kind = decl[1] if decl else "macro_invocation"
        name = (decl[2] or "") if decl else ""
        fn_match = re.match(
            r"(?:pub\s*(?:\([^)]*\)\s*)?)?(?:(?:async|const|unsafe|extern)\s+)*fn\s+([A-Za-z_]\w*)",
            header,
        )
        if fn_match:
            kind, name = "fn", fn_match[1]
        result.append(Item(start, cursor, kind, name, header, tuple(pending)))
        pending = []
    return result


def lint_attributes(text: str, cleaned: str | None = None) -> list[LintAttribute]:
    """Extract `allow`/`expect` attributes, including nested `cfg_attr` branches."""
    result: list[LintAttribute] = []
    for attr in attributes(text, cleaned):
        attr_code = clean_rust_code(attr.raw, scrub_attributes=False)
        for match in re.finditer(r"\b(allow|expect)\s*\(", attr_code):
            closing = matching_delimiter(attr_code, match.end() - 1, "(", ")")
            if closing is None:
                raise ValueError(f"unclosed lint attribute at offset {attr.start}")
            body = attr_code[match.end():closing]
            lints = tuple(part for part in split_top_level(body) if not re.match(r"reason\s*=", part))
            reason_key = re.search(r"\breason\s*=", body)
            reason = None
            if reason_key:
                raw_val = attr.raw[match.end() + reason_key.end():closing].lstrip()
                lit = re.match(r'"((?:\\.|[^"\\])*)"', raw_val, re.DOTALL)
                raw_lit = re.match(r'r(\#*)"(.*?)"\1(?=\s*(?:,|$))', raw_val, re.DOTALL)
                if lit:
                    reason = lit[1]
                elif raw_lit:
                    reason = raw_lit[2]
            result.append(LintAttribute(match[1], attr.start, attr.inner, lints, reason))
    return result


def cfg_requires_test(code: str) -> bool:
    """Return True iff `code` is a `cfg(...)` predicate that is always false when `test=false`."""
    def possible(expr: str) -> set[bool]:
        expr = expr.strip()
        if expr == "test":
            return {False}
        match = re.fullmatch(r"(all|any|not)\s*\((.*)\)", expr, re.DOTALL)
        if not match:
            return {False, True}
        values = [possible(part) for part in split_top_level(match[2])]
        if match[1] == "not":
            return {not v for v in values[0]} if len(values) == 1 else {False, True}
        if match[1] == "all":
            return ({True} if all(True in v for v in values) else set()) | ({False} if any(False in v for v in values) else set())
        return ({True} if any(True in v for v in values) else set()) | ({False} if all(False in v for v in values) else set())

    match = re.fullmatch(r"cfg\s*\((.*)\)", code, re.DOTALL)
    return bool(match) and True not in possible(match[1])
