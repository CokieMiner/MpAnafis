"""Real compiler-emitted assembly extraction from inline `asm!` and compiled crates."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .targets import (
    ARCH_ROOT,
    REPO_ROOT,
    TIER3_ASM_SPECS,
    SourceTarget,
    family_for_rust_target,
    source_target_for_path,
)

_APP_MARKERS = frozenset({"#APP", "//APP", "@APP"})
_NO_APP_MARKERS = frozenset({"#NO_APP", "//NO_APP", "@NO_APP"})
_SYMBOL_LABEL_RE = re.compile(r"^([A-Za-z_][\w.$@]*):$")
_FUNC_TYPE_RE = re.compile(r"^\s*\.type\s+([A-Za-z_][\w.$@]*),\s*[@%]function\b")
_ASM_CALL_RE = re.compile(r"\b(?:core::arch::)?asm!\s*\(")
_MEM_PLACEHOLDER_RE = re.compile(r"\(\s*\{(\w+)\}")
_MACRO_INVOC_RE = re.compile(r"^[A-Za-z_]\w*!\s*\(")
_MACRO_DEF_RE = re.compile(r"\bmacro_rules!\s+[A-Za-z_]\w*\s*\{")
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_]\w*)(?::[^}]*)?\}")
_STR_LIT_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
_OPERAND_RE = re.compile(
    r"^(?:(?P<name>[A-Za-z_]\w*)\s*=\s*)?(?P<kind>in|out|lateout|inout|inlateout)\s*\(\s*(?P<reg>[^)]+)\s*\)\s*(?P<expr>.+)$",
    re.DOTALL,
)
_HASH_SUFFIX_RE = re.compile(r"\[[0-9a-f]{16}\]")
_ARCH_PREFIXES = ("x86_64", "aarch64", "arm", "riscv", "powerpc", "s390x", "loongarch", "mips")
_SKIP_NAMES = frozenset({"mod.rs", "runtime_dispatch.rs", "kernels.rs"})


@dataclass(frozen=True)
class KernelRegion:
    name: str
    asm: str
    family: str
    source: str


def discover_kernels(root: Path = ARCH_ROOT) -> list[Path]:
    """Find architecture kernel source files containing inline `asm!` under `root`."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    for path in root.rglob("*.rs"):
        if path.name in _SKIP_NAMES or "tests" in path.parts:
            continue
        if not (path.name.startswith(_ARCH_PREFIXES) or path.name == "x86.rs"):
            continue
        if _ASM_CALL_RE.search(path.read_text(encoding="utf-8", errors="replace")):
            found.append(path)
    return sorted(found)


def kernel_display_name(path: Path) -> str:
    try:
        return path.resolve().relative_to(ARCH_ROOT.resolve()).as_posix().removesuffix(".rs")
    except ValueError:
        return path.stem


def extract_inline_asm(path: Path) -> tuple[list[KernelRegion], str]:
    """Extract compiler-emitted assembly for `.s` or `.rs` kernel files."""
    text = path.read_text(encoding="utf-8", errors="replace")
    target = source_target_for_path(path)
    base = kernel_display_name(path)
    if path.suffix == ".s":
        return [KernelRegion(base, text, target.family, str(path))], ""

    if "macro_rules!" in text:
        regions = _try_compile_macro_file(text, target, base, path)
        if regions:
            return regions, ""

    local_macros = _extract_local_asm_macros(text) if "macro_rules!" in text else ""
    matches = list(_ASM_CALL_RE.finditer(text))
    if not matches:
        return [], "no asm! blocks found (use `symbols` subcommand for compiled Rust/intrinsic kernels)"

    results: list[KernelRegion] = []
    errors: list[str] = []
    for match in matches:
        close = _find_matching(text, match.end() - 1, "(", ")")
        line_no = text.count("\n", 0, match.start()) + 1
        if close is None:
            errors.append(f"unclosed asm! at line {line_no}")
            continue
        args = _split_top_args(text[match.end():close])
        if not args or any(re.search(r"\$[a-zA-Z_(]", _STR_LIT_RE.sub('""', a)) for a in args):
            continue
        name = f"{base}:L{line_no}" if len(matches) > 1 else base
        asm_text, err = _compile_rust_to_asm(_render_block_harness(args, local_macros=local_macros), target)
        if asm_text is None:
            if "can't find crate for `core`" in err and target.family in TIER3_ASM_SPECS:
                mc_asm, mc_err = _instantiate_tier3_asm(args, target.family)
                if mc_asm is not None:
                    results.append(KernelRegion(name, mc_asm, target.family, f"{path} (llvm-mc)"))
                    continue
                err = mc_err
            errors.append(f"line {line_no}: {err}")
            continue
        regions = _extract_app_regions(asm_text)
        if not regions:
            errors.append(f"line {line_no}: no #APP/#NO_APP region")
            continue
        results.append(KernelRegion(name, "\n".join(body for _, body in regions), target.family, str(path)))

    if not results and errors:
        return [], "; ".join(errors)
    return results, ""


def extract_crate_symbols(
    *,
    crate: str = "mp_anafis_kernels",
    symbol_filter: str | None = None,
    rust_target: str | None = None,
    rustflags: str = "-C target-cpu=native",
    all_features: bool = True,
) -> tuple[list[KernelRegion], str]:
    """Compile a workspace crate in release mode with `--emit=asm` and extract matching functions."""
    env = os.environ.copy()
    env["RUSTFLAGS"] = rustflags
    cmd = ["cargo", "rustc", "-q", "-p", crate, "--lib", "--release"]
    cmd.append("--all-features" if all_features else "--no-default-features")
    if rust_target:
        cmd.extend(["--target", rust_target])
    cmd.extend(["--", "--emit=asm", "-C", "codegen-units=1"])

    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False, timeout=180)
    if proc.returncode != 0:
        return [], (proc.stderr or proc.stdout or "cargo rustc failed")[:1000]

    search_root = REPO_ROOT / "target" / (rust_target or "") / "release"
    asm_files = sorted(search_root.rglob(f"{crate}-*.s"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not asm_files:
        return [], f"no emitted `{crate}-*.s` found under {search_root}"

    raw_funcs = parse_emitted_functions(asm_files[0].read_text(encoding="utf-8", errors="replace"))
    demangled = demangle_symbols(list(raw_funcs))
    family = family_for_rust_target(rust_target)
    pattern = re.compile(symbol_filter, re.IGNORECASE) if symbol_filter else None

    regions = [
        KernelRegion(demangled.get(raw, raw), body, family, asm_files[0].name)
        for raw, body in raw_funcs.items()
        if not pattern or pattern.search(demangled.get(raw, raw)) or pattern.search(raw)
    ]
    return sorted(regions, key=lambda r: r.name), ""


def parse_emitted_functions(asm_text: str) -> dict[str, str]:
    """Parse emitted assembly into `{mangled_symbol: function_body_asm}`."""
    declared = {m.group(1) for line in asm_text.splitlines() if (m := _FUNC_TYPE_RE.match(line))}
    functions: dict[str, str] = {}
    active: str | None = None
    buf: list[str] = []
    for line in asm_text.splitlines():
        s = line.strip()
        lbl = _SYMBOL_LABEL_RE.fullmatch(s)
        if lbl and lbl.group(1) in declared:
            if active is not None and buf:
                functions[active] = "\n".join(buf)
            active, buf = lbl.group(1), []
            continue
        if active is not None:
            if s.startswith((".size", ".section")):
                if buf:
                    functions[active] = "\n".join(buf)
                active, buf = None, []
            else:
                buf.append(line)
    if active is not None and buf:
        functions[active] = "\n".join(buf)
    return functions


def demangle_symbols(raw_names: list[str]) -> dict[str, str]:
    """Demangle Rust symbols via `llvm-cxxfilt` or `c++filt`, stripping crate hash disambiguators."""
    tool = shutil.which("llvm-cxxfilt") or shutil.which("c++filt")
    if not tool or not raw_names:
        return {name: name for name in raw_names}
    proc = subprocess.run(
        [tool], input="\n".join(raw_names) + "\n",
        capture_output=True, text=True, check=False, timeout=15,
    )
    if proc.returncode != 0:
        return {name: name for name in raw_names}
    return {
        raw: _HASH_SUFFIX_RE.sub("", clean.strip())
        for raw, clean in zip(raw_names, proc.stdout.splitlines())
    }


def _skip_rust_noncode(text: str, i: int) -> int | None:
    """Advance past a Rust comment or (raw/normal) string literal starting at `i`, or return None."""
    n = len(text)
    if text.startswith("//", i):
        nl = text.find("\n", i)
        return n if nl == -1 else nl + 1
    if text.startswith("/*", i):
        end = text.find("*/", i + 2)
        return n if end == -1 else end + 2
    if text[i] == "r":
        c = i + 1
        while c < n and text[c] == "#":
            c += 1
        if c < n and text[c] == '"':
            term = '"' + "#" * (c - i - 1)
            end = text.find(term, c + 1)
            return n if end == -1 else end + len(term)
    if text[i] == '"':
        j = i + 1
        while j < n:
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == '"':
                return j + 1
            j += 1
        return n
    return None


def _find_matching(text: str, open_idx: int, open_ch: str, close_ch: str) -> int | None:
    """Find the index of `close_ch` matching `open_ch` at `open_idx`, ignoring strings and comments."""
    depth = 0
    i, n = open_idx, len(text)
    while i < n:
        skipped = _skip_rust_noncode(text, i)
        if skipped is not None:
            i = skipped
            continue
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _split_top_args(body: str) -> list[str]:
    """Split a comma-separated Rust argument list at nesting depth 0, stripping comments."""
    args: list[str] = []
    cur: list[str] = []
    depths = {"(": 0, "[": 0, "{": 0}
    close_map = {")": "(", "]": "[", "}": "{"}
    i, n = 0, len(body)
    while i < n:
        if body.startswith("//", i):
            nl = body.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if body.startswith("/*", i):
            end = body.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        skipped = _skip_rust_noncode(body, i)
        if skipped is not None:
            cur.append(body[i:skipped])
            i = skipped
            continue
        ch = body[i]
        if ch in depths:
            depths[ch] += 1
            cur.append(ch)
        elif ch in close_map and depths[close_map[ch]] > 0:
            depths[close_map[ch]] -= 1
            cur.append(ch)
        elif ch == "," and not any(depths.values()):
            piece = "".join(cur).strip()
            if piece:
                args.append(piece)
            cur = []
        else:
            cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def _extract_local_asm_macros(text: str) -> str:
    """Collect local asm-fragment `macro_rules!` blocks (excluding function generators)."""
    blocks: list[str] = []
    for match in _MACRO_DEF_RE.finditer(text):
        end = _find_matching(text, match.end() - 1, "{", "}")
        if end is not None:
            block = text[match.start():end + 1]
            if "fn " not in block:
                blocks.append(block)
    return "\n".join(blocks)


def _try_compile_macro_file(text: str, target: SourceTarget, base: str, path: Path) -> list[KernelRegion]:
    """Attempt whole-file standalone compilation when a file expands `asm!` through `macro_rules!`."""
    adapted = re.sub(r"use\s+core_anafis::(?:DoubleLimb,\s*)?Limb;", "type Limb = usize;", text)
    adapted = adapted.replace("use super::Limb;", "type Limb = usize;")
    adapted = adapted.replace("#[inline(always)]", "#[inline(never)]\n#[unsafe(no_mangle)]")
    snippet = "#![no_std]\n#![allow(unsafe_code, unused_imports, dead_code, clippy::all)]\n" + adapted
    asm_text, _ = _compile_rust_to_asm(snippet, target)
    if asm_text is None:
        return []
    return [KernelRegion(f"{base}::{sym}", body, target.family, str(path)) for sym, body in _extract_app_regions(asm_text)]


def _render_block_harness(args: list[str], *, local_macros: str = "") -> str:
    """Wrap one parsed `asm!(...)` argument list in a minimal standalone `#![no_std]` Rust file."""
    templates: list[str] = []
    operands: list[str] = []
    options: list[str] = []
    for arg in args:
        s = arg.strip()
        if s.startswith(('"', 'r"', 'r#')) or _MACRO_INVOC_RE.match(s):
            templates.append(s)
        elif s.startswith("options("):
            options.append(s)
        else:
            operands.append(s)

    ptr_names = {m.group(1) for m in _MEM_PLACEHOLDER_RE.finditer("\n".join(templates))}
    lines = [
        "#![no_std]",
        "#![allow(unused_mut, unused_unsafe, unused_variables, unused_macros, clippy::all)]",
        "use core::arch::asm;",
    ]
    if local_macros:
        lines.append(local_macros)
    lines.extend(["#[inline(never)]", "#[unsafe(no_mangle)]", "pub unsafe fn __asm_kernel() {"])

    rebuilt_ops: list[str] = []
    vars_used: list[str] = []
    for idx, op in enumerate(operands):
        m = _OPERAND_RE.match(op)
        if not m:
            rebuilt_ops.append(op)
            continue
        name, kind, reg, expr = m.group("name"), m.group("kind"), m.group("reg").strip(), m.group("expr").strip()
        var = name or f"__op_{idx}"
        vars_used.append(var)
        if var in ptr_names:
            lines.append(f"    let mut {var} = core::hint::black_box({0x1000 * (idx + 1)}usize) as *mut usize;")
        elif reg == "reg_byte":
            lines.append(f"    let mut {var}: u8 = core::hint::black_box({idx + 1}u8);")
        else:
            lines.append(f"    let mut {var}: usize = core::hint::black_box({idx + 1}usize);")
        if expr == "_":
            val = "_"
        elif "=>" in expr:
            val = f"{var} => _" if expr.split("=>", 1)[1].strip() == "_" else f"{var} => {var}"
        else:
            val = var
        rebuilt_ops.append(f"{f'{name} = ' if name else ''}{kind}({reg}) {val}")

    lines.extend(["    unsafe {", "        asm!("])
    lines.extend(f"            {item}," for item in (*templates, *rebuilt_ops, *options))
    lines.extend(["        );", "    }"])
    lines.extend(f"    core::hint::black_box({var});" for var in vars_used)
    lines.append("}")
    return "\n".join(lines) + "\n"


def _instantiate_tier3_asm(args: list[str], family: str) -> tuple[str | None, str]:
    """Instantiate Tier-3 `asm!` templates with ABI registers and verify syntax via `llvm-mc`."""
    spec = TIER3_ASM_SPECS.get(family)
    if not spec:
        return None, f"no Tier-3 register pool for {family}"
    raw_lines = [
        "".join(bytes(m.group(1), "utf-8").decode("unicode_escape") for m in _STR_LIT_RE.finditer(arg))
        for arg in args
        if arg.strip().startswith(('"', 'r"', 'r#', "concat!("))
    ]
    raw_lines = [ln for ln in raw_lines if ln]
    if not raw_lines:
        return None, "no assembly template strings found"

    assigned: dict[str, str] = {}

    def sub_reg(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in assigned:
            if len(assigned) >= len(spec.registers):
                raise ValueError(f"operand count exceeds register pool for {family}")
            assigned[name] = spec.registers[len(assigned)]
        return assigned[name]

    try:
        instantiated = "\n".join(_PLACEHOLDER_RE.sub(sub_reg, ln) for ln in raw_lines) + "\n"
    except ValueError as exc:
        return None, str(exc)

    if mc := shutil.which("llvm-mc"):
        cmd = [mc, f"-triple={spec.llvm_triple}", "-filetype=null"]
        if spec.llvm_cpu:
            cmd.append(f"-mcpu={spec.llvm_cpu}")
        proc = subprocess.run(cmd, input=instantiated, capture_output=True, text=True, check=False, timeout=15)
        if proc.returncode != 0:
            return None, f"llvm-mc syntax error: {(proc.stderr or proc.stdout).strip()[:400]}"
    return instantiated, ""


def _extract_app_regions(asm_text: str) -> list[tuple[str, str]]:
    regions: list[tuple[str, str]] = []
    cur_sym = active_sym = ""
    body: list[str] = []
    inside = False
    for line in asm_text.splitlines():
        s = line.strip()
        if m := _SYMBOL_LABEL_RE.fullmatch(s):
            cur_sym = m.group(1)
        if s in _APP_MARKERS:
            inside, active_sym, body = True, cur_sym, []
            continue
        if s in _NO_APP_MARKERS:
            if inside and body:
                regions.append((active_sym or f"asm_{len(regions) + 1}", "\n".join(body)))
            inside = False
            continue
        if inside and s:
            body.append(s)
    return regions


def _compile_rust_to_asm(snippet: str, target: SourceTarget) -> tuple[str | None, str]:
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "k.rs", Path(tmp) / "k.s"
        src.write_text(snippet, encoding="utf-8")
        cmd = [
            "rustc", "--edition=2024", "-C", "opt-level=3", "--crate-type=lib",
            "--emit=asm", *target.rustc_flags, "-o", str(out), str(src),
        ]
        if target.rust_target:
            cmd[1:1] = ["--target", target.rust_target]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
        if proc.returncode != 0:
            return None, (proc.stderr or proc.stdout or "rustc failed")[:600]
        if not out.is_file():
            return None, "rustc emitted no assembly file"
        return out.read_text(encoding="utf-8", errors="replace"), ""
