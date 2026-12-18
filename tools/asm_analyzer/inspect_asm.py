"""CFG loop extraction, MCA sanitization, and multi-arch microarchitectural hazard checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

_LABEL_RE = re.compile(r"^([.A-Za-z_0-9$]+):$")
_DIRECTIVE_SKIP_PREFIXES = (
    ".cfi_", ".loc", ".file", ".size", ".type", ".globl", ".global", ".local",
    ".section", ".text", ".data", ".rodata", ".bss", ".align", ".p2align",
    ".balign", ".ident", ".addrsig", ".build_version", ".subsections_via_symbols",
    "#", "//", ";",
)

_BRANCH_RES = {
    "x86_64": re.compile(r"^(j[a-z]{1,4}|loop[a-z]*)\s+([.A-Za-z_0-9$]+)\b", re.IGNORECASE),
    "x86_32": re.compile(r"^(j[a-z]{1,4}|loop[a-z]*)\s+([.A-Za-z_0-9$]+)\b", re.IGNORECASE),
    "aarch64": re.compile(r"^(b(?:\.[a-z]{2}|[a-z]{2})?|cbn?z|tbn?z)\s+(?:[^,]+,\s*)*([.A-Za-z_0-9$]+)\b", re.IGNORECASE),
    "arm32": re.compile(r"^(b(?:\.[a-z]{2}|[a-z]{2})?|cbn?z|tbn?z)\s+(?:[^,]+,\s*)*([.A-Za-z_0-9$]+)\b", re.IGNORECASE),
    "ppc64": re.compile(r"^(b(?:dnz|dz|ne|eq|lt|gt|le|ge|c|))\s+(?:[^,]+,\s*)*([.A-Za-z_0-9$]+)\b", re.IGNORECASE),
    "ppc32": re.compile(r"^(b(?:dnz|dz|ne|eq|lt|gt|le|ge|c|))\s+(?:[^,]+,\s*)*([.A-Za-z_0-9$]+)\b", re.IGNORECASE),
    "s390x": re.compile(r"^(brctg|brct|j[a-z]{1,3}|brc)\s+(?:[^,]+,\s*)*([.A-Za-z_0-9$]+)\b", re.IGNORECASE),
}
_RISCV_LIKE_BRANCH_RE = re.compile(r"^(b(?:eq|ne|lt|ge|ltu|geu|eqz|nez)|j)\s+(?:[^,]+,\s*)*([.A-Za-z_0-9$]+)\b", re.IGNORECASE)
for _fam in ("riscv64", "riscv32", "loongarch64", "loongarch32", "mips64", "mips32"):
    _BRANCH_RES[_fam] = _RISCV_LIKE_BRANCH_RE

_FRAME_RES = {
    "x86_64": re.compile(r"^sub[ql]?\s+\$(0x[0-9a-fA-F]+|\d+),\s*%[re]?sp\b"),
    "x86_32": re.compile(r"^sub[ql]?\s+\$(0x[0-9a-fA-F]+|\d+),\s*%[re]?sp\b"),
    "aarch64": re.compile(r"^sub\s+sp,\s*sp,\s*#(0x[0-9a-fA-F]+|\d+)\b"),
    "arm32": re.compile(r"^sub\s+sp,\s*sp,\s*#(0x[0-9a-fA-F]+|\d+)\b"),
    "riscv64": re.compile(r"^addi\s+sp,\s*sp,\s*-(0x[0-9a-fA-F]+|\d+)\b"),
    "riscv32": re.compile(r"^addi\s+sp,\s*sp,\s*-(0x[0-9a-fA-F]+|\d+)\b"),
    "loongarch64": re.compile(r"^addi\.d\s+\$sp,\s*\$sp,\s*-(0x[0-9a-fA-F]+|\d+)\b"),
    "loongarch32": re.compile(r"^addi\.w\s+\$sp,\s*\$sp,\s*-(0x[0-9a-fA-F]+|\d+)\b"),
    "ppc64": re.compile(r"^stdu\s+r?1,\s*-(0x[0-9a-fA-F]+|\d+)\(r?1\)"),
    "ppc32": re.compile(r"^stwu\s+r?1,\s*-(0x[0-9a-fA-F]+|\d+)\(r?1\)"),
    "s390x": re.compile(r"^(?:aghi|agfi)\s+%r15,\s*-(0x[0-9a-fA-F]+|\d+)\b"),
    "mips64": re.compile(r"^daddiu\s+\$(?:sp|29),\s*\$(?:sp|29),\s*-(0x[0-9a-fA-F]+|\d+)\b"),
    "mips32": re.compile(r"^addiu\s+\$(?:sp|29),\s*\$(?:sp|29),\s*-(0x[0-9a-fA-F]+|\d+)\b"),
}

# Fixed-offset scalar stack accesses (excludes indexed stack buffers like `-24(%rsp,%rdi)`).
_X86_RSP_SPILL_RE = re.compile(r"(?:^|[,\s])(?:-?(?:0x[0-9a-fA-F]+|\d+))?\(%[re]?sp\)")
_X86_RBP_SPILL_RE = re.compile(r"(?:^|[,\s])(?:-?(?:0x[0-9a-fA-F]+|\d+))?\(%[re]?bp\)")
_FRAME_PTR_RE = re.compile(r"^mov[ql]?\s+%[re]?sp,\s*%[re]?bp\b")
# LLVM's probed frames reserve the frame in a register and then subtract the
# probe pages from `%rsp` in a loop: `movq %rsp, %r11; subq $N, %r11; ... ;
# subq $M, %rsp`. The page loop hides the reservation from `_FRAME_RES`, which
# then reports the page size instead of the frame; `_probe_frame` recovers it as
# `N + M`, so the loop's page step is never taken for the frame.
_PROBE_SAVE_RE = re.compile(r"^mov[ql]?\s+%[re]?sp,\s*(%[re]?(?:ax|cx|dx|si|di|8|9|1[0-5]))\b")
_PROBE_RESERVE_RE = re.compile(r"^sub[ql]?\s+\$(0x[0-9a-fA-F]+|\d+),\s*(%[a-z0-9]+)\b")
_PROBE_TEST_RE = re.compile(r"^cmp[ql]?\s+(%[a-z0-9]+),\s*%[re]?sp\b")
# Below the loop threshold LLVM unrolls the probe instead: consecutive
# `subq $4096, %rsp` steps, each touching the page it just claimed, and one
# final `subq $M, %rsp` (or `push`) for the remainder.
_PROBE_STEP_RE = re.compile(r"^sub[ql]?\s+\$(?:0x1000|4096),\s*%[re]?sp\b")
_PROBE_TOUCH_RE = re.compile(r"^(?:mov[ql]?\s+\$0,\s*\(%[re]?sp\)|or[ql]?\s+\$0,\s*\(%[re]?sp\)|push[ql]?\b)")
_PROBE_RSP_RE = re.compile(r"^sub[ql]?\s+\$(0x[0-9a-fA-F]+|\d+),\s*%[re]?sp\b")
_ARCH_SPILL_RES = {
    "aarch64": re.compile(r"\[sp(?:\s*,\s*#-?(?:0x[0-9a-fA-F]+|\d+))?\]"),
    "arm32": re.compile(r"\[sp(?:\s*,\s*#-?(?:0x[0-9a-fA-F]+|\d+))?\]"),
    "riscv64": re.compile(r"(?:^|[,\s])-?(?:0x[0-9a-fA-F]+|\d+)?\((?:sp|x2)\)"),
    "riscv32": re.compile(r"(?:^|[,\s])-?(?:0x[0-9a-fA-F]+|\d+)?\((?:sp|x2)\)"),
    "ppc64": re.compile(r"(?:^|[,\s])-?(?:0x[0-9a-fA-F]+|\d+)\(r?1\)"),
    "ppc32": re.compile(r"(?:^|[,\s])-?(?:0x[0-9a-fA-F]+|\d+)\(r?1\)"),
    "s390x": re.compile(r"(?:^|[,\s])-?(?:0x[0-9a-fA-F]+|\d+)\(%r15\)"),
    "mips64": re.compile(r"(?:^|[,\s])-?(?:0x[0-9a-fA-F]+|\d+)\(\$(?:sp|29)\)"),
    "mips32": re.compile(r"(?:^|[,\s])-?(?:0x[0-9a-fA-F]+|\d+)\(\$(?:sp|29)\)"),
    "loongarch64": re.compile(r"^(?:ld|st)\.[dw]\s+\S+,\s*\$sp,"),
    "loongarch32": re.compile(r"^(?:ld|st)\.w\s+\S+,\s*\$sp,"),
}

_CALL_RE = re.compile(r"^(?:callq?|bl|jal|blrl?)\s+(\S+)")
_PANIC_TOKENS = ("panicking", "panic_bounds", "slice_index", "unwrap_failed", "expect_failed", "begin_unwind")
_GATHER_SCATTER_RE = re.compile(r"^vp?(?:gather|scatter)\w*", re.IGNORECASE)
_LEGACY_SSE_RE = re.compile(
    r"^(?:movdq[au]|mov[au]p[sd]|padd[bwdq]|psub[bwdq]|psll[wdq]|psrl[wdq]|"
    r"pandn?|por|pxor|palignr|pshuf[bdhw]|punpck[hl]\w+|pmul\w+)$",
    re.IGNORECASE,
)
_VEX_AVX_RE = re.compile(r"^v(?:mov|p|add|sub|mul|perm|align|shuf|broadcast|extract|insert|zero)", re.IGNORECASE)
_RMW_CARRY_RE = re.compile(r"^(?:adc|sbb)[lq]?\s+%[a-z0-9]+,\s*[^%]*\(", re.IGNORECASE)
_FLAGS_SAVE_RE = re.compile(r"^(?:pushf[qlw]?|popf[qlw]?|sahf|lahf)\b", re.IGNORECASE)
_ADX_CLOBBER_RE = re.compile(r"^(?:add|adc|sub|sbb)[lq]?\b", re.IGNORECASE)
_SETCC_RE = re.compile(r"^set(?:c|b|o|ae|nb|nc)\b", re.IGNORECASE)
_BITSCAN_FALSE_DEP_RE = re.compile(r"^(?:popcnt|lzcnt|tzcnt|bs[fr])[lq]?\s+([^,]+),\s*(%[a-z0-9]+)\b", re.IGNORECASE)
_DIV_INSN_RE = re.compile(
    r"^(?:i?div[lq]?|u?div|div[dw]u?e?|d?divu?|div\.[dw]u?|dlgr?|dsgr?)\b", re.IGNORECASE,
)
_AARCH64_NON_POSTINC_LOAD_RE = re.compile(r"^ld[pr]\s+.+,\s*\[(x\d+)(?:,\s*#-?\d+)?\]\s*$", re.IGNORECASE)
_AARCH64_POSTINC_STORE_RE = re.compile(r"^st[pr]\s+.+,\s*\[(x\d+)\],\s*#-?\d+\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class LoopInfo:
    label: str
    start_idx: int
    end_idx: int
    instructions: tuple[str, ...]
    spills: int
    is_innermost: bool = True


@dataclass(frozen=True)
class CodegenStats:
    total_instructions: int
    stack_frame_bytes: int
    stack_probe_risk: bool
    callee_saves: int
    total_spills: int
    calls: tuple[str, ...]
    panic_calls: tuple[str, ...]
    loops: tuple[LoopInfo, ...]
    hazards: tuple[str, ...]
    arch_notes: tuple[str, ...]


def clean_instructions(asm_text: str, family: str = "x86_64") -> list[str]:
    """Strip comments and non-instruction assembler directives while keeping labels and instructions."""
    # ARM/AArch64 uses `#imm` immediates, so only strip `//` comments there.
    comment_markers = ("//",) if family in ("aarch64", "arm32") else ("#", "//")
    cleaned: list[str] = []
    for raw in asm_text.splitlines():
        line = raw.strip()
        for marker in comment_markers:
            if (pos := line.find(marker)) != -1:
                line = line[:pos].strip()
        if not line or line.startswith(_DIRECTIVE_SKIP_PREFIXES):
            continue
        if line.startswith(".") and not line.endswith(":"):
            continue
        cleaned.append(line)
    return cleaned


def find_loops(lines: list[str], family: str) -> list[LoopInfo]:
    """Identify backward-edge natural loops, handling both named labels and numeric `1b` labels."""
    has_frame_ptr = family in ("x86_64", "x86_32") and any(_FRAME_PTR_RE.match(ln) for ln in lines)
    label_positions: dict[str, list[int]] = {}
    for idx, line in enumerate(lines):
        if m := _LABEL_RE.match(line):
            label_positions.setdefault(m.group(1), []).append(idx)

    by_header: dict[int, LoopInfo] = {}
    for idx, line in enumerate(lines):
        target = _branch_target(line, family)
        if not target:
            continue
        key = target[:-1] if re.fullmatch(r"\d+b", target) else target
        candidates = [pos for pos in label_positions.get(key, ()) if pos < idx]
        if not candidates:
            continue
        start = candidates[-1]
        body = tuple(ln for ln in lines[start + 1:idx + 1] if not _LABEL_RE.match(ln))
        if not body or (start in by_header and len(body) >= len(by_header[start].instructions)):
            continue
        spills = sum(1 for ln in body if _is_stack_access(ln, family, has_frame_ptr))
        by_header[start] = LoopInfo(target, start, idx, body, spills)

    raw_loops = list(by_header.values())
    return [
        LoopInfo(
            lp.label, lp.start_idx, lp.end_idx, lp.instructions, lp.spills,
            is_innermost=not any(o.start_idx > lp.start_idx and o.end_idx < lp.end_idx for o in raw_loops),
        )
        for lp in raw_loops
    ]


def select_mca_region(asm_text: str, family: str, *, loop_only: bool = True) -> tuple[str, str]:
    """Select the dominant innermost loop (or straight-line block) sanitized for `llvm-mca`."""
    lines = clean_instructions(asm_text, family)
    loops = find_loops(lines, family)
    if loop_only and loops:
        innermost = [lp for lp in loops if lp.is_innermost] or loops
        chosen = max(innermost, key=lambda lp: len(lp.instructions))
        body = [ln for ln in chosen.instructions if _branch_target(ln, family) is None]
        if body:
            return "\n".join(body) + "\n", f"loop {chosen.label} ({len(body)} insns)"
    body = [ln for ln in lines if not _LABEL_RE.match(ln) and _branch_target(ln, family) is None and not ln.startswith("ret")]
    return "\n".join(body) + "\n", f"straight-line ({len(body)} insns)"


def inspect_codegen(asm_text: str, family: str) -> CodegenStats:
    """Extract real codegen metrics and documented microarchitectural hazard warnings."""
    lines = clean_instructions(asm_text, family)
    insns = [ln for ln in lines if not _LABEL_RE.match(ln)]
    loops = find_loops(lines, family)
    frame_bytes, callee_saves, total_spills, calls, panic_calls, global_hazards = _scan_region(insns, family)
    hazards = [*global_hazards, *_check_loop_hazards(loops, family)]
    return CodegenStats(
        total_instructions=len(insns),
        stack_frame_bytes=frame_bytes,
        stack_probe_risk=frame_bytes >= 4096,
        callee_saves=callee_saves,
        total_spills=total_spills,
        calls=tuple(calls),
        panic_calls=tuple(panic_calls),
        loops=tuple(loops),
        hazards=tuple(hazards),
        arch_notes=_isa_profile_notes(insns, family),
    )


def _branch_target(line: str, family: str) -> str | None:
    pat = _BRANCH_RES.get(family, _BRANCH_RES["x86_64"])
    match = pat.match(line)
    return match.group(2) if match else None


def _is_stack_access(line: str, family: str, has_frame_ptr: bool) -> bool:
    if family in ("x86_64", "x86_32"):
        return bool(_X86_RSP_SPILL_RE.search(line) or (has_frame_ptr and _X86_RBP_SPILL_RE.search(line)))
    pat = _ARCH_SPILL_RES.get(family)
    return bool(pat and pat.search(line))


def _probe_frame(insns: list[str]) -> int:
    """Bytes reserved by LLVM's inline stack probe, or 0 when there is none.

    The page loop subtracts one page at a time from `%rsp` until it reaches the
    frame held in the scratch register, so the frame is that register's value
    plus the remainder that follows the loop; the loop step is one page and
    must not be added.
    """
    for idx, line in enumerate(insns):
        if (save := _PROBE_SAVE_RE.match(line)) is None:
            continue
        register = save.group(1)
        reserve = next(
            (int(m.group(1), 0) for ln in insns[idx + 1:]
             if (m := _PROBE_RESERVE_RE.match(ln)) and m.group(2) == register),
            None,
        )
        if reserve is None:
            return 0
        entered_loop = False
        for ln in insns[idx + 1:]:
            if (m := _PROBE_TEST_RE.match(ln)) and m.group(1) == register:
                entered_loop = True
            elif entered_loop and (m := _PROBE_RESERVE_RE.match(ln)) and m.group(2) in ("%rsp", "%esp"):
                return reserve + int(m.group(1), 0)
        return reserve
    return 0


def _unrolled_probe_frame(insns: list[str]) -> int:
    """Bytes reserved by LLVM's unrolled probe block, or 0 when there is none.

    Each page is claimed with `subq $4096, %rsp` and touched with
    `movq $0, (%rsp)`; the remainder follows as one smaller `subq` or a `push`.
    """
    for idx in range(len(insns) - 1):
        pages = 0
        pos = idx
        while pos + 1 < len(insns) and _PROBE_STEP_RE.match(insns[pos]) and _PROBE_TOUCH_RE.match(insns[pos + 1]):
            pages += 1
            pos += 2
        if not pages:
            continue
        total = pages * 4096
        if pos < len(insns) and (m := _PROBE_RSP_RE.match(insns[pos])) and int(m.group(1), 0) < 4096:
            total += int(m.group(1), 0)
        elif pos < len(insns) and insns[pos].split(None, 1)[0].lower().startswith("push"):
            total += 8
        return total
    return 0


def _scan_region(insns: list[str], family: str) -> tuple[int, int, int, list[str], list[str], list[str]]:
    frame_bytes = callee_saves = total_spills = gathers = microcoded_loops = legacy_sse = vex_avx = 0
    has_vzeroupper = False
    calls: list[str] = []
    panic_calls: list[str] = []
    frame_re = _FRAME_RES.get(family)
    has_frame_ptr = family in ("x86_64", "x86_32") and any(_FRAME_PTR_RE.match(ln) for ln in insns)
    probe_frame = max(_probe_frame(insns), _unrolled_probe_frame(insns))

    for ln in insns:
        mnemonic = ln.split(None, 1)[0].lower()
        if frame_re and (m := frame_re.match(ln)):
            frame_bytes = max(frame_bytes, int(m.group(1), 0))
        if mnemonic in ("pushq", "push"):
            callee_saves += 1
        if _is_stack_access(ln, family, has_frame_ptr):
            total_spills += 1
        if cm := _CALL_RE.match(ln):
            sym = cm.group(1).split("@", 1)[0]
            calls.append(sym)
            if any(tok in sym.lower() for tok in _PANIC_TOKENS):
                panic_calls.append(sym)
        if _GATHER_SCATTER_RE.match(mnemonic):
            gathers += 1
        if family in ("x86_64", "x86_32"):
            if mnemonic in ("loop", "loope", "loopne", "loopz", "loopnz"):
                microcoded_loops += 1
            elif mnemonic == "vzeroupper":
                has_vzeroupper = True
            elif _LEGACY_SSE_RE.match(mnemonic):
                legacy_sse += 1
            elif _VEX_AVX_RE.match(mnemonic):
                vex_avx += 1

    hazards: list[str] = []
    frame_bytes = max(frame_bytes, probe_frame)
    if frame_bytes >= 4096:
        hazards.append(f"STACK_PROBE: frame {frame_bytes} B >= 4096 B page (triggers stack probe)")
    if gathers:
        hazards.append(f"GATHER_SCATTER: {gathers} vpgather/vpscatter instruction(s) detected")
    if microcoded_loops:
        hazards.append(f"MICROCODED_LOOP: {microcoded_loops} x86 `loop` instruction(s) (use dec/jnz)")
    if legacy_sse and vex_avx and not has_vzeroupper:
        hazards.append(f"AVX_SSE_TRANSITION: mixes {legacy_sse} legacy SSE and {vex_avx} VEX/EVEX insns without vzeroupper")
    if panic_calls:
        hazards.append(f"PANIC_PATH: {len(panic_calls)} panic/bounds call(s): {', '.join(sorted(set(panic_calls))[:3])}")
    return frame_bytes, callee_saves, total_spills, calls, panic_calls, hazards


def _check_loop_hazards(loops: list[LoopInfo], family: str) -> list[str]:
    hazards: list[str] = []
    for lp in loops:
        if lp.spills >= 4 and (lp.is_innermost or lp.spills * 12 >= len(lp.instructions)):
            hazards.append(f"LOOP_SPILLS: loop {lp.label} has {lp.spills} scalar stack accesses across {len(lp.instructions)} insns")
        if div_hits := sum(1 for ln in lp.instructions if _DIV_INSN_RE.match(ln)):
            hazards.append(f"DIV_IN_LOOP: loop {lp.label} executes {div_hits} hardware divide instruction(s)")
        if family in ("x86_64", "x86_32"):
            hazards.extend(_check_x86_loop_hazards(lp))
        elif family == "aarch64":
            non_postinc = {m.group(1).lower() for ln in lp.instructions if (m := _AARCH64_NON_POSTINC_LOAD_RE.match(ln))}
            postinc_st = {m.group(1).lower() for ln in lp.instructions if (m := _AARCH64_POSTINC_STORE_RE.match(ln))}
            if stalled := sorted(non_postinc & postinc_st):
                hazards.append(
                    f"AARCH64_LATE_WRITEBACK: loop {lp.label} loads [{', '.join(stalled)}] then post-increments on store (AGU stall)"
                )
    return hazards


def _check_x86_loop_hazards(lp: LoopInfo) -> list[str]:
    hazards: list[str] = []
    insns = lp.instructions
    if rmw := sum(1 for ln in insns if _RMW_CARRY_RE.match(ln)):
        hazards.append(f"RMW_CARRY_CHAIN: loop {lp.label} has {rmw} memory-dest adc/sbb op(s) coupling load latency into CF")
    if flg := sum(1 for ln in insns if _FLAGS_SAVE_RE.match(ln)):
        hazards.append(f"FLAGS_STACK_SAVE: loop {lp.label} uses pushf/popf/sahf/lahf ({flg}x)")
    if any(ln.split(None, 1)[0].lower().startswith(("adc", "sbb")) for ln in insns):
        if setcc := sum(1 for ln in insns if _SETCC_RE.match(ln)):
            hazards.append(f"CARRY_MATERIALIZE_IN_LOOP: loop {lp.label} materializes carry via setcc ({setcc}x)")
    adx_pos = [i for i, ln in enumerate(insns) if ln.split(None, 1)[0].lower().startswith(("adcx", "adox"))]
    if len(adx_pos) >= 2:
        has_both = any(insns[i].lower().startswith("adcx") for i in adx_pos) and any(insns[i].lower().startswith("adox") for i in adx_pos)
        if has_both:
            if clobbers := sum(1 for ln in insns[adx_pos[0]:adx_pos[-1]] if _ADX_CLOBBER_RE.match(ln)):
                hazards.append(f"ADX_FLAG_CLOBBER: loop {lp.label} mixes {clobbers} add/adc/sub/sbb inside active adcx/adox chains")
    false_deps = 0
    for idx, ln in enumerate(insns):
        if m := _BITSCAN_FALSE_DEP_RE.match(ln):
            src, dst = m.group(1).strip().lower(), m.group(2).strip().lower()
            prev = insns[idx - 1].lower() if idx > 0 else ""
            if src != dst and not (prev.startswith("xor") and dst in prev):
                false_deps += 1
    if false_deps:
        hazards.append(f"FALSE_DEP_BITSCAN: loop {lp.label} has {false_deps} popcnt/lzcnt/tzcnt/bs[fr] without breaking dest dependency")
    return hazards


def _isa_profile_notes(insns: list[str], family: str) -> tuple[str, ...]:
    adcx = adox = mulx = ifma_lo = ifma_hi = vec_perm = arm_mul = arm_umulh = arm_pair = 0
    for ln in insns:
        mn = ln.split(None, 1)[0].lower()
        if mn.startswith("adcx"):
            adcx += 1
        elif mn.startswith("adox"):
            adox += 1
        elif mn.startswith("mulx"):
            mulx += 1
        elif mn == "vpmadd52luq":
            ifma_lo += 1
        elif mn == "vpmadd52huq":
            ifma_hi += 1
        elif mn.startswith(("vperm", "valign", "vpalignr", "vshuf")):
            vec_perm += 1
        elif family == "aarch64":
            if mn == "mul":
                arm_mul += 1
            elif mn == "umulh":
                arm_umulh += 1
            elif mn in ("ldp", "stp"):
                arm_pair += 1
    notes: list[str] = []
    if mulx or adcx or adox:
        notes.append(f"ADX/BMI2: mulx={mulx} adcx={adcx} adox={adox}")
    if ifma_lo or ifma_hi:
        notes.append(f"IFMA: madd52lo={ifma_lo} madd52hi={ifma_hi} shuf/perm={vec_perm}")
    if arm_mul or arm_umulh or arm_pair:
        notes.append(f"AArch64: mul={arm_mul} umulh={arm_umulh} ldp/stp={arm_pair}")
    return tuple(notes)
