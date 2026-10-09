"""Terminal, Markdown, and JSON renderers for assembly analysis results."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .backends import McaReport, PerfReport
from .inspect_asm import CodegenStats


@dataclass(frozen=True)
class RegionAnalysis:
    name: str
    family: str
    mca_region_label: str
    stats: CodegenStats
    reports: tuple[McaReport, ...]


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def _fmt_bottleneck(r: McaReport) -> str:
    parts = []
    if r.data_dep_pct is not None:
        parts.append(f"dep:{r.data_dep_pct:.0f}%")
    if r.resource_pct is not None:
        parts.append(f"res:{r.resource_pct:.0f}%")
    if r.top_ports:
        top_name, top_val = r.top_ports[0]
        parts.append(f"{top_name}={top_val:.1f}")
    if r.note:
        parts.append(f"({r.note})")
    return " ".join(parts) if parts else "-"


def format_analyses(
    items: list[RegionAnalysis],
    *,
    markdown: bool = False,
    as_json: bool = False,
    show_loops: bool = False,
) -> str:
    if as_json:
        return json.dumps([asdict(item) for item in items], indent=2)

    lines: list[str] = []
    if markdown:
        lines.append("| Kernel | Region | Frame | Spills | CPU | Backend | RThr | SimCyc | IPC | uOps | Bottleneck | Hazards |")
        lines.append("| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |")
        for item in items:
            hz = "; ".join(item.stats.hazards) or "none"
            if not item.reports:
                lines.append(
                    f"| `{item.name}` | {item.mca_region_label} | {item.stats.stack_frame_bytes} B | "
                    f"{item.stats.total_spills} | - | - | - | - | - | - | - | {hz} |"
                )
                continue
            for r in item.reports:
                bneck = _fmt_bottleneck(r) if r.ok else r.note[:40]
                lines.append(
                    f"| `{item.name}` | {item.mca_region_label} | {item.stats.stack_frame_bytes} B | "
                    f"{item.stats.total_spills} | {r.cpu} | {r.backend} | {_fmt_num(r.rthroughput)} | "
                    f"{_fmt_num(r.sim_cycles)} | {_fmt_num(r.ipc)} | {_fmt_num(r.uops, 1)} | {bneck} | {hz} |"
                )
        return "\n".join(lines)

    for item in items:
        s = item.stats
        lines.append(f"== {item.name} [{item.family}] ==")
        lines.append(
            f"  insns={s.total_instructions}  frame={s.stack_frame_bytes}B  "
            f"pushes={s.callee_saves}  spills={s.total_spills}  loops={len(s.loops)}  "
            f"mca_target={item.mca_region_label}"
        )
        if s.arch_notes:
            lines.append("  profile: " + " | ".join(s.arch_notes))
        if show_loops and s.loops:
            for lp in s.loops:
                kind = "inner" if lp.is_innermost else "outer"
                madd = sum(1 for ins in lp.instructions if "vpmadd52" in ins)
                extra = f"  vpmadd52={madd}" if madd else ""
                lines.append(f"  loop {lp.label:12s} [{kind}] insns={len(lp.instructions):3d} spills={lp.spills:2d}{extra}")
        for hz in s.hazards:
            lines.append(f"  [!] {hz}")
        for r in item.reports:
            if not r.ok:
                lines.append(f"  {r.cpu:15s} {r.backend:8s} FAIL: {r.note}")
            else:
                lines.append(
                    f"  {r.cpu:15s} {r.backend:8s} RThr={_fmt_num(r.rthroughput):>6s} "
                    f"Sim={_fmt_num(r.sim_cycles):>6s} IPC={_fmt_num(r.ipc):>5s} "
                    f"uOps={_fmt_num(r.uops, 1):>6s}  {_fmt_bottleneck(r)}"
                )
    return "\n".join(lines)


def format_diff(a: RegionAnalysis, b: RegionAnalysis, *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps({"a": asdict(a), "b": asdict(b)}, indent=2)
    lines = [
        f"Diff: {a.name}  vs  {b.name}",
        f"  insns:  {a.stats.total_instructions} -> {b.stats.total_instructions}",
        f"  frame:  {a.stats.stack_frame_bytes}B -> {b.stats.stack_frame_bytes}B",
        f"  spills: {a.stats.total_spills} -> {b.stats.total_spills}",
    ]
    map_b = {(r.cpu, r.backend): r for r in b.reports}
    for ra in a.reports:
        rb = map_b.get((ra.cpu, ra.backend))
        if ra.ok and rb and rb.ok and ra.sim_cycles and rb.sim_cycles:
            delta_pct = (rb.sim_cycles - ra.sim_cycles) / ra.sim_cycles * 100.0
            lines.append(
                f"  {ra.cpu:15s} {ra.backend:8s} RThr {ra.rthroughput:.2f} -> {rb.rthroughput:.2f} | "
                f"Sim {ra.sim_cycles:.2f} -> {rb.sim_cycles:.2f} ({delta_pct:+.1f}%)"
            )
    return "\n".join(lines)


def format_perf(report: PerfReport, *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(asdict(report), indent=2)
    if not report.ok:
        return f"perf failed: {report.note}"
    lines = [f"PMU ({' '.join(report.command)}):"]
    if report.ipc is not None:
        lines.append(f"  IPC: {report.ipc:.3f}")
    for key, val in sorted(report.counters.items()):
        lines.append(f"  {key:26s}: {val:,.0f}")
    return "\n".join(lines)
