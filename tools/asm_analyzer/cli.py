"""CLI commands for assembly extraction, llvm-mca/OSACA analysis, symbol inspection, and PMU."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .backends import McaReport, find_llvm_mca, run_llvm_mca, run_osaca, run_perf_stat
from .extract import KernelRegion, discover_kernels, extract_crate_symbols, extract_inline_asm
from .inspect_asm import inspect_codegen, select_mca_region
from .report import RegionAnalysis, format_analyses, format_diff, format_perf
from .targets import ARCH_ROOT, CPUS, DEFAULT_PROBE_CPUS, resolve_cpus, source_target_for_path


def _analyze_region(
    region: KernelRegion,
    *,
    cpu_arg: str | None,
    backends: list[str],
    loop_only: bool,
    run_mca: bool,
    primary_only: bool = False,
) -> RegionAnalysis:
    stats = inspect_codegen(region.asm, region.family)
    mca_asm, label = select_mca_region(region.asm, region.family, loop_only=loop_only)
    reports: list[McaReport] = []
    if run_mca and mca_asm.strip():
        for cpu in resolve_cpus(cpu_arg, region.family, primary_only=primary_only):
            for backend in backends:
                if backend == "llvm-mca":
                    reports.append(run_llvm_mca(mca_asm, cpu))
                elif backend == "osaca" and cpu.osaca_arch:
                    reports.append(run_osaca(mca_asm, cpu))
    return RegionAnalysis(region.name, region.family, label, stats, tuple(reports))


def _cmd_check(args: argparse.Namespace) -> int:
    mca, osaca, perf = find_llvm_mca(), shutil.which("osaca"), shutil.which("perf")
    probe_cpus = [CPUS[c.strip()] for c in args.cpu.split(",") if c.strip()] if args.cpu else [CPUS[n] for n in DEFAULT_PROBE_CPUS]
    rows = []
    for cpu in probe_cpus:
        smoke = "add r0, r0, r1\n" if cpu.llvm_triple == "arm" else ("nopr %r0\n" if cpu.llvm_triple == "s390x" else "nop\n")
        rows.append({
            "cpu": cpu.name,
            "family": cpu.family,
            "llvm_mca": bool(mca and run_llvm_mca(smoke, cpu, iterations=1).ok),
            "osaca": bool(osaca and cpu.osaca_arch),
        })

    if args.json:
        print(json.dumps({"tools": {"llvm_mca": mca, "osaca": osaca, "perf": perf}, "cpus": rows}, indent=2))
        return 0
    print(f"Tools: llvm-mca={mca or 'missing'} | osaca={osaca or 'missing'} | perf={perf or 'missing'}")
    print("| CPU | Family | llvm-mca | OSACA |")
    print("| :--- | :--- | :--- | :--- |")
    for row in rows:
        print(f"| `{row['cpu']}` | `{row['family']}` | {'yes' if row['llvm_mca'] else 'no'} | {'yes' if row['osaca'] else 'no'} |")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1
    regions, err = extract_inline_asm(path)
    if not regions:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    backends = [b.strip() for b in args.backend.split(",") if b.strip()]
    results = [_analyze_region(r, cpu_arg=args.cpu, backends=backends, loop_only=not args.full, run_mca=not args.no_mca) for r in regions]
    print(format_analyses(results, markdown=args.markdown, as_json=args.json, show_loops=args.loops))
    return 0


def _cmd_symbols(args: argparse.Namespace) -> int:
    regions, err = extract_crate_symbols(
        crate=args.crate,
        symbol_filter=args.filter,
        rust_target=args.target,
        rustflags=args.rustflags,
        all_features=not args.no_default_features,
    )
    if err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    if not regions:
        print("No matching symbols found.", file=sys.stderr)
        return 1
    backends = [b.strip() for b in args.backend.split(",") if b.strip()]
    results = [_analyze_region(r, cpu_arg=args.cpu, backends=backends, loop_only=not args.full, run_mca=args.mca) for r in regions]
    if args.hazards_only:
        results = [r for r in results if r.stats.hazards]
    print(format_analyses(results, markdown=args.markdown, as_json=args.json, show_loops=args.loops))
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    root = Path(args.path) if args.path else ARCH_ROOT
    files = [root] if root.is_file() else discover_kernels(root)
    if not files:
        print(f"Error: no inline-asm kernels found under {root}", file=sys.stderr)
        return 1
    families = {f.strip().lower() for f in args.family.split(",") if f.strip()} if args.family else None
    backends = [b.strip() for b in args.backend.split(",") if b.strip()]
    results: list[RegionAnalysis] = []
    failures: list[str] = []
    for path in files:
        target = source_target_for_path(path)
        if families and target.family not in families:
            continue
        if args.cpu and not resolve_cpus(args.cpu, target.family):
            continue
        regions, err = extract_inline_asm(path)
        if not regions:
            failures.append(f"{path}: {err}")
            continue
        for region in regions:
            res = _analyze_region(
                region,
                cpu_arg=args.cpu,
                backends=backends,
                loop_only=not args.full,
                run_mca=not (args.no_mca or args.hazards_only),
                primary_only=not args.all_cpus,
            )
            if not args.hazards_only or res.stats.hazards:
                results.append(res)
    print(format_analyses(results, markdown=args.markdown, as_json=args.json, show_loops=args.loops))
    if failures and not args.json:
        print(f"\nSkipped/failed ({len(failures)}):", file=sys.stderr)
        for fail in failures:
            print(f"  {fail}", file=sys.stderr)
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    reg_a, err_a = extract_inline_asm(Path(args.kernel_a))
    reg_b, err_b = extract_inline_asm(Path(args.kernel_b))
    if not reg_a:
        print(f"Error ({args.kernel_a}): {err_a}", file=sys.stderr)
        return 1
    if not reg_b:
        print(f"Error ({args.kernel_b}): {err_b}", file=sys.stderr)
        return 1
    backends = [b.strip() for b in args.backend.split(",") if b.strip()]
    largest_a = max(reg_a, key=lambda r: len(r.asm.splitlines()))
    largest_b = max(reg_b, key=lambda r: len(r.asm.splitlines()))
    res_a = _analyze_region(largest_a, cpu_arg=args.cpu, backends=backends, loop_only=not args.full, run_mca=True)
    res_b = _analyze_region(largest_b, cpu_arg=args.cpu, backends=backends, loop_only=not args.full, run_mca=True)
    print(format_diff(res_a, res_b, as_json=args.json))
    return 0


def _cmd_pmu(args: argparse.Namespace) -> int:
    cmd = list(args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd)
    if not cmd:
        print("Error: pmu requires a command after `--`", file=sys.stderr)
        return 1
    report = run_perf_stat(cmd)
    print(format_perf(report, as_json=args.json))
    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="asm_analyzer",
        description="Compiler-emitted assembly extraction, llvm-mca/OSACA modeling, multi-arch hazard inspection, and PMU profiling.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cpu", default=None, help="comma-separated CPU models (default: compatible with ISA)")
        p.add_argument("--backend", default="llvm-mca", help="comma-separated backends: llvm-mca,osaca (default: llvm-mca)")
        p.add_argument("--full", action="store_true", help="feed full region instead of dominant inner loop to MCA")
        p.add_argument("--loops", action="store_true", help="list all detected natural loops in terminal output")
        p.add_argument("--markdown", action="store_true", help="render Markdown table")
        p.add_argument("--json", action="store_true", help="render JSON")

    p_check = sub.add_parser("check", help="probe installed backends and CPU models")
    p_check.add_argument("--cpu", default=None)
    p_check.add_argument("--json", action="store_true")

    p_an = sub.add_parser("analyze", help="extract and analyze inline asm! blocks in a .rs or .s file")
    p_an.add_argument("path", help="kernel file (.rs or .s)")
    p_an.add_argument("--no-mca", action="store_true", help="run static codegen inspection only")
    add_common(p_an)

    p_sym = sub.add_parser("symbols", help="compile a crate with --emit=asm and inspect emitted functions (incl. IFMA/SIMD/Rust)")
    p_sym.add_argument("--crate", default="mp_anafis_kernels", help="Cargo package name (default: mp_anafis_kernels)")
    p_sym.add_argument("--filter", default=None, help="regex matched against demangled symbol names")
    p_sym.add_argument("--target", default=None, help="optional rustc target triple")
    p_sym.add_argument("--rustflags", default="-C target-cpu=native", help="RUSTFLAGS for compilation")
    p_sym.add_argument("--no-default-features", action="store_true")
    p_sym.add_argument("--mca", action="store_true", help="run llvm-mca/OSACA on each matching symbol's hot loop")
    p_sym.add_argument("--hazards-only", action="store_true", help="show only symbols with detected hazards")
    add_common(p_sym)

    p_sw = sub.add_parser("sweep", help="sweep inline-asm kernels across all 13 ISA families")
    p_sw.add_argument("path", nargs="?", default=None, help="optional subdirectory or single file")
    p_sw.add_argument("--family", default=None, help="comma-separated ISA families (e.g. x86_64,aarch64,loongarch64)")
    p_sw.add_argument("--all-cpus", action="store_true", help="run every default CPU per ISA instead of primary flagship only")
    p_sw.add_argument("--no-mca", action="store_true", help="run static codegen inspection only")
    p_sw.add_argument("--hazards-only", action="store_true", help="skip MCA and print only regions with detected hazards")
    add_common(p_sw)

    p_df = sub.add_parser("diff", help="compare two kernel files side by side")
    p_df.add_argument("kernel_a")
    p_df.add_argument("kernel_b")
    add_common(p_df)

    p_pmu = sub.add_parser("pmu", help="profile a command with Linux perf stat")
    p_pmu.add_argument("--json", action="store_true")
    p_pmu.add_argument("cmd", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    dispatch = {
        "check": _cmd_check,
        "analyze": _cmd_analyze,
        "symbols": _cmd_symbols,
        "sweep": _cmd_sweep,
        "diff": _cmd_diff,
        "pmu": _cmd_pmu,
    }
    try:
        return dispatch[args.command](args)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
