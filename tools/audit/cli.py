"""Unified CLI for source structure, imports, lint inventory, and Python tool checks."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .imports import collect_import_findings
from .scanner import ROOT, Finding
from .structure import collect_allow_entries, collect_structure_findings, tool_tree_findings


def _bench_findings(root: Path) -> list[Finding]:
    bench_dir = root / "benches/public_api"
    if not bench_dir.is_dir():
        return []
    if __package__ == "tools.audit":
        from tools.benchmark.planning import check_tree
    else:
        from benchmark.planning import check_tree
    return [Finding(**(item | {"path": "benches/public_api/" + item["path"]})) for item in check_tree(bench_dir)]


def _run_allows(args: argparse.Namespace) -> int:
    mode = "all" if args.all_lints else "non_clippy" if args.non_clippy else "clippy"
    entries, findings = collect_allow_entries(
        production_only=args.prod_only, test_only=args.test_only, lint_filter=args.lint, mode=mode,
    )
    prod_counts: Counter[str] = Counter()
    test_counts: Counter[str] = Counter()
    files_by_lint: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        target = test_counts if entry.in_test else prod_counts
        for lint in entry.lints:
            target[lint] += 1
            files_by_lint[lint].add(entry.path)

    if args.json:
        payload = {
            "mode": mode,
            "total_entries": len(entries),
            "findings": [f.__dict__ for f in findings],
            "by_lint": {
                lint: {"prod": prod_counts[lint], "test": test_counts[lint], "files": sorted(files_by_lint[lint])}
                for lint in sorted(files_by_lint)
            },
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Lint entries ({mode}): {len(entries)} | findings: {len(findings)}")
        for lint in sorted(files_by_lint):
            print(f"  {lint} (prod:{prod_counts[lint]} test:{test_counts[lint]} files:{len(files_by_lint[lint])})")
        for f in findings:
            print(f"  {f.path}:{f.line} [{f.kind}] {f.detail}")
    return 1 if findings else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MpAnaFis unified source and tooling auditor.")
    parser.add_argument("command", nargs="?", default="all", choices=("all", "structure", "imports", "allows"),
                        help="Audit mode (default: all)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--deny-oversized", action="store_true", help="Fail on production files > 500 lines (arch exempt)")
    parser.add_argument("--lint", help="Filter `allows` output to a single lint")
    loc = parser.add_mutually_exclusive_group()
    loc.add_argument("--prod-only", action="store_true", help="Scan production files only (`allows`)")
    loc.add_argument("--test-only", action="store_true", help="Scan test files only (`allows`)")
    lint_mode = parser.add_mutually_exclusive_group()
    lint_mode.add_argument("--non-clippy", action="store_true", help="Only non-Clippy lints (`allows`)")
    lint_mode.add_argument("--all-lints", action="store_true", help="Both Clippy and non-Clippy lints (`allows`)")
    args = parser.parse_args(argv)

    if args.command == "allows":
        return _run_allows(args)

    try:
        findings: list[Finding] = []
        oversized = []
        if args.command in {"all", "structure"}:
            struct_findings, oversized = collect_structure_findings(deny_oversized=args.deny_oversized)
            findings.extend(struct_findings)
        if args.command in {"all", "imports"}:
            findings.extend(collect_import_findings())
        if args.command == "all":
            findings.extend(tool_tree_findings())
            findings.extend(_bench_findings(ROOT))
    except (OSError, ValueError) as error:
        print(f"audit: {error}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({
            "command": args.command,
            "findings": [f.__dict__ for f in findings],
            "oversized_files": [o.__dict__ for o in oversized],
        }, indent=2))
    else:
        print(f"Audit ({args.command}) findings: {len(findings)}")
        if oversized:
            print(f"Files > 500 lines (arch exempt): {len(oversized)}")
            for item in oversized:
                print(f"  {item.path} ({item.lines} lines)")
        for f in findings:
            print(f"  {f.path}:{f.line} [{f.kind}] {f.detail}")
    return int(bool(findings))
