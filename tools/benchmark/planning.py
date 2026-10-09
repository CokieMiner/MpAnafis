"""Catalog selection, A/B/B/A execution plans, plan validation, and Rust source symmetry audits."""

from __future__ import annotations

import fnmatch
import math
import re
from pathlib import Path

try:
    from audit.scanner import clean_rust_code, split_top_level, top_level_items
except ModuleNotFoundError:
    from tools.audit.scanner import clean_rust_code, split_top_level, top_level_items

from .schema import ENGINES, Benchmark, BenchmarkError


def select(catalog: list[Benchmark], patterns: list[str]) -> list[Benchmark]:
    """Select canonical full paths with shell-style patterns, never ambiguous suffix regexes."""
    selected = {}
    for pattern in patterns or ["*"]:
        matches = [item for item in catalog if fnmatch.fnmatchcase(item.path, pattern)]
        if not matches:
            raise BenchmarkError(f"benchmark selector matched nothing: {pattern!r}")
        selected.update((item.path, item) for item in matches)
    return sorted(selected.values(), key=lambda item: item.path)


def validate_catalog(catalog: list[Benchmark], *, require_comparison: bool = False) -> None:
    for item in catalog:
        parts = item.path.split("::")
        if len(parts) < 4 or parts[0] != "int" or parts[1] not in {"signed", "unsigned"}:
            raise BenchmarkError(f"benchmark is outside a numeric category: {item.path}")
        if "mp" not in item.engines:
            raise BenchmarkError(f"comparison without an Mp benchmark: {item.path}")
        if require_comparison and not item.comparisons:
            raise BenchmarkError(f"benchmark has no available comparator: {item.path}")
        if parts[-1] in {"predicates", "shl_policies", "checked_rounding", "to_size"}:
            raise BenchmarkError(f"split the combined benchmark into one method per case: {item.path}")


def benchmark_filter(path: str, engine: str, arguments: list[str]) -> str:
    prefix = "^public_api::" + re.escape(path + "::" + engine)
    if arguments:
        return prefix + "::(?:" + "|".join(re.escape(value) for value in arguments) + ")$"
    return prefix + r"(?:::[^:]+)?$"


def execution_plan(
    catalog: list[Benchmark],
    arguments: list[str],
    *,
    rounds: int,
    compare: bool = True,
) -> list[dict]:
    """Plan paired A/B/B/A runs for each isolated function and argument selection."""
    if rounds < 1:
        raise BenchmarkError("rounds must be positive")
    plan = []
    for item in catalog:
        peers = (item.comparisons if compare else ()) or (None,)
        for round_index in range(rounds):
            for peer_index, other in enumerate(peers):
                sequence = ("mp", other, other, "mp") if other else ("mp",)
                paired_round = round_index * len(peers) + peer_index
                for position, engine in enumerate(sequence):
                    plan.append({
                        "path": item.path, "engine": engine,
                        "round": paired_round, "position": position,
                        "filter": benchmark_filter(item.path, engine, arguments),
                    })
    return plan


def validate_plan(plan: dict, catalog: list[Benchmark]) -> None:
    if not isinstance(plan, dict):
        raise BenchmarkError("plan must be a JSON object")
    if plan.get("schema_version") != 1:
        raise BenchmarkError("unsupported benchmark plan schema")
    settings = plan["settings"]
    if not isinstance(settings, dict):
        raise BenchmarkError("settings must be a JSON object")
    for name in ("threads", "samples", "sample_size"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise BenchmarkError(f"{name} must be a positive integer")
    timeout = settings["timeout"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise BenchmarkError("timeout must be finite and positive")
    cpus = settings["cpus"]
    if not isinstance(cpus, list) or any(type(cpu) is not int or cpu < 0 for cpu in cpus):
        raise BenchmarkError("cpus must be a list of nonnegative integers")
    if len(set(cpus)) != len(cpus) or (cpus and len(cpus) < settings["threads"]):
        raise BenchmarkError("CPU affinity must contain at least one distinct CPU per worker")
    if not isinstance(plan["arguments"], list) or any(not isinstance(arg, str) or not arg.isdecimal() for arg in plan["arguments"]):
        raise BenchmarkError("arguments must be decimal strings")
    if not isinstance(plan["runs"], list) or not plan["runs"]:
        raise BenchmarkError("plan contains no runs")
    known = {item.path: item for item in catalog}
    for entry in plan["runs"]:
        if not isinstance(entry, dict):
            raise BenchmarkError("each run must be a JSON object")
        item = known.get(entry["path"])
        if item is None or entry["engine"] not in item.engines:
            raise BenchmarkError(f"planned benchmark is unavailable: {entry}")
        arguments = entry.get("arguments", plan["arguments"])
        if not isinstance(arguments, list) or any(not isinstance(arg, str) or not arg.isdecimal() for arg in arguments):
            raise BenchmarkError("run arguments must be decimal strings")
        if entry["filter"] != benchmark_filter(entry["path"], entry["engine"], arguments):
            raise BenchmarkError("plan filter does not match its declared function, engine, and arguments")


def check_source(text: str, path: str = "fixture.rs") -> list[dict]:
    """Enforce symmetric declarations in handwritten benchmark pairs and shared templates."""
    findings = []

    def add(kind: str, offset: int, detail: str) -> None:
        findings.append({"kind": kind, "path": path, "line": text.count("\n", 0, offset) + 1, "detail": detail})

    def inspect(source: str, base: int) -> None:
        cleaned = clean_rust_code(source, scrub_attributes=False)
        try:
            items = top_level_items(source)
        except ValueError as error:
            add("unparsed_benchmark_source", base, str(error))
            return
        benches = {}
        for item in items:
            if item.kind == "mod" and cleaned[item.start:item.end].rstrip().endswith("}"):
                opening = cleaned.index("{", item.start, item.end)
                inspect(source[opening + 1:item.end - 1], base + opening + 1)
            annotation = next((a for a in item.attributes if re.match(r"divan\s*::\s*bench\s*\(", a.code)), None)
            if annotation is None:
                continue
            if item.name not in ENGINES:
                add("nonstandard_benchmark_engine", base + item.start, f"use mp/rug/gmp/flint engine names, not {item.name!r}")
                continue
            config = {}
            contents = annotation.code[annotation.code.index("(") + 1:annotation.code.rfind(")")]
            for field in split_top_level(contents):
                key, separator, value = field.partition("=")
                config[key.strip()] = re.sub(r"\s+", "", value) if separator else True
            if item.name in benches:
                add("duplicate_benchmark_engine", base + item.start, "each function/scenario declares an engine once")
            body = cleaned[item.start:item.end]
            timing = tuple(re.findall(r"\.\s*(bench_local(?:_values|_refs)?|bench(?:_values|_refs)?)\s*\(", body))
            benches[item.name] = (item, config, timing)
        if benches:
            if "mp" not in benches:
                add("benchmark_without_mp", base, "comparison group needs an mp entry")
                return
            _mp, expected, expected_timing = benches["mp"]
            for engine, (item, config, timing) in benches.items():
                if config != expected:
                    add("asymmetric_benchmark_configuration", base + item.start, f"{engine} and mp must use identical argument ladders, sampling, and counters")
                if timing != expected_timing:
                    add("asymmetric_benchmark_timing", base + item.start, f"{engine} and mp must use the same timing and input-reset strategy")

    inspect(text, 0)
    return findings


def check_tree(root: Path) -> list[dict]:
    findings = []
    for path in sorted(root.rglob("*.rs")):
        findings.extend(check_source(path.read_text(), str(path.relative_to(root))))
    return findings
