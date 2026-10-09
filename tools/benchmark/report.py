"""Shared reports, measured size curves, explicit series selection, and figure rendering."""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .schema import BenchmarkError, Measurement, validate_output_path


def summarize(rows: list[Measurement]) -> list[dict]:
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        if row.key in seen:
            raise BenchmarkError(f"duplicate measurement: {row.key}")
        seen.add(row.key)
        groups[row.suite, row.configuration, row.path, row.argument, row.engine].append(row)
    result = []
    for (suite, configuration, path, argument, engine), values in sorted(groups.items(), key=lambda item: str(item[0])):
        medians = [row.median_ns for row in values]
        result.append({
            "suite": suite, "configuration": configuration, "path": path,
            "argument": argument, "engine": engine,
            "median_ns": statistics.median(medians),
            "min_run_median_ns": min(medians), "max_run_median_ns": max(medians),
            "runs": len(values), "samples": sum(row.samples for row in values),
            "iterations": sum(row.iterations for row in values),
        })
    return result


def write_report(
    rows: list[Measurement],
    output: Path,
    *,
    plots: bool = False,
    plot_comparison: dict | None = None,
) -> None:
    output = validate_output_path(output)
    if not rows:
        raise BenchmarkError("cannot report an empty measurement set")
    summary = summarize(rows)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (output / "measurements.json").write_text(json.dumps([asdict(row) for row in rows], indent=2) + "\n")

    lines = [
        "# Benchmark results", "",
        "Times are nanoseconds per benchmark iteration, including any documented operand batch.",
        "Repeated runs use the median of run medians; ranges describe runs, not confidence intervals.",
        "Function paths, suites, arguments, worker labels, and configurations remain separate.", "",
        "## Measurements", "",
        "| Suite | Configuration | Function/scenario | Argument | Engine/tier | Median ns | Run median range ns | Runs |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            f"| {row['suite']} | {row['configuration']} | `{row['path']}` | {row['argument'] or '—'} "
            f"| {row['engine']} | {row['median_ns']:.4g} "
            f"| {row['min_run_median_ns']:.4g}–{row['max_run_median_ns']:.4g} | {row['runs']} |"
        )
    public = [row for row in summary if row["suite"] == "public_api"]
    if public:
        lines.extend([
            "", "## Public API comparisons", "",
            "Speedup is comparator time / Mp time; values above one favor Mp.", "",
            "All measured comparators are shown. The fastest reference is selected by its measured median within each configuration and argument.", "",
            "| Configuration | Function/scenario | Argument | Comparator | Mp ns | Comparator ns | Speedup |",
            "| --- | --- | --- | --- | ---: | ---: | ---: |",
        ])
        grouped = defaultdict(dict)
        for row in public:
            grouped[row["configuration"], row["path"], row["argument"]][row["engine"]] = row
        for (configuration, path, argument), engines in sorted(grouped.items(), key=lambda item: str(item[0])):
            mp = engines.get("mp")
            comparisons = sorted((k for k in ("rug", "gmp", "flint") if k in engines), key=lambda k: engines[k]["median_ns"])
            if mp is None or not comparisons:
                continue
            for index, comparison in enumerate(comparisons):
                peer = engines[comparison]["median_ns"]
                speedup = f"{peer / mp['median_ns']:.3f}×" if mp["median_ns"] else "—"
                label = comparison + (" (fastest measured)" if index == 0 else "")
                lines.append(f"| {configuration} | `{path}` | {argument or '—'} | {label} | {mp['median_ns']:.4g} | {peer:.4g} | {speedup} |")
    if any(row["suite"] == "kernels" for row in summary):
        lines.extend([
            "", "Internal engine/tier labels and operand shapes are reported verbatim.",
            "Ratios are not inferred between different worker budgets, forced tiers, or sampling ladders.",
        ])
    if plot_comparison is not None and not plots:
        raise BenchmarkError("a plot comparison requires plotting to be enabled")
    if plots:
        destinations = plot_summary(summary, output, comparison=plot_comparison)
        if destinations:
            lines.extend(["", "## Time versus size", ""])
            if plot_comparison is not None:
                lines.extend([
                    plot_comparison["description"], "",
                    "Each curve selects an explicit engine and configuration. Measurements and comparison tables retain their original configurations.", "",
                ])
                (output / "plot-comparison.json").write_text(json.dumps(plot_comparison, indent=2) + "\n")
            lines.extend(f"- [{dest.with_suffix('').as_posix()}]({dest.as_posix()})" for dest in destinations)
        else:
            lines.extend(["", "No size-sweep plots: each curve requires at least two numeric arguments."])
    (output / "report.md").write_text("\n".join(lines) + "\n")


def plot_summary(summary: list[dict], output: Path, *, comparison: dict | None = None) -> list[Path]:
    if isinstance(comparison, dict) and "panels" in comparison:
        if set(comparison) != {"name", "title", "description", "panels"}:
            raise BenchmarkError("panel comparison requires name, title, description, and panels")
        if any(not isinstance(comparison[field], str) or not comparison[field].strip()
               for field in ("name", "title", "description")) or not re.fullmatch(r"[A-Za-z0-9_-]+", comparison["name"]):
            raise BenchmarkError("panel comparison has invalid labels or filename")
        panels = comparison["panels"]
        if not isinstance(panels, list) or len(panels) < 2:
            raise BenchmarkError("panel comparison requires at least two panels")
        group = [(key, curves, panel) for panel in panels for key, curves in comparison_sweeps(summary, panel).items()]
        if len({(key[0], key[2]) for key, _, _ in group}) != 1:
            raise BenchmarkError("comparison panels must show the same suite and function")
        groups = [group]
    else:
        sweeps = size_sweeps(summary) if comparison is None else comparison_sweeps(summary, comparison)
        groups = [[(key, curves, comparison)] for key, curves in sweeps.items()]
    if not groups:
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise BenchmarkError("plotting requires matplotlib; JSON/CSV/Markdown do not") from error
    destinations = []
    for group in groups:
        figure, axes = plt.subplots(
            1, len(group), squeeze=False,
            figsize=(10 if len(group) == 1 else 15, 6), layout="constrained",
        )
        for axis, ((suite, configuration, path), engines, panel) in zip(axes[0], group, strict=True):
            _draw_sweep(
                axis, engines,
                title=f"{suite}::{path}\n{configuration}" if panel is None else panel["title"],
                xlabel="Benchmark size argument (units defined by the case)" if panel is None else panel["xlabel"],
                ylabel="ns / benchmark iteration" if panel is None else panel["ylabel"],
            )
        suite, configuration, path = group[0][0]
        if len(group) > 1:
            figure.suptitle(comparison["title"])
            configuration = "comparison-" + comparison["name"]
        relative = plot_path(suite, path, configuration)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=180)
        if comparison is not None:
            figure.savefig(destination.with_suffix(".svg"))
        plt.close(figure)
        destinations.append(relative)
    return destinations


def comparison_sweeps(summary: list[dict], specification: dict) -> dict:
    """Select explicit curves without merging source configurations or inferring ratios."""
    if not isinstance(specification, dict):
        raise BenchmarkError("plot comparison must be an object")
    required = {"name", "suite", "path", "title", "xlabel", "ylabel", "description", "series"}
    if set(specification) - {"argument_units"} != required:
        raise BenchmarkError("plot comparison fields do not match the required schema")
    for field in required - {"series"}:
        if not isinstance(specification[field], str) or not specification[field].strip():
            raise BenchmarkError(f"plot comparison {field} must be a nonempty string")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", specification["name"]):
        raise BenchmarkError("plot comparison name must be a filename component")
    units = specification.get("argument_units", "numeric")
    if not isinstance(units, str) or units not in {"numeric", "balanced_limbs"}:
        raise BenchmarkError("plot argument units must be numeric or balanced_limbs")
    selected = specification["series"]
    if not isinstance(selected, list) or len(selected) < 2:
        raise BenchmarkError("plot comparison requires at least two explicit series")
    curves = {}
    identities = set()
    for series in selected:
        if not isinstance(series, dict):
            raise BenchmarkError("plot series must be an object")
        series_units = series.get("argument_units", units)
        if not isinstance(series_units, str) or series_units not in {"numeric", "balanced_limbs"}:
            raise BenchmarkError("plot series argument units must be numeric or balanced_limbs")
        source_path = series.get("path", specification["path"])
        if not isinstance(source_path, str) or not source_path.strip():
            raise BenchmarkError("plot series path must be a nonempty string")
        fields = {"label", "engine", "configuration"} | ({"workers"} if series_units == "balanced_limbs" else set())
        if set(series) - {"path", "argument_units"} != fields:
            raise BenchmarkError("plot series fields must identify its engine, configuration, and applicable workers")
        if any(not isinstance(series[f], str) or not series[f].strip() for f in ("label", "engine", "configuration")):
            raise BenchmarkError("plot series fields must be nonempty strings")
        if series_units == "balanced_limbs" and (type(series["workers"]) is not int or series["workers"] <= 0):
            raise BenchmarkError("balanced plot series requires a positive worker count")
        identity = series["configuration"], series["engine"]
        selector_identity = (*identity, source_path, series["workers"] if series_units == "balanced_limbs" else None)
        if series["label"] in curves or selector_identity in identities:
            raise BenchmarkError("plot series labels and identities must be distinct")
        values = []
        for row in summary:
            if (row["suite"], row["path"], row["configuration"], row["engine"]) != (
                    specification["suite"], source_path, *identity) or row["argument"] is None:
                continue
            if series_units == "numeric" and row["argument"].isdigit():
                values.append(dict(row, plot_size=int(row["argument"])))
            elif series_units == "balanced_limbs":
                geometry = re.fullmatch(r"([0-9]+)-limbs/([0-9]+)-workers", row["argument"])
                if geometry and int(geometry[2]) == series["workers"]:
                    values.append(dict(row, plot_size=int(geometry[1])))
        if len({row["plot_size"] for row in values}) < 2:
            raise BenchmarkError(f"plot series {series['label']!r} requires two measured numeric sizes")
        curves[series["label"]] = sorted(values, key=lambda row: row["plot_size"])
        identities.add(selector_identity)
    key = specification["suite"], "comparison-" + specification["name"], specification["path"]
    return {key: curves}


def size_sweeps(summary: list[dict]) -> dict[tuple[str, str, str], dict[str, list[dict]]]:
    """Select measured numeric curves; single points and shaped arguments stay in tables."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in summary:
        if row["argument"] is not None and row["argument"].isdigit():
            grouped[row["suite"], row["configuration"], row["path"]][row["engine"]].append(row)
    result = {}
    for key, engines in sorted(grouped.items()):
        curves = {
            engine: sorted(rows, key=lambda row: int(row["argument"]))
            for engine, rows in sorted(engines.items())
            if len({int(row["argument"]) for row in rows}) >= 2
        }
        if curves:
            result[key] = curves
    return result


def plot_path(suite: str, path: str, configuration: str) -> Path:
    return Path("plots", suite, *path.split("::"), configuration + ".png")


def _draw_sweep(axis, engines: dict[str, list[dict]], *, title: str, xlabel: str, ylabel: str) -> None:
    for engine, series in engines.items():
        sizes = [row["plot_size"] if "plot_size" in row else int(row["argument"]) for row in series]
        medians = [row["median_ns"] for row in series]
        bounds = [
            [row["median_ns"] - row["min_run_median_ns"] for row in series],
            [row["max_run_median_ns"] - row["median_ns"] for row in series],
        ]
        axis.errorbar(sizes, medians, yerr=bounds, marker="o", markersize=3, capsize=2, label=engine)
    entries = [row for series in engines.values() for row in series]
    if all((row["plot_size"] if "plot_size" in row else int(row["argument"])) > 0 for row in entries):
        axis.set_xscale("log", base=2)
    if all(row["min_run_median_ns"] > 0 for row in entries):
        axis.set_yscale("log")
    else:
        axis.set_ylim(bottom=0)
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.grid(which="both", alpha=0.25)
    axis.legend()
