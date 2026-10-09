"""Benchmark identities, repository output bounds, and Divan tree parsing."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINES = frozenset({"mp", "rug", "gmp", "flint"})
SUITES = frozenset({"public_api", "kernels"})

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_TREE = re.compile(r"^([ │]*)(?:├─|╰─) (.*)$")
_DURATION = re.compile(r"^(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(ps|ns|[µμu]s|ms|s)$")
_SCALE = {
    "ps": 0.001, "ns": 1.0, "us": 1_000.0, "µs": 1_000.0,
    "μs": 1_000.0, "ms": 1_000_000.0, "s": 1_000_000_000.0,
}


class BenchmarkError(ValueError):
    """Invalid benchmark input, configuration, or incomplete measurement."""


@dataclass(frozen=True)
class Benchmark:
    path: str
    engines: tuple[str, ...]

    @property
    def category(self) -> str:
        return "::".join(self.path.split("::")[:3])

    @property
    def comparisons(self) -> tuple[str, ...]:
        return tuple(engine for engine in ("rug", "gmp", "flint") if engine in self.engines)


@dataclass(frozen=True)
class Measurement:
    path: str
    engine: str
    argument: str | None
    fastest_ns: float
    slowest_ns: float
    median_ns: float
    mean_ns: float
    samples: int
    iterations: int
    run: str = "imported"
    configuration: str = "unspecified"
    suite: str = "public_api"

    def __post_init__(self) -> None:
        if self.suite not in SUITES:
            raise BenchmarkError("invalid benchmark suite")
        path_pattern = (
            r"int::(?:signed|unsigned)(?:::[A-Za-z_][A-Za-z_0-9]*){2,}"
            if self.suite == "public_api"
            else r"[A-Za-z_][A-Za-z_0-9]*(?:::[A-Za-z_][A-Za-z_0-9]*)+"
        )
        if not isinstance(self.path, str) or not re.fullmatch(path_pattern, self.path):
            raise BenchmarkError("invalid measurement function path")
        if (self.suite == "public_api" and self.engine not in ENGINES) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", self.engine):
            raise BenchmarkError("invalid measurement engine")
        argument_pattern = r"[0-9]+" if self.suite == "public_api" else r"[0-9]+(?:x[0-9]+)?(?:-limbs/[0-9]+-workers)?"
        if self.argument is not None and (not isinstance(self.argument, str) or not re.fullmatch(argument_pattern, self.argument)):
            raise BenchmarkError("invalid measurement argument")
        for value in (self.fastest_ns, self.slowest_ns, self.median_ns, self.mean_ns):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise BenchmarkError("measurement durations must be finite and nonnegative")
        if not self.fastest_ns <= self.median_ns <= self.slowest_ns or not self.fastest_ns <= self.mean_ns <= self.slowest_ns:
            raise BenchmarkError("inconsistent timing range")
        if type(self.samples) is not int or type(self.iterations) is not int or self.samples <= 0 or self.iterations < self.samples:
            raise BenchmarkError("invalid sample/iteration counts")
        if not isinstance(self.run, str) or not self.run or not re.fullmatch(r"[A-Za-z0-9_-]+", self.configuration):
            raise BenchmarkError("invalid run or configuration identity")

    @property
    def key(self) -> tuple[str, str, str | None, str, str, str]:
        return self.path, self.engine, self.argument, self.run, self.configuration, self.suite


def validate_output_path(path: Path, *, documentation: bool = False, root: Path = ROOT) -> Path:
    """Resolve symlinks before enforcing repository output placement."""
    resolved = path.resolve()
    root = root.resolve()
    allowed = root / ("docs/int/benchmarks" if documentation else "target/bench-results")
    if resolved.is_relative_to(root) and not resolved.is_relative_to(allowed):
        raise BenchmarkError(f"repository benchmark output must be under {allowed}: {resolved}")
    return resolved


def duration_ns(value: str) -> float:
    match = _DURATION.fullmatch(value.strip())
    if not match:
        raise BenchmarkError(f"invalid Divan duration: {value!r}")
    result = float(match[1]) * _SCALE[match[2]]
    if not math.isfinite(result):
        raise BenchmarkError(f"non-finite Divan duration: {value!r}")
    return result


def tree_rows(text: str, *, suite: str = "public_api"):
    """Yield full node paths and optional measurement columns; reject broken trees."""
    stack: list[str] = []
    if suite not in SUITES:
        raise BenchmarkError(f"unknown benchmark suite: {suite}")
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = _ANSI.sub("", raw).rstrip()
        match = _TREE.match(line)
        if not match:
            first = line.split(maxsplit=1)[:1]
            if first and first[0] in SUITES and first[0] != suite:
                raise BenchmarkError(f"unexpected suite {first[0]!r}; selected {suite!r}")
            if first == [suite]:
                stack = [suite]
            continue
        if not stack:
            raise BenchmarkError(f"Divan tree has no {suite} root at line {line_number}")
        indent = len(match[1])
        depth = indent // 3 + 1
        if indent % 3 or depth > len(stack):
            raise BenchmarkError(f"invalid Divan tree indentation at line {line_number}")
        columns = [item.strip() for item in match[2].split("│")]
        first = re.fullmatch(r"(.+?)\s{2,}(\d.*)", columns[0])
        values = None
        if first and len(columns) >= 6 and _DURATION.fullmatch(first[2].strip()):
            label = first[1].strip()
            values = [first[2].strip(), *columns[1:6]]
        else:
            label = columns[0].strip()
        stack[depth:] = [label]
        yield tuple(stack[1:]), values, line_number


def parse_catalog(text: str) -> list[Benchmark]:
    groups: dict[str, set[str]] = {}
    for path, _values, _line in tree_rows(text):
        if path[-1] in ENGINES:
            groups.setdefault("::".join(path[:-1]), set()).add(path[-1])
    if not groups:
        raise BenchmarkError("no public API benchmarks discovered")
    return [Benchmark(path, tuple(sorted(engines))) for path, engines in sorted(groups.items())]


def parse_measurements(text: str, *, run: str = "imported", suite: str = "public_api") -> list[Measurement]:
    result: list[Measurement] = []
    seen = set()
    for path, columns, line in tree_rows(text, suite=suite):
        if columns is None:
            continue
        if suite == "kernels":
            engine_positions = [len(path) - (2 if path[-1][:1].isdigit() else 1)]
        else:
            engine_positions = [i for i, part in enumerate(path) if part in ENGINES]
        if len(engine_positions) != 1:
            raise BenchmarkError(f"missing or ambiguous engine at line {line}")
        position = engine_positions[0]
        if len(path) > position + 2:
            raise BenchmarkError(f"unsupported nested benchmark arguments at line {line}")
        try:
            samples, iterations = (int(item.replace(",", "")) for item in columns[4:6])
        except ValueError as error:
            raise BenchmarkError(f"invalid sample counts at line {line}") from error
        if samples <= 0 or iterations < samples:
            raise BenchmarkError(f"invalid sample/iteration counts at line {line}")
        measurement = Measurement(
            path="::".join(path[:position]), engine=path[position],
            argument=path[position + 1] if len(path) > position + 1 else None,
            fastest_ns=duration_ns(columns[0]), slowest_ns=duration_ns(columns[1]),
            median_ns=duration_ns(columns[2]), mean_ns=duration_ns(columns[3]),
            samples=samples, iterations=iterations, run=run, suite=suite,
        )
        if measurement.key in seen:
            raise BenchmarkError(f"duplicate measurement at line {line}: {measurement.key}; import runs separately")
        seen.add(measurement.key)
        result.append(measurement)
    if not result:
        raise BenchmarkError("no timing rows found; --list and --test output are not measurements")
    return result
