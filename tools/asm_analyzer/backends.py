"""Real execution-model backends: llvm-mca (with bottleneck analysis), OSACA, and Linux perf."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .targets import CpuSpec, REPO_ROOT


@dataclass(frozen=True)
class McaReport:
    backend: str
    cpu: str
    ok: bool
    rthroughput: float | None = None
    sim_cycles: float | None = None
    ipc: float | None = None
    uops: float | None = None
    dispatch_width: int | None = None
    data_dep_pct: float | None = None
    resource_pct: float | None = None
    top_ports: tuple[tuple[str, float], ...] = ()
    note: str = ""


@dataclass(frozen=True)
class PerfReport:
    ok: bool
    command: tuple[str, ...]
    counters: dict[str, float]
    ipc: float | None
    note: str = ""


def find_llvm_mca() -> str | None:
    for candidate in ("llvm-mca", "llvm-mca-20", "llvm-mca-19", "llvm-mca-18"):
        if shutil.which(candidate):
            return candidate
    return None


def run_llvm_mca(asm_code: str, cpu: CpuSpec, *, iterations: int = 200) -> McaReport:
    """Run `llvm-mca -bottleneck-analysis` on sanitized assembly and parse key metrics."""
    binary = find_llvm_mca()
    if not binary:
        return McaReport("llvm-mca", cpu.name, False, note="llvm-mca not installed")
    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as tmp_file:
        tmp_file.write(asm_code)
        tmp_path = Path(tmp_file.name)
    try:
        cmd = [
            binary,
            f"-mtriple={cpu.llvm_triple}",
            f"-mcpu={cpu.llvm_cpu}",
            f"-iterations={iterations}",
            "-bottleneck-analysis",
            *cpu.mca_extra_args,
        ]
        if cpu.llvm_features:
            cmd.append(f"-mattr={','.join(cpu.llvm_features)}")
        cmd.append(str(tmp_path))
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=30)
        if proc.returncode != 0:
            return McaReport("llvm-mca", cpu.name, False, note=(proc.stderr or proc.stdout).strip()[:400])
        skipped = len(re.findall(r"found an unsupported instruction", proc.stderr))
        note = f"partial:{skipped} lack-sched" if skipped else ""
        return parse_llvm_mca(proc.stdout, cpu.name, iterations, note=note)
    finally:
        tmp_path.unlink(missing_ok=True)


def parse_llvm_mca(output: str, cpu_name: str, iterations: int, *, note: str = "") -> McaReport:
    """Parse throughput, simulated cycles, IPC, uOps, bottleneck shares, and top ports."""
    rthroughput = sim_cycles = ipc = uops = data_dep = resource_pct = None
    dispatch_width = None
    lines = output.splitlines()
    for line in lines:
        if "Block RThroughput:" in line:
            rthroughput = _float_after_colon(line)
        elif "Total Cycles:" in line:
            total = _float_after_colon(line)
            sim_cycles = total / max(iterations, 1) if total is not None else None
        elif "Total uOps:" in line:
            total_u = _float_after_colon(line)
            uops = total_u / max(iterations, 1) if total_u is not None else None
        elif line.startswith("IPC:"):
            ipc = _float_after_colon(line)
        elif "Dispatch Width:" in line:
            val = _float_after_colon(line)
            dispatch_width = int(val) if val is not None else None
        elif "Data Dependencies:" in line:
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%", line)
            data_dep = float(m.group(1)) if m else None
        elif "Resource Pressure:" in line:
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%", line)
            resource_pct = float(m.group(1)) if m else None

    ports = _parse_mca_ports(lines)
    top_ports = tuple(sorted(ports.items(), key=lambda kv: kv[1], reverse=True)[:4])
    if rthroughput is None and sim_cycles is None:
        return McaReport("llvm-mca", cpu_name, False, note="could not parse llvm-mca metrics")
    return McaReport(
        backend="llvm-mca",
        cpu=cpu_name,
        ok=True,
        rthroughput=rthroughput,
        sim_cycles=sim_cycles,
        ipc=ipc,
        uops=uops,
        dispatch_width=dispatch_width,
        data_dep_pct=data_dep,
        resource_pct=resource_pct,
        top_ports=top_ports,
        note=note,
    )


def _float_after_colon(line: str) -> float | None:
    try:
        return float(line.split(":", 1)[1].strip().split()[0])
    except (IndexError, ValueError):
        return None


def _parse_mca_ports(lines: list[str]) -> dict[str, float]:
    names: dict[str, str] = {}
    for line in lines:
        m = re.match(r"^\[([0-9]+(?:\.[0-9]+)?)\]\s+-\s+(\S.*)$", line.strip())
        if m:
            names[m.group(1)] = m.group(2).strip()
    pressure: dict[str, float] = {}
    for idx, line in enumerate(lines):
        if line.strip() != "Resource pressure per iteration:" or idx + 2 >= len(lines):
            continue
        keys = re.findall(r"\[([0-9]+(?:\.[0-9]+)?)\]", lines[idx + 1])
        vals = lines[idx + 2].split()
        for k, v in zip(keys, vals):
            if v != "-":
                try:
                    pressure[names.get(k, k)] = float(v)
                except ValueError:
                    pass
        break
    return pressure


def run_osaca(asm_code: str, cpu: CpuSpec) -> McaReport:
    """Run OSACA (`--consider-flag-deps`) when installed and CPU has an OSACA profile."""
    if not shutil.which("osaca"):
        return McaReport("osaca", cpu.name, False, note="osaca not installed")
    if not cpu.osaca_arch:
        return McaReport("osaca", cpu.name, False, note=f"no OSACA model for {cpu.name}")
    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as tmp_file:
        tmp_file.write(asm_code)
        tmp_path = Path(tmp_file.name)
    try:
        proc = subprocess.run(
            ["osaca", f"--arch={cpu.osaca_arch}", "--consider-flag-deps", str(tmp_path)],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=30,
        )
        if proc.returncode != 0:
            return McaReport("osaca", cpu.name, False, note=(proc.stderr or proc.stdout).strip()[:300])
        return parse_osaca(proc.stdout, cpu.name)
    finally:
        tmp_path.unlink(missing_ok=True)


def parse_osaca(output: str, cpu_name: str) -> McaReport:
    """Parse OSACA throughput (`TP`) and loop-carried dependency (`LCD`) cycle bounds."""
    if "No final analysis is given" in output or re.search(r"performance data for \d+ instructions? is missing", output):
        return McaReport("osaca", cpu_name, False, note="OSACA lacks instruction data for this kernel")
    tp = lcd = None
    for line in output.splitlines():
        if "Throughput (TP):" in line:
            tp = _float_after_colon(line)
        elif "Loop-Carried Dependencies (LCD):" in line:
            lcd = _float_after_colon(line)
    if tp is None and lcd is None:
        return McaReport("osaca", cpu_name, False, note="OSACA cycle summary not found")
    bound = max(v for v in (tp, lcd) if v is not None)
    return McaReport(backend="osaca", cpu=cpu_name, ok=True, rthroughput=tp or bound, sim_cycles=bound)


def run_perf_stat(command: list[str]) -> PerfReport:
    """Run Linux `perf stat` around `command` and parse hardware PMU counters."""
    if not shutil.which("perf"):
        return PerfReport(False, tuple(command), {}, None, "perf not installed")
    events = "cycles,instructions,branches,branch-misses,L1-dcache-loads,L1-dcache-load-misses"
    proc = subprocess.run(
        ["perf", "stat", "-x,", "-e", events, "--", *command],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        return PerfReport(False, tuple(command), {}, None, (proc.stderr or proc.stdout).strip()[:500])
    counters: dict[str, float] = {}
    for line in proc.stderr.splitlines():
        parts = line.split(",")
        if len(parts) >= 3:
            try:
                counters[parts[2].strip()] = float(parts[0].strip())
            except ValueError:
                pass
    cyc = counters.get("cycles")
    ins = counters.get("instructions")
    ipc = (ins / cyc) if cyc and ins and cyc > 0 else None
    return PerfReport(True, tuple(command), counters, ipc)
