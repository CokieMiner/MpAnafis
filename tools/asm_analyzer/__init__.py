"""Assembly extraction, llvm-mca/OSACA modeling, and codegen hazard analysis."""

from .backends import McaReport, PerfReport, run_llvm_mca, run_osaca, run_perf_stat
from .cli import main
from .extract import KernelRegion, discover_kernels, extract_crate_symbols, extract_inline_asm
from .inspect_asm import CodegenStats, inspect_codegen, select_mca_region
from .targets import ARCH_ROOT, CPUS, CpuSpec

__all__ = [
    "ARCH_ROOT",
    "CPUS",
    "CodegenStats",
    "CpuSpec",
    "KernelRegion",
    "McaReport",
    "PerfReport",
    "discover_kernels",
    "extract_crate_symbols",
    "extract_inline_asm",
    "inspect_codegen",
    "main",
    "run_llvm_mca",
    "run_osaca",
    "run_perf_stat",
    "select_mca_region",
]
