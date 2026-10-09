"""CPU scheduling models, Rust target triples, Tier-3 register pools, and ISA mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCH_ROOT = REPO_ROOT / "crates" / "mp_anafis_kernels" / "src" / "arch"


@dataclass(frozen=True)
class CpuSpec:
    name: str
    family: str
    llvm_triple: str
    llvm_cpu: str
    llvm_features: tuple[str, ...] = ()
    osaca_arch: str | None = None
    mca_extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceTarget:
    family: str
    rust_target: str | None
    rustc_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Tier3AsmSpec:
    llvm_triple: str
    registers: tuple[str, ...]
    llvm_cpu: str | None = None


CPUS: dict[str, CpuSpec] = {
    "znver2": CpuSpec("znver2", "x86_64", "x86_64", "znver2", ("+adx", "+bmi2", "+avx2")),
    "znver3": CpuSpec("znver3", "x86_64", "x86_64", "znver3", ("+adx", "+bmi2", "+avx2")),
    "znver4": CpuSpec("znver4", "x86_64", "x86_64", "znver4", ("+adx", "+bmi2", "+avx2", "+avx512f", "+avx512ifma")),
    "znver5": CpuSpec("znver5", "x86_64", "x86_64", "znver5", ("+adx", "+bmi2", "+avx2", "+avx512f", "+avx512ifma")),
    "skylake": CpuSpec("skylake", "x86_64", "x86_64", "skylake", ("+adx", "+bmi2", "+avx2"), "SKL"),
    "icelake-server": CpuSpec(
        "icelake-server", "x86_64", "x86_64", "icelake-server",
        ("+adx", "+bmi2", "+avx2", "+avx512f", "+avx512ifma"), "ICX",
    ),
    "alderlake": CpuSpec("alderlake", "x86_64", "x86_64", "alderlake", ("+adx", "+bmi2", "+avx2")),
    "i686": CpuSpec("i686", "x86_32", "i386", "skylake"),
    "neoverse-n1": CpuSpec("neoverse-n1", "aarch64", "aarch64", "neoverse-n1", (), "N1"),
    "neoverse-v1": CpuSpec("neoverse-v1", "aarch64", "aarch64", "neoverse-v1"),
    "neoverse-v2": CpuSpec("neoverse-v2", "aarch64", "aarch64", "neoverse-v2"),
    "apple-m1": CpuSpec("apple-m1", "aarch64", "aarch64", "apple-m1"),
    "cortex-a9": CpuSpec("cortex-a9", "arm32", "arm", "cortex-a9"),
    "pwr9": CpuSpec("pwr9", "ppc64", "powerpc64le", "pwr9"),
    "pwr10": CpuSpec("pwr10", "ppc64", "powerpc64le", "pwr10"),
    "pwr9-32": CpuSpec("pwr9-32", "ppc32", "powerpc", "pwr9", (), None, ("-skip-unsupported-instructions=lack-sched",)),
    "z15": CpuSpec("z15", "s390x", "s390x", "z15"),
    "z16": CpuSpec("z16", "s390x", "s390x", "z16"),
    "sifive-u74": CpuSpec("sifive-u74", "riscv64", "riscv64", "sifive-u74"),
    "sifive-p550": CpuSpec("sifive-p550", "riscv64", "riscv64", "sifive-p550"),
    "rocket-rv32": CpuSpec("rocket-rv32", "riscv32", "riscv32", "rocket-rv32", ("+m",)),
    "mips64r2": CpuSpec("mips64r2", "mips64", "mips64", "mips64r2"),
    "mips32r2": CpuSpec("mips32r2", "mips32", "mips", "mips32r2"),
}

# Ordered flagship-first per ISA family.
DEFAULT_CPUS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "x86_64": ("znver5", "icelake-server", "skylake"),
    "x86_32": ("i686",),
    "aarch64": ("neoverse-v2", "neoverse-n1"),
    "arm32": ("cortex-a9",),
    "ppc64": ("pwr10", "pwr9"),
    "ppc32": ("pwr9-32",),
    "s390x": ("z16",),
    "riscv64": ("sifive-u74", "sifive-p550"),
    "riscv32": ("rocket-rv32",),
    "mips64": ("mips64r2",),
    "mips32": ("mips32r2",),
    # Upstream LLVM has no instruction-level scheduling model for LoongArch yet; static analysis still runs.
    "loongarch64": (),
    "loongarch32": (),
}

DEFAULT_PROBE_CPUS: tuple[str, ...] = (
    "znver3", "znver4", "znver5", "skylake", "icelake-server", "alderlake", "i686",
    "neoverse-n1", "neoverse-v2", "cortex-a9", "pwr10", "pwr9-32", "z16",
    "sifive-u74", "rocket-rv32", "mips64r2", "mips32r2",
)

_MIPS_REGS = (
    "$4", "$5", "$6", "$7", "$8", "$9", "$10", "$11", "$12", "$13", "$14", "$15",
    "$24", "$25", "$16", "$17", "$18", "$19", "$20", "$21", "$22", "$23", "$2", "$3",
)
_LOONGARCH_REGS = (
    "$a0", "$a1", "$a2", "$a3", "$a4", "$a5", "$a6", "$a7",
    "$t0", "$t1", "$t2", "$t3", "$t4", "$t5", "$t6", "$t7", "$t8",
    "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$s8",
)

# Register pools used with `llvm-mc` verification for Tier-3 Rust targets lacking prebuilt `core` rlibs.
TIER3_ASM_SPECS: dict[str, Tier3AsmSpec] = {
    "mips64": Tier3AsmSpec("mips64", _MIPS_REGS, "mips64r2"),
    "mips32": Tier3AsmSpec("mips", _MIPS_REGS, "mips32r2"),
    "loongarch32": Tier3AsmSpec("loongarch32", _LOONGARCH_REGS),
}

_STEM_EXACT_TARGETS: dict[str, SourceTarget] = {
    "x86_64_ifma": SourceTarget("x86_64", None, ("-C", "target-feature=+adx,+bmi2,+avx2,+avx512f,+avx512ifma")),
    "x86_64_avx512": SourceTarget("x86_64", None, ("-C", "target-feature=+avx512f,+avx512vl,+avx512bw,+avx2")),
    "x86_64_avx2": SourceTarget("x86_64", None, ("-C", "target-feature=+avx2")),
    "x86_64_adx": SourceTarget("x86_64", None, ("-C", "target-feature=+adx,+bmi2")),
    "x86_64_bmi2": SourceTarget("x86_64", None, ("-C", "target-feature=+bmi2")),
    "x86": SourceTarget("x86_32", "i686-unknown-linux-gnu"),
    "powerpc64_p9": SourceTarget("ppc64", "powerpc64le-unknown-linux-gnu", ("-C", "target-cpu=pwr9")),
}

_STEM_PREFIX_TARGETS: tuple[tuple[str, SourceTarget], ...] = (
    ("x86_64", SourceTarget("x86_64", None)),
    ("aarch64", SourceTarget("aarch64", "aarch64-unknown-linux-gnu")),
    ("arm", SourceTarget("arm32", "armv7-unknown-linux-gnueabihf")),
    ("powerpc64", SourceTarget("ppc64", "powerpc64le-unknown-linux-gnu")),
    ("powerpc", SourceTarget("ppc32", "powerpc-unknown-linux-gnu")),
    ("s390x", SourceTarget("s390x", "s390x-unknown-linux-gnu")),
    ("riscv64", SourceTarget("riscv64", "riscv64gc-unknown-linux-gnu")),
    ("riscv32", SourceTarget("riscv32", "riscv32im-unknown-none-elf")),
    ("loongarch64", SourceTarget("loongarch64", "loongarch64-unknown-linux-gnu")),
    ("loongarch32", SourceTarget("loongarch32", "loongarch32-unknown-none")),
    ("mips64", SourceTarget("mips64", "mips64-unknown-linux-gnuabi64")),
    ("mips", SourceTarget("mips32", "mips-unknown-linux-gnu")),
)

_TRIPLE_PREFIX_FAMILIES: tuple[tuple[str, str], ...] = (
    ("aarch64", "aarch64"),
    ("arm", "arm32"),
    ("thumb", "arm32"),
    ("riscv64", "riscv64"),
    ("riscv32", "riscv32"),
    ("powerpc64", "ppc64"),
    ("powerpc", "ppc32"),
    ("s390x", "s390x"),
    ("loongarch64", "loongarch64"),
    ("loongarch32", "loongarch32"),
    ("mips64", "mips64"),
    ("mips", "mips32"),
    ("i686", "x86_32"),
    ("i586", "x86_32"),
)


def source_target_for_path(path: Path) -> SourceTarget:
    """Infer architecture family, Rust target triple, and rustc feature flags from a kernel filename."""
    stem = path.stem.lower()
    if stem in _STEM_EXACT_TARGETS:
        return _STEM_EXACT_TARGETS[stem]
    for prefix, target in _STEM_PREFIX_TARGETS:
        if stem.startswith(prefix):
            return target
    return SourceTarget("x86_64", None)


def family_for_rust_target(rust_target: str | None) -> str:
    """Map an explicit Rust target triple to its ISA family."""
    if not rust_target:
        return "x86_64"
    for prefix, family in _TRIPLE_PREFIX_FAMILIES:
        if rust_target.startswith(prefix):
            return family
    return "x86_64"


def resolve_cpus(cpu_arg: str | None, family: str, *, primary_only: bool = False) -> list[CpuSpec]:
    """Resolve user-supplied CPU names or select defaults compatible with `family`."""
    if not cpu_arg:
        names = DEFAULT_CPUS_BY_FAMILY.get(family, ())
        if primary_only and names:
            names = names[:1]
        return [CPUS[name] for name in names]
    specs: list[CpuSpec] = []
    for raw in cpu_arg.split(","):
        name = raw.strip()
        if not name:
            continue
        if name not in CPUS:
            raise ValueError(f"unknown CPU model '{name}'; known: {', '.join(sorted(CPUS))}")
        spec = CPUS[name]
        if spec.family == family:
            specs.append(spec)
    return specs
