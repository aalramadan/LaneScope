import concurrent.futures
import dataclasses
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from lanescope.tpu import chips, compiler_dumps, targets
from lanescope.tpu.targets import Target, Value

DUMP_OPTIONS = (
    "--xla_jf_dump_to={folder}/jf --xla_jf_dump_llo_text=true"
    " --xla_jf_dump_static_llo_profile_to={folder}/static"
    " --xla_mosaic_enable_llo_source_annotations=true"
)
PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[2]
STATED_LIMIT = re.compile(r"(?:and limit|of) ([0-9.]+)M")
STATED_NEED = re.compile(r"Scoped allocation with size ([0-9.]+)M")
# Above the physical VMEM, libtpu states the sizes in bytes and names the memory as space=vmem.
PHYSICAL_OVERFLOW = re.compile(
    r"Allocation \(size=(\d+)\) would exceed memory \(size=(\d+)\)"
    r" :: \S+ \[shape = '[^']*', space=vmem"
)


@dataclasses.dataclass
class CompiledVariant:
    """The compile of a target with one set of keyword values for one chip."""

    params: dict[str, Value]
    seconds: float
    error: str
    vmem_limit: int
    kernels: list[compiler_dumps.KernelDump]
    grid_gaps: list[str] = dataclasses.field(default_factory=list)

    @property
    def cycles(self) -> int | None:
        """Return the estimated cycles of every kernel, or None when the compile failed."""
        if self.error or not self.kernels:
            return None
        return sum(kernel.cycles or 0 for kernel in self.kernels)

    @property
    def spills(self) -> int:
        """Return the spill stores and fills of every kernel."""
        return sum(kernel.spill_stores + kernel.fills for kernel in self.kernels)

    @property
    def peak_vmem_bytes(self) -> int:
        """Return the VMEM of the kernel that needs the most, since each kernel has its own."""
        return max((kernel.vmem_bytes for kernel in self.kernels), default=0)

    @property
    def above_vmem_limit(self) -> bool:
        """Return whether a kernel that compiled holds more buffers than the VMEM limit."""
        return not self.error and self.peak_vmem_bytes > self.vmem_limit

    @property
    def overflows_vmem(self) -> bool:
        """Return whether the compile failed for lack of VMEM."""
        return "memory space vmem" in self.error or bool(PHYSICAL_OVERFLOW.search(self.error))

    @property
    def vmem_needed(self) -> int | None:
        """Return the VMEM that a failed compile asks for, when its error states it."""
        physical = PHYSICAL_OVERFLOW.search(self.error)
        if physical:
            return int(physical.group(1))
        stated = STATED_NEED.search(self.error)
        return round(float(stated.group(1)) * chips.MIB) if stated else None


@dataclasses.dataclass
class CompiledTarget:
    """The compiles of a target for one chip, the current setting first."""

    target: Target
    chip: chips.Chip
    defaults: dict[str, Value]
    current: CompiledVariant
    others: list[CompiledVariant]
    seconds: float
    jobs: int


@dataclasses.dataclass
class TimedVariant:
    """The run times of a target with one set of keyword values on a TPU."""

    params: dict[str, Value]
    error: str
    first_seconds: float | None = None
    median_seconds: float | None = None
    min_seconds: float | None = None
    output_error: float | None = None
    output_differs: bool = False
    grid_gaps: list[str] = dataclasses.field(default_factory=list)


def require_tpu_compiler() -> None:
    """Raise ImportError when JAX or the TPU compiler is not installed."""
    missing = [name for name in ("jax", "libtpu") if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError(
            f"lanescope tpu needs {' and '.join(missing)}, which pip install 'lanescope[tpu]' adds"
        )


def installed_versions() -> dict[str, str | None]:
    """Return the versions of JAX and the TPU compiler, None for a package not installed."""
    versions: dict[str, str | None] = {}
    for name in ("jax", "jaxlib", "libtpu"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def compile_target(
    target: Target,
    chip: chips.Chip,
    fixed: dict[str, Value],
    choices: list[tuple[str, list[Value]]],
    jobs: int,
) -> CompiledTarget:
    """Compile the current setting, then every combination of the choices, jobs at a time."""
    require_tpu_compiler()
    start = time.perf_counter()
    current, result = _compile(target, chip, fixed)
    defaults = result["defaults"]
    names, takes_any = result["keywords"]
    unknown = sorted(({name for name, _ in choices} | set(fixed)) - set(names))
    if unknown and not takes_any:
        raise ValueError(f"{target} takes no keyword {', '.join(unknown)}")
    grid = [
        params
        for params in targets.variants(choices, fixed)
        if {**defaults, **params} != current.params
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        others = [variant for variant, _ in pool.map(lambda p: _compile(target, chip, p), grid)]
    seconds = time.perf_counter() - start
    return CompiledTarget(target, chip, defaults, current, others, seconds, jobs)


def time_target(
    target: Target, variants: list[dict[str, Value]], repeats: int, calls: int
) -> tuple[str, list[TimedVariant]]:
    """Time each variant on the TPU of this machine and return the TPU name with the times."""
    require_tpu_compiler()
    folder = pathlib.Path(tempfile.mkdtemp(prefix="lanescope-tpu-"))
    try:
        request = {"variants": variants, "repeats": repeats, "calls": calls}
        result = _run_child("lanescope.tpu.device_timing", target, folder, request, {})
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return result["device"], [TimedVariant(**row) for row in result["rows"]]


def _compile(
    target: Target, chip: chips.Chip, params: dict[str, Value]
) -> tuple[CompiledVariant, dict[str, Any]]:
    folder = pathlib.Path(tempfile.mkdtemp(prefix="lanescope-tpu-"))
    try:
        options = " ".join(
            filter(None, (os.environ.get("LIBTPU_INIT_ARGS"), DUMP_OPTIONS.format(folder=folder)))
        )
        # libtpu locks the machine for one process, which compiles without a TPU do not need.
        environment = {
            "LIBTPU_INIT_ARGS": options,
            "JAX_PLATFORMS": "cpu",
            "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
        }
        request = {"chip": chip.name, "params": params}
        result = _run_child("lanescope.tpu.offline_compile", target, folder, request, environment)
        kernels = [] if result["error"] else compiler_dumps.read_dump(folder)
    finally:
        # Each compile leaves tens of megabytes of compiler files.
        shutil.rmtree(folder, ignore_errors=True)
    physical = PHYSICAL_OVERFLOW.search(result["error"])
    stated = STATED_LIMIT.search(result["error"])
    own = set(result["vmem_limits"])
    if physical:
        limit = int(physical.group(2))
    elif stated:
        limit = round(float(stated.group(1)) * chips.MIB)
    elif len(own) == 1 and None not in own:
        limit = own.pop()
    else:
        limit = chip.vmem_limit
    variant = CompiledVariant(
        {**result["defaults"], **params},
        result["seconds"],
        result["error"],
        limit,
        kernels,
        result.get("grid_gaps", []),
    )
    return variant, result


def _run_child(
    module: str,
    target: Target,
    folder: pathlib.Path,
    request: dict[str, Any],
    environment: dict[str, str],
) -> dict[str, Any]:
    result_path = folder / "result.json"
    request = {
        "path": str(target.path.resolve()),
        "function": target.function,
        "inputs": target.inputs,
        "result": str(result_path),
        **request,
    }
    (folder / "request.json").write_text(json.dumps(request))
    path = os.pathsep.join(filter(None, (str(PACKAGE_ROOT), os.environ.get("PYTHONPATH"))))
    run = subprocess.run(
        [sys.executable, "-m", module, str(folder / "request.json")],
        env={**os.environ, **environment, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        check=False,
    )
    if not result_path.exists():
        lines = [line for line in run.stderr.splitlines() if line.strip()]
        raise ValueError(
            f"the process for {target} stopped: {lines[-1] if lines else run.returncode}"
        )
    result = json.loads(result_path.read_text())
    if "load_error" in result:
        raise ValueError(f"{target}: {result['load_error']}")
    return result
