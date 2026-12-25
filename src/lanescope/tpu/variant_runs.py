import concurrent.futures
import dataclasses
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from lanescope import text_view
from lanescope.tpu import chips, compiler_dumps, targets
from lanescope.tpu.targets import Target, Value

DUMP_OPTIONS = (
    "--xla_jf_dump_to={folder}/jf --xla_jf_dump_llo_text=true"
    " --xla_mosaic_enable_llo_source_annotations=true"
)
STATIC_PROFILE_OPTION = "--xla_jf_dump_static_llo_profile_to={folder}/static"
LIBTPU_ABORT = "libtpu stopped with "
PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[2]
MEMINFO = pathlib.Path("/proc/meminfo")
# One compile with the static profile of libtpu took up to 5.79 GB (flash attention backward).
COMPILE_MEMORY = 6 * 2**30
FATAL_LOG = re.compile(r"^F\d{4} [\d:.]+\s+\d+ [^\]]+\] (.+)$", re.MULTILINE)
PYTHON_ERROR = re.compile(r"^\w+(?:Error|Exception)\b.*$", re.MULTILINE)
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
    loaded_decisions: list[dict[str, Any]] = dataclasses.field(default_factory=list)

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


class CompileStopped(ValueError):
    """The process of a compile or a timing run that stopped before it wrote its result."""

    def __init__(self, target: Target, reason: str) -> None:
        super().__init__(f"the process for {target} stopped: {reason}")
        self.reason = reason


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


def available_memory() -> int | None:
    """Return the bytes of memory that new processes may take, or None where unknown."""
    try:
        found = re.search(r"^MemAvailable:\s+(\d+) kB", MEMINFO.read_text(), re.MULTILINE)
    except OSError:
        return None
    return int(found.group(1)) * 1024 if found else None


def default_jobs() -> int:
    """Return how many compiles may run at a time, by the processors and the free memory."""
    jobs = min(4, os.cpu_count() or 1)
    memory = available_memory()
    if memory is not None:
        jobs = min(jobs, memory // COMPILE_MEMORY)
    return max(1, jobs)


def compile_target(
    target: Target,
    chip: chips.Chip,
    fixed: dict[str, Value],
    choices: list[tuple[str, list[Value]]],
    jobs: int,
    timeout: float | None = None,
) -> CompiledTarget:
    """Compile the current setting, then every combination of the choices, jobs at a time."""
    require_tpu_compiler()
    start = time.perf_counter()
    current, result = _compile(target, chip, fixed, timeout)
    defaults = result["defaults"]
    names, takes_any = result["keywords"]
    unknown = sorted(({name for name, _ in choices} | set(fixed)) - set(names))
    if unknown and not takes_any:
        known = f". Its keywords are {text_view.listed(sorted(defaults))}" if defaults else ""
        raise ValueError(f"{target} takes no keyword {', '.join(unknown)}{known}")
    grid = [
        params
        for params in targets.variants(choices, fixed)
        if {**defaults, **params} != current.params
    ]

    def compile_other(params: dict[str, Value]) -> CompiledVariant:
        try:
            return _compile(target, chip, params, timeout)[0]
        except CompileStopped as stopped:
            return CompiledVariant({**defaults, **params}, 0.0, stopped.reason, chip.vmem_limit, [])

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        others = list(pool.map(compile_other, grid))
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
        result = _run_child("lanescope.tpu.device_timing", target, folder, request, {}, None)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return result["device"], [TimedVariant(**row) for row in result["rows"]]


def _compile(
    target: Target, chip: chips.Chip, params: dict[str, Value], timeout: float | None
) -> tuple[CompiledVariant, dict[str, Any]]:
    folder = pathlib.Path(tempfile.mkdtemp(prefix="lanescope-tpu-"))
    try:
        request = {"chip": chip.name, "params": params}
        try:
            result = _compile_child(
                target, folder, request, (DUMP_OPTIONS, STATIC_PROFILE_OPTION), timeout
            )
        except CompileStopped as stopped:
            if not stopped.reason.startswith(LIBTPU_ABORT):
                raise
            # libtpu 0.0.55 aborts on some kernels, such as gmm, with both dumps in one compile.
            for partial in ("jf", "static"):
                shutil.rmtree(folder / partial, ignore_errors=True)
            static = _compile_child(target, folder, request, (STATIC_PROFILE_OPTION,), timeout)
            result = _compile_child(target, folder, request, (DUMP_OPTIONS,), timeout)
            result["seconds"] += static["seconds"]
        kernels = [] if result["error"] else compiler_dumps.read_dump(folder)
        compiler_dumps.add_source_text(kernels)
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
        result.get("loaded_decisions", []),
    )
    return variant, result


def _compile_child(
    target: Target,
    folder: pathlib.Path,
    request: dict[str, Any],
    dumps: tuple[str, ...],
    timeout: float | None,
) -> dict[str, Any]:
    wanted = " ".join(option.format(folder=folder) for option in dumps)
    # libtpu locks the machine for one process, which compiles without a TPU do not need.
    environment = {
        "LIBTPU_INIT_ARGS": " ".join(filter(None, (os.environ.get("LIBTPU_INIT_ARGS"), wanted))),
        "JAX_PLATFORMS": "cpu",
        "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
        # libtpu keeps the logs of each process in /tmp/tpu_logs unless told otherwise.
        "TPU_LOG_DIR": str(folder / "logs"),
    }
    return _run_child(
        "lanescope.tpu.offline_compile", target, folder, request, environment, timeout
    )


def _run_child(
    module: str,
    target: Target,
    folder: pathlib.Path,
    request: dict[str, Any],
    environment: dict[str, str],
    timeout: float | None,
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
    try:
        run = subprocess.run(
            [sys.executable, "-m", module, str(folder / "request.json")],
            env={**os.environ, **environment, "PYTHONPATH": path},
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as expired:
        raise CompileStopped(
            target, f"the process ran past the timeout of {expired.timeout:g} s"
        ) from expired
    if not result_path.exists():
        raise CompileStopped(target, _stop_reason(run))
    result = json.loads(result_path.read_text())
    if "load_error" in result:
        raise ValueError(f"{target}: {result['load_error']}")
    return result


def _stop_reason(run: subprocess.CompletedProcess[str]) -> str:
    # libtpu prints its start banner and a stack trace around the one line that names the fault.
    fatal = FATAL_LOG.search(run.stderr)
    if fatal:
        return f"{LIBTPU_ABORT}{fatal.group(1).strip()}"
    errors = PYTHON_ERROR.findall(run.stderr)
    if errors:
        return errors[-1].strip()
    if run.returncode == -signal.SIGKILL:
        return "the process was killed (SIGKILL), as the system does when memory runs out"
    if run.returncode < 0:
        return f"the process ended on the signal {signal.Signals(-run.returncode).name}"
    return f"the process ended with the exit code {run.returncode}"
