import argparse
import dataclasses
import importlib.metadata
import importlib.util
import json
import pathlib
import sys
import tempfile
import tomllib
import urllib.parse
from collections.abc import Callable

import numpy as np

import lanescope
from lanescope import demos, kernel_names
from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, DriverError, version_text
from lanescope.cuda.nvrtc import CompileError
from lanescope.cuda.toolchain import Toolchain, cache_folder, find_toolchain
from lanescope.model.counters import count_instructions
from lanescope.recorder import capture
from lanescope.recorder.build import BuildError, build_recorder
from lanescope.trace import Trace

OK, MISSING, WARNING = "ok", "missing", "warning"
MIN_PYTHON = (3, 11)
# The driver API numbers GPUs from 0. The check stops at the first number it cannot open.
MAX_GPUS = 16
# A driver of this CUDA version or later takes the CUDA 13 tools of the gpu-cuda13 extra.
CUDA_13 = 13000
STEPS = ("record", "time", "validate", "gui")
REPOSITORY = "https://github.com/aalramadan/LaneScope.git"
# The demo program launches the transpose of the demo trace once, on a 64 by 64 matrix.
DEMO_SIZE = 64
DEMO_PROGRAM = f"""
import ctypes

from lanescope import demos
from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import find_toolchain

driver = Driver()
source = 'extern "C" ' + "\\n".join(demos.TRANSPOSE_SOURCE)
options = [f"--gpu-architecture={{driver.arch()}}", "--generate-line-info"]
program = nvrtc.compile_cuda(source, "transpose.cu", options, find_toolchain().nvrtc)
kernel = driver.function(driver.load(program.cubin), "transpose")
size = {DEMO_SIZE} * {DEMO_SIZE} * demos.FLOAT_BYTES
out, matrix = driver.alloc(size), driver.alloc(size)
driver.upload(matrix, bytes(size))
blocks = {DEMO_SIZE} // demos.TILE
arguments = [ctypes.c_uint64(out), ctypes.c_uint64(matrix), ctypes.c_int({DEMO_SIZE})]
driver.launch(kernel, (blocks, blocks, 1), (demos.TILE, demos.BLOCK_ROWS, 1), arguments)
driver.free(out)
driver.free(matrix)
driver.close()
"""


@dataclasses.dataclass(frozen=True)
class Check:
    """One item of the check: its state, what it found, and the command that fixes a gap."""

    item: str
    state: str
    found: str
    fix: str = ""


@dataclasses.dataclass(frozen=True)
class Gpu:
    """A GPU that the driver lists, with its compute capability, such as 12.0."""

    index: int
    name: str
    capability: str


@dataclasses.dataclass(frozen=True)
class DriverFacts:
    """The CUDA version of the driver and its GPUs, or the reason it could not load."""

    version: int | None
    gpus: tuple[Gpu, ...]
    error: str = ""


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare doctor."""
    doctor = commands.add_parser(
        "doctor",
        help="check whether this machine can record, time, and validate, and how to fix it",
    )
    doctor.add_argument(
        "--record",
        action="store_true",
        help="also record the demo transpose on the GPU and check its launch",
    )
    doctor.add_argument("--json", action="store_true", help="print JSON for tools and agents")
    doctor.set_defaults(run=_doctor)


def read_driver(
    open_driver: Callable[[int], Driver] = lambda index: Driver(device=index),
) -> DriverFacts:
    """Return the CUDA version of the driver and each GPU it lists, without failing on no GPU."""
    gpus = []
    version = None
    for index in range(MAX_GPUS):
        try:
            driver = open_driver(index)
        except DriverError as error:
            return DriverFacts(version, tuple(gpus), "" if gpus else str(error))
        try:
            version = driver.version()
            gpus.append(Gpu(index, driver.name(), capability(driver.arch())))
        except DriverError as error:
            return DriverFacts(version, tuple(gpus), str(error))
        finally:
            driver.close()
    return DriverFacts(version, tuple(gpus))


def capability(arch: str) -> str:
    """Return the compute capability of an architecture name, such as 12.0 for sm_120."""
    number = arch.removeprefix("sm_")
    return f"{number[:-1]}.{number[-1:]}"


def cuda_tools_version(tools: Toolchain) -> tuple[int, int] | None:
    """Return the CUDA version of the tools, read from NVRTC, or None without NVRTC."""
    if tools.nvrtc is None:
        return None
    try:
        return nvrtc.version(tools.nvrtc)
    except (OSError, CompileError):
        return None


def install_command(extra: str) -> str:
    """Return the pip command that adds an extra of pyproject.toml, such as gpu, to this install.

    A clone that holds this package installs from its folder, written as . when the command
    runs there, and keeps an editable install editable. An install from an address names
    that address, and any other the repository.
    """
    clone = _clone_folder()
    origin = _install_origin()
    if clone is not None:
        editable = origin is not None and origin[0] == clone and origin[1]
        where = "." if clone == pathlib.Path.cwd().resolve() else str(clone)
        return f'pip install {"-e " if editable else ""}"{where}[{extra}]"'
    if origin is not None and isinstance(origin[0], pathlib.Path):
        return f'pip install "{origin[0]}[{extra}]"'
    source = origin[0] if origin is not None else f"git+{REPOSITORY}"
    return f'pip install "lanescope[{extra}] @ {source}"'


def _clone_folder() -> pathlib.Path | None:
    """Return the folder of the clone whose src/ holds this package, or None for an install."""
    root = pathlib.Path(lanescope.__file__).resolve().parents[2]
    try:
        project = tomllib.loads((root / "pyproject.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return root if project.get("project", {}).get("name") == "lanescope" else None


def _install_origin() -> tuple[pathlib.Path | str, bool] | None:
    """Return the folder or the address that pip installed LaneScope from, and whether the
    install is editable, or None when pip kept no record of it."""
    try:
        record = importlib.metadata.distribution("lanescope").read_text("direct_url.json")
        found = json.loads(record or "null")
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None
    if not isinstance(found, dict) or not isinstance(found.get("url"), str):
        return None
    url = found["url"]
    if isinstance(found.get("vcs_info"), dict):
        return f"{found['vcs_info'].get('vcs', 'git')}+{url}", False
    if url.startswith("file://") and isinstance(found.get("dir_info"), dict):
        folder = pathlib.Path(urllib.parse.unquote(urllib.parse.urlparse(url).path))
        return folder.resolve(), bool(found["dir_info"].get("editable"))
    return url, False


def environment_checks(
    tools: Toolchain, driver: DriverFacts, tools_version: tuple[int, int] | None
) -> list[Check]:
    """Return one check per item that recording, timing, validating, and the GUI need."""
    extra = "gpu-cuda13" if (driver.version or 0) >= CUDA_13 else "gpu"
    cuda_fix = install_command(extra)
    python = ".".join(map(str, sys.version_info[:3]))
    checks = [
        Check("Python", OK, python)
        if sys.version_info >= MIN_PYTHON
        else Check("Python", MISSING, python, "install Python 3.11 or later"),
        Check("NumPy", OK, np.__version__),
        _path_check("g++", tools.compiler, MISSING, "sudo apt install g++"),
        _path_check(
            "C++ demangler", kernel_names.demangler(tools), WARNING, "sudo apt install binutils"
        ),
    ]
    if driver.version is None:
        checks.append(
            Check(
                "NVIDIA driver",
                MISSING,
                driver.error,
                "install the NVIDIA driver, which on WSL2 is the Windows driver",
            )
        )
    else:
        checks.append(Check("NVIDIA driver", OK, f"CUDA {version_text(driver.version)}"))
    checks += [
        Check(f"GPU {gpu.index}", OK, f"{gpu.name}, compute capability {gpu.capability}")
        for gpu in driver.gpus
    ]
    if tools.nvcc is None and tools.nvrtc is not None and tools.ptxas is not None:
        checks.append(
            Check("nvcc", OK, "not found, and NVRTC with ptxas builds the recorder in its place")
        )
    else:
        checks.append(_path_check("nvcc", tools.nvcc, MISSING, cuda_fix))
    checks += [
        _path_check("ptxas", tools.ptxas, MISSING, cuda_fix),
        _path_check("NVRTC", tools.nvrtc, MISSING, cuda_fix),
        _path_check("Compute Sanitizer library", tools.sanitizer_lib, MISSING, cuda_fix),
        _path_check("Compute Sanitizer headers", tools.sanitizer_include, MISSING, cuda_fix),
        _path_check("CUDA headers", tools.cuda_include, MISSING, cuda_fix),
        _path_check("CUPTI", tools.cupti_lib if tools.cupti_include else None, MISSING, cuda_fix),
        _path_check("nvdisasm", tools.nvdisasm, WARNING, cuda_fix),
        _path_check("CRT headers", tools.crt_include, MISSING, cuda_fix),
        _versions_check(driver.version, tools_version),
        _path_check("Nsight Compute", tools.ncu, MISSING, "lanescope get-ncu"),
        _module_check("MCP SDK", "mcp", WARNING, install_command("mcp")),
    ]
    return checks


def ready_steps(checks: list[Check]) -> dict[str, bool]:
    """Return which of record, time, validate, and gui the checks allow."""
    state = {check.item: check.state for check in checks}

    def present(*items: str) -> bool:
        return all(state.get(item) in (OK, WARNING) for item in items)

    gpu = state.get("NVIDIA driver") == OK and "GPU 0" in state
    base = present("Python", "NumPy")
    record = (
        base
        and gpu
        and present(
            "g++", "nvcc", "ptxas", "NVRTC", "Compute Sanitizer library",
            "Compute Sanitizer headers", "CUDA headers",
        )
    )  # fmt: skip
    newer_tools = state.get("CUDA tools for the driver") == MISSING
    return {
        "record": record,
        "time": base and gpu and present("g++", "CUPTI", "CUDA headers", "CRT headers"),
        "validate": record and not newer_tools and present("Nsight Compute"),
        "gui": base,
    }


def record_demo(tools: Toolchain, folder: pathlib.Path) -> Check:
    """Record the demo transpose on the GPU and check that its launch has the counts of the demo."""
    try:
        driver = Driver()
        arch = driver.arch()
        driver.close()
        built = build_recorder(folder / "build", arch, tools, cache=cache_folder())
        script = folder / "demo_transpose.py"
        script.write_text(DEMO_PROGRAM)
        recording = folder / "record"
        status = capture.record_command([sys.executable, str(script)], built, recording)
        if status:
            return Check("recording", MISSING, f"the demo program ended with status {status}")
        paths = capture.import_recording(recording, tools.disassemblers)
    except (OSError, ValueError, DriverError, BuildError, CompileError) as error:
        return Check("recording", MISSING, str(error))
    if len(paths) != 1:
        return Check("recording", MISSING, f"{len(paths)} launches in place of the one of the demo")
    trace = Trace.load(paths[0])
    found = _shared_counts(trace)
    expected = _shared_counts(demos.transpose_trace(DEMO_SIZE // demos.TILE))
    kernel = trace.metadata.get("kernel")
    if kernel != "transpose" or found != expected:
        return Check(
            "recording",
            MISSING,
            f"kernel {kernel} with {found[0]:,} passes and {found[1]:,} extra, where the demo "
            f"has transpose with {expected[0]:,} and {expected[1]:,}",
        )
    return Check(
        "recording",
        OK,
        f"one launch of transpose with {found[0]:,} passes and {found[1]:,} extra, as expected",
    )


def _doctor(args: argparse.Namespace) -> int:
    tools = find_toolchain()
    checks = environment_checks(tools, read_driver(), cuda_tools_version(tools))
    ready = ready_steps(checks)
    if args.record:
        if ready["record"]:
            with tempfile.TemporaryDirectory(prefix="lanescope-doctor-") as folder:
                checks.append(record_demo(tools, pathlib.Path(folder)))
        else:
            checks.append(
                Check("recording", MISSING, "not tried, since a tool it needs is missing")
            )
        ready["record"] = checks[-1].state == OK
        ready["validate"] &= ready["record"]
    if args.json:
        print(
            json.dumps(
                {"checks": [dataclasses.asdict(check) for check in checks], "ready": ready},
                indent=2,
            )
        )
    else:
        width = max(len(check.item) for check in checks)
        for check in checks:
            fix = f" (fix: {check.fix})" if check.fix else ""
            print(f"{check.state:<8} {check.item:<{width}}  {check.found}{fix}")
        print(_ready_line(ready))
    return 0 if ready["record"] else 1


def _ready_line(ready: dict[str, bool]) -> str:
    """Return the line that says which steps this machine can run."""
    can = [step for step in STEPS if ready[step]]
    cannot = [step for step in STEPS if not ready[step]]
    parts = []
    if can:
        parts.append(f"This machine can run lanescope {_listed(can)}.")
    if cannot:
        parts.append(f"It cannot run lanescope {_listed(cannot)} until the gaps above are fixed.")
    return " ".join(parts)


def _listed(steps: list[str]) -> str:
    if len(steps) < 3:
        return " and ".join(steps)
    return f"{', '.join(steps[:-1])}, and {steps[-1]}"


def _shared_counts(trace: Trace) -> tuple[int, int]:
    counters = [counter for counter in count_instructions(trace) if counter.unit == "wavefronts"]
    return sum(c.achieved for c in counters), sum(c.excessive for c in counters)


def _path_check(item: str, path: pathlib.Path | None, gap: str, fix: str) -> Check:
    if path is None:
        return Check(item, gap, "not found", fix)
    return Check(item, OK, str(path))


def _module_check(item: str, module: str, gap: str, fix: str) -> Check:
    if importlib.util.find_spec(module) is None:
        return Check(item, gap, "not installed", fix)
    return Check(item, OK, "installed")


def _versions_check(driver_version: int | None, tools_version: tuple[int, int] | None) -> Check:
    """Return whether the CUDA tools suit the driver: not newer, and of CUDA 13 for its driver."""
    item = "CUDA tools for the driver"
    if driver_version is None or tools_version is None:
        return Check(item, WARNING, "not checked without the driver and NVRTC")
    major, minor = tools_version
    found = f"tools of CUDA {major}.{minor}, driver of CUDA {version_text(driver_version)}"
    if major * 1000 + minor * 10 > driver_version:
        return Check(
            item,
            MISSING,
            f"{found}, newer than the driver",
            "update the NVIDIA driver, or set LANESCOPE_USE_WHEELS=1 to use the CUDA wheels",
        )
    if driver_version >= CUDA_13 and major < 13:
        return Check(item, WARNING, found, install_command("gpu-cuda13"))
    return Check(item, OK, found)
