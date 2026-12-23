import argparse
import dataclasses
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable

import numpy as np

from lanescope import demos, kernel_names
from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, DriverError, version_text
from lanescope.cuda.install_extras import CUDA_13, install_command, tools_install_command
from lanescope.cuda.nvrtc import CompileError
from lanescope.cuda.toolchain import Toolchain, cache_folder, find_toolchain
from lanescope.model.counters import count_instructions
from lanescope.recorder import capture
from lanescope.recorder.build import REFUSED_COMPILER, BuildError, build_recorder
from lanescope.trace import Trace

OK, MISSING, WARNING = "ok", "missing", "warning"
MIN_PYTHON = (3, 11)
# The driver API numbers GPUs from 0. The check stops at the first number it cannot open.
MAX_GPUS = 16
STEPS = ("record", "time", "validate", "gui")
# The CUDA tools whose versions doctor compares with the driver and with each other.
VERSIONED_TOOLS = ("NVRTC", "nvcc", "Compute Sanitizer", "CUDA headers")
NVCC_RELEASE = re.compile(r"release (\d+)\.(\d+)")
RUNTIME_VERSION = re.compile(r"#define\s+CUDART_VERSION\s+(\d+)")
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


def cuda_tool_versions(tools: Toolchain) -> dict[str, tuple[int, int]]:
    """Return the CUDA version of NVRTC, nvcc, the Compute Sanitizer, and the CUDA headers.

    A tool that is missing or gives no version is left out.
    """
    versions = dict(
        zip(
            VERSIONED_TOOLS,
            (
                _nvrtc_version(tools),
                _nvcc_version(tools),
                _sanitizer_version(tools),
                _headers_version(tools),
            ),
            strict=True,
        )
    )
    return {name: version for name, version in versions.items() if version is not None}


def _nvrtc_version(tools: Toolchain) -> tuple[int, int] | None:
    if tools.nvrtc is None:
        return None
    try:
        return nvrtc.version(tools.nvrtc)
    except (OSError, CompileError):
        return None


def _nvcc_version(tools: Toolchain) -> tuple[int, int] | None:
    if tools.nvcc is None:
        return None
    try:
        result = subprocess.run(
            [str(tools.nvcc), "--version"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = NVCC_RELEASE.search(result.stdout)
    return (int(found[1]), int(found[2])) if found else None


def _sanitizer_version(tools: Toolchain) -> tuple[int, int] | None:
    # The tool itself names its own release, such as 2026.4.0; its folder names the CUDA one.
    if tools.sanitizer_lib is None:
        return None
    try:
        text = (tools.sanitizer_lib / "docs" / "VERSION").read_text().strip()
    except OSError:
        return None
    found = re.fullmatch(r"(\d+)\.(\d+)(\.\d+)*", text)
    return (int(found[1]), int(found[2])) if found else None


def _headers_version(tools: Toolchain) -> tuple[int, int] | None:
    if tools.cuda_include is None:
        return None
    try:
        text = (tools.cuda_include / "cuda_runtime_api.h").read_text(errors="replace")
    except OSError:
        return None
    found = RUNTIME_VERSION.search(text)
    if found is None:
        return None
    number = int(found[1])
    return number // 1000, number % 1000 // 10


def environment_checks(
    tools: Toolchain, driver: DriverFacts, tool_versions: dict[str, tuple[int, int]]
) -> list[Check]:
    """Return one check per item that recording, timing, validating, and the GUI need."""
    cuda_fix = tools_install_command(driver.version)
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
    elif tools.nvcc is not None and (error := nvcc_error(tools)) is not None:
        checks.append(_failed_nvcc(tools, error, cuda_fix))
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
        _versions_check(driver.version, tool_versions),
    ]
    if len(set(tool_versions.values())) > 1:
        checks.append(_mixed_versions_check(tool_versions))
    checks += [
        _path_check("Nsight Compute", tools.ncu, MISSING, "lanescope get-ncu"),
        _module_check("MCP SDK", "mcp", WARNING, install_command("mcp")),
    ]
    return checks


def nvcc_error(tools: Toolchain) -> str | None:
    """Compile an empty kernel with nvcc and return its error, such as a refused host compiler."""
    assert tools.nvcc
    with tempfile.TemporaryDirectory(prefix="lanescope-nvcc-") as folder:
        source = pathlib.Path(folder) / "empty.cu"
        source.write_text("__global__ void empty() {}\n")
        command = [
            str(tools.nvcc),
            "--fatbin",
            "-o",
            str(source.with_suffix(".fatbin")),
            str(source),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, check=False, timeout=120
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return str(error)
    if result.returncode == 0:
        return None
    return result.stderr or result.stdout or f"exit status {result.returncode}"


def _failed_nvcc(tools: Toolchain, error: str, cuda_fix: str) -> Check:
    refused = REFUSED_COMPILER.search(error)
    if refused is None:
        lines = [line.strip() for line in error.splitlines() if line.strip()]
        first = next((line for line in lines if "error" in line.lower()), lines[0] if lines else "")
        return Check("nvcc", MISSING, f"{tools.nvcc} fails on an empty kernel: {first}", cuda_fix)
    # The words after the error name the versions that nvcc supports.
    detail = re.split(r"!| The nvcc flag", error[refused.end() :], maxsplit=1)[0].strip(" .")
    found = f"{tools.nvcc} refuses the host compiler" + (f", {detail}" if detail else "")
    fix = "set CUDA_HOME to a newer CUDA toolkit"
    if tools.nvrtc is not None and tools.ptxas is not None:
        return Check(
            "nvcc", WARNING, f"{found}, and NVRTC with ptxas builds the recorder in its place", fix
        )
    return Check(
        "nvcc",
        MISSING,
        found,
        f"{fix}, or NVCC_APPEND_FLAGS=-allow-unsupported-compiler to try the compiler anyway",
    )


def ready_steps(checks: list[Check]) -> dict[str, bool]:
    """Return which of record, time, validate, and gui the checks allow."""
    state = {check.item: check.state for check in checks}

    def present(*items: str) -> bool:
        return all(state.get(item) in (OK, WARNING) for item in items)

    gpu = state.get("NVIDIA driver") == OK and "GPU 0" in state
    base = present("Python", "NumPy")
    # The state of nvcc covers NVRTC with ptxas, which build the recorder in its place.
    record = (
        base
        and gpu
        and present(
            "g++", "nvcc", "Compute Sanitizer library", "Compute Sanitizer headers",
            "CUDA headers",
        )
    )  # fmt: skip
    newer_tools = state.get("CUDA tools for the driver") == MISSING
    return {
        "record": record,
        "time": base and gpu and present("g++", "CUPTI", "CUDA headers", "CRT headers"),
        "validate": record and not newer_tools and present("NVRTC", "Nsight Compute"),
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
    checks = environment_checks(tools, read_driver(), cuda_tool_versions(tools))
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


def _versions_check(driver_version: int | None, versions: dict[str, tuple[int, int]]) -> Check:
    """Return whether the CUDA tools suit the driver: not newer, and of CUDA 13 for its driver."""
    item = "CUDA tools for the driver"
    if driver_version is None or not versions:
        return Check(item, WARNING, "not checked without the driver and the CUDA tools")
    driver = f"driver of CUDA {version_text(driver_version)}"
    newest, oldest = max(versions.values()), min(versions.values())
    if _version_number(newest) > driver_version:
        newer = [name for name, version in versions.items() if version == newest]
        return Check(
            item,
            MISSING,
            f"{_listed(newer)} of CUDA {_version(newest)}, newer than the {driver}",
            f"update the NVIDIA driver, or run {tools_install_command(driver_version)} and set "
            "LANESCOPE_USE_WHEELS=1 to use the CUDA wheels",
        )
    span = _version(oldest) if oldest == newest else f"{_version(oldest)} to {_version(newest)}"
    found = f"tools of CUDA {span}, {driver}"
    if driver_version >= CUDA_13 and oldest[0] < 13:
        return Check(item, WARNING, found, tools_install_command(driver_version))
    return Check(item, OK, found)


def _mixed_versions_check(versions: dict[str, tuple[int, int]]) -> Check:
    """Return the warning that the CUDA tools come from several versions of CUDA."""
    groups = [
        f"{_listed([name for name, found in versions.items() if found == version])} of CUDA "
        f"{_version(version)}"
        for version in sorted(set(versions.values()))
    ]
    return Check(
        "CUDA tool versions",
        WARNING,
        f"{', '.join(groups)}; nvcc may refuse the headers of another version",
        "install the CUDA tools of one version",
    )


def _version(version: tuple[int, int]) -> str:
    return f"{version[0]}.{version[1]}"


def _version_number(version: tuple[int, int]) -> int:
    """Return a version in the numbering of the driver, such as 13050 for CUDA 13.5."""
    return version[0] * 1000 + version[1] * 10
