import json
import pathlib
import tomllib

import pytest

from lanescope.cli import main
from lanescope.commands import environment_check
from lanescope.cuda.driver import DriverError
from lanescope.cuda.toolchain import Toolchain

CLONE = pathlib.Path(__file__).resolve().parent.parent
GPU = environment_check.Gpu(0, "NVIDIA GeForce RTX 5070 Laptop GPU", "12.0")
CUDA_13_DRIVER = environment_check.DriverFacts(13020, (GPU,))
TOOLS_OF_CUDA_13_1 = (
    'pip install "cuda-toolkit[nvcc,crt,nvrtc,cudart,cupti,sanitizer]==13.1.*" '
    '"nvidia-cuda-nvdisasm>=13.0" "ncu-report>=2025.1"'
)
NO_DRIVER = environment_check.DriverFacts(None, (), "cannot load the CUDA driver libcuda.so.1")


def full_tools(tmp_path, **changes):
    """Return a toolchain whose every tool is a path under tmp_path, with the changes given."""
    found = {
        name: tmp_path / name
        for name in (
            "sanitizer_include", "sanitizer_lib", "cuda_include", "ptxas", "nvcc", "nvrtc", "ncu",
            "nvdisasm", "compiler", "cupti_include", "cupti_lib", "crt_include",
        )
    }  # fmt: skip
    return Toolchain(**(found | changes))


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """Replace the toolchain, the driver, and the version of the tools that doctor reads."""

    def install(tools=None, driver=CUDA_13_DRIVER, version=(13, 0)):
        monkeypatch.setattr(
            environment_check, "find_toolchain", lambda: tools or full_tools(tmp_path)
        )
        monkeypatch.setattr(environment_check, "read_driver", lambda: driver)
        versions = {name: version for name in environment_check.VERSIONED_TOOLS}
        if isinstance(version, dict):
            versions = version
        elif version is None:
            versions = {}
        monkeypatch.setattr(environment_check, "cuda_tool_versions", lambda found: versions)
        monkeypatch.setattr(environment_check, "nvcc_error", lambda found: None)

    return install


def lines_by_item(out):
    """Return the state and what each line of doctor found, by its item."""
    found = {}
    for line in out.splitlines()[:-1]:
        state, rest = line.split(maxsplit=1)
        for item in found_items(rest):
            found[item] = (state, rest.removeprefix(item).strip())
    return found


def found_items(rest):
    names = [
        "Python", "NumPy", "g++", "C++ demangler", "NVIDIA driver", "GPU 0", "nvcc", "ptxas",
        "NVRTC", "Compute Sanitizer library", "Compute Sanitizer headers", "CUDA headers",
        "CUPTI", "nvdisasm", "CRT headers", "CUDA tools for the driver", "CUDA tool versions",
        "Nsight Compute", "MCP SDK", "recording",
    ]  # fmt: skip
    return [name for name in names if rest.startswith(name + " ")]


def test_doctor_on_a_complete_machine_finds_every_tool_and_can_run_every_step(machine, capsys):
    machine()
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    lines = lines_by_item(out)
    assert lines["GPU 0"] == ("ok", "NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0")
    assert lines["NVIDIA driver"][1].endswith("CUDA 13.2")
    for item in ("ptxas", "NVRTC", "CUPTI", "CRT headers", "Nsight Compute", "g++"):
        assert lines[item][0] == "ok"
    assert lines["CUDA tools for the driver"][1].endswith("tools of CUDA 13.0, driver of CUDA 13.2")
    assert out.splitlines()[-1] == "This machine can run lanescope record, time, validate, and gui."


def test_doctor_without_a_driver_names_the_fix_and_exits_with_status_1(machine, capsys):
    machine(driver=NO_DRIVER, version=(12, 8))
    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    state, rest = lines_by_item(out)["NVIDIA driver"]
    assert state == "missing"
    assert rest.endswith(
        "cannot load the CUDA driver libcuda.so.1 (fix: install the NVIDIA driver, which on WSL2 "
        "is the Windows driver)"
    )
    assert "GPU 0" not in out
    assert out.splitlines()[-1] == (
        "This machine can run lanescope gui. It cannot run lanescope record, time, and validate "
        "until the gaps above are fixed."
    )


def test_doctor_names_get_ncu_for_validate_and_the_extra_for_missing_cuda_tools(
    machine, tmp_path, capsys, monkeypatch
):
    monkeypatch.chdir(CLONE)
    machine(tools=full_tools(tmp_path, ncu=None, cupti_lib=None, nvdisasm=None))
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    lines = lines_by_item(out)
    assert lines["Nsight Compute"] == ("missing", "not found (fix: lanescope get-ncu)")
    assert lines["CUPTI"][1].endswith('not found (fix: pip install ".[gpu-cuda13]")')
    assert lines["nvdisasm"][0] == "warning"
    assert out.splitlines()[-1] == (
        "This machine can run lanescope record and gui. It cannot run lanescope time and validate "
        "until the gaps above are fixed."
    )


REFUSAL = (
    "host_config.h:137:2: error: #error -- unsupported GNU version! gcc versions later than 15 "
    "are not supported! The nvcc flag '-allow-unsupported-compiler' can be used to override "
    "this version check"
)


def test_doctor_names_a_host_compiler_that_nvcc_refuses_and_records_through_nvrtc(
    machine, monkeypatch, capsys
):
    machine()
    monkeypatch.setattr(environment_check, "nvcc_error", lambda found: REFUSAL)
    assert main(["doctor"]) == 0
    state, found = lines_by_item(capsys.readouterr().out)["nvcc"]
    assert state == "warning"
    assert "refuses the host compiler, gcc versions later than 15 are not supported" in found
    assert "NVRTC with ptxas builds the recorder in its place" in found


def test_doctor_without_nvrtc_cannot_record_where_nvcc_refuses_the_host_compiler(
    machine, monkeypatch, tmp_path, capsys
):
    machine(full_tools(tmp_path, nvrtc=None))
    monkeypatch.setattr(environment_check, "nvcc_error", lambda found: REFUSAL)
    assert main(["doctor"]) == 1
    state, found = lines_by_item(capsys.readouterr().out)["nvcc"]
    assert state == "missing"
    assert "CUDA_HOME" in found


def test_doctor_records_with_nvcc_alone_and_validates_only_with_nvrtc(machine, tmp_path, capsys):
    machine(full_tools(tmp_path, nvrtc=None, ptxas=None))
    assert main(["doctor"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        "This machine can run lanescope record, time, and gui. It cannot run lanescope validate "
        "until the gaps above are fixed."
    )


def test_nvcc_error_is_none_for_an_nvcc_that_compiles_and_names_a_failure(tmp_path):
    nvcc = tmp_path / "nvcc"
    nvcc.write_text("#!/bin/sh\nexit 0\n")
    nvcc.chmod(0o755)
    assert environment_check.nvcc_error(full_tools(tmp_path, nvcc=nvcc)) is None
    nvcc.write_text("#!/bin/sh\necho 'error: #error -- unsupported GNU version!' >&2\nexit 1\n")
    assert "unsupported GNU version" in environment_check.nvcc_error(
        full_tools(tmp_path, nvcc=nvcc)
    )


def test_doctor_takes_nvrtc_with_ptxas_in_place_of_nvcc(machine, tmp_path, capsys):
    machine(tools=full_tools(tmp_path, nvcc=None))
    assert main(["doctor"]) == 0
    assert lines_by_item(capsys.readouterr().out)["nvcc"] == (
        "ok",
        "not found, and NVRTC with ptxas builds the recorder in its place",
    )


@pytest.mark.parametrize(
    ("driver_version", "tools_version", "state", "ending"),
    [
        (13020, (12, 8), "warning", '(fix: pip install ".[gpu-cuda13]")'),
        (13010, (12, 8), "warning", f"(fix: {TOOLS_OF_CUDA_13_1})"),
        (13010, (13, 2), "missing", "newer than the driver of CUDA 13.1 (fix: update the NVIDIA "
         f"driver, or run {TOOLS_OF_CUDA_13_1} and set LANESCOPE_USE_WHEELS=1 to use the CUDA "
         "wheels)"),
        (12080, (13, 0), "missing", "newer than the driver of CUDA 12.8 (fix: update the NVIDIA "
         'driver, or run pip install ".[gpu]" and set LANESCOPE_USE_WHEELS=1 to use the CUDA '
         "wheels)"),
        (12080, (12, 4), "ok", "tools of CUDA 12.4, driver of CUDA 12.8"),
    ],
)  # fmt: skip
def test_doctor_checks_that_the_cuda_tools_suit_the_driver(
    machine, capsys, monkeypatch, driver_version, tools_version, state, ending
):
    monkeypatch.chdir(CLONE)
    machine(driver=environment_check.DriverFacts(driver_version, (GPU,)), version=tools_version)
    main(["doctor"])
    out = capsys.readouterr().out
    assert lines_by_item(out)["CUDA tools for the driver"][0] == state
    assert lines_by_item(out)["CUDA tools for the driver"][1].endswith(ending)
    assert ("validate" in out.splitlines()[-1].split("cannot")[0]) == (state != "missing")


def test_doctor_json_gives_the_same_checks_and_the_steps_this_machine_can_run(
    machine, tmp_path, capsys
):
    machine(tools=full_tools(tmp_path, compiler=None))
    assert main(["doctor", "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    compiler = next(check for check in data["checks"] if check["item"] == "g++")
    assert compiler == {
        "item": "g++",
        "state": "missing",
        "found": "not found",
        "fix": "sudo apt install g++",
    }
    assert data["ready"] == {"record": False, "time": False, "validate": False, "gui": True}


def test_doctor_record_is_not_tried_without_the_tools_it_needs(machine, capsys):
    machine(driver=NO_DRIVER)
    assert main(["doctor", "--record"]) == 1
    state, rest = lines_by_item(capsys.readouterr().out)["recording"]
    assert state == "missing"
    assert rest.endswith("not tried, since a tool it needs is missing")


def test_doctor_record_reports_the_recording_of_the_demo(machine, monkeypatch, capsys):
    machine()
    found = environment_check.Check("recording", "ok", "one launch of transpose")
    monkeypatch.setattr(environment_check, "record_demo", lambda tools, folder: found)
    assert main(["doctor", "--record"]) == 0
    assert lines_by_item(capsys.readouterr().out)["recording"][0] == "ok"


class FakeDriver:
    """A driver of one GPU per index, with the calls that doctor makes."""

    def __init__(self, index):
        self.index = index
        self.closed = False

    def version(self):
        return 13010

    def name(self):
        return f"GPU number {self.index}"

    def arch(self):
        return ("sm_120", "sm_89")[self.index]

    def close(self):
        self.closed = True


def test_the_driver_lists_each_gpu_with_its_compute_capability_until_the_first_it_cannot_open():
    opened = []

    def open_driver(index):
        if index == 2:
            raise DriverError("invalid device ordinal")
        opened.append(FakeDriver(index))
        return opened[-1]

    facts = environment_check.read_driver(open_driver)
    assert facts == environment_check.DriverFacts(
        13010,
        (
            environment_check.Gpu(0, "GPU number 0", "12.0"),
            environment_check.Gpu(1, "GPU number 1", "8.9"),
        ),
    )
    assert all(driver.closed for driver in opened)


def test_a_machine_without_a_driver_gives_the_reason_and_no_gpu():
    def open_driver(index):
        raise DriverError("cannot load the CUDA driver")

    facts = environment_check.read_driver(open_driver)
    assert facts == environment_check.DriverFacts(None, (), "cannot load the CUDA driver")


def test_doctor_follows_get_ncu_in_the_help(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert out.index("get-ncu") < out.index("doctor") < out.index("gui")


def test_the_extras_that_doctor_names_exist_in_pyproject():
    extras = tomllib.loads((CLONE / "pyproject.toml").read_text())["project"]
    assert {"gpu", "gpu-cuda13", "mcp"} <= set(extras["optional-dependencies"])


def test_cuda_tool_versions_reads_nvcc_the_compute_sanitizer_and_the_cuda_headers(tmp_path):
    nvcc = tmp_path / "nvcc"
    nvcc.write_text(
        "#!/bin/sh\necho 'Cuda compilation tools, release 13.5, V13.5.79'\n", encoding="utf-8"
    )
    nvcc.chmod(0o755)
    sanitizer = tmp_path / "compute-sanitizer"
    (sanitizer / "docs").mkdir(parents=True)
    (sanitizer / "docs" / "VERSION").write_text("13.4\n")
    headers = tmp_path / "include"
    headers.mkdir()
    (headers / "cuda_runtime_api.h").write_text("#define CUDART_VERSION  13020\n")
    tools = full_tools(
        tmp_path, nvcc=nvcc, sanitizer_lib=sanitizer, cuda_include=headers, nvrtc=None
    )
    assert environment_check.cuda_tool_versions(tools) == {
        "nvcc": (13, 5),
        "Compute Sanitizer": (13, 4),
        "CUDA headers": (13, 2),
    }


def test_doctor_names_the_cuda_tool_that_is_newer_than_the_driver(machine, capsys):
    versions = {"NVRTC": (13, 2), "nvcc": (13, 5), "Compute Sanitizer": (13, 5)}
    machine(driver=environment_check.DriverFacts(13020, (GPU,)), version=versions)
    main(["doctor"])
    state, found = lines_by_item(capsys.readouterr().out)["CUDA tools for the driver"]
    assert state == "missing"
    assert found.startswith("nvcc and Compute Sanitizer of CUDA 13.5, newer than the driver")


def test_doctor_warns_about_cuda_tools_of_mixed_versions(machine, capsys):
    versions = {
        "NVRTC": (13, 2),
        "nvcc": (13, 5),
        "Compute Sanitizer": (13, 5),
        "CUDA headers": (13, 2),
    }
    machine(driver=environment_check.DriverFacts(13050, (GPU,)), version=versions)
    assert main(["doctor"]) == 0
    lines = lines_by_item(capsys.readouterr().out)
    assert lines["CUDA tools for the driver"][0] == "ok"
    state, found = lines["CUDA tool versions"]
    assert state == "warning"
    assert found.startswith(
        "NVRTC and CUDA headers of CUDA 13.2, nvcc and Compute Sanitizer of CUDA 13.5"
    )


def test_doctor_reports_no_version_line_for_cuda_tools_of_one_version(machine, capsys):
    machine()
    main(["doctor"])
    assert "CUDA tool versions" not in lines_by_item(capsys.readouterr().out)
