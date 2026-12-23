import pathlib
import tomllib

import pytest

from lanescope.cuda import install_extras, toolchain
from lanescope.recorder import capture

CLONE = pathlib.Path(__file__).resolve().parent.parent


def test_install_command_of_a_clone_installs_from_its_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(install_extras, "_install_origin", lambda: None)
    monkeypatch.chdir(CLONE)
    assert install_extras.install_command("gpu") == 'pip install ".[gpu]"'
    monkeypatch.chdir(tmp_path)
    assert install_extras.install_command("gpu") == f'pip install "{CLONE}[gpu]"'


def test_install_command_keeps_an_editable_install_of_the_clone_editable(monkeypatch):
    monkeypatch.setattr(install_extras, "_install_origin", lambda: (CLONE, True))
    monkeypatch.chdir(CLONE)
    assert install_extras.install_command("mcp") == 'pip install -e ".[mcp]"'


@pytest.mark.parametrize(
    ("origin", "command"),
    [
        (
            ("git+https://github.com/aalramadan/LaneScope", False),
            'pip install "lanescope[gpu] @ git+https://github.com/aalramadan/LaneScope"',
        ),
        ((pathlib.Path("/src/LaneScope"), False), 'pip install "/src/LaneScope[gpu]"'),
        (None, 'pip install "lanescope[gpu] @ git+https://github.com/aalramadan/LaneScope.git"'),
    ],
)
def test_install_command_of_an_installed_copy_names_where_it_came_from(
    monkeypatch, origin, command
):
    monkeypatch.setattr(install_extras, "_clone_folder", lambda: None)
    monkeypatch.setattr(install_extras, "_install_origin", lambda: origin)
    assert install_extras.install_command("gpu") == command


class IndexInstall:
    """The metadata of a copy from an index such as PyPI, for which pip records no address."""

    def read_text(self, name):
        return None


@pytest.mark.parametrize(
    ("pipx", "command"),
    [
        (False, 'pip install "lanescope[gpu]"'),
        (True, 'pipx install --force "lanescope[gpu]"'),
    ],
)
def test_a_copy_from_an_index_takes_its_extras_from_the_index(monkeypatch, pipx, command):
    monkeypatch.setattr(install_extras, "_clone_folder", lambda: None)
    monkeypatch.setattr(install_extras, "_in_pipx", lambda: pipx)
    monkeypatch.setattr(
        install_extras.importlib.metadata, "distribution", lambda name: IndexInstall()
    )
    assert install_extras.install_command("gpu") == command


@pytest.fixture
def from_git(monkeypatch):
    """Make the install commands name the repository, as for a copy that pip kept no record of."""
    monkeypatch.setattr(install_extras, "_clone_folder", lambda: None)
    monkeypatch.setattr(install_extras, "_install_origin", lambda: None)


GIT = "git+https://github.com/aalramadan/LaneScope.git"


@pytest.mark.parametrize(
    ("version", "extra"),
    [(13010, "gpu-cuda13"), (13000, "gpu-cuda13"), (12090, "gpu"), (None, "gpu")],
)
def test_the_gpu_extra_follows_the_cuda_version_of_the_driver(version, extra):
    assert install_extras.gpu_extra(version) == extra


@pytest.mark.parametrize(("version", "release"), [(13000, "13.0"), (13010, "13.1")])
def test_a_driver_before_the_release_of_gpu_cuda13_takes_the_tools_of_its_own_release(
    monkeypatch, version, release
):
    monkeypatch.setattr(install_extras, "driver_version", lambda: version)
    assert install_extras.gpu_install_command() == (
        f'pip install "cuda-toolkit[nvcc,crt,nvrtc,cudart,cupti,sanitizer]=={release}.*" '
        '"nvidia-cuda-nvdisasm>=13.0" "ncu-report>=2025.1"'
    )


def test_an_environment_of_pipx_gets_the_commands_of_pipx(monkeypatch, from_git, tmp_path):
    (tmp_path / "pipx_metadata.json").write_text("{}")
    monkeypatch.setattr(install_extras.sys, "prefix", str(tmp_path))
    assert install_extras.install_command("gpu-cuda13") == (
        f'pipx install --force "lanescope[gpu-cuda13] @ {GIT}"'
    )
    assert install_extras.tools_install_command(13010) == (
        'pipx inject lanescope "cuda-toolkit[nvcc,crt,nvrtc,cudart,cupti,sanitizer]==13.1.*" '
        '"nvidia-cuda-nvdisasm>=13.0" "ncu-report>=2025.1"'
    )


def test_the_release_of_gpu_cuda13_is_the_one_that_pyproject_pins():
    project = tomllib.loads((CLONE / "pyproject.toml").read_text())["project"]
    major, minor = (
        install_extras.GPU_CUDA13_RELEASE // 1000,
        install_extras.GPU_CUDA13_RELEASE % 1000 // 10,
    )
    pins = [
        line
        for line in project["optional-dependencies"]["gpu-cuda13"]
        if line.startswith("cuda-toolkit")
    ]
    assert [line.partition("==")[2] for line in pins] == [f"{major}.{minor}.*"]


def test_the_gpu_install_command_names_the_extra_of_the_local_driver(monkeypatch, from_git):
    monkeypatch.setattr(install_extras, "driver_version", lambda: 13020)
    assert install_extras.gpu_install_command() == f'pip install "lanescope[gpu-cuda13] @ {GIT}"'
    monkeypatch.setattr(install_extras, "driver_version", lambda: None)
    assert install_extras.gpu_install_command() == f'pip install "lanescope[gpu] @ {GIT}"'


def test_missing_cuda_tools_name_the_extra_of_the_local_driver(monkeypatch, from_git, tmp_path):
    monkeypatch.setattr(install_extras, "driver_version", lambda: 13020)
    tools = toolchain.Toolchain(
        sanitizer_include=tmp_path, sanitizer_lib=tmp_path, cuda_include=tmp_path, ptxas=None,
        nvcc=None, nvrtc=None, ncu=None, nvdisasm=None, compiler=tmp_path,
    )  # fmt: skip
    with pytest.raises(toolchain.ToolchainError) as error:
        tools.require("nvdisasm")
    assert f'or run pip install "lanescope[gpu-cuda13] @ {GIT}" for every tool' in str(error.value)


def test_a_recording_without_nvdisasm_names_the_extra_of_the_local_driver(monkeypatch, from_git):
    monkeypatch.setattr(install_extras, "driver_version", lambda: 13020)
    note = capture.missing_disassembler_note()
    assert note.startswith("nvdisasm was not found, therefore the traces carry no source lines")
    assert note.endswith(f'Run pip install "lanescope[gpu-cuda13] @ {GIT}" to add it.')
