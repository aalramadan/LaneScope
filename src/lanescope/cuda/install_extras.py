import importlib.metadata
import json
import pathlib
import sys
import tomllib
import urllib.parse

import lanescope
from lanescope.cuda.driver import driver_version

CUDA_13 = 13000
# The CUDA version of the tools that the gpu-cuda13 extra pins, too new for an older driver.
GPU_CUDA13_RELEASE = 13020
REPOSITORY = "https://github.com/aalramadan/LaneScope.git"


def gpu_extra(version: int | None) -> str:
    """Return the extra whose CUDA tools have the major version of a driver, such as 13010."""
    return "gpu-cuda13" if (version or 0) >= CUDA_13 else "gpu"


def gpu_install_command() -> str:
    """Return the pip command that adds the CUDA tools that suit the driver of this machine."""
    return tools_install_command(driver_version())


def tools_install_command(version: int | None) -> str:
    """Return the pip command that adds the CUDA tools that suit a driver of this CUDA version.

    A driver of CUDA 13 that is older than the tools of gpu-cuda13 takes those of its release.
    """
    if version is not None and CUDA_13 <= version < GPU_CUDA13_RELEASE:
        release = f"{version // 1000}.{version % 1000 // 10}"
        # nvdisasm has no wheel before CUDA 13.2 and runs without the driver.
        add = "pipx inject lanescope" if _in_pipx() else "pip install"
        return (
            f'{add} "cuda-toolkit[nvcc,crt,nvrtc,cudart,cupti,sanitizer]=={release}.*" '
            '"nvidia-cuda-nvdisasm>=13.0" "ncu-report>=2025.1"'
        )
    return install_command(gpu_extra(version))


def install_command(extra: str) -> str:
    """Return the pip command that adds an extra of pyproject.toml, such as gpu, to this install.

    A clone that holds this package installs from its folder, written as . when the command
    runs there, and keeps an editable install editable. An install from an address names
    that address, one from an index such as PyPI the package alone, and any other the
    repository. pipx replaces the environment that it made, where pip would install into
    another one.
    """
    clone = _clone_folder()
    origin = _install_origin()
    if clone is not None:
        editable = origin is not None and origin[0] == clone and origin[1]
        where = "." if clone == pathlib.Path.cwd().resolve() else str(clone)
        return f'pip install {"-e " if editable else ""}"{where}[{extra}]"'
    install = "pipx install --force" if _in_pipx() else "pip install"
    source = origin[0] if origin is not None else f"git+{REPOSITORY}"
    if source is None:
        return f'{install} "lanescope[{extra}]"'
    if isinstance(source, pathlib.Path):
        return f'{install} "{source}[{extra}]"'
    return f'{install} "lanescope[{extra}] @ {source}"'


def _in_pipx() -> bool:
    """Return whether pipx made the environment of this process."""
    return (pathlib.Path(sys.prefix) / "pipx_metadata.json").is_file()


def _clone_folder() -> pathlib.Path | None:
    """Return the folder of the clone whose src/ holds this package, or None for an install."""
    root = pathlib.Path(lanescope.__file__).resolve().parents[2]
    try:
        project = tomllib.loads((root / "pyproject.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return root if project.get("project", {}).get("name") == "lanescope" else None


def _install_origin() -> tuple[pathlib.Path | str | None, bool] | None:
    """Return the folder or the address that pip installed LaneScope from, and whether the
    install is editable, or None when LaneScope is not installed or its record is damaged.

    pip records every origin except an index, which comes back as (None, False).
    """
    try:
        record = importlib.metadata.distribution("lanescope").read_text("direct_url.json")
        if record is None:
            return None, False
        found = json.loads(record)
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
