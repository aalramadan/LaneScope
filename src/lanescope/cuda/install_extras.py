import importlib.metadata
import json
import pathlib
import tomllib
import urllib.parse

import lanescope
from lanescope.cuda.driver import driver_version

# A driver of this CUDA version or later takes the CUDA 13 tools of the gpu-cuda13 extra.
CUDA_13 = 13000
REPOSITORY = "https://github.com/aalramadan/LaneScope.git"


def gpu_extra(version: int | None) -> str:
    """Return the extra whose CUDA tools suit a driver of this CUDA version, such as 13010."""
    return "gpu-cuda13" if (version or 0) >= CUDA_13 else "gpu"


def gpu_install_command() -> str:
    """Return the pip command that adds the CUDA tools that suit the driver of this machine."""
    return install_command(gpu_extra(driver_version()))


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
