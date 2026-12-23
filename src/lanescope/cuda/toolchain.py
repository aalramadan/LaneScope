import dataclasses
import glob
import importlib.util
import os
import pathlib
import shutil
from collections.abc import Mapping, Sequence

from lanescope.cuda import install_extras
from lanescope.nsight.installer import cached_ncu

Path = pathlib.Path
CRT_HEADER = "crt/host_defines.h"


class ToolchainError(RuntimeError):
    """A tool that a step needs is missing."""


@dataclasses.dataclass(frozen=True)
class Toolchain:
    """Paths of the CUDA tools, with None for a tool that was not found."""

    sanitizer_include: Path | None
    sanitizer_lib: Path | None
    cuda_include: Path | None
    ptxas: Path | None
    nvcc: Path | None
    nvrtc: Path | None
    ncu: Path | None
    nvdisasm: Path | None
    compiler: Path | None
    disassemblers: tuple[Path, ...] = ()
    cupti_include: Path | None = None
    cupti_lib: Path | None = None
    # The folder of crt/host_defines.h, which the runtime headers of CUPTI include. The
    # wheels for CUDA 12 keep it with the compiler, apart from cuda.h.
    crt_include: Path | None = None
    # The CUDA toolkit that the tools come from, or None for the NVIDIA wheels.
    root: Path | None = None

    def require(self, *names: str) -> None:
        """Raise ToolchainError naming every listed tool that is missing.

        A missing C++ compiler gets a remedy of its own, since neither a CUDA
        toolkit nor the NVIDIA wheels bring one.
        """
        missing = [name for name in names if getattr(self, name) is None]
        cuda = [name for name in missing if name != "compiler"]
        problems = []
        if cuda:
            problems.append(
                f"missing CUDA tools: {', '.join(cuda)}. Install a CUDA toolkit, "
                f"or run {install_extras.gpu_install_command()} for every tool but ncu."
            )
        if self.root is not None and {"cupti_include", "cupti_lib"} & set(cuda):
            problems.append(
                f"The CUDA toolkit at {self.root} has no CUPTI in include/ or extras/CUPTI/, "
                "and the nvidia-cuda-cupti wheel is not installed."
            )
        if "compiler" in missing:
            problems.append(
                "C++ compiler not found, neither g++ nor the command that CXX names. "
                "Install g++ with: sudo apt install g++"
            )
        if problems:
            raise ToolchainError(" ".join(problems))


def find_toolchain(environ: Mapping[str, str] | None = None) -> Toolchain:
    """Return the tools of the first complete toolkit, or of the NVIDIA wheels.

    LANESCOPE_USE_WHEELS=1 takes the wheels even where a complete toolkit exists,
    such as a toolkit newer than the CUDA version of the driver.
    """
    env = os.environ if environ is None else environ
    path = env.get("PATH", "")
    roots = _toolkit_roots(env)
    cache = cache_folder(env)
    cached = cached_ncu(cache) if cache else None
    ncu = _first_file(
        ([cached] if cached else [])
        + [root / "bin" / "ncu" for root in roots]
        + _on_path("ncu", path)
        + [Path(p) for p in sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu"), reverse=True)]
    )
    disassemblers = tuple(
        dict.fromkeys(
            candidate
            for candidate in [d / "bin" / "nvdisasm" for d in _wheel_dirs("nvidia.cu13")]
            + [root / "bin" / "nvdisasm" for root in roots]
            + _on_path("nvdisasm", path)
            if candidate.is_file() and os.access(candidate, os.X_OK)
        )
    )
    nvdisasm = disassemblers[0] if disassemblers else None
    compiler = _first_file(_on_path(env.get("CXX", "g++"), path))
    use_wheels = env.get("LANESCOPE_USE_WHEELS") == "1"
    root = None if use_wheels else next((root for root in roots if _complete(root)), None)
    # The CUDA 13 wheels share one folder laid out like a toolkit.
    root = root or next((d for d in _wheel_dirs("nvidia.cu13") if _complete(d)), None)
    if root is not None:
        # A toolkit without CUPTI, such as one installed without its extras, takes the wheel.
        wheels = [*_wheel_dirs("nvidia.cu13"), *_wheel_dirs("nvidia.cuda_cupti")]
        cupti_include, cupti_lib = _cupti([root, root / "extras" / "CUPTI", *wheels])
        sanitizer_include, sanitizer_lib = _sanitizer(root)
        return Toolchain(
            sanitizer_include=sanitizer_include,
            sanitizer_lib=sanitizer_lib,
            cuda_include=root / "include",
            ptxas=_first_file([root / "bin" / "ptxas"]),
            nvcc=root / "bin" / "nvcc",
            nvrtc=_first_file(
                [
                    Path(p)
                    for lib in ("lib64", "lib")
                    for p in sorted(glob.glob(str(root / lib / "libnvrtc.so*")))
                ]
            ),
            ncu=ncu,
            nvdisasm=nvdisasm,
            compiler=compiler,
            disassemblers=disassemblers,
            cupti_include=cupti_include,
            cupti_lib=cupti_lib,
            crt_include=_first_dir([root / "include"], CRT_HEADER),
            root=root,
        )
    sanitizer = _wheel_dirs("nvidia.cuda_sanitizer_api")
    cupti_include, cupti_lib = _cupti(_wheel_dirs("nvidia.cuda_cupti"))
    return Toolchain(
        sanitizer_include=_first_dir(
            [d / "include" for d in sanitizer]
            + [d / "compute-sanitizer" / "include" for d in sanitizer],
            "sanitizer.h",
        ),
        sanitizer_lib=_first_dir(
            [d / "lib" for d in sanitizer] + [d / "compute-sanitizer" for d in sanitizer],
            "libsanitizer-public.so",
        ),
        cuda_include=_first_dir(
            [d / "include" for d in _wheel_dirs("nvidia.cuda_runtime")], "cuda.h"
        ),
        ptxas=_first_file([d / "bin" / "ptxas" for d in _wheel_dirs("nvidia.cuda_nvcc")]),
        nvcc=None,
        nvrtc=_first_file(
            [
                Path(p)
                for d in _wheel_dirs("nvidia.cuda_nvrtc")
                for p in sorted(glob.glob(str(d / "lib" / "libnvrtc.so.*")))
            ]
        ),
        ncu=ncu,
        nvdisasm=nvdisasm,
        compiler=compiler,
        disassemblers=disassemblers,
        cupti_include=cupti_include,
        cupti_lib=cupti_lib,
        crt_include=_first_dir(
            [d / "include" for d in _wheel_dirs("nvidia.cuda_nvcc")]
            + [d / "include" for d in _wheel_dirs("nvidia.cuda_runtime")],
            CRT_HEADER,
        ),
    )


def cache_folder(environ: Mapping[str, str] | None = None) -> Path | None:
    """Return the folder for downloads such as Nsight Compute.

    The folder is LANESCOPE_CACHE when set, and ~/.cache/lanescope otherwise.
    """
    env = os.environ if environ is None else environ
    if env.get("LANESCOPE_CACHE"):
        return Path(env["LANESCOPE_CACHE"])
    return Path(env["HOME"]) / ".cache" / "lanescope" if env.get("HOME") else None


def _complete(root: Path) -> bool:
    tools = all((root / part).is_file() for part in ("bin/nvcc", "include/cuda.h"))
    return tools and _sanitizer(root) != (None, None)


def _sanitizer(root: Path) -> tuple[Path | None, Path | None]:
    """Return the folders of the headers and of the library of the Compute Sanitizer."""
    # The wheels keep them in the folder of a toolkit since CUDA 13.4 only.
    for include, lib in (
        (root / "compute-sanitizer" / "include", root / "compute-sanitizer"),
        (root / "include", root / "lib"),
    ):
        if (include / "sanitizer.h").is_file() and (lib / "libsanitizer-public.so").is_file():
            return include, lib
    return None, None


def _cupti(folders: Sequence[Path]) -> tuple[Path | None, Path | None]:
    for folder in folders:
        libraries = [
            Path(p)
            for lib in ("lib64", "lib")
            for p in sorted(glob.glob(str(folder / lib / "libcupti.so*")))
        ]
        if (folder / "include" / "cupti.h").is_file() and libraries:
            return folder / "include", libraries[0]
    return None, None


def _toolkit_roots(env: Mapping[str, str]) -> list[Path]:
    names = [env.get("CUDA_HOME"), env.get("CUDA_PATH"), "/usr/local/cuda"]
    return [Path(name) for name in names if name]


def _wheel_dirs(package: str) -> list[Path]:
    try:
        spec = importlib.util.find_spec(package)
    except ModuleNotFoundError:
        return []
    if spec is None or not spec.submodule_search_locations:
        return []
    return [Path(location) for location in spec.submodule_search_locations]


def _on_path(name: str, path: str) -> list[Path]:
    found = shutil.which(name, path=path)
    return [Path(found)] if found else []


def _first_dir(candidates: Sequence[Path], marker: str) -> Path | None:
    return next((d for d in candidates if (d / marker).is_file()), None)


def _first_file(candidates: Sequence[Path]) -> Path | None:
    return next((f for f in candidates if f.is_file()), None)
