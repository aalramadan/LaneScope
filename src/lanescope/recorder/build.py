import dataclasses
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence

from lanescope.cuda import nvrtc
from lanescope.cuda.toolchain import CRT_HEADER, Toolchain, find_toolchain

RECORDER_DIR = pathlib.Path(__file__).parent
LIBRARY_NAME = "liblanescope_recorder.so"
SANITIZER_LIBRARY = "libsanitizer-public.so"
# A change to one of these files makes a cached build stale. This file holds the options.
SOURCES = ("recorder.cpp", "record.h", "cubin.h", "launch_facts.h", "patches.cu", "build.py")
TIMER_LIBRARY = "liblanescope_kernel_timer.so"
TIMER_SOURCES = ("kernel_timer.cpp", "cubin.h", "build.py")
# The error of nvcc for a host compiler whose version it does not support, such as gcc 16.
REFUSED_COMPILER = re.compile(r"#error -- unsupported [\w .+]*?(version|compiler)!")
REFUSED_COMPILER_FIX = (
    "This nvcc does not support the version of the host compiler. Set CUDA_HOME to a newer "
    "CUDA toolkit, or set NVCC_APPEND_FLAGS=-allow-unsupported-compiler to try the compiler "
    "anyway."
)


class BuildError(RuntimeError):
    """A compiler step failed, with its output as the message."""


@dataclasses.dataclass(frozen=True)
class RecorderBuild:
    """Files that a recorded run loads."""

    library: pathlib.Path
    patches: pathlib.Path
    sanitizer_library: pathlib.Path


def check_arch(arch: str) -> str:
    """Return the compute capability digits of an architecture name such as sm_89."""
    match = re.fullmatch(r"sm_(\d{2,3})[af]?", arch)
    if match is None:
        raise ValueError(f"an architecture looks like sm_89, not {arch}")
    return match.group(1)


def build_recorder(
    out_dir: pathlib.Path,
    arch: str,
    tools: Toolchain | None = None,
    cache: pathlib.Path | None = None,
) -> RecorderBuild:
    """Build the recorder library and the patches for `arch` into `out_dir`.

    With a cache folder, the files of an earlier build from the same sources and tools for
    the same architecture are copied in place of a new compile, which takes a second or more.
    """
    number = check_arch(arch)
    tools = tools or find_toolchain()
    tools.require("sanitizer_include", "sanitizer_lib", "cuda_include", "compiler")
    assert tools.sanitizer_lib and tools.sanitizer_include and tools.cuda_include and tools.compiler
    out_dir.mkdir(parents=True, exist_ok=True)
    if cache is None:
        return _compile_recorder_files(out_dir, arch, number, tools)
    entry = cache / "recorder" / _build_key(arch, tools)
    try:
        patches = _build_cache_entry(entry, arch, number, tools)
        for path in entry.iterdir():
            # A new file in place of the old one spares a program that still maps the library.
            staged = out_dir / f".{path.name}.part"
            shutil.copy2(path, staged)
            os.replace(staged, out_dir / path.name)
    except (OSError, BuildError):
        # A cache that cannot serve the build, such as one on a full disk, leaves the
        # compile to out_dir, where a real compiler error shows again.
        return _compile_recorder_files(out_dir, arch, number, tools)
    library = out_dir / LIBRARY_NAME
    return RecorderBuild(library, out_dir / patches, tools.sanitizer_lib / SANITIZER_LIBRARY)


def build_kernel_timer(
    out_dir: pathlib.Path, tools: Toolchain | None = None, cache: pathlib.Path | None = None
) -> pathlib.Path:
    """Build the library that times every kernel launch through CUPTI and return its path.

    With a cache folder, a library from the same sources and tools is copied in place of a
    new compile, as for the recorder.
    """
    tools = tools or find_toolchain()
    tools.require("cupti_include", "cupti_lib", "cuda_include", "crt_include", "compiler")
    out_dir.mkdir(parents=True, exist_ok=True)
    library = out_dir / TIMER_LIBRARY
    if cache is None:
        return _compile_timer(library, tools)
    cached = cache / "recorder" / _timer_key(tools) / TIMER_LIBRARY
    try:
        if not (cached.is_file() and cached.stat().st_size > 0):
            cached.parent.mkdir(parents=True, exist_ok=True)
            # Each build compiles to a name of its own, so no timing loads half a library.
            _publish(_compile_timer(cached.with_name(f".{os.getpid()}.part"), tools), cached)
        staged = out_dir / f".{TIMER_LIBRARY}.part"
        shutil.copy2(cached, staged)
        os.replace(staged, library)
    except (OSError, BuildError):
        return _compile_timer(library, tools)
    return library


def _timer_key(tools: Toolchain) -> str:
    digest = hashlib.sha256(b"kernel timer")
    for name in TIMER_SOURCES:
        digest.update((RECORDER_DIR / name).read_bytes())
    assert tools.cupti_include and tools.cuda_include and tools.crt_include
    used = (
        tools.compiler, tools.cupti_lib, tools.cupti_include / "cupti.h",
        tools.cuda_include / "cuda.h", tools.crt_include / CRT_HEADER,
    )  # fmt: skip
    _add_files(digest, used)
    return digest.hexdigest()[:20]


def _publish(staged: pathlib.Path, path: pathlib.Path) -> None:
    try:
        descriptor = os.open(staged, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _compile_timer(library: pathlib.Path, tools: Toolchain) -> pathlib.Path:
    assert tools.cupti_include and tools.cupti_lib and tools.cuda_include and tools.compiler
    assert tools.crt_include
    _run([
        str(tools.compiler), "-std=c++17", "-O2", "-fPIC", "-shared",
        f"-I{RECORDER_DIR}", f"-I{tools.cupti_include}", f"-I{tools.cuda_include}",
        f"-I{tools.crt_include}", str(RECORDER_DIR / "kernel_timer.cpp"),
        str(tools.cupti_lib), f"-Wl,-rpath,{tools.cupti_lib.parent}",
        "-o", str(library),
    ])  # fmt: skip
    return library


def _build_key(arch: str, tools: Toolchain) -> str:
    digest = hashlib.sha256(arch.encode())
    for name in SOURCES:
        digest.update((RECORDER_DIR / name).read_bytes())
    assert tools.sanitizer_lib and tools.sanitizer_include and tools.cuda_include
    used = (
        tools.compiler, tools.nvcc, tools.nvrtc, tools.ptxas,
        tools.sanitizer_lib / SANITIZER_LIBRARY,
        tools.sanitizer_include / "sanitizer.h",
        tools.cuda_include / "cuda.h",
    )  # fmt: skip
    _add_files(digest, used)
    return digest.hexdigest()[:20]


def _add_files(digest, paths: Sequence[pathlib.Path | None]) -> None:
    for path in paths:
        if path is not None and path.exists():
            info = path.stat()
            digest.update(f"{path.resolve()} {info.st_size} {info.st_mtime_ns}".encode())


def _build_cache_entry(entry: pathlib.Path, arch: str, number: str, tools: Toolchain) -> str:
    """Build the cache entry unless it is complete, and return the name of its patches."""
    patches = _entry_patches(entry, arch)
    if patches is not None:
        return patches
    # An entry that a crash left empty or half written gets built again.
    shutil.rmtree(entry, ignore_errors=True)
    entry.parent.mkdir(parents=True, exist_ok=True)
    # The build takes the name of the entry only when complete and on disk, so no
    # recording sees half of one.
    staging = pathlib.Path(tempfile.mkdtemp(prefix=".build-", dir=entry.parent))
    try:
        built = _compile_recorder_files(staging, arch, number, tools)
        for path in (*staging.iterdir(), staging):
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        try:
            staging.rename(entry)
        except OSError:
            # Another recording filled the entry first.
            patches = _entry_patches(entry, arch)
            if patches is None:
                raise
            return patches
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return built.patches.name


def _entry_patches(entry: pathlib.Path, arch: str) -> str | None:
    """Return the name of the patches of a complete cache entry, or None."""
    if not _filled(entry / LIBRARY_NAME):
        return None
    # The patches come from nvcc, or from NVRTC where nvcc is missing or refuses the compiler.
    names = (f"patches-{arch}.fatbin", f"patches-{arch}.cubin")
    return next((name for name in names if _filled(entry / name)), None)


def _filled(path: pathlib.Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _compile_recorder_files(
    out_dir: pathlib.Path, arch: str, number: str, tools: Toolchain
) -> RecorderBuild:
    assert tools.sanitizer_lib and tools.sanitizer_include and tools.cuda_include and tools.compiler
    library = out_dir / LIBRARY_NAME
    _run([
        str(tools.compiler), "-std=c++17", "-O2", "-fPIC", "-shared",
        f"-I{RECORDER_DIR}", f"-I{tools.sanitizer_include}", f"-I{tools.cuda_include}",
        str(RECORDER_DIR / "recorder.cpp"),
        f"-L{tools.sanitizer_lib}", "-lsanitizer-public",
        f"-Wl,-rpath,{tools.sanitizer_lib}", "-ldl",
        "-o", str(library),
    ])  # fmt: skip
    patches = _build_patches(out_dir, arch, number, tools)
    return RecorderBuild(library, patches, tools.sanitizer_lib / SANITIZER_LIBRARY)


def _build_patches(out_dir: pathlib.Path, arch: str, number: str, tools: Toolchain) -> pathlib.Path:
    source = RECORDER_DIR / "patches.cu"
    if tools.nvcc is not None:
        patches = out_dir / f"patches-{arch}.fatbin"
        try:
            _run([
                str(tools.nvcc), "--fatbin", "--compile-as-tools-patch",
                f"-gencode=arch=compute_{number},code={arch}", f"-I{RECORDER_DIR}",
                "-o", str(patches), "-c", str(source),
            ])  # fmt: skip
            return patches
        except BuildError as error:
            if not (REFUSED_COMPILER.search(str(error)) and tools.nvrtc and tools.ptxas):
                raise
        # NVRTC compiles without a host compiler.
        print(
            f"lanescope: {tools.nvcc} refuses the host compiler. NVRTC with ptxas builds the "
            "patches of the recorder in its place.",
            file=sys.stderr,
        )
    patches = out_dir / f"patches-{arch}.cubin"
    tools.require("nvrtc", "ptxas")
    assert tools.nvrtc and tools.ptxas
    program = nvrtc.compile_cuda(
        source.read_text(),
        source.name,
        [
            f"--gpu-architecture=compute_{number}",
            "--relocatable-device-code=true",
            f"--include-path={RECORDER_DIR}",
            "-std=c++17",
        ],
        tools.nvrtc,
    )
    ptx = out_dir / f"patches-{arch}.ptx"
    ptx.write_bytes(program.ptx)
    # ptxas refuses --compile-only together with the tools-patch mode.
    _run(
        [
            str(tools.ptxas),
            f"-arch={arch}",
            "--compile-as-tools-patch",
            str(ptx),
            "-o",
            str(patches),
        ]
    )
    return patches


def _run(command: Sequence[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        output = result.stderr or result.stdout
        hint = f"\n{REFUSED_COMPILER_FIX}" if REFUSED_COMPILER.search(output) else ""
        raise BuildError(f"{command[0]} failed:\n{output}{hint}")
