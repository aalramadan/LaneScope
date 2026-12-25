import concurrent.futures
import contextlib
import dataclasses
import json
import os
import pathlib
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import typing
import warnings
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence

import numpy as np

from lanescope.cuda import install_extras, line_info
from lanescope.recorder.build import RecorderBuild
from lanescope.text_view import plural
from lanescope.trace import WARP_SIZE, WIDTHS, Kind, Space, Trace

RECORD_DTYPE = np.dtype(
    [
        ("pc", "<u8"),
        ("addr", "<u8", (WARP_SIZE,)),
        ("cta", "<u4"),
        ("warp", "<u4"),
        ("mask", "<u4"),
        ("width", "<u2"),
        ("space", "u1"),
        ("kind", "u1"),
    ]
)
LAUNCH_FORMAT = 1
LAUNCH_NAME = re.compile(r"launch-(\d+)\.json")
# The import of a launch holds about four times its records in memory, so the launches
# that import at once keep their records within this many bytes together.
IMPORT_BYTES = 1 << 29
IMPORT_THREADS = 8
# Past this many launches of at most PROCESS_BYTES of records each, the import runs in
# processes, since the interpreter lock holds threads back on the many small steps of a
# small launch. Large launches spend their time in NumPy and zlib, which threads share well.
PROCESS_LAUNCHES = 64
PROCESS_BYTES = 1 << 23
# A worker is a new interpreter that imports this package alone. A pool of multiprocessing
# would import the main script of the caller in each worker, which runs a script without a
# __main__ guard again.
IMPORT_WORKER = (sys.executable, "-m", "lanescope.recorder.import_worker")
# The source lines, the origins of inlined instructions, the counted opcodes, the loads of the
# compare-and-swap loops, and the bytes of each load, for each kernel of a module.
ModuleLines = tuple[
    dict[str, line_info.FunctionLines],
    dict[str, line_info.FunctionLines],
    dict[str, dict[int, str]],
    dict[str, dict[int, int]],
    dict[str, dict[int, int]],
]
TRACE_COLUMNS = tuple(field.name for field in dataclasses.fields(Trace) if field.name != "metadata")


class TraceFacts(typing.NamedTuple):
    """What the report of an import reads of each trace, a small part of its metadata."""

    listing: bool
    lines: bool
    records: int
    dropped: int
    grid: tuple[int, ...]
    skipped_widths: dict[int, int] = {}
    changed_sources: tuple[str, ...] = ()
    shape: tuple = ()
    crowded_out: bool = False


class ImportedTrace(typing.NamedTuple):
    """A trace that an import wrote, with the launch description that it came from."""

    trace: pathlib.Path
    launch: pathlib.Path
    facts: TraceFacts


# A saved trace, the module whose lines it took, and a warning about its launch.
SavedTrace = tuple[ImportedTrace | None, pathlib.Path | None, str]
# The files that a recording and its import write, which the next recording replaces.
RECORDING_FILE = re.compile(
    r"launch-\d+\.(json|bin)|module-\d+\.cubin|trace-\d+\.npz|recording\.json"
)
# Each process of a recording writes its launches, modules, and manifest into a folder of its own.
PROCESS_FOLDER = re.compile(r"process-(\d+)")
PROCESS_MANIFEST = "process.json"
MANIFEST = "recording.json"
# The counts of the manifest of a process, which the manifest of the recording sums.
MANIFEST_COUNTS = (
    "seen", "saved", "filtered", "outside_ctas", "beyond_limit", "memory_limit",
    "allocation_failed", "without_patches", "modules_without_patches", "graph_not_recorded",
)  # fmt: skip
# The facts of a launch that its trace keeps under the same names.
LAUNCH_FACTS = (
    "pid", "module", "cluster", "capacity", "static_shared_bytes", "max_dynamic_shared_bytes",
    "compiled_registers", "max_active_blocks", "exited", "threads", "device",
)  # fmt: skip
# The header and the counters of a launch in pinned memory, before its records.
BUFFER_BYTES = 72
# The most bytes of records that the buffers past the first size write for one process.
LARGER_RECORD_BYTES = 16 << 30
# Without the SASS of each kernel, a trace cannot tell ldmatrix, cp.async, or the kind of an
# atomic from a plain access.
WITHOUT_DISASSEMBLER = (
    "nvdisasm was not found, therefore the traces carry no source lines or SASS opcodes, and "
    "ldmatrix, cp.async, and compare-and-swap count as plain loads, stores, and atomics."
)
NO_DISASSEMBLER = f"{WITHOUT_DISASSEMBLER} lanescope doctor names the command that adds it."


def missing_disassembler_note() -> str:
    """Return the note on a recording without nvdisasm, with the pip command for the driver."""
    return f"{WITHOUT_DISASSEMBLER} Run {install_extras.gpu_install_command()} to add it."


def environment(
    build: RecorderBuild,
    out_dir: pathlib.Path,
    capacity: int = 1 << 18,
    ctas: tuple[int, int] = (0, 64),
    kernel: str = "",
    launches: int = 0,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the environment that loads the recorder into a child process.

    The loader splits LD_PRELOAD at spaces as well as colons. A library goes in by its
    path, which also reaches the processes of a program that replaces LD_LIBRARY_PATH,
    and a library whose path holds a space goes in by name. Their folders go on
    LD_LIBRARY_PATH, which splits only at colons and semicolons. A folder whose path
    holds either raises ValueError.
    """
    env = dict(os.environ if base is None else base)
    libraries = (build.library, build.sanitizer_library)
    folders = list(dict.fromkeys(str(library.parent.resolve()) for library in libraries))
    for folder in folders:
        if ":" in folder or ";" in folder:
            raise ValueError(
                f"the recorder cannot load a library from {folder}, since LD_LIBRARY_PATH "
                "splits paths at colons and semicolons. Use a folder whose path has neither."
            )
    search = ":".join(folders)
    env["LD_LIBRARY_PATH"] = (
        f"{search}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else search
    )
    preload = ":".join(
        library.name if " " in str(library.resolve()) else str(library.resolve())
        for library in libraries
    )
    env["LD_PRELOAD"] = f"{preload}:{env['LD_PRELOAD']}" if env.get("LD_PRELOAD") else preload
    env["LANESCOPE_OUT"] = str(out_dir)
    env["LANESCOPE_PATCHES"] = str(build.patches)
    env["LANESCOPE_CAPACITY"] = str(capacity)
    env["LANESCOPE_LARGEST_CAPACITY"] = str(largest_capacity())
    env["LANESCOPE_LARGER_BYTES"] = str(larger_record_bytes(out_dir))
    env["LANESCOPE_CTAS"] = f"{ctas[0]}:{ctas[1]}"
    if kernel:
        env["LANESCOPE_KERNEL"] = kernel
    if launches:
        env["LANESCOPE_LAUNCHES"] = str(launches)
    return env


def largest_capacity() -> int:
    """Return the most records per launch whose buffer takes at most half the memory of the host."""
    host = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return max(1, (host // 2 - BUFFER_BYTES) // RECORD_DTYPE.itemsize)


def larger_record_bytes(folder: pathlib.Path) -> int:
    """Return the most bytes that the larger buffers of a process write to the disk of a folder."""
    existing = next(path for path in (folder, *folder.parents) if path.exists())
    return min(LARGER_RECORD_BYTES, shutil.disk_usage(existing).free // 10)


def check_capacity(capacity: int) -> None:
    """Raise ValueError for a capacity whose record buffer the host cannot pin for one launch."""
    largest = largest_capacity()
    if capacity > largest:
        needed = BUFFER_BYTES + capacity * RECORD_DTYPE.itemsize
        host = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        raise ValueError(
            f"--capacity {capacity} needs {needed / 1e9:.1f} GB of pinned memory for each launch, "
            f"more than half of the {host / 1e9:.1f} GB of this machine. A capacity up to "
            f"{largest} fits, and --ctas records fewer CTAs."
        )


def record_command(
    command: Sequence[str], build: RecorderBuild, out_dir: pathlib.Path, **settings
) -> int:
    """Run a command under the recorder and return its exit status.

    The run first removes the launch files, modules, and traces of an earlier
    recording in the folder. The recorder numbers the launches of each run from 0,
    so a run with fewer launches would otherwise leave older ones behind.
    """
    check_capacity(settings.get("capacity", 1 << 18))
    out_dir.mkdir(parents=True, exist_ok=True)
    env = environment(build, out_dir, **settings)
    for path in out_dir.iterdir():
        if RECORDING_FILE.fullmatch(path.name) and path.is_file():
            path.unlink()
        elif PROCESS_FOLDER.fullmatch(path.name) and path.is_dir():
            shutil.rmtree(path)
    return subprocess.run(list(command), env=env, check=False).returncode


def launch_files(out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return the launch-<n>.json files of a recording, in launch order.

    A recording of version 1.2 or older keeps them in its folder. A newer one keeps those
    of each process in a folder of the process, and the processes follow in the order in
    which they started. Other names, such as launch-1.orig.json for a copy, hold no launch.
    """
    files = _numbered_launches(out_dir)
    for folder in process_folders(out_dir):
        files += _numbered_launches(folder)
    return files


def _numbered_launches(folder: pathlib.Path) -> list[pathlib.Path]:
    numbered = [
        (int(match.group(1)), path)
        for path in folder.glob("launch-*.json")
        if (match := LAUNCH_NAME.fullmatch(path.name))
    ]
    return [path for _, path in sorted(numbered)]


def process_folders(out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return the folders of the processes of a recording, in the order in which they started.

    A folder whose process left no manifest has no start time, and it follows the others.
    """
    if not out_dir.is_dir():
        return []
    found = []
    for path in out_dir.iterdir():
        if (match := PROCESS_FOLDER.fullmatch(path.name)) and path.is_dir():
            started = _process_manifest(path).get("started")
            known = isinstance(started, int) and not isinstance(started, bool)
            found.append((not known, started if known else 0, int(match.group(1)), path))
    return [path for *_, path in sorted(found, key=lambda item: item[:3])]


def seen_kernels(out_dir: pathlib.Path) -> list[str]:
    """Return the kernel names that recording.json lists, the first 100 of each process."""
    names = _json_object(out_dir / MANIFEST).get("kernels", [])
    return [name for name in names if isinstance(name, str)] if isinstance(names, list) else []


def _process_manifest(folder: pathlib.Path) -> dict:
    return _json_object(folder / PROCESS_MANIFEST)


def _json_object(path: pathlib.Path) -> dict:
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def recording_manifest(out_dir: pathlib.Path) -> dict | None:
    """Merge the manifests of the processes of a recording into recording.json and return it.

    The manifest sums the fates of the launches of every process. A recording without
    process folders, from version 1.2 or older, has none and gives None.
    """
    folders = process_folders(out_dir)
    processes = [_process_manifest(folder) for folder in folders]
    missing = [
        folder.name for folder, manifest in zip(folders, processes, strict=True) if not manifest
    ]
    if missing:
        warnings.warn(
            f"{', '.join(missing)} of {out_dir} {'holds' if len(missing) == 1 else 'hold'} no "
            f"{PROCESS_MANIFEST}, since the process ended before the recorder wrote one. The "
            "counts of recording.json leave such a process out, and the traces of its launches "
            "follow those of the other processes.",
            stacklevel=2,
        )
    processes = [manifest for manifest in processes if manifest]
    if not processes:
        return None
    first = processes[0]
    merged = {
        "format": 1,
        "processes": [
            {"pid": manifest.get("pid"), "ended": bool(manifest.get("ended"))}
            for manifest in processes
        ],
        "kernel": first.get("kernel", ""),
        "ctas": first.get("ctas"),
        "capacity": first.get("capacity"),
        "launch_limit": first.get("launch_limit", 0),
    }
    for key in MANIFEST_COUNTS:
        merged[key] = sum(int(manifest.get(key, 0)) for manifest in processes)
    merged["unfinished"] = [
        launch for manifest in processes for launch in manifest.get("unfinished", [])
    ]
    merged["kernels"] = sorted(
        {name for manifest in processes for name in manifest.get("kernels", [])}
    )
    staged = out_dir / f".{MANIFEST}.part"
    staged.write_text(json.dumps(merged, indent=1) + "\n")
    os.replace(staged, out_dir / MANIFEST)
    return merged


def load_launch(info_path: pathlib.Path) -> tuple[dict, np.ndarray]:
    """Return the launch description and its records, raising ValueError for a bad file."""
    return _launch_info(info_path), _launch_records(info_path)


def _launch_info(info_path: pathlib.Path) -> dict:
    try:
        info = json.loads(info_path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{info_path} is no launch description ({error})") from error
    if not isinstance(info, dict):
        raise ValueError(f"{info_path} is no launch description")
    if info.get("format") != LAUNCH_FORMAT:
        raise ValueError(f"{info_path} has launch format {info.get('format')!r}, expected 1")
    if info.get("record_bytes") != RECORD_DTYPE.itemsize:
        raise ValueError(f"{info_path} has {info.get('record_bytes')}-byte records, expected 280")
    for key, valid in LAUNCH_FIELDS.items():
        if key in info and not valid(info[key]):
            raise ValueError(
                f"{info_path} holds {key} {info[key]!r}, which is no {key} of a launch"
            )
    return info


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _sizes(value: object) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(_count(size) for size in value)


# The fields of a launch description that the import reads, with a check of each.
LAUNCH_FIELDS = {
    "kernel": lambda value: isinstance(value, str),
    "arch": lambda value: isinstance(value, str),
    "launch": _count,
    "module": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "function_pc": _count,
    "function_size": _count,
    "grid": _sizes,
    "block": _sizes,
    "cluster": _sizes,
    "records": _count,
    "dropped": _count,
    "capacity": _count,
    "pid": _count,
    "static_shared_bytes": _count,
    "max_dynamic_shared_bytes": _count,
    "compiled_registers": _count,
    "max_active_blocks": _count,
    "exited": _count,
    "threads": _count,
    "device": lambda value: isinstance(value, dict) and all(_count(v) for v in value.values()),
}


def _launch_records(info_path: pathlib.Path) -> np.ndarray:
    data = info_path.with_suffix(".bin").read_bytes()
    if len(data) % RECORD_DTYPE.itemsize:
        raise ValueError(f"{info_path.with_suffix('.bin')} ends inside a record")
    return np.frombuffer(data, dtype=RECORD_DTYPE)


def to_trace(info: dict, records: np.ndarray) -> Trace:
    """Return the trace of one launch, with the PCs inside the kernel relative to its start.

    A PC outside the kernel, such as one of a device function that the compiler kept out
    of line, stays absolute.
    """
    ran = records["mask"] != 0
    width = _moved_widths(records["width"])
    known = np.isin(width, WIDTHS)
    keep = ran & known
    kept = records if keep.all() else records[keep]
    base = int(info.get("function_pc", 0))
    end = base + int(info.get("function_size", 0)) if info.get("function_size") else 2**64
    inside = (kept["pc"] >= base) & (kept["pc"] < end)
    relative = base > 0 and (bool(inside.any()) or not len(kept))
    lanes = (kept["mask"][:, None] >> np.arange(WARP_SIZE, dtype=np.uint32)) & 1
    metadata = {
        "kernel": str(info.get("kernel", "")),
        "arch": str(info.get("arch", "")),
        "launch": int(info.get("launch", 0)),
        "grid": [int(v) for v in info.get("grid", [])],
        "block": [int(v) for v in info.get("block", [])],
        "records": int(info.get("records", len(records))),
        "dropped": int(info.get("dropped", 0)),
        "skipped": int(len(records) - len(kept)),
        "pc_base": base if relative else 0,
    }
    widths, counts = np.unique(records["width"][ran & ~known], return_counts=True)
    if widths.size:
        metadata["skipped_widths"] = {
            str(width): count for width, count in zip(widths.tolist(), counts.tolist(), strict=True)
        }
    metadata |= {key: info[key] for key in LAUNCH_FACTS if key in info}
    return Trace(
        pc=np.where(inside, kept["pc"] - np.uint64(base), kept["pc"]) if relative else kept["pc"],
        space=kept["space"],
        kind=kept["kind"],
        width=width if keep.all() else width[keep],
        mask=kept["mask"],
        cta=kept["cta"],
        warp=kept["warp"],
        # Inactive lanes may hold any value, so they are cleared for a stable trace.
        addr=np.where(lanes == 1, kept["addr"], np.uint64(0)),
        metadata=metadata,
    )


def _moved_widths(used: np.ndarray) -> np.ndarray:
    """Return the bytes that an access moves for a lane, given the bytes that the program uses.

    The Compute Sanitizer names 12 bytes for a load of a float4 whose last element nobody reads.
    """
    sizes = np.array(WIDTHS, dtype=used.dtype)
    place = np.searchsorted(sizes, used)
    partial = (used > 0) & (place < sizes.size)
    return np.where(partial, sizes[np.minimum(place, sizes.size - 1)], used)


def import_recording(
    out_dir: pathlib.Path, disassemblers: Sequence[pathlib.Path] = ()
) -> list[pathlib.Path]:
    """Write trace-<n>.npz into a recording for each of its launch files and return their paths."""
    return [imported.trace for imported in import_traces(out_dir, disassemblers)]


def import_traces(
    out_dir: pathlib.Path, disassemblers: Sequence[pathlib.Path] = ()
) -> list[ImportedTrace]:
    """Write trace-<n>.npz into a recording for each of its launch files and return their facts.

    The traces number the launches of all processes in turn. With nvdisasm among the
    disassemblers, each trace also maps its PCs to the source lines of its kernel. A
    damaged launch file gets a warning and no trace. The modules and large launches go
    through threads, since nvdisasm, NumPy, and the compression of a trace spend most of
    their time outside the interpreter lock, and many small launches go through processes.
    A launch with more records than the import holds at once runs alone.
    """
    recording_manifest(out_dir)
    launches = []
    for path, number in _trace_numbers(out_dir, launch_files(out_dir)):
        try:
            launches.append((path, number, _launch_info(path)))
        except (OSError, ValueError) as error:
            warnings.warn(f"{error}. The import leaves this launch out.", stacklevel=2)
    modules = _module_listings(launches, disassemblers)
    sizes = [_record_bytes(path) for path, _, _ in launches]
    small = [index for index, size in enumerate(sizes) if size <= PROCESS_BYTES]
    workers = min(IMPORT_THREADS, os.cpu_count() or 1)
    saved: list[SavedTrace | None] = [None] * len(launches)
    if len(small) > PROCESS_LAUNCHES and workers > 1:
        batches = [small[worker::workers] for worker in range(workers)]
        failure = _save_in_workers(out_dir, launches, modules, batches, saved)
        if failure:
            warnings.warn(
                f"{failure}. The import saved the traces of that worker in this process.",
                stacklevel=2,
            )
    left = [index for index, result in enumerate(saved) if result is None]
    memory = _ByteLimit(IMPORT_BYTES)

    def save_within_memory(index: int) -> SavedTrace:
        with memory.hold(sizes[index]):
            return save_trace(out_dir, launches[index], modules)

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for index, result in zip(left, pool.map(save_within_memory, left), strict=True):
            saved[index] = result
    done = [result for result in saved if result is not None]
    for _, _, problem in done:
        if problem:
            warnings.warn(problem, stacklevel=2)
    # A module that nvdisasm cannot read leaves the traces that would take its lines without them.
    for module in dict.fromkeys(module for _, module, _ in done if module is not None):
        if isinstance(failed := modules[module], ValueError):
            warnings.warn(
                f"{failed}. Its traces carry no source lines, and their shared memory counts take "
                "the plain rules of loads and stores, marked ~ in a summary. An nvdisasm of the "
                "CUDA version that built the module may read it: with the bin folder of that CUDA "
                f"toolkit on PATH, lanescope import {out_dir} reads the module again.",
                stacklevel=2,
            )
    imported = [trace for trace, _, _ in done if trace is not None]
    for problem in _shared_problems(imported):
        warnings.warn(problem, stacklevel=2)
    return imported


def _shared_problems(imported: Sequence[ImportedTrace]) -> list[str]:
    """Return one warning for each problem that many traces of an import may share."""
    problems = []
    skipped: Counter[int] = Counter()
    for _, _, facts in imported:
        skipped.update(facts.skipped_widths)
    if skipped:
        launches = sum(bool(facts.skipped_widths) for _, _, facts in imported)
        widths = " and ".join(str(width) for width in sorted(skipped))
        problems.append(
            f"{plural(skipped.total(), 'access')} of {widths} bytes in "
            f"{plural(launches, 'launch')} have no counting rule in LaneScope, which knows "
            f"widths of {', '.join(map(str, WIDTHS))} bytes. The traces leave them out, "
            "therefore their counts are low."
        )
    changed = sorted({file for _, _, facts in imported for file in facts.changed_sources})
    if changed:
        problems.append(
            f"{', '.join(changed)} changed after the recording, therefore the traces may show "
            "the wrong text and the wrong line for an instruction. Record the program again "
            "after a new build."
        )
    return problems


def launch_shape(metadata: Mapping) -> tuple:
    """Return the process, module, kernel, grid, and block that the recorder sizes buffers by."""
    return (
        metadata.get("pid"),
        metadata.get("module"),
        metadata.get("kernel"),
        tuple(metadata.get("grid") or ()),
        tuple(metadata.get("block") or ()),
    )


def recorded_elsewhere(launches: Sequence[tuple[tuple, int]]) -> list[bool]:
    """Return for each launch, given as its shape and its dropped accesses, whether it dropped
    accesses and another launch of its shape dropped none."""
    whole = {shape for shape, dropped in launches if not dropped}
    return [dropped > 0 and shape in whole for shape, dropped in launches]


def prune_launch_files(imported: Sequence[ImportedTrace]) -> int:
    """Remove the description and the records of each launch whose trace exists, and return
    the number of files removed."""
    removed = 0
    for trace, launch, _ in imported:
        if not trace.is_file():
            continue
        for path in (launch, launch.with_suffix(".bin")):
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def _save_in_workers(
    out_dir: pathlib.Path,
    launches: Sequence[tuple[pathlib.Path, int, dict]],
    modules: dict[pathlib.Path, ModuleLines | ValueError],
    batches: Sequence[Sequence[int]],
    saved: list[SavedTrace | None],
) -> str:
    """Save the launches of each batch in a worker process of its own, filling `saved`.

    Returns a description of the first worker that failed, whose launches stay None.
    """
    package = str(pathlib.Path(__file__).resolve().parents[2])
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [package, environment.get("PYTHONPATH", "")])
    )
    failure = ""
    with tempfile.TemporaryDirectory(prefix="lanescope-import-") as folder:
        running = []
        for number, batch in enumerate(batches):
            given = pathlib.Path(folder, f"batch-{number}.pickle")
            taken = pathlib.Path(folder, f"saved-{number}.pickle")
            with given.open("wb") as file:
                pickle.dump((out_dir, [launches[index] for index in batch], modules), file)
            worker = subprocess.Popen(
                [*IMPORT_WORKER, str(given), str(taken)],
                env=environment,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            running.append((worker, batch, taken))
        for worker, batch, taken in running:
            _, errors = worker.communicate()
            try:
                if worker.returncode != 0:
                    raise ValueError(errors.strip().splitlines()[-1:] or ["no message"])
                with taken.open("rb") as file:
                    results = pickle.load(file)
            except (OSError, ValueError, EOFError, pickle.UnpicklingError) as error:
                failure = failure or (
                    f"An import worker ended with status {worker.returncode} ({error})"
                )
                continue
            for index, result in zip(batch, results, strict=True):
                saved[index] = result
    return failure


def _trace_numbers(
    out_dir: pathlib.Path, paths: Sequence[pathlib.Path]
) -> list[tuple[pathlib.Path, int]]:
    """Pair each launch file with the number of its trace.

    A launch file at the top of the recording keeps its own number, and the launches of
    the processes follow in turn.
    """
    numbered = []
    following = 0
    for path in paths:
        if path.parent == out_dir:
            number = int(path.stem.split("-")[1])
        else:
            number = following
        following = max(following, number + 1)
        numbered.append((path, number))
    return numbered


class _ByteLimit:
    """Lets threads go on while the bytes that they hold fit a limit together, or one alone."""

    def __init__(self, limit: int):
        self.limit = limit
        self.held = 0
        self.changed = threading.Condition()

    @contextlib.contextmanager
    def hold(self, amount: int) -> Iterator[None]:
        with self.changed:
            self.changed.wait_for(lambda: not self.held or self.held + amount <= self.limit)
            self.held += amount
        try:
            yield
        finally:
            with self.changed:
                self.held -= amount
                self.changed.notify_all()


def _record_bytes(info_path: pathlib.Path) -> int:
    records = info_path.with_suffix(".bin")
    return records.stat().st_size if records.is_file() else 0


def _module_path(info_path: pathlib.Path, info: dict) -> pathlib.Path | None:
    """Return the module of a launch, which lies in the folder of its own process."""
    module = info.get("module")
    if not isinstance(module, int) or not info.get("function_pc"):
        return None
    path = info_path.parent / f"module-{module}.cubin"
    return path if path.is_file() else None


def _module_listings(
    launches: Sequence[tuple[pathlib.Path, int, dict]], disassemblers: Sequence[pathlib.Path]
) -> dict[pathlib.Path, ModuleLines | ValueError]:
    kernels: dict[pathlib.Path, set[str]] = {}
    for path, _, info in launches:
        if (module := _module_path(path, info)) is not None:
            kernels.setdefault(module, set()).add(str(info.get("kernel", "")))
    if not disassemblers or not kernels:
        return {}

    def listing(cubin: pathlib.Path) -> ModuleLines | ValueError:
        try:
            text = line_info.module_listing(disassemblers, cubin, kernels[cubin])
        except ValueError as error:
            return error
        return (
            line_info.parse_line_listing(text),
            line_info.origins(text),
            line_info.opcodes(text),
            line_info.spin_loads(text),
            line_info.load_widths(text),
        )

    with concurrent.futures.ThreadPoolExecutor(min(len(kernels), os.cpu_count() or 1)) as pool:
        return dict(zip(kernels, pool.map(listing, kernels), strict=True))


def _with_load_widths(trace: Trace, widths: dict[int, int]) -> Trace:
    """Return the trace with the width and the address of the opcode of each load.

    The Compute Sanitizer names the bytes that the program uses, from the first one on, such as
    8 bytes for a 16-byte load whose second half nobody reads.
    """
    if not widths:
        return trace
    offsets = np.array(sorted(widths), dtype=np.uint64)
    sizes = np.array([widths[offset] for offset in offsets.tolist()], dtype=trace.width.dtype)
    place = np.minimum(np.searchsorted(offsets, trace.pc), offsets.size - 1)
    rows = np.flatnonzero((offsets[place] == trace.pc) & (sizes[place] > trace.width))
    if not rows.size:
        return trace
    width, addr = trace.width.copy(), trace.addr.copy()
    width[rows] = sizes[place[rows]]
    addr[rows] &= ~(width[rows, None].astype(np.uint64) - np.uint64(1))
    return dataclasses.replace(trace, width=width, addr=addr)


def _with_spin_swaps(trace: Trace, loads: dict[int, int]) -> Trace:
    """Return the trace with a row of each ATOMS.CAST.SPIN after each row of its load.

    The Compute Sanitizer reports no such compare-and-swap, but the lanes of each run of
    its load run it next at the same addresses, as spin_loads finds.
    """
    swaps = {load: swap for swap, load in loads.items()}
    rows = np.flatnonzero(np.isin(trace.pc, list(swaps)) & (trace.space == Space.SHARED))
    if not rows.size:
        return trace
    added = {name: getattr(trace, name)[rows] for name in TRACE_COLUMNS}
    added["pc"] = np.array([swaps[pc] for pc in added["pc"].tolist()], dtype=np.uint64)
    added["kind"] = np.full(rows.size, Kind.ATOMIC)
    # A stable sort puts each added row right after the row of its load.
    order = np.argsort(np.concatenate([np.arange(len(trace)), rows]), kind="stable")
    columns = {
        name: np.concatenate([getattr(trace, name), added[name]])[order] for name in TRACE_COLUMNS
    }
    return Trace(**columns, metadata=trace.metadata)


def save_trace(
    out_dir: pathlib.Path,
    launch: tuple[pathlib.Path, int, dict],
    modules: dict[pathlib.Path, ModuleLines | ValueError],
) -> SavedTrace:
    """Save the trace of one launch and return its path, the module whose lines it takes, and
    a warning about the launch file, or no path for a launch file that it cannot read."""
    info_path, number, info = launch
    try:
        records = _launch_records(info_path)
    except (OSError, ValueError) as error:
        return None, None, f"{error}. The import leaves this launch out."
    problem = ""
    if len(records) < int(info.get("records", 0)):
        problem = (
            f"{info_path.with_suffix('.bin')} holds {len(records)} of the {info['records']} "
            "records that its launch description names. Its trace has these alone."
        )
    try:
        trace = to_trace(info, records)
    except (TypeError, ValueError) as error:
        return (
            None,
            None,
            f"{info_path} gives no trace ({error}). The import leaves this launch out.",
        )
    module = _module_path(info_path, info)
    listed = False
    if not (trace.metadata["pc_base"] and module in modules):
        module = None
    elif not isinstance(found := modules[module], ValueError):
        kernel = str(info.get("kernel", ""))
        lines, inlined, codes, spins, widths = found
        listed = kernel in codes
        # The recorder writes the module as the program loads it.
        recorded = module.stat().st_mtime
        data = line_info.metadata(lines.get(kernel, {}), inlined.get(kernel), recorded)
        if kernel_codes := codes.get(kernel):
            data["opcodes"] = {f"{offset:#x}": opcode for offset, opcode in kernel_codes.items()}
        trace = dataclasses.replace(trace, metadata=trace.metadata | data)
        trace = _with_load_widths(trace, widths.get(kernel, {}))
        trace = _with_spin_swaps(trace, spins.get(kernel, {}))
    trace = dataclasses.replace(trace, metadata=trace.metadata | {"listing": listed})
    path = out_dir / f"trace-{number}.npz"
    trace.save(path)
    return ImportedTrace(path, info_path, _facts(trace.metadata)), module, problem


def crowded_out(metadata: dict) -> bool:
    """Return whether the other kernels of its CUDA graph took the records that a launch lacks.

    These kernels share one buffer. Therefore, a larger capacity would not keep the records.
    """
    room = int(metadata.get("capacity", 0)) - int(metadata.get("records", 0))
    return int(metadata.get("dropped", 0)) > 0 and room > 0


def _facts(metadata: dict) -> TraceFacts:
    return TraceFacts(
        listing=bool(metadata["listing"]),
        lines=bool(metadata.get("lines")),
        records=metadata["records"],
        dropped=metadata["dropped"],
        grid=tuple(metadata["grid"]),
        skipped_widths={int(k): v for k, v in metadata.get("skipped_widths", {}).items()},
        changed_sources=tuple(metadata.get("changed_sources", ())),
        shape=launch_shape(metadata),
        crowded_out=crowded_out(metadata),
    )
