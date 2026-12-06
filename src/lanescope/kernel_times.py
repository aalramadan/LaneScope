import dataclasses
import json
import os
import pathlib
import re
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

FILE_FORMAT = 1
RUN_FILE = "run.json"
TIMES_FILE = "kernel-times.json"
# The timer writes the times of each process to this path with its process id appended.
TIMES_VARIABLE = "LANESCOPE_KERNEL_TIMES"
INJECTION_VARIABLE = "CUDA_INJECTION64_PATH"
PROCESS_TIMES = "times"
PROCESS_FILE = re.compile(re.escape(PROCESS_TIMES) + r"\.\d+")
# A failed run quotes this many of the last lines of its error output.
QUOTED_LINES = 5
# The period of the kernel timer, kFlushPeriod, on which each process writes its times.
FLUSH_SECONDS = 0.1
# The counts of each launch configuration of a kernel besides its block size.
RESOURCE_COUNTS = ("static_shared_bytes", "dynamic_shared_bytes", "registers", "launches")


@dataclasses.dataclass(frozen=True)
class LaunchResources:
    """One launch configuration of a kernel, with the launches of a round that used it."""

    block: tuple[int, int, int]
    static_shared_bytes: int
    dynamic_shared_bytes: int
    registers: int
    launches: int


@dataclasses.dataclass(frozen=True)
class KernelTime:
    """The time of one kernel over the rounds of a timing.

    The times of kernels that share a name in several modules add up in one row, which
    `modules` counts. A file of version 1.2 or older gives no launch resources and one module.
    """

    name: str
    launches: int
    median_ns: float
    fastest_round_ns: int
    slowest_round_ns: int
    even_launches: bool
    launch_resources: tuple[LaunchResources, ...] = ()
    modules: int = 1


def write_stored_command(
    folder: pathlib.Path,
    command: Sequence[str],
    cwd: pathlib.Path | None = None,
    settings: dict | None = None,
) -> None:
    """Store the command of a folder and remove the kernel times of an earlier command.

    The settings of a recording, such as its --kernel, --ctas, and --capacity, join the command.
    """
    folder.mkdir(parents=True, exist_ok=True)
    run = {"format": FILE_FORMAT, "command": list(command), "cwd": str(cwd or pathlib.Path.cwd())}
    run |= settings or {}
    (folder / TIMES_FILE).unlink(missing_ok=True)
    _replace_json(folder / RUN_FILE, run)


def read_stored_command(folder: pathlib.Path) -> tuple[list[str], pathlib.Path]:
    """Return the stored command of a folder and the folder it runs in."""
    path = folder / RUN_FILE
    if not path.is_file():
        raise ValueError(
            f"{folder} holds no {RUN_FILE}. Record the program again with lanescope record, "
            f"or give it after --, such as lanescope time {folder} -- ./my_app"
        )
    try:
        run = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is no stored command ({error})") from error
    command = run.get("command") if isinstance(run, dict) else None
    if (
        not isinstance(run, dict)
        or run.get("format") != FILE_FORMAT
        or not isinstance(command, list)
        or not command
        or not all(isinstance(part, str) for part in command)
        or not isinstance(run.get("cwd"), str)
    ):
        raise ValueError(f"{path} is no stored command of format {FILE_FORMAT}")
    return command, pathlib.Path(run["cwd"])


def time_folders(
    folders: Sequence[pathlib.Path],
    timer: pathlib.Path,
    rounds: int,
    report: Callable[[int, pathlib.Path, float], None] | None = None,
    commands: Sequence[Sequence[str]] | None = None,
) -> list[dict]:
    """Run the stored command of each folder in turns, write the kernel times of each, and
    return them.

    Each round runs every folder once, in the given order. A drift of the GPU clock then
    hits every folder alike. A run that fails or leaves no times raises ValueError
    before any folder gets its times. Commands, one per folder, run in the current folder in
    place of the stored ones, and each folder stores its command with its times.
    """
    if commands is None:
        runs = [read_stored_command(folder) for folder in folders]
    else:
        runs = [(list(command), pathlib.Path.cwd()) for command in commands]
    seconds: list[list[float]] = [[] for _ in folders]
    measured: list[list[dict[str, dict]]] = [[] for _ in folders]
    untimed: list[list[int]] = [[] for _ in folders]
    unfinished: list[list[int]] = [[] for _ in folders]
    for round_index in range(rounds):
        for index, (folder, (command, cwd)) in enumerate(zip(folders, runs, strict=True)):
            run = _time_one_run(folder, command, cwd, timer, round_index)
            seconds[index].append(run.wall_seconds)
            measured[index].append(run.kernels)
            untimed[index].append(run.untimed_launches)
            unfinished[index].append(run.unfinished_processes)
            if report is not None:
                report(round_index, folder, run.wall_seconds)
    results = []
    for index, (folder, (command, cwd)) in enumerate(zip(folders, runs, strict=True)):
        result = {
            "format": FILE_FORMAT,
            "rounds": rounds,
            "wall_seconds": seconds[index],
            "untimed_launches": untimed[index],
            "unfinished_processes": unfinished[index],
            "kernels": _times_by_kernel(measured[index]),
        }
        if commands is not None:
            write_stored_command(folder, command, cwd)
        _replace_json(folder / TIMES_FILE, result)
        results.append(result)
    return results


def read_times(folder: pathlib.Path) -> dict | None:
    """Return the kernel times that lanescope time wrote into a folder, or None without them."""
    path = folder / TIMES_FILE
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} holds no kernel times ({error})") from error
    if not _valid_times(result):
        raise ValueError(
            f"{path} holds no kernel times of format {FILE_FORMAT}. Time the folder again with "
            f"lanescope time {folder}"
        )
    return result


def trace_launch_resources(trace_path: pathlib.Path, metadata: Mapping[str, Any]) -> list[dict]:
    """Return the launch configurations that lanescope time measured for the kernel of a trace.

    `metadata` is that of the trace, and the kernel times lie in its folder. A folder
    without them, or with a file that cannot be read, gives none.
    """
    try:
        result = read_times(trace_path.parent)
    except ValueError:
        return []
    found = result["kernels"].get(str(metadata.get("kernel", ""))) if result else None
    return list(found.get("launch_resources", [])) if found else []


def round_totals(result: dict, names: Iterable[str] | None = None) -> list[int]:
    """Return the nanoseconds of each round of a timing, summed over the named kernels or all."""
    kernels = result["kernels"]
    picked = [kernels[name] for name in (kernels if names is None else names) if name in kernels]
    return [
        sum(kernel["nanoseconds"][index] for kernel in picked) for index in range(result["rounds"])
    ]


def median_total(result: dict) -> float:
    """Return the median over the rounds of a timing of the time of all its kernels."""
    return statistics.median(round_totals(result))


def ranked(result: dict) -> list[KernelTime]:
    """Return the kernels of a timing by their median time over the rounds, longest first."""
    medians = {
        name: statistics.median(kernel["nanoseconds"]) for name, kernel in result["kernels"].items()
    }
    found = [
        KernelTime(
            name=name,
            launches=round(statistics.median(kernel["launches"])),
            median_ns=medians[name],
            fastest_round_ns=min(kernel["nanoseconds"]),
            slowest_round_ns=max(kernel["nanoseconds"]),
            even_launches=len(set(kernel["launches"])) == 1,
            launch_resources=tuple(
                LaunchResources(
                    block=tuple(resources["block"]),
                    static_shared_bytes=resources["static_shared_bytes"],
                    dynamic_shared_bytes=resources["dynamic_shared_bytes"],
                    registers=resources["registers"],
                    launches=resources["launches"],
                )
                for resources in kernel.get("launch_resources", [])
            ),
            modules=kernel.get("modules", 1),
        )
        for name, kernel in result["kernels"].items()
    ]
    return sorted(found, key=lambda kernel: (-kernel.median_ns, kernel.name))


@dataclasses.dataclass(frozen=True)
class _TimedRun:
    wall_seconds: float
    kernels: dict[str, dict]
    untimed_launches: int
    unfinished_processes: int


@dataclasses.dataclass
class _ProcessTimes:
    kernels: dict[str, dict] = dataclasses.field(default_factory=dict)
    untimed_launches: int = 0
    unfinished_processes: int = 0


def _replace_json(path: pathlib.Path, value: object) -> None:
    """Write a JSON file through a temporary file, which an interrupt leaves behind whole."""
    staged = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        staged.write_text(json.dumps(value, indent=1) + "\n")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _time_one_run(
    folder: pathlib.Path,
    command: Sequence[str],
    cwd: pathlib.Path,
    timer: pathlib.Path,
    round_index: int,
) -> _TimedRun:
    with tempfile.TemporaryDirectory(prefix="lanescope-times-") as scratch:
        env = dict(os.environ)
        env[INJECTION_VARIABLE] = str(timer)
        env[TIMES_VARIABLE] = str(pathlib.Path(scratch) / PROCESS_TIMES)
        start = time.perf_counter()
        try:
            done = subprocess.run(
                list(command),
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                check=False,
            )
        except OSError as error:
            raise ValueError(f"the command of {folder} cannot start: {error}") from error
        wall = time.perf_counter() - start
        where = f"the command of {folder} in round {round_index + 1}"
        quoted = "\n".join(done.stderr.splitlines()[-QUOTED_LINES:])
        tail = f":\n{quoted}" if quoted else ""
        if done.returncode:
            # subprocess reports a program that a signal kills by the negative signal number.
            ending = (
                f"was killed by signal {-done.returncode}"
                if done.returncode < 0
                else f"exited with status {done.returncode}"
            )
            raise ValueError(f"{where} {ending}{tail}")
        merged = _merge_process_times(pathlib.Path(scratch))
        if not merged.kernels:
            raise ValueError(
                f"{where} exited with status 0 and left no kernel times. It launched no CUDA "
                "kernel, or CUPTI could not time its kernels. A process that ends through _exit "
                "or a signal, such as a worker of a multiprocessing Pool, may also have lost the "
                f"times of the kernels it launched in its last {FLUSH_SECONDS:g} s{tail}"
            )
    return _TimedRun(wall, merged.kernels, merged.untimed_launches, merged.unfinished_processes)


def _merge_process_times(scratch: pathlib.Path) -> _ProcessTimes:
    """Return the times of every process of one run by kernel name, the launches that CUPTI
    gave no time, and the processes that ended without the exit handler of the timer."""
    merged = _ProcessTimes()
    for path in sorted(scratch.iterdir()):
        if not PROCESS_FILE.fullmatch(path.name):
            continue
        try:
            written = json.loads(path.read_text())
            found = written["kernels"]
            merged.untimed_launches += int(written.get("skipped", 0)) + int(
                written.get("dropped", 0)
            )
            merged.unfinished_processes += int(not written.get("exited", True))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"the kernel timer wrote an unreadable file ({error})") from error
        for name, times in found.items():
            resources = times.get("launch_resources", [])
            if name not in merged.kernels:
                merged.kernels[name] = dict(times) | {
                    "launch_resources": _add_launch_resources({}, resources)
                }
                continue
            kept = merged.kernels[name]
            kept["launches"] += times["launches"]
            kept["nanoseconds"] += times["nanoseconds"]
            kept["shortest"] = min(kept["shortest"], times["shortest"])
            kept["longest"] = max(kept["longest"], times["longest"])
            # Each process loads its own copy of a module, which adds no other kernel.
            kept["modules"] = max(kept.get("modules", 1), times.get("modules", 1))
            _add_launch_resources(kept["launch_resources"], resources)
    return merged


def _add_launch_resources(counts: dict[tuple, int], found: Sequence[dict]) -> dict[tuple, int]:
    """Add the launches of each launch configuration that the timer wrote to `counts`."""
    for resources in found:
        configuration = (
            tuple(resources["block"]),
            resources["static_shared_bytes"],
            resources["dynamic_shared_bytes"],
            resources["registers"],
        )
        counts[configuration] = counts.get(configuration, 0) + resources["launches"]
    return counts


def _valid_times(result: object) -> bool:
    if not isinstance(result, dict) or result.get("format") != FILE_FORMAT:
        return False
    rounds, kernels = result.get("rounds"), result.get("kernels")
    if not isinstance(rounds, int) or rounds < 1 or not isinstance(kernels, dict):
        return False
    return all(
        isinstance(kernel, dict)
        and all(
            isinstance(kernel.get(name), list)
            and len(kernel[name]) == rounds
            and all(isinstance(value, int) and value >= 0 for value in kernel[name])
            for name in ("launches", "nanoseconds")
        )
        and isinstance(kernel.get("modules", 1), int)
        and _valid_launch_resources(kernel.get("launch_resources", []))
        for kernel in kernels.values()
    )


def _valid_launch_resources(found: object) -> bool:
    return isinstance(found, list) and all(
        isinstance(resources, dict)
        and isinstance(resources.get("block"), list)
        and len(resources["block"]) == 3
        and all(
            isinstance(value, int)
            for value in (
                *resources["block"],
                *(resources.get(name) for name in RESOURCE_COUNTS),
            )
        )
        for resources in found
    )


def _times_by_kernel(per_round: Sequence[dict[str, dict]]) -> dict[str, dict]:
    names = sorted({name for kernels in per_round for name in kernels})
    result = {}
    for name in names:
        present = [kernels[name] for kernels in per_round if name in kernels]
        configurations = sorted(
            {configuration for times in present for configuration in times["launch_resources"]}
        )
        result[name] = {
            "launches": [kernels.get(name, {}).get("launches", 0) for kernels in per_round],
            "nanoseconds": [kernels.get(name, {}).get("nanoseconds", 0) for kernels in per_round],
            "shortest": min(times["shortest"] for times in present),
            "longest": max(times["longest"] for times in present),
            "modules": max(times.get("modules", 1) for times in present),
            # A configuration gives the median of its launches over the rounds.
            "launch_resources": [
                {
                    "block": list(block),
                    "static_shared_bytes": static_shared,
                    "dynamic_shared_bytes": dynamic_shared,
                    "registers": registers,
                    "launches": round(
                        statistics.median(
                            kernels.get(name, {})
                            .get("launch_resources", {})
                            .get((block, static_shared, dynamic_shared, registers), 0)
                            for kernels in per_round
                        )
                    ),
                }
                for block, static_shared, dynamic_shared, registers in configurations
            ],
        }
    return result
