import collections
import concurrent.futures
import dataclasses
import gc
import json
import math
import multiprocessing
import os
import pathlib
import re
import statistics
import sys
from collections.abc import Generator, Iterable, Mapping, Sequence

from lanescope import kernel_names, kernel_times, trace_reports
from lanescope.model import data_dependence
from lanescope.model.counters import (
    count_instructions,
    guessed_source_instructions,
    lacks_opcode_rules,
)
from lanescope.recorder import capture
from lanescope.trace import Trace

# The recorder names the traces of one run trace-<n>.npz, and the launches of a run add
# up per kernel. Any other trace file stands for a run of its own, such as a demo.
RECORDED_NAME = re.compile(r"trace-\d+\.npz")
UNITS = ("wavefronts", "sectors")
SKIPPED_FOLDERS = frozenset({"__pycache__", "node_modules"})
# The lines of each unit that a summary keeps, worst first.
MAX_LINES = 500
# A summary reads at most this many trace files, which bounds a mistyped folder.
MAX_TRACES = 20_000
# A pool of processes starts one worker for each BYTES_PER_WORKER of trace files, each of
# which counts TRACE_BYTES more for its fixed cost. A worker costs about 0.65 s of processor
# time to start, and 24 MB take about 2 s to read in one process.
BYTES_PER_WORKER = 24_000_000
TRACE_BYTES = 16_000
MAX_WORKERS = 8
# Each worker has at most this many traces queued, which bounds the work that a program
# still waits for once it stops.
WINDOW_PER_WORKER = 4
# A summary names this many of its files without a trace, with the reason of each.
NAMED_UNREADABLE = 3
# An error about a kernel name lists this many of the kernels it could mean.
NAMED_KERNELS = 5
DIGITS = re.compile(r"(\d+)")
# The flags of a line whose counts rest on a guess, one per kind of guess.
ESTIMATE_FLAGS = ("guessed_zero_fill", "without_opcode_rules")
# The CTAs that lanescope record keeps of each launch without --ctas.
DEFAULT_CTAS = [0, 64]
# The counts of launches that a recording left without a trace, as recording.json gives them.
LEFT_OUT_LAUNCHES = (
    "beyond_limit", "memory_limit", "allocation_failed", "without_patches", "graph_not_recorded",
)  # fmt: skip
# The options of lanescope record that set what a recording holds, as run.json stores them.
RECORD_OPTIONS = ("kernel", "ctas", "capacity", "launches")


@dataclasses.dataclass(frozen=True)
class Instruction:
    """The counts of one memory instruction in one trace."""

    pc: int
    space: str
    unit: str
    kind: str
    # The bytes of each lane, which the counts of Nsight Compute leave open.
    width: int | None
    line: int | None
    source: str
    instruction: str
    requests: int
    achieved: int
    ideal: int
    excessive: int
    data_dependent: bool
    fewest: int
    most: int
    # The hashes of the distinct patterns of lane offsets and the distinct excess counts of
    # a shared instruction with excess, which judge its line over all launches of its kernel.
    patterns: frozenset[int] | None = frozenset()
    excess_counts: frozenset[int] = frozenset()
    # The file, line, and text that an inlined instruction comes from, such as a line of a
    # header that the kernel calls.
    origin: tuple[str, int, str] | None = None
    # Whether the counts rest on a guessed address of a cp.async lane that fills zeros, and
    # whether the shared counts took the plain rules for want of the instruction listing.
    guessed_zero_fill: bool = False
    without_opcode_rules: bool = False


@dataclasses.dataclass(frozen=True)
class TraceFacts:
    """What a summary keeps of one trace: its kernel, its recording limits, and its counts."""

    kernel: str
    source_file: str
    dropped: int
    has_lines: bool
    instructions: tuple[Instruction, ...]
    # The thread blocks of the launch, or 0 for a trace that keeps no grid.
    blocks: int = 0
    # The records that the buffer kept, or 0 for a trace older than this count.
    records: int = 0
    # What the recorder sizes a buffer by.
    shape: tuple = ()
    # Whether the other kernels of a CUDA graph took the records that the launch lacks.
    crowded_out: bool = False


def trace_files(root: pathlib.Path, limit: int) -> list[pathlib.Path]:
    """Return up to `limit` .npz files of a file or a folder, skipping hidden and cache folders."""
    if not root.is_dir():
        return [root] if root.suffix == ".npz" and limit > 0 else []
    found: list[pathlib.Path] = []
    for folder, names, files in os.walk(root):
        names[:] = sorted(
            (name for name in names if not name.startswith(".") and name not in SKIPPED_FOLDERS),
            key=launch_order,
        )
        for name in sorted(files, key=launch_order):
            if name.endswith(".npz"):
                if len(found) == limit:
                    return found
                found.append(pathlib.Path(folder) / name)
    return found


def launch_order(name: str) -> list[str | int]:
    """Return a sort key that compares the numbers in a name as numbers, trace-2 before trace-10."""
    return [int(part) if index % 2 else part for index, part in enumerate(DIGITS.split(name))]


def run_of(path: pathlib.Path) -> pathlib.Path:
    """Return the run of a trace file: the folder of a recorded trace, or the file itself."""
    return path.parent if RECORDED_NAME.fullmatch(path.name) else path


def run_times(runs: Mapping[str, pathlib.Path]) -> tuple[dict[str, dict], list[dict]]:
    """Return the kernel times of each run that has them by its name, and the unreadable ones.

    The times of a recording lie in its folder, and those of a trace file beside it. An
    unreadable file names its run, its path, and the reason.
    """
    found = {}
    unreadable = []
    for name, run in runs.items():
        folder = _run_folder(run)
        try:
            result = kernel_times.read_times(folder)
        except ValueError as error:
            path = str(folder / kernel_times.TIMES_FILE)
            unreadable.append({"run": name, "file": path, "reason": str(error)})
            continue
        if result is not None:
            found[name] = result
    return found, unreadable


def recording_settings(folder: pathlib.Path) -> dict:
    """Return the command and the record options of a recording folder, as run.json stores them.

    A folder without a readable run.json gives an empty answer.
    """
    run = _json_object(folder / kernel_times.RUN_FILE)
    return {name: run[name] for name in ("command", "cwd", *RECORD_OPTIONS) if name in run}


def recording_scope(
    folder: pathlib.Path, launch_blocks: Sequence[Sequence[int]] = ()
) -> dict | None:
    """Return what a recording folder leaves out of the run of its program, or None for nothing.

    The options come from recording.json, or from run.json for a recording without one:
    a --kernel filter that left kernels out, a --ctas range that left thread blocks out,
    and the launches that --launches, the memory limit of the recorder, a failed buffer, a
    module without patches, or a CUDA graph left without a trace. `launch_blocks` gives the
    thread blocks of the recorded launches as pairs of blocks and launches, as summarize
    counts them. `beyond_ctas` counts the launches with blocks outside the range, the
    largest of which has `largest_grid` blocks. Without the blocks of every launch, a range
    other than the default counts as partial. `unfinished` counts the launches that had not
    finished when their process ended.
    """
    manifest = _json_object(folder / capture.MANIFEST)
    settings = recording_settings(folder)
    kernel = manifest.get("kernel", settings.get("kernel", ""))
    ctas = manifest.get("ctas", settings.get("ctas"))
    if not (isinstance(ctas, list) and len(ctas) == 2):
        ctas = DEFAULT_CTAS if manifest or settings else None
    beyond = [blocks for blocks, _ in launch_blocks if ctas and blocks > _recorded(ctas, blocks)]
    known = bool(launch_blocks) and all(blocks for blocks, _ in launch_blocks)
    chosen = ctas is not None and list(ctas) != DEFAULT_CTAS and not known
    filtered = int(manifest.get("filtered", 0))
    found = {
        "kernel": kernel if kernel and (filtered or not manifest) else None,
        "filtered": filtered,
        "ctas": list(ctas) if ctas and (beyond or chosen) else None,
        "beyond_ctas": sum(launches for blocks, launches in launch_blocks if blocks in beyond),
        "largest_grid": max(beyond, default=0),
        "launch_limit": int(manifest.get("launch_limit", settings.get("launches", 0)) or 0),
        **{name: int(manifest.get(name, 0)) for name in LEFT_OUT_LAUNCHES},
        "unfinished": len(manifest.get("unfinished", [])),
    }
    partial = found["kernel"] or found["ctas"] or found["unfinished"]
    if not partial and not any(found[name] for name in LEFT_OUT_LAUNCHES):
        return None
    return found


def _recorded(ctas: Sequence[int], blocks: int) -> int:
    """Return how many of the `blocks` thread blocks of a launch a --ctas range records."""
    first, count = ctas
    return max(0, min(blocks, first + count) - first)


def run_scopes(
    runs: Mapping[str, pathlib.Path], launch_blocks: Mapping[str, Sequence[Sequence[int]]]
) -> list[dict]:
    """Return the run, its folder, and the scope of each run whose recording leaves part out.

    `launch_blocks` gives the thread blocks of the launches of each run, as summarize does.
    """
    found = []
    for name, run in runs.items():
        folder = _run_folder(run)
        scope = recording_scope(folder, launch_blocks.get(name, ()))
        if scope is not None:
            found.append({"run": name, "folder": str(folder)} | scope)
    return found


def _json_object(path: pathlib.Path) -> dict:
    """Return the JSON object of a file, or an empty one for a missing or unreadable file."""
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def read_facts(path: pathlib.Path) -> TraceFacts | None:
    """Return the facts of a trace file, or None for a file that holds no trace."""
    try:
        return trace_facts(Trace.load(path))
    except (ValueError, OSError):
        return None


def unreadable_reason(path: pathlib.Path) -> str:
    """Return why read_facts finds no trace in a file, or an empty text when it now finds one."""
    try:
        trace_facts(Trace.load(path))
    except (ValueError, OSError) as error:
        return str(error)
    return ""


def read_many(
    paths: Sequence[pathlib.Path], processes: bool = False
) -> Generator[TraceFacts | None, None, None]:
    """Yield the facts of each trace file in order, read in several processes on request.

    Each worker imports the main module of the program again, therefore only a program
    whose main module guards its start, such as the lanescope command, asks for processes.
    The pool starts only where pool_workers finds work for two workers or more.
    """
    workers = pool_workers(paths) if processes else 0
    if not workers or not _main_importable():
        yield from (read_facts(path) for path in paths)
        return
    # Fresh interpreters suit a caller with threads of its own, such as the server of the GUI.
    context = multiprocessing.get_context("spawn")
    pool = concurrent.futures.ProcessPoolExecutor(workers, mp_context=context)
    pending: collections.deque[concurrent.futures.Future] = collections.deque()
    try:
        for path in paths:
            pending.append(pool.submit(read_facts, path))
            if len(pending) > WINDOW_PER_WORKER * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        # A reader closed early, as by a stopping server, drops the traces still queued.
        pool.shutdown(wait=True, cancel_futures=True)
        # The queues of a closed pool hold semaphores until a collection frees them, and a
        # program stopped before that would report them as leaked.
        gc.collect()


def pool_workers(paths: Sequence[pathlib.Path]) -> int:
    """Return the workers of a pool that reads the trace files, or 0 where one process does.

    Each worker gets BYTES_PER_WORKER of work, up to one per processor and MAX_WORKERS.
    """
    work = sum(_file_size(path) + TRACE_BYTES for path in paths)
    workers = min(work // BYTES_PER_WORKER, len(paths), os.cpu_count() or 1, MAX_WORKERS)
    return workers if workers > 1 else 0


def _file_size(path: pathlib.Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _main_importable() -> bool:
    """Return whether a new interpreter can import the main module, as each worker does."""
    path = getattr(sys.modules.get("__main__"), "__file__", None)
    return path is None or pathlib.Path(path).is_file()


def trace_facts(trace: Trace) -> TraceFacts:
    """Return the facts of one trace that a summary adds up."""
    counters = count_instructions(trace)
    evidence = data_dependence.input_evidence(trace, counters)
    guessed = guessed_source_instructions(trace)
    plain = lacks_opcode_rules(trace)
    instructions = []
    for counter in counters:
        line = trace.source_line(counter.pc)
        key = (counter.pc, int(counter.space), int(counter.kind), counter.width)
        found = evidence.get(key)
        instructions.append(
            Instruction(
                pc=counter.pc,
                space=counter.space.name.lower(),
                unit=counter.unit,
                kind=counter.kind.name.lower(),
                width=counter.width,
                line=line[0] if line else None,
                source=line[1] if line else "",
                instruction=trace.opcode(counter.pc)
                or f"{counter.kind.name.lower()} {counter.width} B",
                requests=counter.requests,
                achieved=counter.achieved,
                ideal=counter.ideal,
                excessive=counter.excessive,
                data_dependent=found is not None and found.data_dependent,
                fewest=counter.fewest,
                most=counter.most,
                patterns=found.patterns if found else frozenset(),
                excess_counts=found.excess_counts if found else frozenset(),
                origin=trace.origin(counter.pc),
                **trace_reports.estimate_flags(counter, guessed, plain),
            )
        )
    metadata = trace.metadata
    grid = metadata.get("grid")
    return TraceFacts(
        kernel=str(metadata.get("kernel", "")),
        source_file=str(metadata.get("source_file", "")),
        dropped=int(metadata.get("dropped", 0)),
        has_lines=bool(metadata.get("lines")),
        instructions=tuple(instructions),
        blocks=math.prod(int(size) for size in grid) if isinstance(grid, list) and grid else 0,
        records=int(metadata.get("records", 0)),
        shape=capture.launch_shape(metadata),
        crowded_out=capture.crowded_out(metadata),
    )


def _dropped_accesses(launches: list[tuple[str, TraceFacts]]) -> dict:
    """Return what full record buffers left out, from the run and the facts of each launch.

    `recorded_elsewhere` counts the launches that another one of their shape recorded whole. Of
    the others, `crowded_out` counts those that lost the room to their CUDA graph, and `capacity`
    holds the records that the largest of the rest needs, or None if unknown.
    """
    elsewhere = capture.recorded_elsewhere(
        [((run, *facts.shape), facts.dropped) for run, facts in launches]
    )
    lost = [facts.dropped for _, facts in launches if facts.dropped]
    wanting = [
        facts
        for (_, facts), whole in zip(launches, elsewhere, strict=True)
        if facts.dropped and not whole
    ]
    # A launch needs one record for every access it made, kept or left out.
    needs = [
        facts.records + facts.dropped
        for facts in wanting
        if facts.records and not facts.crowded_out
    ]
    return {
        "traces": len(lost),
        "records": sum(lost),
        "recorded_elsewhere": sum(elsewhere),
        "crowded_out": sum(facts.crowded_out for facts in wanting),
        "capacity": max(needs, default=None),
    }


def summarize(
    items: Iterable[tuple[str, str, TraceFacts | None]],
    by_template: bool = True,
    times: Mapping[str, dict] | None = None,
    unreadable_times: Sequence[dict] = (),
    every_line: bool = False,
) -> dict:
    """Return the counts of many traces by kernel template and by source line, worst first.

    Each item names a trace by the id that opens it and by its run, with its facts, or
    with None for a file that holds no trace. Each entry of a template lists its kernel
    instances, and without `by_template` each instance stands alone. The lines keep only
    instructions with extra passes or sectors, the worst MAX_LINES of each unit unless
    `every_line` asks for all. `times` holds the kernel times of the runs that lanescope
    time timed, by run, and `unreadable_times` the files of times that run_times could not
    read. A line flags with guessed_zero_fill and without_opcode_rules the counts that rest
    on a guess in any of its launches. `launch_blocks` gives for
    each run the pairs of thread blocks and launches, 0 blocks for a trace without a grid.
    """
    times = times or {}
    blocks: dict[str, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    traces = unreadable = without_lines = 0
    launches: list[tuple[str, TraceFacts]] = []
    runs: dict[str, None] = {}
    kernels: dict[tuple[str, str], dict] = {}
    lines: dict[tuple, dict] = {}
    for trace_id, run, facts in items:
        if facts is None:
            unreadable += 1
            continue
        traces += 1
        runs[run] = None
        blocks[run][facts.blocks] += 1
        without_lines += not facts.has_lines
        launches.append((run, facts))
        kernel = kernels.setdefault((run, facts.kernel), _kernel_entry(run, facts.kernel))
        kernel["launches"] += 1
        for item in facts.instructions:
            _add(kernel["totals"][item.unit], item)
            worst = kernel["worst"][item.unit]
            if item.excessive > 0 and (worst is None or item.excessive > worst["excessive"]):
                kernel["worst"][item.unit] = _page_opening(trace_id, item)
            if item.excessive == 0:
                continue
            key = (run, facts.kernel, *_line_place(facts, item), item.instruction, item.space)
            entry = lines.setdefault(key, _line_entry(run, facts, item))
            _add_to_line(entry, trace_id, item)
    names = kernel_names.readable(kernel for _, kernel in kernels)
    totals = {unit: _empty_totals() for unit in UNITS}
    for kernel in kernels.values():
        full = names[kernel["kernel"]]
        kernel |= {"name": kernel_names.short_name(full), "full_name": full}
        kernel |= _instance_time(times.get(kernel["run"]), kernel["kernel"])
        for unit in UNITS:
            for name, value in kernel["totals"][unit].items():
                totals[unit][name] += value
    templates, owners = _group_templates(kernels, by_template)
    ranked_lines = []
    line_counts = {}
    merged = _merge_lines(lines, templates, owners)
    for unit in UNITS:
        found = [entry for entry in merged.values() if entry["unit"] == unit]
        line_counts[unit] = len(found)
        found.sort(
            key=lambda entry: (
                -entry["excessive"], entry["run"], entry["template"], entry["kernel"],
                *_shown_place(entry), entry["instruction"],
            )
        )  # fmt: skip
        for entry in found[: None if every_line else MAX_LINES]:
            template = templates[owners[(entry["run"], entry["kernel"])]]
            ranked_lines.append(_finished_line(entry, template))
    for template in templates.values():
        for place in [template, *template["instances"]]:
            for worst in place["worst"].values():
                if worst:
                    worst.pop("excessive", None)
    return {
        "traces": traces,
        "unreadable": unreadable,
        "runs": list(runs),
        "totals": totals,
        "without_lines": without_lines,
        "dropped": _dropped_accesses(launches),
        "times": [_run_time(run, times[run]) for run in runs if run in times],
        "unreadable_times": list(unreadable_times),
        "kernels": sorted(templates.values(), key=_kernel_order),
        "lines": ranked_lines,
        "line_counts": line_counts,
        "launch_blocks": {run: sorted(blocks[run].items()) for run in runs},
    }


def of_named_kernels(
    items: Iterable[tuple[str, str, TraceFacts | None]], text: str
) -> list[tuple[str, str, TraceFacts | None]]:
    """Return the items of the kernels whose name holds a text, in its C++ or its mangled form.

    An item without facts stays, since a summary counts the files without a trace.
    """
    items = list(items)
    found = kernel_names.readable(facts.kernel for _, _, facts in items if facts is not None)
    held = {kernel for kernel, name in found.items() if text in kernel or text in name}
    if found and not held:
        names = [kernel_names.short_name(name) for name in dict.fromkeys(found.values())]
        more = f" and {len(names) - NAMED_KERNELS:,} more" if len(names) > NAMED_KERNELS else ""
        raise ValueError(
            f"no kernel name holds {text!r}. The launches run kernels such as "
            f"{', '.join(names[:NAMED_KERNELS])}{more}"
        )
    return [item for item in items if item[2] is None or item[2].kernel in held]


def summarize_files(
    paths: Sequence[pathlib.Path],
    facts: Iterable[TraceFacts | None],
    by_template: bool = True,
    run: pathlib.Path | None = None,
    kernel: str = "",
    ids: Sequence[str] | None = None,
    every_line: bool = False,
) -> dict:
    """Return the summary of trace files with the kernel times of their runs.

    Each recorded trace belongs to the run of its folder, unless `run` names one folder or
    trace file for all of them. A run takes the kernel times of its folder only when the
    summary holds the whole run, and partial_times names the others. untimed names the
    whole runs without kernel times, and unreadable_files the first files without a trace.
    `kernel` keeps only the launches of the kernels whose name holds this text. `ids` names
    each trace in the answer in place of its path.
    """
    runs = [run or run_of(path) for path in paths]
    names = [str(found_run) for found_run in runs]
    by_name = dict(zip(names, runs, strict=True))
    whole, partial = _timed_scope(by_name, names, given=run is not None)
    times, unreadable_times = run_times(whole)
    unreadable: list[pathlib.Path] = []

    def items() -> Generator[tuple[str, str, TraceFacts | None], None, None]:
        shown = ids or [str(path) for path in paths]
        for path, trace_id, name, found in zip(paths, shown, names, facts, strict=True):
            if found is None and len(unreadable) < NAMED_UNREADABLE:
                unreadable.append(path)
            yield trace_id, name, found

    data = summarize(
        of_named_kernels(items(), kernel) if kernel else items(),
        by_template=by_template,
        times=times,
        unreadable_times=unreadable_times,
        every_line=every_line,
    )
    unread = {entry["run"] for entry in unreadable_times}
    untimed = [
        {
            "run": name,
            "folder": str(_run_folder(found_run)),
            "stored_command": (_run_folder(found_run) / kernel_times.RUN_FILE).is_file(),
        }
        for name, found_run in whole.items()
        if name not in times and name not in unread and name in data["runs"]
    ]
    return data | {
        "name_holds": kernel,
        "unreadable_files": [
            {"file": str(path), "reason": unreadable_reason(path)} for path in unreadable
        ],
        "partial_times": partial,
        "untimed": untimed,
        "partial_recordings": run_scopes(
            {name: by_name[name] for name in data["runs"]}, data["launch_blocks"]
        ),
    }


def worst_place(data: dict) -> tuple[str, str] | None:
    """Return the trace and the PC of the worst line of a summary, shared memory first."""
    for unit in UNITS:
        line = next((line for line in data["lines"] if line["unit"] == unit), None)
        if line is not None:
            return line["worst"]["id"], line["worst"]["pc"]
    return None


def _timed_scope(
    runs: Mapping[str, pathlib.Path], names: Sequence[str], given: bool
) -> tuple[dict[str, pathlib.Path], list[dict]]:
    """Return the runs that a summary holds whole by name, and the others whose folder has times.

    `names` gives the run of each trace. The kernel times of a folder cover every launch
    of its run, which a part of the run, such as one trace file of a recording, would not
    match.
    """
    whole = {}
    partial = []
    for name, count in collections.Counter(names).items():
        found_run = runs[name]
        if _holds_whole_run(found_run, count, given):
            whole[name] = found_run
        elif (_run_folder(found_run) / kernel_times.TIMES_FILE).is_file():
            partial.append({"run": name, "folder": str(_run_folder(found_run))})
    return whole, partial


def _holds_whole_run(run: pathlib.Path, count: int, given: bool) -> bool:
    """Return whether `count` traces are a whole run: its folder, or a file alone in its folder."""
    if run.is_dir():
        return given or count >= sum(1 for name in os.listdir(run) if RECORDED_NAME.fullmatch(name))
    return [name for name in os.listdir(run.parent) if name.endswith(".npz")] == [run.name]


def _run_folder(run: pathlib.Path) -> pathlib.Path:
    return run if run.is_dir() else run.parent


def _group_templates(
    kernels: dict[tuple[str, str], dict], by_template: bool
) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], tuple[str, str]]]:
    """Return the entries of the templates of each run and the template key of each kernel."""
    templates: dict[tuple[str, str], dict] = {}
    owners = {}
    for key, kernel in kernels.items():
        template = kernel_names.template_name(kernel["full_name"])
        owner = (kernel["run"], template if by_template else kernel["kernel"])
        entry = templates.setdefault(owner, _template_entry(kernel["run"], template))
        owners[key] = owner
        entry["instances"].append(kernel)
        entry["launches"] += kernel["launches"]
        for unit in UNITS:
            for name, value in kernel["totals"][unit].items():
                entry["totals"][unit][name] += value
            worst, found = entry["worst"][unit], kernel["worst"][unit]
            if found and (worst is None or found["excessive"] > worst["excessive"]):
                entry["worst"][unit] = dict(found)
    for entry in templates.values():
        instances = entry["instances"]
        instances.sort(key=_kernel_order)
        if len(instances) == 1:
            entry |= {"name": instances[0]["name"], "full_name": instances[0]["full_name"]}
        else:
            entry |= {
                "name": kernel_names.short_name(entry["template"]),
                "full_name": entry["template"],
            }
        entry |= template_time(instances)
    shown = kernel_names.distinct_short_names(entry["full_name"] for entry in templates.values())
    for entry in templates.values():
        entry["name"] = shown[entry["full_name"]]
    return templates, owners


def _instance_time(result: dict | None, kernel: str) -> dict:
    """Return the median time of a kernel over the rounds of its run, with each round.

    `time_modules` counts the modules whose kernels of this name the time adds up.
    """
    found = result["kernels"].get(kernel) if result else None
    if found is None:
        return {"time_ns": None, "timed_launches": None, "round_ns": None, "time_modules": None}
    return {
        "time_ns": round(statistics.median(found["nanoseconds"])),
        "timed_launches": round(statistics.median(found["launches"])),
        "round_ns": list(found["nanoseconds"]),
        "time_modules": int(found.get("modules", 1)),
    }


def template_time(instances: Sequence[dict]) -> dict:
    """Return the time of the timed instances of a template, round by round.

    The median of the rounds of the sum stays within the range of the rounds, which a sum
    of the medians of the instances can leave.
    """
    timed = [instance for instance in instances if instance["round_ns"] is not None]
    if not timed:
        return {"time_ns": None, "timed_launches": None, "round_ns": None, "time_modules": None}
    rounds = [sum(values) for values in zip(*(item["round_ns"] for item in timed), strict=True)]
    return {
        "time_ns": round(statistics.median(rounds)),
        "timed_launches": sum(instance["timed_launches"] for instance in timed),
        "round_ns": rounds,
        "time_modules": max(instance.get("time_modules") or 1 for instance in timed),
    }


def _run_time(run: str, result: dict) -> dict:
    """Return the kernel time of a run over every kernel it launched, also those without a trace."""
    rounds = kernel_times.round_totals(result)
    return {
        "run": run,
        "rounds": result["rounds"],
        "total_ns": round(statistics.median(rounds)),
        "round_ns": rounds,
    }


def _merge_lines(
    lines: dict[tuple, dict],
    templates: dict[tuple[str, str], dict],
    owners: dict[tuple[str, str], tuple[str, str]],
) -> dict[tuple, dict]:
    """Return the lines of each kernel added up per template.

    Each kernel judges on its own launches whether its line follows the input, since two
    instances with fixed layouts of their own differ like input values. A line without a
    line table stays apart per kernel, since the PCs of two instances do not match.
    """
    merged: dict[tuple, dict] = {}
    for (run, kernel, file, where, instruction, space), line in lines.items():
        line["data_dependent"] |= _follows_input_over_launches(line)
        for name in ("patterns", "excess_counts"):
            del line[name]
        owner = owners[(run, kernel)]
        placed = line["line"] is not None or line["origin"] is not None
        place = where if placed else (kernel, where)
        key = (owner, file, place, instruction, space)
        entry = merged.get(key)
        if entry is None:
            merged[key] = line | {"template": templates[owner]["template"], "instances": 1}
            continue
        for name in _empty_totals():
            entry[name] += line[name]
        entry["instances"] += 1
        entry["traces"] |= line["traces"]
        for flag in ESTIMATE_FLAGS:
            entry[flag] |= line[flag]
        entry["data_dependent"] |= line["data_dependent"]
        entry["fewest"] = min(entry["fewest"], line["fewest"])
        entry["most"] = max(entry["most"], line["most"])
        if line["worst"]["excessive"] > entry["worst"]["excessive"]:
            for name in ("worst", "kernel", "file", "line", "source"):
                entry[name] = line[name]
    return merged


def _line_place(facts: TraceFacts, item: Instruction) -> tuple[str, int | str]:
    """Return the file and the line that a line of a summary keys on, or its PC without a line.

    An inlined instruction keys on the line it comes from, therefore the instructions of a
    header that one call line inlines stay apart.
    """
    if item.origin is not None:
        return item.origin[0], item.origin[1]
    return facts.source_file, item.line if item.line is not None else f"{item.pc:#x}"


def _shown_place(entry: dict) -> tuple[str, int]:
    origin = entry["origin"]
    if origin is not None:
        return origin["file"], origin["line"]
    return entry["file"], entry["line"] or 0


def _finished_line(entry: dict, template: dict) -> dict:
    """Return a line as a summary gives it, with the launches of every kernel that adds to it."""
    launches = len(entry.pop("traces"))
    dependent = entry["data_dependent"]
    fewest, most = entry.pop("fewest"), entry.pop("most")
    entry["worst"].pop("excessive")
    return entry | {
        "data_dependent": dependent,
        "pc": entry["worst"]["pc"],
        "name": template["name"],
        "full_name": template["full_name"],
        "launches": launches,
        "kernel_achieved": template["totals"][entry["unit"]]["achieved"],
        "excess_range": [fewest, most] if dependent else None,
    }


def _kernel_order(entry: dict) -> tuple:
    return (
        -entry["totals"]["wavefronts"]["excessive"],
        -entry["totals"]["sectors"]["excessive"],
        entry["run"],
        entry["name"],
    )


def _kernel_entry(run: str, kernel: str) -> dict:
    return {
        "run": run,
        "kernel": kernel,
        "launches": 0,
        "totals": {unit: _empty_totals() for unit in UNITS},
        "worst": {unit: None for unit in UNITS},
    }


def _template_entry(run: str, template: str) -> dict:
    return {
        "run": run,
        "template": template,
        "launches": 0,
        "totals": {unit: _empty_totals() for unit in UNITS},
        "worst": {unit: None for unit in UNITS},
        "instances": [],
    }


def _line_entry(run: str, facts: TraceFacts, item: Instruction) -> dict:
    return {
        "run": run,
        "kernel": facts.kernel,
        "file": facts.source_file if item.line is not None else "",
        "line": item.line,
        "source": item.source,
        "space": item.space,
        "kind": item.kind,
        "width": item.width,
        "unit": item.unit,
        "instruction": item.instruction,
        "origin": (
            None
            if item.origin is None
            else dict(zip(("file", "line", "text"), item.origin, strict=True))
        ),
        "traces": set(),
        "guessed_zero_fill": False,
        "without_opcode_rules": False,
        "data_dependent": False,
        "fewest": item.fewest,
        "most": item.most,
        "patterns": {},
        "excess_counts": set(),
        "worst": {"excessive": -1},
        **_empty_totals(),
    }


def _add_to_line(entry: dict, trace_id: str, item: Instruction) -> None:
    _add(entry, item)
    entry["traces"].add(trace_id)
    for flag in ESTIMATE_FLAGS:
        entry[flag] |= getattr(item, flag)
    entry["data_dependent"] |= item.data_dependent
    entry["fewest"] = min(entry["fewest"], item.fewest)
    entry["most"] = max(entry["most"], item.most)
    _add_evidence(entry, trace_id, item.patterns, item.excess_counts)
    if item.excessive > entry["worst"]["excessive"]:
        entry["worst"] = _page_opening(trace_id, item)
        # The call lines that inline one origin can differ, and the line names the worst.
        entry["line"], entry["source"] = item.line, item.source


def _add_evidence(
    entry: dict, trace_id: str, patterns: Iterable[int] | None, excess_counts: Iterable[int]
) -> None:
    # A launch with too many patterns to keep leaves the line to the rule for one trace.
    if patterns is None:
        entry["patterns"] = None
    elif entry["patterns"] is not None:
        # Each pattern keeps the number of launches that hold it and the last of them.
        for pattern in patterns:
            launches, last = entry["patterns"].get(pattern, (0, None))
            if last != trace_id:
                entry["patterns"][pattern] = (launches + 1, trace_id)
    entry["excess_counts"].update(excess_counts)


def _follows_input_over_launches(line: dict) -> bool:
    """Return whether a line follows the input over its launches, as for warps in one launch.

    A pattern of lane offsets that recurs in two or more launches comes from a layout or a
    loop, such as a stride sweep of one warp, and values leave few such patterns.
    """
    found = line["patterns"]
    patterns = None if found is None else frozenset(found)
    recurring = 0 if found is None else sum(launches >= 2 for launches, _ in found.values())
    return data_dependence.follows_input_over_launches(
        line["requests"], len(line["traces"]), patterns, line["excess_counts"]
    ) and recurring < data_dependence.MAX_RECURRING_SHARE * len(found or ())


def _empty_totals() -> dict[str, int]:
    return {"requests": 0, "achieved": 0, "ideal": 0, "excessive": 0}


def _add(total: dict, item: Instruction) -> None:
    for name in ("requests", "achieved", "ideal", "excessive"):
        total[name] += getattr(item, name)


def _page_opening(trace_id: str, item: Instruction) -> dict:
    """Return where the page opens an instruction: its trace, its PC, and its space."""
    return {"id": trace_id, "pc": f"{item.pc:#x}", "space": item.space, "excessive": item.excessive}
