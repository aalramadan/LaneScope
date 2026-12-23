import collections
import dataclasses
import json
import math
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable

from lanescope.commands.argument_types import MAX_CAPACITY
from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, version_text
from lanescope.cuda.toolchain import Toolchain, cache_folder, find_toolchain
from lanescope.fixes.layouts import Padding, XorSwizzle, apply_layout_change, infer_buffer
from lanescope.model.counters import count_instructions
from lanescope.nsight import calibration, counter_comparison
from lanescope.recorder import capture
from lanescope.recorder.build import build_recorder
from lanescope.trace import Kind, Space, Trace

TRACE_NAME = re.compile(r"trace-(\d+)")
SUMMARY = "validation.json"
# A check of a program records every CTA of each launch by default, as Nsight Compute counts them.
EVERY_CTA = (0, 1 << 30)
DEFAULT_CAPACITY = 1 << 18
# Each layout kernel of the bench with the plain kernel it is predicted from, its change,
# and the opcodes of its shared stores and loads.
PREDICTIONS = (
    ("transpose_padded", "transpose_tile", Padding(128, 4), ("STS", "LDS")),
    ("transpose_swizzled", "transpose_tile", XorSwizzle(5, 2, 5), ("STS", "LDS")),
    ("matmul_swizzled", "matmul_plain", XorSwizzle(3, 4, 3), ("LDGSTS", "LDSM")),
)


class ValidationError(RuntimeError):
    """A step of the GPU check failed."""


@dataclasses.dataclass(frozen=True)
class CheckRows:
    """The launch number of each trace file of a GPU check, with the rows of each launch."""

    launches: dict[pathlib.Path, int]
    rows: dict[int, list[dict]]


@dataclasses.dataclass(frozen=True)
class Prediction:
    """Predicted and measured shared-memory wavefronts of one transpose kernel."""

    kernel: str
    change: str
    kind: Kind
    predicted: int
    measured: float | None


def check_versions(tools: Toolchain, driver_version: int) -> None:
    """Raise ValidationError when the CUDA tools are newer than the driver supports."""
    tools.require("nvrtc")
    assert tools.nvrtc is not None
    major, minor = nvrtc.version(tools.nvrtc)
    if major * 1000 + minor * 10 > driver_version:
        raise ValidationError(
            f"the CUDA tools are version {major}.{minor}, newer than the "
            f"{version_text(driver_version)} that the driver supports. "
            "Update the NVIDIA driver, point CUDA_HOME at an older toolkit, or set "
            "LANESCOPE_USE_WHEELS=1 to use the CUDA wheels of the driver's version, "
            "which scripts/gpu_validate.sh installs."
        )


@dataclasses.dataclass(frozen=True)
class Launch:
    """One launch of the calibration run with its trace and its counters, when they match it."""

    index: int
    name: str
    trace: Trace | None
    counters: counter_comparison.KernelCounters | None


def launch_names(random_count: int = 0, seed: int = 0) -> list[str]:
    """Return the case or kernel name of each launch of the calibration run, in order."""
    cases = calibration.launch_order_cases(random_count, seed)
    return [case.name for case in cases] + _fixed_kernels()


def launch_kernels(random_count: int = 0, seed: int = 0) -> list[str]:
    """Return the kernel of each launch of the calibration run, in order."""
    cases = calibration.launch_order_cases(random_count, seed)
    return [case.kernel for case in cases] + _fixed_kernels()


def _fixed_kernels() -> list[str]:
    return [*calibration.TRANSPOSE_KERNELS, *calibration.MATMUL_KERNELS]


def pair_launches(
    traces: list[Trace],
    kernels: list[counter_comparison.KernelCounters] | None,
    random_count: int = 0,
    seed: int = 0,
) -> tuple[list[Launch], list[str]]:
    """Pair each launch with the trace and the counters of its own kernel, and list each gap."""
    names, expected = launch_names(random_count, seed), launch_kernels(random_count, seed)
    return _match_launch(traces, kernels, names, expected)


def _match_launch(
    traces: list[Trace],
    kernels: list[counter_comparison.KernelCounters] | None,
    names: list[str],
    expected: list[str],
) -> tuple[list[Launch], list[str]]:
    problems = []
    if len(traces) != len(names):
        problems.append(
            f"The recorder wrote {len(traces)} launches, while the run has {len(names)}."
        )
    if kernels is not None and len(kernels) != len(names):
        problems.append(
            f"Nsight Compute reported {len(kernels)} launches, while the run has {len(names)}."
        )
    launches = []
    for index, (name, kernel) in enumerate(zip(names, expected, strict=True)):
        trace = traces[index] if index < len(traces) else None
        if trace is not None and trace.metadata.get("kernel") != kernel:
            problems.append(f"Launch {index} ({name}) recorded {trace.metadata.get('kernel')}.")
            trace = None
        counters = kernels[index] if kernels is not None and index < len(kernels) else None
        if counters is not None and kernel not in (
            counters.kernel.split("(")[0].strip(),
            counters.mangled,
        ):
            problems.append(
                f"Launch {index} ({name}) has Nsight Compute counters of {counters.kernel}."
            )
            counters = None
        launches.append(Launch(index, name, trace, counters))
    return launches, problems


def validate_against_nsight(
    out_dir: pathlib.Path,
    arch: str | None = None,
    tools: Toolchain | None = None,
    random_count: int = 0,
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> pathlib.Path:
    """Run the GPU check and return the path of its summary.

    With `random_count`, the run adds that many random lane patterns of `seed`
    for the plain loads and stores and as many for ldmatrix and cp.async, after
    the fixed cases. These test the model on patterns that played no part in
    fitting it. `progress` hears the name of each stage as it starts: recording,
    nsight, and comparing.
    """
    progress = progress or _quiet
    tools = tools or find_toolchain()
    driver = Driver()
    arch = arch or driver.arch()
    supported = driver.version()
    gpu = f"{driver.name()} ({arch}), driver CUDA version {version_text(supported)}"
    driver.close()
    check_versions(tools, supported)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress("recording")
    build = build_recorder(out_dir / "build", arch, tools, cache=cache_folder())
    cubin = out_dir / f"bench-{arch}.cubin"
    cubin.write_bytes(calibration.compile_kernels(arch, tools, out_dir / "bench.cu"))
    command = [sys.executable, "-m", "lanescope", "bench", "run", "--cubin", str(cubin)]
    if random_count:
        command += ["--random", str(random_count), "--seed", str(seed)]
    names = launch_names(random_count, seed)
    record_dir = out_dir / "record"
    if capture.record_command(command, build, record_dir, ctas=(0, 1 << 30)) != 0:
        raise ValidationError(f"the recorded run failed. Its launch files are in {record_dir}.")
    paths = capture.import_recording(record_dir, tools.disassemblers)
    if not paths:
        raise ValidationError(
            f"the recorder wrote no launch files in {record_dir}. "
            "The output of the recorded run above names the cause."
        )
    traces = [Trace.load(path) for path in paths]
    lines = [f"# LaneScope validation on {gpu}", "", *_trace_lines(traces, names)]
    if not tools.disassemblers:
        lines += ["", capture.NO_DISASSEMBLER]
    if tools.ncu is None:
        lines += [
            "",
            "Nsight Compute was not found, so the comparison was skipped. Run "
            "`lanescope get-ncu` or install Nsight Compute, then run the check again.",
        ]
        return _write_validation_files(out_dir, lines, [], [])
    report = out_dir / "ncu" / "bench.ncu-rep"
    progress("nsight")
    _profile_with_ncu(tools, command, report)
    progress("comparing")
    kernels = counter_comparison.read_report(report)
    counter_comparison.dump_source_counters(kernels, out_dir / "ncu-metrics.json")
    launches, problems = pair_launches(traces, kernels, random_count, seed)
    rows = [
        row
        for launch in launches
        if launch.trace is not None and launch.counters is not None
        for row in counter_comparison.compare_launch_counters(
            launch.index, launch.trace, launch.counters
        )
    ]
    predictions = predict_layouts(launches)
    lines += ["", *problems]
    lines += [
        "",
        *_metric_lines(kernels),
        "",
        *_summary_lines(rows, calibration.launch_groups(random_count, seed)),
        "",
        *_prediction_lines(predictions),
    ]
    lines += ["", *_mismatch_lines(rows, names), *_timing_lines(rows, names)]
    return _write_validation_files(out_dir, lines, rows, predictions)


def validate_program(
    out_dir: pathlib.Path,
    command: list[str],
    kernel: str = "",
    arch: str | None = None,
    tools: Toolchain | None = None,
    progress: Callable[[str], None] | None = None,
    capacity: int = DEFAULT_CAPACITY,
    ctas: tuple[int, int] = EVERY_CTA,
    launches: int = 0,
) -> pathlib.Path:
    """Record a program, profile it with Nsight Compute, and compare the two launch by launch.

    Both tools see each launch of the kernels whose names hold `kernel`, up to the first
    `launches` of each kernel when it is above zero. The recorder keeps `capacity` records
    of the CTAs `ctas` of each launch, every CTA by default, as Nsight Compute counts
    them, and only the launches whose CTAs it kept whole take part in the comparison. A
    recording whose record buffer filled up, or that kept no launch whole, stops the check
    before the profile. Returns the path of the summary. `progress` hears the name of each
    stage as it starts, as for the bench.
    """
    progress = progress or _quiet
    tools = tools or find_toolchain()
    if tools.ncu is None:
        raise ValidationError(
            "Nsight Compute was not found. Run `lanescope get-ncu` or install Nsight Compute."
        )
    driver = Driver()
    arch = arch or driver.arch()
    supported = driver.version()
    gpu = f"{driver.name()} ({arch}), driver CUDA version {version_text(supported)}"
    driver.close()
    check_versions(tools, supported)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress("recording")
    build = build_recorder(out_dir / "build", arch, tools, cache=cache_folder())
    record_dir = out_dir / "record"
    status = capture.record_command(
        command,
        build,
        record_dir,
        capacity=capacity,
        ctas=ctas,
        kernel=kernel,
        launches=launches,
    )
    if status != 0:
        raise ValidationError(f"the recorded run failed. Its launch files are in {record_dir}.")
    paths = capture.import_recording(record_dir, tools.disassemblers)
    if not paths:
        raise ValidationError(
            f"the recorder saw no launch of a kernel whose name holds {kernel!r}."
        )
    traces = [Trace.load(path) for path in paths]
    _stop_on_dropped_records(traces)
    whole = [not _cut(trace, ctas) for trace in traces]
    if not any(whole):
        largest = max(math.prod(trace.metadata.get("grid") or [0]) for trace in traces)
        raise ValidationError(
            f"--ctas {ctas[0]}:{ctas[1]} kept only part of the CTAs of every launch, while "
            "Nsight Compute counts every CTA, therefore no count would compare like with like. "
            f"Run lanescope validate without --ctas, or with --ctas 0:{largest} to keep the "
            f"{largest} CTAs of the largest launch."
        )
    names = [str(trace.metadata.get("kernel", "")) for trace in traces]
    report = out_dir / "ncu" / "program.ncu-rep"
    progress("nsight")
    if launches:
        # No kernel had more recorded launches, and a later run would profile none.
        launches = max(collections.Counter(names).values())
    _profile_with_ncu(tools, command, report, kernel, launches)
    progress("comparing")
    if launches:
        found = [counter_comparison.read_report(_nth_report(report, n)) for n in range(launches)]
        kernels = _in_launch_order(names, found)
    else:
        kernels = counter_comparison.read_report(report)
    counter_comparison.dump_source_counters(kernels, out_dir / "ncu-metrics.json")
    paired, problems = _match_launch(traces, kernels, names, names)
    rows = [
        row
        for launch in paired
        if launch.trace is not None and launch.counters is not None and whole[launch.index]
        for row in counter_comparison.compare_launch_counters(
            launch.index, launch.trace, launch.counters
        )
    ]
    # Nsight Compute gives the short name of a C++ kernel, which reads better than the
    # mangled one.
    labels = [
        launch.counters.kernel.split("(")[0].strip() if launch.counters else name
        for launch, name in zip(paired, names, strict=True)
    ]
    lines = [f"# LaneScope validation of {' '.join(command)} on {gpu}", ""]
    lines += [*_trace_lines(traces, labels), *_cta_lines(traces, ctas), ""]
    if not tools.disassemblers:
        lines += [capture.NO_DISASSEMBLER, ""]
    lines += [*problems, "", *_metric_lines(kernels), ""]
    lines += [*_summary_lines(rows, []), "", *_mismatch_lines(rows, labels)]
    lines += _timing_lines(rows, labels)
    return _write_validation_files(out_dir, lines, rows, [])


def _stop_on_dropped_records(traces: list[Trace]) -> None:
    """Raise ValidationError when a full record buffer left accesses out of a launch.

    Counts with accesses left out fall short of those of Nsight Compute, which a comparison
    would report as misses. The error names the capacity that the largest launch needs.
    """
    lost = [trace for trace in traces if int(trace.metadata.get("dropped", 0))]
    if not lost:
        return
    dropped = sum(int(trace.metadata["dropped"]) for trace in lost)
    needed = max(
        int(trace.metadata.get("records", 0)) + int(trace.metadata["dropped"]) for trace in lost
    )
    largest = min(MAX_CAPACITY, capture.largest_capacity())
    advice = (
        f"The largest launch needs --capacity {needed}. Run lanescope validate again with "
        f"--capacity {needed}, or on a smaller run of the program."
        if needed <= largest
        else f"The largest launch needs {needed:,} records, more than the {largest:,} that one "
        "launch can keep. Check a smaller run of the program, such as one on a smaller input."
    )
    raise ValidationError(
        f"the record buffer filled up in {len(lost)} of {_launches(len(traces))} and left out "
        f"{dropped:,} accesses, therefore their counts would fall short of those of Nsight "
        f"Compute. {advice}"
    )


def _cta_lines(traces: list[Trace], ctas: tuple[int, int]) -> list[str]:
    """Return the line on the launches whose CTAs a --ctas range left out, if any."""
    first, count = ctas
    cut = sum(_cut(trace, ctas) for trace in traces)
    if not cut:
        return []
    return [
        f"The recorder kept CTAs {first} to {first + count - 1} of each launch, while Nsight "
        f"Compute counts every CTA, therefore the comparison leaves out {_launches(cut)} with "
        "more CTAs."
    ]


def _cut(trace: Trace, ctas: tuple[int, int]) -> bool:
    """Return whether a --ctas range left out CTAs of the launch of a trace."""
    first, count = ctas
    return first > 0 or first + count < math.prod(trace.metadata.get("grid") or [0])


def _launches(count: int) -> str:
    return f"{count} launch{'' if count == 1 else 'es'}"


def _quiet(stage: str) -> None:
    """Hear the stages of a check without a word, for a caller that asks for none."""


def summary_path(trace_path: pathlib.Path) -> pathlib.Path | None:
    """Return the validation.json of the GPU check that wrote a trace, or None for no check.

    The check writes its traces as record/trace-<n>.npz and its summary in the
    folder above.
    """
    if trace_path.parent.name != "record" or not TRACE_NAME.fullmatch(trace_path.stem):
        return None
    summary = trace_path.parent.parent / SUMMARY
    return summary if summary.is_file() else None


def read_check_rows(summary: pathlib.Path) -> CheckRows | None:
    """Return the launches and rows of the GPU check of a summary, or None without a list of rows.

    The check numbers its launches in the order of its trace files in record/.
    """
    traces = sorted(
        (
            path
            for path in (summary.parent / "record").glob("trace-*.npz")
            if TRACE_NAME.fullmatch(path.stem)
        ),
        key=lambda path: int(path.stem.split("-")[1]),
    )
    try:
        data = json.loads(summary.read_text())
    except (OSError, ValueError, RecursionError):
        # ValueError also covers a number with more digits than Python converts, and
        # RecursionError a summary nested deeper than the JSON reader goes.
        return None
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return None
    by_launch: dict[int, list[dict]] = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("launch"), int):
            by_launch.setdefault(row["launch"], []).append(row)
    return CheckRows({path: launch for launch, path in enumerate(traces)}, by_launch)


def measured_counts(
    trace_path: pathlib.Path, kernel: str, check: CheckRows | None = None
) -> dict[tuple[int, str], tuple[float | None, str]] | None:
    """Return the Nsight Compute counts of a checked trace by offset and quantity, with its SASS.

    Each row names its kernel, which must be the kernel of the trace. A trace of no
    check, or of a summary without a list of rows, gives None. `check` gives the rows
    that read_check_rows read before, which spares reading the summary for each trace.
    """
    summary = summary_path(trace_path)
    if summary is None:
        return None
    check = check or read_check_rows(summary)
    if check is None or trace_path not in check.launches:
        return None
    found: dict[tuple[int, str], tuple[float | None, str]] = {}
    for row in check.rows.get(check.launches[trace_path], []):
        offset, quantity, nsight = row.get("offset"), row.get("quantity"), row.get("nsight")
        # Nsight Compute names a C++ kernel with its signature, the recorder without it.
        name = row.get("kernel")
        if not isinstance(name, str) or name.split("(")[0].strip() != kernel:
            continue
        if isinstance(offset, int) and isinstance(quantity, str):
            value = None
            if isinstance(nsight, (int, float)) and not isinstance(nsight, bool):
                try:
                    value = float(nsight)
                except OverflowError:
                    value = None
                if value is not None and not math.isfinite(value):
                    value = None
            found[offset, quantity] = (value, str(row.get("sass", "")))
    return found


def predict_layouts(launches: list[Launch]) -> list[Prediction]:
    """Predict each layout kernel from its plain kernel, next to the counters of the first."""
    by_name = {launch.name: launch for launch in launches}
    predictions = []
    for kernel, plain, change, opcodes in PREDICTIONS:
        trace = by_name[plain].trace if plain in by_name else None
        if trace is None:
            continue
        changed = apply_layout_change(trace, infer_buffer(trace), change)
        counters = by_name[kernel].counters if kernel in by_name else None
        for kind, opcode in zip((Kind.STORE, Kind.LOAD), opcodes, strict=True):
            predicted = sum(
                c.achieved
                for c in count_instructions(changed)
                if c.space == Space.SHARED and c.kind == kind
            )
            measured = None
            if counters is not None:
                values = counters.quantity("shared_wavefronts")[1]
                hits = [
                    value
                    for offset, value in values.items()
                    if counter_comparison.opcode(counters.sass.get(offset, "")).split(".")[0]
                    == opcode
                ]
                measured = sum(hits) if hits else None
            predictions.append(Prediction(kernel, change.describe(), kind, predicted, measured))
    return predictions


def _profile_with_ncu(
    tools: Toolchain,
    command: list[str],
    report: pathlib.Path,
    kernel: str = "",
    launches: int = 0,
) -> None:
    """Profile the launches of a program whose kernel names hold `kernel` into `report`.

    With `launches` above zero, Nsight Compute profiles only the first `launches` of each
    kernel, as the recorder keeps them. It counts launches per kernel only for a single
    invocation, therefore each invocation takes a run of its own and a report of its own,
    which _nth_report names.
    """
    report.parent.mkdir(parents=True, exist_ok=True)
    (report.parent / "ncu.log").unlink(missing_ok=True)
    pattern = f".*{re.escape(kernel)}.*" if kernel else ".*"
    if not launches:
        # The recorder keeps a launch when any part of its mangled name holds the text, and
        # Nsight Compute matches the whole name, by default without namespaces or parameters.
        names = ["--kernel-name-base", "mangled", "--kernel-name", f"regex:{pattern}"]
        _run_ncu(tools, command, report, names if kernel else [])
        return
    # The fields of a kernel id end at each colon, which the pattern therefore leaves out.
    pattern = pattern.replace(":", ".")
    for index in range(launches):
        names = ["--kernel-name-base", "mangled", "--kernel-id", f"::regex:{pattern}:{index + 1}"]
        _run_ncu(tools, command, _nth_report(report, index), names)


def _nth_report(report: pathlib.Path, index: int) -> pathlib.Path:
    """Return the report of the launch `index` (from 0) of each kernel beside `report`."""
    return report.with_name(f"{report.stem}-launch-{index + 1}{report.suffix}")


def _in_launch_order(
    names: list[str], reports: list[list[counter_comparison.KernelCounters]]
) -> list[counter_comparison.KernelCounters]:
    """Return the counters of reports that each hold one launch of every kernel, in the order
    of the recorded launches, which `names` gives by their kernel.

    Counters that no recorded launch takes follow at the end, where the pairing names them.
    """
    pending = [list(found) for found in reports]
    seen: collections.Counter[str] = collections.Counter()
    ordered = []
    for name in names:
        index = seen[name]
        seen[name] += 1
        found = pending[index] if index < len(pending) else []
        match = next(
            (item for item in found if name in (item.mangled, item.kernel.split("(")[0].strip())),
            None,
        )
        if match is not None:
            found.remove(match)
            ordered.append(match)
    return ordered + [item for found in pending for item in found]


def _run_ncu(tools: Toolchain, command: list[str], report: pathlib.Path, names: list[str]) -> None:
    assert tools.ncu is not None
    # The source counters hold every count the comparison reads. The full set of sections
    # makes a report of a few gigabytes for a thousand launches, too large to load.
    result = subprocess.run(
        [str(tools.ncu), "--section", "SourceCounters", "--import-source", "no",
         "--force-overwrite", *names, "--export", str(report), *command],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    with (report.parent / "ncu.log").open("a") as log:
        log.write(result.stdout + result.stderr)
    if "ERR_NVGPUCTRPERM" in result.stdout + result.stderr:
        raise ValidationError(
            "Nsight Compute has no access to the GPU counters. On WSL2, enable "
            "'Allow access to the GPU performance counters to all users' in the NVIDIA "
            "Control Panel of Windows (Desktop, Enable Developer Settings) and run again."
        )
    if result.returncode != 0 or not report.exists():
        raise ValidationError(
            f"Nsight Compute failed. Its output is in {report.parent / 'ncu.log'}."
        )


def _trace_lines(traces: list[Trace], names: list[str]) -> list[str]:
    records = sum(len(trace) for trace in traces)
    dropped = sum(int(trace.metadata.get("dropped", 0)) for trace in traces)
    lines = [
        f"The recorder wrote {len(traces)} launches of {len(names)} "
        f"with {records} warp-level accesses."
    ]
    if dropped:
        lines.append(f"It dropped {dropped} accesses for lack of buffer space.")
    empty = [
        names[i] if i < len(names) else str(i) for i, trace in enumerate(traces) if len(trace) == 0
    ]
    if empty:
        lines.append(f"These launches have no records: {', '.join(empty)}.")
    return lines


def _metric_lines(kernels: list[counter_comparison.KernelCounters]) -> list[str]:
    if not kernels:
        return ["Nsight Compute reported no kernels."]
    lines = ["| Quantity | Nsight Compute metric |", "|---|---|"]
    for quantity in counter_comparison.QUANTITIES:
        # A kernel without global accesses reports no global metric at all.
        names = (kernel.quantity(quantity)[0] for kernel in kernels)
        lines.append(f"| {quantity} | {next(filter(None, names), None) or 'not found'} |")
    return lines


def _summary_lines(
    rows: list[counter_comparison.CounterComparison],
    groups: list[tuple[str, list[calibration.Case]]],
) -> list[str]:
    timing = sum(row.timing_dependent for row in rows)
    rows = [row for row in rows if not row.timing_dependent]
    matched = sum(row.matches for row in rows)
    lines = [f"LaneScope matches Nsight Compute in {matched} of {len(rows)} instruction counts."]
    if timing:
        lines.append(
            f"It leaves out {timing} count{'' if timing == 1 else 's'} of compare-and-swap loops "
            "as timing-dependent: warps of one CTA update the same shared words there, and the "
            "passes of such a loop depend on how the warps interleave, which differs from run "
            "to run."
        )
    unseen = {(row.launch, row.offset): row.opcode for row in rows if not row.seen}
    if unseen:
        opcodes = collections.Counter(unseen.values()).most_common()
        named = ", ".join(f"{opcode} in {count}" for opcode, count in opcodes)
        lines.append(
            f"Nsight Compute counts {len(unseen)} instructions that the traces never hold, "
            f"which count as misses: {named}."
        )
    start = 0
    for label, cases in groups:
        group = [row for row in rows if start <= row.launch < start + len(cases)]
        lines.append(
            f"The {len(cases)} {label} give {sum(row.matches for row in group)} of {len(group)}."
        )
        start += len(cases)
    lines.append("")
    lines += ["| Opcode and quantity | Matched | Total |", "|---|---|---|"]
    for key, entry in counter_comparison.summarize(rows).items():
        lines.append(f"| {key} | {entry['matched']} | {entry['total']} |")
    return lines


def _prediction_lines(predictions: list[Prediction]) -> list[str]:
    lines = [
        "| Kernel | Change | Kind | Predicted wavefronts | Measured |",
        "|---|---|---|---|---|",
    ]
    for p in predictions:
        measured = "n/a" if p.measured is None else f"{p.measured:g}"
        lines.append(
            f"| {p.kernel} | {p.change} | {p.kind.name.lower()} | {p.predicted} | {measured} |"
        )
    return lines


def _mismatch_lines(
    rows: list[counter_comparison.CounterComparison], names: list[str]
) -> list[str]:
    return _count_table(
        [row for row in rows if not row.matches and not row.timing_dependent], names
    )


def _timing_lines(rows: list[counter_comparison.CounterComparison], names: list[str]) -> list[str]:
    """Return the table of the timing-dependent counts, or no lines without any."""
    timing = [row for row in rows if row.timing_dependent]
    if not timing:
        return []
    return ["", "Timing-dependent counts, left out above:", "", *_count_table(timing, names)]


def _count_table(rows: list[counter_comparison.CounterComparison], names: list[str]) -> list[str]:
    lines = [
        "| Launch | Offset | SASS | Quantity | LaneScope | Nsight Compute |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        name = names[row.launch] if row.launch < len(names) else str(row.launch)
        nsight = "n/a" if row.nsight is None else f"{row.nsight:g}"
        lines.append(
            f"| {name} | {row.offset:#x} | {row.sass} | {row.quantity} "
            f"| {row.lanescope} | {nsight} |"
        )
    return lines


def matched_counts(rows: list[dict]) -> tuple[int, int]:
    """Return the matched and total counts of summary rows, leaving out timing-dependent ones."""
    counted = [row for row in rows if not row.get("timing_dependent")]
    return sum(bool(row["matches"]) for row in counted), len(counted)


def _write_validation_files(
    out_dir: pathlib.Path,
    lines: list[str],
    rows: list[counter_comparison.CounterComparison],
    predictions: list[Prediction],
) -> pathlib.Path:
    payload = {
        "rows": [dataclasses.asdict(row) | {"matches": row.matches} for row in rows],
        "predictions": [dataclasses.asdict(p) | {"kind": p.kind.name.lower()} for p in predictions],
    }
    (out_dir / SUMMARY).write_text(json.dumps(payload, indent=1))
    summary = out_dir / "validation.md"
    summary.write_text("\n".join(lines) + "\n")
    return summary
