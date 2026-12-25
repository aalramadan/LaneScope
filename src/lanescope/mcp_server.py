import argparse
import inspect
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Annotated

import lanescope
from lanescope import __version__, kernel_times, recording_comparison, trace_reports
from lanescope.commands import argument_types, trace_views
from lanescope.commands.layout_changes import worst_fixable_line
from lanescope.cuda import install_extras
from lanescope.fixes.layouts import Buffer, Change, ColumnMajor, Padding, XorSwizzle
from lanescope.model.counters import count_instructions, worst_first
from lanescope.recorder import capture
from lanescope.summary import MAX_TRACES, UNITS, read_many, summarize_files, trace_files
from lanescope.summary_text import missing_path, no_trace_files
from lanescope.tpu import chips
from lanescope.trace import Space, Trace

try:
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.server.mcpserver.resolve import ListRoots, Resolve
    from mcp.types import ListRootsResult, ToolAnnotations
except ImportError:  # The MCP SDK is an optional dependency.
    Context = MCPServer = ToolError = ListRoots = Resolve = ListRootsResult = None
    ToolAnnotations = None

# A program that runs longer than this under record or time is stopped, unless the call
# gives another limit.
DEFAULT_TIMEOUT = 600.0
# The record tool lists this many traces of a recording, and counts the others.
LISTED_TRACES = 50
# The record and time tools run the command line of this package in a process of its own,
# which keeps the output of the program away from the messages of the protocol.
LANESCOPE = [sys.executable, "-m", "lanescope"]
# A failed run quotes this many of the last lines of the error output of its program.
QUOTED_LINES = 5
# The arguments that name files or folders, which a relative path names inside a root of
# the client, or inside the folder of the server for a client without roots.
PATH_ARGUMENTS = ("trace_path", "recording_path", "before_path", "after_path", "working_folder")
# What a coding agent reads first: the loop of a fix and when to use each tool.
INSTRUCTIONS = """\
LaneScope counts the shared-memory bank conflicts and global-memory sectors of CUDA \
kernels as Nsight Compute does, from a recording of their memory accesses, and ranks \
the layout changes that remove them. The loop of a fix:
1. record runs a CUDA program under the recorder and writes a recording folder. The \
server offers it when it runs as lanescope mcp --allow-run; otherwise run lanescope \
record --out FOLDER -- ./my_app in a shell.
2. summary ranks the kernels and source lines of a recording by their extra wavefronts \
and sectors. Use it first on every recording; each line names its trace and pc.
3. suggest ranks paddings, swizzles, column layouts, and packings of rows of the shared \
buffer of the worst line, or of a trace and pc that summary names, with the C++ of each change.
4. whatif predicts the counts of one chosen change before the code changes, such as a \
padding that the code can take more easily than the best change.
5. After the change, record the new build into a second folder. time runs the stored \
commands of both folders in turns and measures each kernel; it also needs --allow-run.
6. compare sets the second recording against the first, with the counts and, after time, \
the speedup of each kernel.
explain and lanes show the counts of every instruction of a trace and the lanes of one \
access, for a closer look at a line. A tool that takes a trace also takes a recording \
folder and then reads the trace of its worst line. A relative path names a file in a \
root of the client; an absolute path always works. With --allow-run, tpu_check and \
tpu_suggest compile the Pallas kernels of a JAX function for a TPU without one and rank \
their block sizes by the cycles that the TPU compiler estimates."""


def explain(trace_path: str) -> dict:
    """Return the shared wavefronts and global sectors of every instruction, worst first.

    An instruction with data_dependent true has bank conflicts that follow the values the
    kernel reads, such as the bins of a histogram, and excess_range gives the fewest and the
    most extra wavefronts of one of its warps; suggest ranks layout changes on such
    instructions with the warps whose conflicts each lowers. An instruction with
    guessed_zero_fill has counts that rest on an inferred address of a cp.async lane that
    fills zeros, which the recording hides. One with without_opcode_rules is a shared access
    of a kernel whose instruction listing could not be read, counted as a plain load or store
    even where it is an ldmatrix, a cp.async, or a shared atomic. launch gives the recorded
    launch: the threads and the shared memory of a block, shared_bytes being a lower bound
    when lower_bound is true, the blocks per SM in blocks with the limit of each of shared
    memory, threads, the device, registers (by_registers, null without a register count,
    which makes the blocks an upper bound), and the driver (by_driver, which also counts
    block barriers, null where it allows as many blocks as the others), limited_by naming
    the limits that set them, and a sentence to show. It is null for a trace without device
    facts, such as one recorded by an earlier version. After lanescope time of the
    recording, the shared memory is the one measured at launch, with lower_bound false. A
    recording folder in trace_path stands for the trace of its worst line, which picked names
    with the pc of that line.
    """
    path, picked = _picked(trace_path)
    trace, resources = _load(path)
    return _with_picked(picked, trace_reports.explain(trace, resources))


def lanes(trace_path: str, pc: str = "") -> str:
    """Return the lane-by-bank or lane-by-sector view of the worst access of an instruction.

    For an instruction whose conflicts follow the values the kernel reads, a last line says
    that a layout change may remove a part of them and that lanescope suggest ranks each
    change on the recorded values. A recording folder in trace_path stands for the trace of
    its worst line, and pc for that line by default; a first line then names both. Without
    pc, a trace file shows its worst instruction.
    """
    path, picked = _picked(trace_path)
    trace = Trace.load(path)
    if pc:
        address = _address(pc)
    elif picked is not None and picked["pc"] is not None:
        address = int(picked["pc"], 16)
    else:
        counters = worst_first(count_instructions(trace))
        if not counters:
            raise ValueError(f"{path} holds no memory access")
        address = counters[0].pc
    trace_views.require_pc(trace, address)
    view = trace_reports.lanes(trace, address)
    if picked is not None:
        view = f"pc {address:#x} of {path}, the trace of the worst line in {trace_path}\n\n{view}"
    note = trace_views.data_dependent_lanes_note(trace, address)
    return f"{view}\n\n{note}" if note else view


def whatif(
    trace_path: str,
    buffer_start: int,
    buffer_size: int,
    pad_row_bytes: int = 0,
    pad_bytes: int = 0,
    swizzle_bits: int = 0,
    swizzle_base: int = -1,
    swizzle_shift: int = 0,
    columns_row_bytes: int = 0,
    columns_element_bytes: int = 0,
    kept_pcs: list[str] | None = None,
    params: dict | None = None,
) -> dict:
    """Predict the counters after a layout change of a shared buffer.

    Give pad_row_bytes and pad_bytes for a padding of each row, swizzle_bits, swizzle_base,
    and swizzle_shift for the CuTe Swizzle<bits, base, shift> on byte offsets, or
    columns_row_bytes and columns_element_bytes to store the rows of the buffer by columns
    of elements. Or give in params the params of a change that suggest lists, which also covers
    its packed rows with an XOR per 128-byte line. Give exactly one of the four. split_pcs
    names the instructions with lanes inside and outside the buffer, of which the change moves
    only the lanes inside.
    split_accesses gives the pcs of the plain loads and stores whose alignment the change
    breaks, which the compiler then issues as narrower ones, or null; the counters after
    count them as accesses of into_bytes bytes. kept_pcs names stores that clear the buffer
    in storage order and keep their index, as storage_order of a change of suggest does, and
    storage_order gives their lines, or null. launch
    says what the extra bytes do to the launch of the kernel: the outcome (same launch,
    fits, fewer blocks, or over the limit), the shared memory of a block before and after in
    bytes_before and bytes_after, whether it is a lower bound, the blocks per SM in
    blocks_before and blocks_after with the limit of each of shared memory, threads, the
    device, and registers (by_registers, null without a register count), the shared memory
    limit it stays under in limit_before and limit_after (default, opt-in, or beyond the
    opt-in), and a sentence to show. It is null for a trace without device facts. A
    recording folder in trace_path stands for the trace that suggest picks in it, the one
    of its worst line that a layout change can fix, which picked names with its pc.
    """
    change: Change
    given = (pad_row_bytes, swizzle_bits, columns_row_bytes, params)
    if sum(bool(first) for first in given) > 1:
        raise ValueError("give only one of a padding, a swizzle, a column layout, and params")
    buffer = Buffer(buffer_start, buffer_size)
    if params:
        change = trace_reports.change_from_params(params)
    elif pad_row_bytes:
        # A missing pad_bytes takes its default of zero, a padding that changes nothing.
        if pad_bytes <= 0:
            raise ValueError("a padding needs pad_bytes above zero, such as 4")
        change = Padding(pad_row_bytes, pad_bytes)
    elif swizzle_bits:
        if swizzle_base < 0:
            raise ValueError("a swizzle needs swizzle_base, such as 2 for 4-byte accesses")
        change = XorSwizzle(swizzle_bits, swizzle_base, swizzle_shift)
    elif columns_row_bytes:
        if columns_element_bytes <= 0:
            raise ValueError("a column layout needs columns_element_bytes, such as 4 for floats")
        change = ColumnMajor.of_buffer(buffer, columns_row_bytes, columns_element_bytes)
    else:
        raise ValueError(
            "give pad_row_bytes for a padding, swizzle_bits for a swizzle, or columns_row_bytes "
            "for a column layout, or the params of a change that suggest lists"
        )
    path, picked = pathlib.Path(trace_path), None
    if path.is_dir():
        picked = worst_fixable_line(path)
        path = pathlib.Path(picked["trace"])
    trace, resources = _load(path)
    kept = [_address(pc) for pc in kept_pcs or []]
    for pc in kept:
        trace_views.require_pc(trace, pc, Space.SHARED)
    return _with_picked(picked, trace_reports.whatif(trace, buffer, change, resources, kept))


def suggest(
    trace_path: str,
    pc: str = "",
    buffer_start: int = 0,
    buffer_size: int = 0,
    limit: int = 5,
    element_bytes: int = 0,
    same_launch: bool = False,
) -> dict:
    """Rank paddings, swizzles, column layouts, and packings of rows of a shared buffer.

    Each change gives the excess wavefronts of the buffer, and with counts_above true also
    those of the shared arrays above it, which some padding alters, and the excess global sectors of
    the cp.async copies that fill it, before and after the change, and its C++ forms in
    forms for elements of element_bytes bytes, by default the width that most accesses use.
    Give buffer_start and buffer_size for a known buffer. Otherwise the buffer is the range
    that the instruction at pc touches, the worst shared instruction by default, or that
    range grown through the instructions that overlap it, whichever a change helps more:
    inferred names the pc and whether the range grew, and passed_over gives the other range
    with the excess wavefronts that its best change removes, against removed in the chosen
    buffer. The ranking counts the instructions with fixed lane patterns.
    dependent_instructions lists those whose conflicts follow the input values with their
    excess before and after the first change, the least excess that one change leaves them
    in fewest_excessive with that change, fewest_warps_lowered of their
    fewest_warps_with_excess warps whose excess it lowers, and layout_helps, true when it
    lowers a tenth of their excess in more warps than luck does. dependent_fewest gives the
    same for all of them together. ranks_dependent is true when the search starts from an
    instruction that follows the input values: the ranking then counts every instruction on
    its recorded values and keeps only changes that help in more warps than luck does, which
    may help less on other inputs. Each change then gives warps_lowered of its
    warps_with_excess warps whose excess it lowers, each null otherwise. split_pcs names the
    instructions with lanes inside and outside the buffer. tried counts the changes that fit
    the buffer, and with no change found, note says that none of them lowers the excess.
    screened, for a buffer of more distinct accesses than a full count of every change
    takes, gives the sample on which each change was estimated, the distinct accesses, and
    the best estimates that were counted in full and alone are listed; null otherwise.
    Each change gives in launch what its extra bytes do to the launch of the kernel, as
    whatif does, and in split_accesses the plain loads and stores whose alignment it
    breaks, as whatif does. storage_order, null for most changes, names the lines whose
    stores clear the whole buffer in storage order and keep their index under the change,
    with their pcs and a sentence to show. Such a change holds only where each of these lines
    writes one value everywhere, which the trace does not show, therefore check the source or
    ask the user. wide_accesses names the plain accesses of bytes bytes that the
    compiler can split under the code of a swizzle or a column layout for narrower elements,
    which then removes less than predicted; element_bytes of that size keeps them whole.
    Among changes of equal counts, one that keeps every access aligned ranks first, then one
    that keeps the launch. The top-level launch gives the recorded launch as explain does,
    with limited_by naming the limits of shared memory, threads, the device, registers, or
    the driver that set its blocks per SM.
    Both are null for a trace without device facts. same_launch lists only the changes that
    keep the blocks per SM and stay inside the limit, and launch_left_out counts the others.
    A recording folder in trace_path, without pc and buffer, stands for the trace of its
    worst line that a layout change can fix, which picked names with its pc, kernel, and
    excessive wavefronts.
    """
    if buffer_start and not buffer_size:
        raise ValueError("a buffer needs buffer_size beside buffer_start")
    buffer = Buffer(buffer_start, buffer_size) if buffer_size else None
    path = pathlib.Path(trace_path)
    picked = None
    if path.is_dir():
        if pc or buffer is not None:
            raise ValueError(
                "a recording folder takes no pc or buffer; give one of its traces, such as the "
                "trace that summary names for the line"
            )
        picked = worst_fixable_line(path)
        path, pc = pathlib.Path(picked["trace"]), picked["pc"]
    trace, resources = _load(path)
    if pc:
        trace_views.require_pc(trace, _address(pc), Space.SHARED)
    return _with_picked(
        picked,
        trace_reports.suggest(
            trace,
            buffer,
            _address(pc) if pc else None,
            limit,
            element_bytes or None,
            same_launch,
            resources,
        ),
    )


def summary(recording_path: str, limit: int = 20, kernel: str = "") -> dict:
    """Rank the kernel templates and source lines of a recording by extra wavefronts and sectors.

    Give the folder of a recording or a trace file. With kernel, the answer adds up only the
    kernels whose name holds this text. Each entry of kernels is one template,
    such as cub::DeviceMergeSortBlockSortKernel, and lists its kernel instances in
    instances. A source line adds up over the instances of its template. The answer keeps
    the worst lines of each unit up to the limit. Each line names the trace and the PC that
    the other tools take, and data_dependent says whether its conflicts follow the input
    values over all launches, with excess_range the fewest and the most extra units of one
    warp. A layout change may remove a part of such conflicts, and suggest ranks each
    change on the recorded values. A line inlined from another file, such as a header,
    keys on its origin there, with the call line in file, line, and source. After
    lanescope time, each kernel gives time_ns, its median time over the rounds, and times
    gives the kernel time of the run. unreadable_times names each kernel-times.json that
    could not be read, whose run keeps its counts without times. A line flags with
    guessed_zero_fill and without_opcode_rules the estimated counts that explain describes.
    partial_recordings lists each run whose recording left part of the program out: the
    kernel filter with the launches it left out in filtered; the ctas range as FIRST, COUNT
    when it left thread blocks out, with beyond_ctas the launches that have blocks outside it
    and largest_grid the most blocks of one of them, since lanescope record keeps the first
    64 blocks of each launch by default while kernel times cover every block; the
    launch_limit with the later launches it left out in beyond_limit; and the launches left
    out by memory_limit, allocation_failed, without_patches, graph_not_recorded, and
    unfinished. launch_blocks gives for each run pairs of thread blocks and launches, 0
    blocks for a trace without its grid. dropped counts the accesses that a full record
    buffer left out, with the launches in traces, those of them whose kernel another launch
    recorded whole in recorded_elsewhere, and the --capacity that the others need in capacity.
    time_modules above 1 marks a kernel name that several modules share, whose time adds up
    all of them.
    """
    # A negative limit would slice lines off the end of each unit.
    if limit < 0:
        raise ValueError("limit must be zero or more")
    root = pathlib.Path(recording_path)
    if not root.exists():
        raise ValueError(missing_path(recording_path))
    paths = trace_files(root, MAX_TRACES)
    if not paths:
        raise ValueError(no_trace_files(recording_path))
    data = summarize_files(paths, read_many(paths), kernel=kernel)
    kept = [
        line for unit in UNITS for line in [x for x in data["lines"] if x["unit"] == unit][:limit]
    ]
    return data | {"lines": kept}


def compare(before_path: str, after_path: str) -> dict:
    """Compare two recordings, such as before and after a fix, by kernel template.

    Give a recording folder or a trace file for each side. Each row of kernels gives the
    launches, the wavefronts and sectors (achieved, ideal, excessive), and the median
    time_ns over the rounds of lanescope time of each side, with time_range_ns over the
    rounds and the speedup, before over after. within_spread is true where the ranges of
    the rounds lie apart by less than the larger spread of the two sides, its slowest round
    minus its fastest, and a Mann-Whitney U test of the rounds finds no difference at the 5%
    level, which makes no speedup claim. matched_instances is all where both
    sides hold the same instances of the template, some where the row adds up only the
    shared ones, and none where the instances differ and the row adds up all of them.
    only_before and only_after list the templates of one side alone, and the instances of
    one side alone with their kernel. total adds up every kernel of each side. timed gives
    the rounds of each side, or null for a side that lanescope time has not timed.
    unreadable_times names each kernel-times.json that could not be read.
    partial_recordings and dropped give for each side what its recording left out, as
    summary does, such as the thread blocks beyond the ctas range in beyond_ctas.
    same_recording is true when the two sides name one recording, and counts then match.
    commands gives the stored command of each side, or null for a side without one; two
    commands that differ, such as two builds of one program, are the normal use. options
    names each record option, such as ctas, that differs, whose counts then compare
    different work.
    """
    before, after = pathlib.Path(before_path), pathlib.Path(after_path)
    data = recording_comparison.compare_summaries(
        recording_comparison.read_side(before), recording_comparison.read_side(after)
    )
    return data | recording_comparison.recording_differences(before, after)


def record(
    command: list[str],
    working_folder: str,
    out_folder: str,
    kernel: str = "",
    ctas: str = "",
    launches: int = 0,
    capacity: int = 0,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> dict:
    """Run a CUDA program under the recorder, as lanescope record does, and import its traces.

    command holds the program and its arguments, one item each, with no shell between
    them. The program runs in working_folder, and out_folder, relative to it unless
    absolute, receives the traces. A recording into a folder that holds one replaces it.
    kernel records only the kernels whose C++ name holds the text, ctas takes FIRST:COUNT
    of the CTAs of each launch (0:64 by default), launches records the first launches of
    each kernel in each module, and capacity the records kept per launch. A program still
    running after timeout_seconds is stopped. The answer gives the folder, its traces,
    recording with the fate of the launches as recording.json gives it, run with the
    command and the options that lanescope time and compare read, and messages with the
    notes of the recorder, such as lost records. Then summary ranks the conflicts, time times the
    kernels, and compare sets a recording after a fix against the one before.
    """
    if not command or not all(isinstance(part, str) and part for part in command):
        raise ValueError("command needs the program and its arguments as a list of strings")
    cwd = pathlib.Path(working_folder).resolve()
    if not cwd.is_dir():
        raise ValueError(f"no such working folder: {working_folder}")
    if ctas:
        try:
            argument_types.ctas(ctas)
        except argparse.ArgumentTypeError:
            raise ValueError(
                f"ctas takes FIRST:COUNT with a positive count, such as 0:64, got {ctas!r}"
            ) from None
    out = cwd / out_folder
    arguments = ["record", "--out", str(out)]
    for option, value in (("--kernel", kernel), ("--ctas", ctas)):
        if value:
            arguments += [option, value]
    for option, count in (("--launches", launches), ("--capacity", capacity)):
        if count:
            arguments += [option, str(count)]
    done = _run_lanescope([*arguments, "--", *command], cwd, timeout_seconds)
    traces = sorted(out.glob("trace-*.npz"), key=lambda path: int(path.stem.split("-")[1]))
    return {
        "out": str(out),
        "traces": [str(path) for path in traces[:LISTED_TRACES]],
        "trace_count": len(traces),
        "recording": _json_file(out / capture.MANIFEST),
        "run": _json_file(out / kernel_times.RUN_FILE),
        "messages": _messages(done.stderr),
    }


def time(folders: list[str], rounds: int = 5, timeout_seconds: float = DEFAULT_TIMEOUT) -> dict:
    """Time every kernel of the stored command of each recording folder, as lanescope time does.

    Each folder runs the command that lanescope record stored in it, without the recorder,
    rounds times in turns over the folders, such as the recordings before and after a fix.
    A run still going after timeout_seconds is stopped. The answer gives for each folder
    its kernel times as kernel-times.json holds them: per kernel the launches and the
    nanoseconds of each round, the modules that share its name, and its launch_resources
    (block size, static and dynamic shared memory, and registers), which make the launch
    of explain, suggest, and whatif exact. messages holds the notes of the timing.
    """
    if not folders:
        raise ValueError("folders needs at least one recording folder")
    if rounds < 1:
        raise ValueError("rounds must be one or more")
    paths = [pathlib.Path(folder).resolve() for folder in folders]
    done = _run_lanescope(
        ["time", "--rounds", str(rounds), *map(str, paths)], pathlib.Path.cwd(), timeout_seconds
    )
    return {
        "folders": [
            {"folder": str(path), "times": kernel_times.read_times(path)} for path in paths
        ],
        "messages": _messages(done.stderr),
    }


def tpu_check(
    target: str,
    working_folder: str,
    inputs: str = "inputs",
    settings: list[str] | None = None,
    chip: str = "",
    lines: int = 8,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> dict:
    """Compile the Pallas kernels of a JAX function for a TPU, as lanescope tpu check does.

    It needs no TPU and changes no file. target is FILE[:FUNCTION], the function kernel by
    default, with FILE relative to working_folder, where the command runs. inputs names
    the shapes and dtypes of the arguments in that file, or a function that returns them,
    settings holds NAME=VALUE keyword values of the function, and chip the TPU generation,
    v5e by default. The answer gives the text of the command in report, with the estimated
    cycles, spills, VMEM buffers, and the lines busiest source lines of each kernel, and its
    JSON in result: the target, the chip with its VMEM limit, and in current the setting
    with its error, its kernels, grid_gaps that may make the result wrong, and
    loaded_decisions, the branches and loops whose loaded values the estimate takes as zero.
    compiled is false when the compile failed, whose reason report and current.error give.
    """
    options = ["--lines", str(lines)]
    return _tpu("check", target, working_folder, inputs, settings, chip, options, timeout_seconds)


def tpu_suggest(
    target: str,
    working_folder: str,
    tries: list[str],
    inputs: str = "inputs",
    settings: list[str] | None = None,
    chip: str = "",
    top: int = 10,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> dict:
    """Rank the block sizes or other keyword values of a Pallas kernel, as lanescope tpu suggest.

    It compiles each combination of the tries, such as bm=128,256,512, for a TPU without
    one and ranks them by the cycles that the TPU compiler estimates, which a timed run on
    the TPU should confirm. It changes no file. target, working_folder, inputs, settings,
    and chip are those of tpu_check, and top the settings that report shows. result gives
    the current setting in current and the others in others, each with its params, its
    error, and its kernels. compiled is false when no setting compiled.
    """
    if not tries:
        raise ValueError("tries needs at least one NAME=V1,V2, such as bm=128,256")
    options = ["--top", str(top)] + [part for values in tries for part in ("--try", values)]
    return _tpu("suggest", target, working_folder, inputs, settings, chip, options, timeout_seconds)


TOOLS = (explain, lanes, whatif, suggest, summary, compare)
# The tools that run programs, which a server offers only with --allow-run.
RUN_TOOLS = (record, time)
# The tools that compile and run the JAX code of a file for a TPU, also only with --allow-run.
TPU_TOOLS = (tpu_check, tpu_suggest)


def _tpu(
    action: str,
    target: str,
    working_folder: str,
    inputs: str,
    settings: list[str] | None,
    chip: str,
    options: list[str],
    timeout: float,
) -> dict:
    """Run lanescope tpu with an action and return its report, its JSON, and its messages."""
    if chip and chip not in chips.CHIPS:
        raise ValueError(f"chip takes one of {', '.join(sorted(chips.CHIPS))}, not {chip!r}")
    cwd = pathlib.Path(working_folder)
    arguments = ["tpu", action, target, "--inputs", inputs]
    arguments += [part for setting in settings or () for part in ("--set", setting)]
    if chip:
        arguments += ["--chip", chip]
    with tempfile.TemporaryDirectory(prefix="lanescope-tpu-") as folder:
        result = pathlib.Path(folder) / "result.json"
        done = _run_lanescope([*arguments, *options, "--json", str(result)], cwd, timeout, (0, 1))
        return {
            "report": done.stdout,
            "result": _json_file(result),
            "compiled": done.returncode == 0,
            "messages": _messages(done.stderr),
        }


def _load(path: pathlib.Path) -> tuple[Trace, list[dict]]:
    """Return a trace with the launch configurations that lanescope time measured for it."""
    trace = Trace.load(path)
    return trace, kernel_times.trace_launch_resources(path, trace.metadata)


def _picked(trace_path: str) -> tuple[pathlib.Path, dict | None]:
    """Return the trace file of a path, with the trace and the PC picked in a recording folder."""
    path = pathlib.Path(trace_path)
    if not path.is_dir():
        return path, None
    trace, pc = trace_views.worst_trace(path)
    return trace, {"trace": str(trace), "pc": pc}


def _with_picked(picked: dict | None, data: dict) -> dict:
    return data if picked is None else {"picked": picked} | data


def _address(pc: str) -> int:
    try:
        return int(pc, 0)
    except ValueError:
        raise ValueError(f"pc takes an address such as 0x120, not {pc!r}") from None


def _client_roots(ctx: Context) -> ListRoots | None:
    """Ask the client for its roots, where it declared that it has them."""
    capabilities = ctx.client_capabilities
    if capabilities is None or capabilities.roots is None:
        return None
    assert ListRoots is not None
    return ListRoots()


def _root_folders(roots: ListRootsResult | None) -> list[pathlib.Path]:
    """Return the local folders of the roots of a client."""
    if roots is None:
        return []
    locations = [urllib.parse.urlparse(str(root.uri)) for root in roots.roots]
    return [
        pathlib.Path(urllib.request.url2pathname(location.path))
        for location in locations
        if location.scheme == "file"
    ]


def _resolved(given: str, roots: list[pathlib.Path]) -> str:
    """Return the absolute path of a file or folder that a tool takes, which must exist.

    A relative path names the first root of the client that holds it, or the folder of the
    server for a client without roots.
    """
    path = pathlib.Path(given).expanduser()
    if path.is_absolute():
        if not path.exists():
            closest = next(parent for parent in path.parents if parent.exists())
            raise ValueError(
                f"no such file or folder: {given}. The closest folder that exists is {closest}."
            )
        return str(path)
    bases = roots or [pathlib.Path.cwd()]
    for base in bases:
        if (base / path).exists():
            return str(base / path)
    if roots:
        where = f"in any root of the client: {', '.join(map(str, roots))}"
    else:
        where = f"in {bases[0]}, the folder of this server, since the client names no roots"
    raise ValueError(f"no such file or folder: {given} {where}. Give an absolute path.")


def build_mcp_server(allow_run: bool = False):
    """Return an MCP server with the LaneScope tools, and with record and time on request."""
    if MCPServer is None:
        raise ImportError(f"the MCP server needs {install_extras.install_command('mcp')}")
    mcp = MCPServer(
        "lanescope",
        version=__version__,
        instructions=INSTRUCTIONS,
    )
    assert ToolAnnotations is not None
    for tool in TOOLS:
        reading = ToolAnnotations(read_only_hint=True, open_world_hint=False)
        mcp.tool(annotations=reading)(_reported(tool))
    # record replaces the recording in its folder and time the kernel times of each folder.
    running = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)
    for tool in RUN_TOOLS if allow_run else ():
        mcp.tool(annotations=running)(_reported(tool))
    # The TPU tools write no file, but they run the Python code of the target.
    compiling = ToolAnnotations(read_only_hint=True, open_world_hint=True)
    for tool in TPU_TOOLS if allow_run else ():
        mcp.tool(annotations=compiling)(_reported(tool))
    return mcp


def _run_lanescope(
    arguments: list[str], cwd: pathlib.Path, timeout: float, accepted: tuple[int, ...] = (0,)
) -> subprocess.CompletedProcess:
    """Run a command of the lanescope command line and return it, raising ValueError on failure.

    The command runs in a session of its own, which lets a time limit stop the program
    that it runs as well. A status outside accepted is a failure.
    """
    source = str(pathlib.Path(lanescope.__file__).parent.parent)
    path = os.environ.get("PYTHONPATH")
    env = dict(os.environ, PYTHONPATH=f"{source}{os.pathsep}{path}" if path else source)
    process = subprocess.Popen(
        [*LANESCOPE, *arguments],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise ValueError(
            f"the program still ran after {timeout:g} s and was stopped. A program that waits "
            "for input or hangs never ends; a longer run needs a larger timeout_seconds."
        ) from None
    if process.returncode not in accepted:
        # The last message of the command line says why it stopped, and the program's own
        # last lines of error output often say why it failed.
        messages = _messages(err)
        program = [line for line in err.splitlines() if not line.startswith("lanescope: ")]
        reason = messages[-1] if messages else f"lanescope exited with status {process.returncode}"
        if program:
            reason += f" The last lines of its error output: {' | '.join(program[-QUOTED_LINES:])}"
        raise ValueError(reason)
    return subprocess.CompletedProcess(process.args, process.returncode, out, err)


def _messages(stderr: str) -> list[str]:
    """Return the messages of the command line in its error output, without their prefix."""
    prefix = "lanescope: "
    return [line[len(prefix) :] for line in stderr.splitlines() if line.startswith(prefix)]


def _json_file(path: pathlib.Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _reported(tool: Callable) -> Callable:
    """Return a tool that takes its paths in the roots of the client and reports its errors.

    The SDK hides the text of unexpected exceptions, while an agent needs the reason to
    correct its call. A ToolError reaches the agent with its message.
    """
    assert ToolError is not None and Resolve is not None and ListRootsResult is not None
    reported = ToolError

    def call(roots: ListRootsResult | None, **arguments):
        try:
            folders = _root_folders(roots)
            for name in PATH_ARGUMENTS:
                if name in arguments:
                    arguments[name] = _resolved(arguments[name], folders)
            if "folders" in arguments:
                arguments["folders"] = [
                    _resolved(folder, folders) for folder in arguments["folders"]
                ]
            return tool(**arguments)
        except (ValueError, OSError) as error:
            raise reported(str(error)) from error

    # The SDK fills a parameter marked with Resolve from the client and keeps it out of the
    # arguments that the agent sees.
    signature = inspect.signature(tool)
    roots = inspect.Parameter(
        "roots",
        inspect.Parameter.KEYWORD_ONLY,
        annotation=Annotated[ListRootsResult | None, Resolve(_client_roots)],
    )
    call.__signature__ = signature.replace(parameters=[*signature.parameters.values(), roots])
    call.__annotations__ = tool.__annotations__ | {"roots": roots.annotation}
    call.__name__, call.__qualname__, call.__doc__ = tool.__name__, tool.__name__, tool.__doc__
    return call


def serve(allow_run: bool = False) -> None:
    """Serve the tools over stdio, after one line on stderr that says how a client adds them.

    `allow_run` adds the tools record and time, which run programs.
    """
    server = build_mcp_server(allow_run)
    mode = (
        "It offers record, time, tpu_check, and tpu_suggest, which run programs on this "
        "machine, beside the tools that read recordings."
        if allow_run
        else "It offers the tools that read recordings; lanescope mcp --allow-run adds record, "
        "time, tpu_check, and tpu_suggest, which run programs."
    )
    # Standard output carries the messages of the protocol, therefore the line goes to stderr.
    print(
        "lanescope: this server speaks MCP on stdio and waits for a client. A client adds it "
        f"as the command lanescope with the argument mcp. {mode}",
        file=sys.stderr,
        flush=True,
    )
    server.run("stdio")
