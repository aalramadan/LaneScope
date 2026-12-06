import functools
import pathlib
import sys
from collections.abc import Callable

from lanescope import __version__, recording_comparison, trace_reports
from lanescope.fixes.layouts import Buffer, Change, ColumnMajor, Padding, XorSwizzle
from lanescope.summary import MAX_TRACES, UNITS, read_many, summarize_files, trace_files
from lanescope.trace import Trace

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # The MCP SDK is an optional dependency.
    MCPServer = ToolError = None


def explain(trace_path: str) -> dict:
    """Return the shared wavefronts and global sectors of every instruction, worst first.

    An instruction with guessed_zero_fill has counts that rest on an inferred address of a
    cp.async lane that fills zeros, which the recording hides. One with without_opcode_rules
    is a shared access of a kernel whose instruction listing could not be read, counted as a
    plain load or store even where it is an ldmatrix, a cp.async, or a shared atomic.
    launch gives the recorded launch: the threads and the shared memory of a block,
    shared_bytes being a lower bound when lower_bound is true, the blocks per SM with the
    limit of each of shared memory, threads, and the device, limited_by naming those that
    set them, and a sentence to show. It is null for a trace without device facts, such
    as one recorded by an earlier version.
    """
    return trace_reports.explain(Trace.load(trace_path))


def lanes(trace_path: str, pc: str) -> str:
    """Return the lane-by-bank or lane-by-sector view of the worst access of an instruction."""
    return trace_reports.lanes(Trace.load(trace_path), int(pc, 0))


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
) -> dict:
    """Predict the counters after a padding, an XOR swizzle, or a column layout of a shared buffer.

    Give pad_row_bytes and pad_bytes for a padding of each row, swizzle_bits, swizzle_base,
    and swizzle_shift for the CuTe Swizzle<bits, base, shift> on byte offsets, or
    columns_row_bytes and columns_element_bytes to store the rows of the buffer by columns
    of elements. Give exactly one of the three. split_pcs names the instructions with lanes
    inside and outside the buffer, of which the change moves only the lanes inside. launch
    says what the extra bytes do to the launch of the kernel: the outcome (same launch,
    fits, fewer blocks, or over the limit), the shared memory of a block before and after,
    whether it is a lower bound, the blocks per SM before and after with the limit of each
    of shared memory, threads, and the device, the shared memory limit it stays under before
    and after (default, opt-in, or beyond the opt-in), and a sentence to show. It is null
    for a trace without device facts.
    """
    change: Change
    if sum(bool(first) for first in (pad_row_bytes, swizzle_bits, columns_row_bytes)) > 1:
        raise ValueError("give only one of a padding, a swizzle, and a column layout")
    buffer = Buffer(buffer_start, buffer_size)
    if pad_row_bytes:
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
            "for a column layout"
        )
    return trace_reports.whatif(Trace.load(trace_path), buffer, change)


def suggest(
    trace_path: str,
    pc: str = "",
    buffer_start: int = 0,
    buffer_size: int = 0,
    limit: int = 5,
    element_bytes: int = 0,
    same_launch: bool = False,
) -> dict:
    """Rank paddings, swizzles, and column layouts of a shared buffer.

    Each change gives the excess wavefronts of the buffer and the excess global sectors of
    the cp.async copies that fill it, before and after the change, and its C++ forms in
    forms for elements of element_bytes bytes, by default the width that most accesses use.
    Give buffer_start and buffer_size for a known buffer. Otherwise the buffer is the range
    that the instruction at pc touches, the worst shared instruction by default, or that
    range grown through the instructions that overlap it, whichever a change helps more:
    inferred names the pc and whether the range grew, and passed_over gives the other range
    with the excess wavefronts that its best change removes, against removed in the chosen
    buffer. The ranking counts the instructions with fixed lane patterns.
    dependent_instructions lists those whose conflicts follow the input values with their
    excess before and after the first change. ranks_dependent is true when every instruction
    of the buffer follows the input values and the ranking counts them, which makes a fix
    help less on other inputs. split_pcs names the instructions with lanes inside and
    outside the buffer. tried counts the changes that fit the buffer, and with no change
    found, note says that none of them lowers the excess. Each change gives in launch what
    its extra bytes do to the launch of the kernel: the outcome (same launch, fits, fewer
    blocks, or over the limit), the shared memory of a block before and after, whether it is
    a lower bound, the blocks per SM before and after with the limit of each of shared
    memory, threads, and the device, the shared memory limit it stays under before and after
    (default, opt-in, or beyond the opt-in), and a sentence to show. Among changes of equal
    counts, one that keeps the launch ranks first. The top-level launch gives the recorded
    launch as explain does. Both are null for a trace without device facts. same_launch
    lists only the changes that keep the blocks per SM and stay inside the limit, and
    launch_left_out counts the others.
    """
    if buffer_start and not buffer_size:
        raise ValueError("a buffer needs buffer_size beside buffer_start")
    buffer = Buffer(buffer_start, buffer_size) if buffer_size else None
    return trace_reports.suggest(
        Trace.load(trace_path),
        buffer,
        int(pc, 0) if pc else None,
        limit,
        element_bytes or None,
        same_launch,
    )


def summary(recording_path: str, limit: int = 20) -> dict:
    """Rank the kernel templates and source lines of a recording by extra wavefronts and sectors.

    Give the folder of a recording or a trace file. Each entry of kernels is one template,
    such as cub::DeviceMergeSortBlockSortKernel, and lists its kernel instances in
    instances. A source line adds up over the instances of its template. The answer keeps
    the worst lines of each unit up to the limit. Each line names the trace and the PC that
    the other tools take, and says whether its conflicts follow the input values over all
    launches, which no layout removes. A line inlined from another file, such as a header,
    keys on its origin there, with the call line in file, line, and source. After
    lanescope time, each kernel gives time_ns, its median time over the rounds, and times
    gives the kernel time of the run. unreadable_times names each kernel-times.json that
    could not be read, whose run keeps its counts without times. A line flags with
    guessed_zero_fill and without_opcode_rules the estimated counts that explain describes.
    """
    # A negative limit would slice lines off the end of each unit.
    if limit < 0:
        raise ValueError("limit must be zero or more")
    root = pathlib.Path(recording_path)
    if not root.exists():
        raise ValueError(f"no such file or folder: {recording_path}")
    paths = trace_files(root, MAX_TRACES)
    if not paths:
        raise ValueError(f"found no trace files in {recording_path}")
    data = summarize_files(paths, read_many(paths))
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
    minus its fastest, which makes no speedup claim. matched_instances is all where both
    sides hold the same instances of the template, some where the row adds up only the
    shared ones, and none where the instances differ and the row adds up all of them.
    only_before and only_after list the templates of one side alone, and the instances of
    one side alone with their kernel. total adds up every kernel of each side. timed gives
    the rounds of each side, or null for a side that lanescope time has not timed.
    unreadable_times names each kernel-times.json that could not be read.
    """
    before = recording_comparison.read_side(pathlib.Path(before_path))
    after = recording_comparison.read_side(pathlib.Path(after_path))
    return recording_comparison.compare_summaries(before, after)


TOOLS = (explain, lanes, whatif, suggest, summary, compare)


def build_mcp_server():
    """Return an MCP server with the LaneScope tools."""
    if MCPServer is None:
        raise ImportError("the MCP server needs pip install 'lanescope[mcp]'")
    mcp = MCPServer(
        "lanescope",
        version=__version__,
        instructions="Lane-level analyses of CUDA memory counters.",
    )
    for tool in TOOLS:
        mcp.tool()(_reported(tool))
    return mcp


def _reported(tool: Callable) -> Callable:
    # The SDK hides the text of unexpected exceptions, while an agent needs the reason
    # to correct its call. A ToolError reaches the agent with its message.
    @functools.wraps(tool)
    def call(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except (ValueError, OSError) as error:
            assert ToolError is not None
            raise ToolError(str(error)) from error

    return call


def serve() -> None:
    """Serve the tools over stdio, after one line on stderr that says how a client adds them."""
    server = build_mcp_server()
    # Standard output carries the messages of the protocol, therefore the line goes to stderr.
    print(
        "lanescope: this server speaks MCP on stdio and waits for a client. A client adds it "
        "as the command lanescope with the argument mcp.",
        file=sys.stderr,
        flush=True,
    )
    server.run("stdio")
