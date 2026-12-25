import argparse
import json
import pathlib
import re
import sys

import numpy as np

from lanescope import kernel_times, summary, summary_text, text_view, trace_reports
from lanescope.commands import argument_types
from lanescope.model.counters import InstructionCounters, count_instructions, worst_first
from lanescope.model.data_dependence import data_dependent
from lanescope.nsight import report_summary
from lanescope.recorder import capture
from lanescope.trace import Space, Trace, read_metadata

TRACE_HELP = "trace file, or recording folder for the trace with its worst line"

# What the letters and the lines of the bank grid of lanes mean.
BANK_GRID_KEY = """key:
  A, B, ...   the word that a lane touches in a bank: A is the first distinct word of
              that bank in the phase, B the second, and . a bank that the lane leaves alone
  words       how many distinct words each bank serves, 1 to 9, then A for 10 up to W for 32
  phase       lanes that shared memory serves apart from the others, such as each half
              of a warp of 8-byte accesses
  worst bank  the bank with the most distinct words. A bank serves one word per pass,
              therefore this bank takes the most passes of the phase"""
# The most instructions or rows that a message names.
NAMED = 10
# A summary of more traces than this shows its progress on a terminal.
PROGRESS_TRACES = 8
# GPUs from sm_90 on run thread block clusters and TMA copies, which the recorder leaves out.
CLUSTER_ARCH = 90

TABLE_HEADER = (
    f"{'pc':8}{'line':>5}  {'space':7}{'kind':6}{'width':>5}{'requests':>10}  {'unit':11}"
    f"{'achieved':>9}{'ideal':>7}{'excessive':>10}{'of kernel':>11}"
)


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare explain, summary, and lanes."""
    explain = commands.add_parser(
        "explain", help="counters of every memory instruction, worst first"
    )
    explain.add_argument("trace", type=pathlib.Path, help=TRACE_HELP)
    explain.add_argument("--json", action="store_true", help="print JSON for tools and agents")
    explain.set_defaults(run=print_explanation)

    summing = commands.add_parser(
        "summary",
        help="extra passes of every kernel and line of a recording or of a report of "
        "Nsight Compute, worst first",
    )
    summing.add_argument(
        "paths",
        nargs="+",
        type=pathlib.Path,
        help="recording folders or trace files, or reports of Nsight Compute, "
        f"which end in {' or '.join(report_summary.SUFFIXES)}",
    )
    summing.add_argument(
        "--global",
        dest="global_memory",
        action="store_true",
        help="rank the extra sectors of global memory in place of the passes of shared memory",
    )
    summing.add_argument(
        "--kernel",
        default="",
        metavar="TEXT",
        help="add up only the kernels whose name holds this text, in its C++ or its mangled form",
    )
    summing.add_argument(
        "--limit",
        type=argument_types.positive_count,
        default=10,
        help="most kernels and lines to list, %(default)s by default",
    )
    summing.add_argument(
        "--sort",
        choices=summary_text.ORDERS,
        default="extra",
        help="order of the kernels: by extra passes or sectors, or by the time of lanescope time",
    )
    summing.add_argument(
        "--instances",
        action="store_true",
        help="list each instance of a kernel template as a kernel of its own",
    )
    summing.add_argument(
        "--full-names",
        action="store_true",
        help="name each kernel with its template arguments in full, such as for library kernels",
    )
    add_output_options(summing)
    summing.set_defaults(run=_summary)

    lanes = commands.add_parser("lanes", help="lane-by-lane view of one access of an instruction")
    lanes.add_argument("trace", type=pathlib.Path, help=TRACE_HELP)
    lanes.add_argument(
        "--pc",
        type=argument_types.prefixed_integer,
        help="PC of the instruction, such as 0x120, the worst one by default",
    )
    shown = lanes.add_mutually_exclusive_group()
    shown.add_argument("--row", type=int, help="trace row to show instead of the worst access")
    shown.add_argument(
        "--rows",
        action="store_true",
        help="list the rows of the instruction by their access pattern, worst first",
    )
    lanes.set_defaults(run=_lanes)


def add_output_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that print JSON or Markdown in place of text, one at a time."""
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--json", action="store_true", help="print JSON for tools and agents")
    formats.add_argument(
        "--markdown",
        action="store_true",
        help="print GitHub Markdown to paste into a pull request or an issue",
    )


def pick_trace(
    path: pathlib.Path, command: str, with_pc: bool = False
) -> tuple[pathlib.Path, str | None]:
    """Return the trace file that a command takes for a path, with the PC of its worst line.

    A recording folder gives the trace of the worst line of its summary, and the command
    says on stderr which trace it took. A trace file stands for itself, without a PC.
    """
    if not path.exists():
        raise ValueError(summary_text.missing_path(path))
    if not path.is_dir():
        return path, None
    trace, pc = worst_trace(path)
    shown = text_view.printable(path)
    if pc is None:
        why = f"the first trace in {shown}, since no line adds extra passes or sectors"
    else:
        at_pc = f", at pc {pc}" if with_pc else ""
        why = f"the trace of the worst line in {shown}{at_pc}"
    print(f"lanescope: {command} shows {text_view.printable(trace)}, {why}.", file=sys.stderr)
    return trace, pc


def worst_trace(folder: pathlib.Path) -> tuple[pathlib.Path, str | None]:
    """Return the trace of the worst line of a recording folder with its PC.

    A recording without extra passes or sectors gives its first readable trace, without a PC.
    """
    paths = summary.trace_files(folder, summary.MAX_TRACES)
    if not paths:
        raise ValueError(summary_text.no_trace_files(folder))
    facts = list(summary.read_many(paths, processes=True))
    data = summary.summarize_files(paths, facts)
    if not data["traces"]:
        raise ValueError(summary_text.no_readable_trace(data))
    place = summary.worst_place(data)
    if place is None:
        return next(
            found for found, read in zip(paths, facts, strict=True) if read is not None
        ), None
    return pathlib.Path(place[0]), place[1]


def print_explanation(args: argparse.Namespace) -> int:
    """Print the counters of every memory instruction of a trace, as explain does."""
    path, _ = pick_trace(args.trace, "explain")
    trace = Trace.load(path)
    data = trace_reports.explain(trace, kernel_times.trace_launch_resources(path, trace.metadata))
    _warn_about_dropped_records(trace)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    kernel = text_view.printable(data["name"] or "?")
    arch = text_view.printable(trace.metadata.get("arch", "?"))
    print(f"kernel {kernel} ({arch}), {len(trace)} warp-level accesses")
    if data["launch"] is not None:
        print(f"launch: {data['launch']['sentence']}")
    print()
    print(TABLE_HEADER)
    achieved: dict[str, int] = {}
    for record in data["instructions"]:
        achieved[record["unit"]] = achieved.get(record["unit"], 0) + record["achieved"]
    for record in data["instructions"]:
        share = summary_text.percent(record["excessive"], achieved[record["unit"]])
        marks = summary_text.line_marks(record)
        mark = f" {marks}" if marks else ""
        print(
            f"{int(record['pc'], 16):#06x}  {record['line'] or '-':>5}  {record['space']:7}"
            f"{record['kind']:6}{record['width']:5d}{record['requests']:10d}  {record['unit']:11}"
            f"{record['achieved']:9d}{record['ideal']:7d}{record['excessive']:10d}{share:>11}{mark}"
        )
        if origin := text_view.describe_origin(trace, int(record["pc"], 16)):
            print(f"{'':15}{text_view.printable(origin)}")
    notes = summary_text.estimate_notes(data["instructions"])
    if any(record["data_dependent"] for record in data["instructions"]):
        notes.insert(
            0, summary_text.plain_sentence(summary_text.data_dependent_note("instruction"))
        )
    if notes:
        print()
        print("\n".join(notes))
    return 0


def _warn_about_dropped_records(trace: Trace) -> None:
    """Say on stderr that a full record buffer left accesses out of the trace, as summary does."""
    dropped = int(trace.metadata.get("dropped", 0))
    option = "--kernel" if capture.crowded_out(trace.metadata) else "a larger --capacity"
    if dropped:
        print(
            "lanescope: the record buffer filled up and left out "
            f"{text_view.plural(dropped, 'access')}, therefore "
            f"the counts of the last instructions are low. Record again with {option} "
            "or with fewer CTAs, such as --ctas 0:8.",
            file=sys.stderr,
        )


def require_pc(trace: Trace, pc: int, space: Space | None = None) -> list[InstructionCounters]:
    """Return the counters of an instruction, or raise ValueError that names the valid PCs.

    With `space`, only the accesses of that memory count.
    """
    counters = [
        counter
        for counter in worst_first(count_instructions(trace))
        if space is None or counter.space == space
    ]
    found = [counter for counter in counters if counter.pc == pc]
    if found:
        return found
    what = "memory" if space is None else space.name.lower()
    pcs = list(dict.fromkeys(f"{counter.pc:#x}" for counter in counters))
    if not pcs:
        raise ValueError(f"the trace has no {what} access")
    named = text_view.listed(pcs[:NAMED])
    rest = f", and {len(pcs) - NAMED} more that lanescope explain lists" if len(pcs) > NAMED else ""
    raise ValueError(
        f"the trace has no {what} access at pc {pc:#x}. Its {what} instructions are at "
        f"{named}{rest}, worst first."
    )


def _summary(args: argparse.Namespace) -> int:
    reports = [path for path in args.paths if path.suffix in report_summary.SUFFIXES]
    if reports:
        return _summarize_reports(args, reports)
    found: dict[pathlib.Path, pathlib.Path] = {}
    given = 0
    for root in args.paths:
        if not root.exists():
            raise ValueError(summary_text.missing_path(root))
        for path in summary.trace_files(root, summary.MAX_TRACES - len(found)):
            given += 1
            # One folder lists each file once, and only several paths can name one twice.
            found.setdefault(path.resolve() if len(args.paths) > 1 else path, path)
    paths = list(found.values())
    if not paths:
        raise ValueError(summary_text.no_trace_files(*args.paths))
    facts = _read_facts(paths)
    data = summary.summarize_files(paths, facts, by_template=not args.instances, kernel=args.kernel)
    if not data["traces"]:
        raise ValueError(summary_text.no_readable_trace(data))
    _print_summary(args, data)
    if given > len(paths):
        repeated = given - len(paths)
        were = (
            "file was given twice and counts"
            if repeated == 1
            else "files were given twice and count"
        )
        print(f"lanescope: {repeated:,} trace {were} once.", file=sys.stderr)
    _print_notes(args, data)
    first = next(path for path, read in zip(paths, facts, strict=True) if read is not None)
    arch = str(read_metadata(first).get("arch", ""))
    if (number := re.match(r"sm_(\d+)", arch)) and int(number[1]) >= CLUSTER_ARCH:
        print(
            "lanescope: LaneScope does not record distributed shared memory or TMA copies, "
            f"which kernels on {arch} can use, and these counts leave them out.",
            file=sys.stderr,
        )
    if len(paths) == summary.MAX_TRACES:
        limit = f"{summary.MAX_TRACES:,}"
        print(f"lanescope: summed only the first {limit} trace files", file=sys.stderr)
    return 0


def _summarize_reports(args: argparse.Namespace, reports: list[pathlib.Path]) -> int:
    """Print the summary of reports of Nsight Compute, with the layout of a recording's."""
    if len(reports) < len(args.paths):
        other = next(path for path in args.paths if path not in reports)
        raise ValueError(
            "summary reads reports of Nsight Compute or recordings, not both in one call. "
            f"{reports[0]} is a report and {other} is none."
        )
    for path in reports:
        if not path.is_file():
            raise ValueError(f"no such report of Nsight Compute: {path}")
    # Two paths can name one report, which counts once.
    found: dict[pathlib.Path, pathlib.Path] = {}
    for path in reports:
        found.setdefault(path.resolve(), path)
    paths = list(found.values())
    data = report_summary.summarize_reports(
        paths, _unit(args), by_template=not args.instances, kernel=args.kernel
    )
    _print_summary(args, data)
    _print_notes(args, data)
    for note in report_summary.without_counters_notes(data):
        print(f"lanescope: {note}", file=sys.stderr)
    return 0


def _unit(args: argparse.Namespace) -> str:
    return "sectors" if args.global_memory else "wavefronts"


def _print_summary(args: argparse.Namespace, data: dict) -> None:
    unit = _unit(args)
    if args.json:
        print(json.dumps(data, indent=2))
    elif args.markdown:
        print(
            summary_text.render_summary_markdown(data, unit, args.limit, args.sort, args.full_names)
        )
    else:
        print(summary_text.render_summary_text(data, unit, args.limit, args.sort, args.full_names))


def _print_notes(args: argparse.Namespace, data: dict) -> None:
    unit = _unit(args)
    if args.sort == "time" and not data["times"]:
        print(
            "lanescope: no kernel times to sort by, therefore the kernels keep the order of "
            f"extra {summary_text.UNITS[unit][1]}.",
            file=sys.stderr,
        )
    for note in summary_text.notes(data):
        print(f"lanescope: {note}", file=sys.stderr)


def _read_facts(paths: list[pathlib.Path]) -> list[summary.TraceFacts | None]:
    """Return the facts of each trace, with the progress on a terminal for a large recording."""
    found = []
    shown = sys.stderr.isatty() and len(paths) > PROGRESS_TRACES
    for index, facts in enumerate(summary.read_many(paths, processes=True), 1):
        found.append(facts)
        if shown:
            print(f"\rsumming launch {index:,} of {len(paths):,}", end="", file=sys.stderr)
    if shown:
        print("\r\033[K", end="", file=sys.stderr)
    return found


def _lanes(args: argparse.Namespace) -> int:
    path, worst_pc = pick_trace(args.trace, "lanes", with_pc=args.pc is None)
    trace = Trace.load(path)
    pc = args.pc
    if pc is None and worst_pc is not None:
        pc = int(worst_pc, 16)
    if pc is None:
        counters = worst_first(count_instructions(trace))
        if not counters:
            raise ValueError(f"{path} holds no memory access")
        pc = counters[0].pc
        print(
            f"lanescope: lanes shows pc {pc:#x}, the worst instruction of the trace.",
            file=sys.stderr,
        )
    # A generic instruction may access two spaces, and lanes shows the worse one.
    space = max(require_pc(trace, pc), key=lambda counter: counter.excessive).space
    if args.rows:
        _print_rows(path, trace, pc, space)
        return 0
    if args.row is not None:
        rows = np.flatnonzero(trace.pc == pc)
        if args.row not in rows:
            examples = text_view.listed([str(row) for row in rows[:3].tolist()])
            raise ValueError(
                f"row {args.row} is no access of pc {pc:#x}. Its {len(rows):,} rows include "
                f"{examples}. lanescope lanes {summary_text.quoted(path)} --pc {pc:#x} "
                "--rows lists them by their excess."
            )
    view = trace_reports.lanes(trace, pc, args.row)
    print(view)
    if space == Space.SHARED:
        print()
        print(BANK_GRID_KEY)
    if note := data_dependent_lanes_note(trace, pc):
        print()
        print(note)
    return 0


def data_dependent_lanes_note(trace: Trace, pc: int) -> str:
    """Return the note under the lanes of an instruction whose conflicts follow its values."""
    if not any(key[0] == pc for key in data_dependent(trace, count_instructions(trace))):
        return ""
    return summary_text.plain_sentence(summary_text.data_dependent_note("instruction"))


def _print_rows(path: pathlib.Path, trace: Trace, pc: int, space: Space) -> None:
    """Print the access patterns of an instruction, worst first, with a row of each."""
    data = trace_reports.patterns(trace, pc, space)
    kind = trace.access(data["patterns"][0]["row"]).kind.name.lower()
    patterns = text_view.plural(data["count"], "pattern")
    rows = text_view.plural(data["rows"], "row")
    print(f"pc {pc:#x}, {data['space']} {kind}: {rows} in {patterns}, worst first")
    print(
        f"{'row':>8}{'CTA':>8}{'warp':>6}{'achieved':>10}{'ideal':>7}{'excessive':>10}"
        f"{'rows alike':>12}"
    )
    for item in data["patterns"]:
        print(
            f"{item['row']:8d}{item['cta']:8d}{item['warp']:6d}{item['achieved']:10d}"
            f"{item['ideal']:7d}{item['excessive']:10d}{item['repeats']:12,d}"
        )
    if data["count"] > len(data["patterns"]):
        more = text_view.plural(data["count"] - len(data["patterns"]), "more pattern")
        print(f"and {more} with less excess")
    print(f"lanescope lanes {summary_text.quoted(path)} --pc {pc:#x} --row ROW shows one of them.")
