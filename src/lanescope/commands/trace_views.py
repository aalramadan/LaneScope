import argparse
import json
import pathlib
import sys

from lanescope import summary, summary_text, text_view, trace_reports
from lanescope.commands import argument_types
from lanescope.model.counters import count_instructions, worst_first
from lanescope.trace import Trace

TRACE_HELP = "trace file, or recording folder for the trace with its worst line"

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
        "summary", help="extra passes of every kernel and line of a recording, worst first"
    )
    summing.add_argument(
        "paths", nargs="+", type=pathlib.Path, help="recording folders or trace files"
    )
    summing.add_argument(
        "--global",
        dest="global_memory",
        action="store_true",
        help="rank the extra sectors of global memory in place of the passes of shared memory",
    )
    summing.add_argument(
        "--limit",
        type=argument_types.positive_count,
        default=10,
        help="most kernels and lines to list",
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
    add_output_options(summing)
    summing.set_defaults(run=_summary)

    lanes = commands.add_parser("lanes", help="lane-by-lane view of one access of an instruction")
    lanes.add_argument("trace", type=pathlib.Path, help=TRACE_HELP)
    lanes.add_argument(
        "--pc",
        type=argument_types.prefixed_integer,
        help="PC of the instruction, such as 0x120, the worst one by default",
    )
    lanes.add_argument("--row", type=int, help="trace row to show instead of the worst access")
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
        raise ValueError(
            f"no such file or folder: {path}. lanescope record --out FOLDER -- ./my_app records "
            "a program, and lanescope demo writes a trace to try."
        )
    if not path.is_dir():
        return path, None
    paths = summary.trace_files(path, summary.MAX_TRACES)
    if not paths:
        raise ValueError(
            f"{path} holds no trace files. lanescope record --out {summary_text.quoted(path)} "
            "-- ./my_app records a program into it."
        )
    facts = list(summary.read_many(paths, processes=True))
    data = summary.summarize_files(paths, facts)
    if not data["traces"]:
        raise ValueError(summary_text.no_readable_trace(data))
    place = summary.worst_place(data)
    shown = text_view.printable(path)
    if place is None:
        trace = next(found for found, read in zip(paths, facts, strict=True) if read is not None)
        why = f"the first trace in {shown}, since no line adds extra passes or sectors"
        pc = None
    else:
        trace, pc = pathlib.Path(place[0]), place[1]
        at_pc = f", at pc {pc}" if with_pc else ""
        why = f"the trace of the worst line in {shown}{at_pc}"
    print(f"lanescope: {command} shows {text_view.printable(trace)}, {why}.", file=sys.stderr)
    return trace, pc


def print_explanation(args: argparse.Namespace) -> int:
    """Print the counters of every memory instruction of a trace, as explain does."""
    path, _ = pick_trace(args.trace, "explain")
    trace = Trace.load(path)
    data = trace_reports.explain(trace)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    kernel = text_view.printable(data["name"] or "?")
    arch = text_view.printable(trace.metadata.get("arch", "?"))
    print(f"kernel {kernel} ({arch}), {len(trace)} warp-level accesses")
    print()
    print(TABLE_HEADER)
    achieved: dict[str, int] = {}
    for record in data["instructions"]:
        achieved[record["unit"]] = achieved.get(record["unit"], 0) + record["achieved"]
    for record in data["instructions"]:
        share = summary_text.percent(record["excessive"], achieved[record["unit"]])
        mark = f" {summary_text.MARK}" if record["data_dependent"] else ""
        print(
            f"{int(record['pc'], 16):#06x}  {record['line'] or '-':>5}  {record['space']:7}"
            f"{record['kind']:6}{record['width']:5d}{record['requests']:10d}  {record['unit']:11}"
            f"{record['achieved']:9d}{record['ideal']:7d}{record['excessive']:10d}{share:>11}{mark}"
        )
        if origin := text_view.describe_origin(trace, int(record["pc"], 16)):
            print(f"{'':15}{text_view.printable(origin)}")
    if any(record["data_dependent"] for record in data["instructions"]):
        print()
        print(f"{summary_text.MARK} {text_view.DATA_DEPENDENT}")
    return 0


def _summary(args: argparse.Namespace) -> int:
    found: dict[pathlib.Path, pathlib.Path] = {}
    given = 0
    for root in args.paths:
        if not root.exists():
            raise ValueError(f"no such file or folder: {root}")
        for path in summary.trace_files(root, summary.MAX_TRACES - len(found)):
            given += 1
            # One folder lists each file once, and only several paths can name one twice.
            found.setdefault(path.resolve() if len(args.paths) > 1 else path, path)
    paths = list(found.values())
    if not paths:
        raise ValueError(f"found no trace files in {', '.join(str(root) for root in args.paths)}")
    data = summary.summarize_files(paths, _read_facts(paths), by_template=not args.instances)
    if not data["traces"]:
        raise ValueError(summary_text.no_readable_trace(data))
    unit = "sectors" if args.global_memory else "wavefronts"
    if args.json:
        print(json.dumps(data, indent=2))
    elif args.markdown:
        print(summary_text.render_summary_markdown(data, unit, args.limit, args.sort))
    else:
        print(summary_text.render_summary_text(data, unit, args.limit, args.sort))
    if given > len(paths):
        repeated = given - len(paths)
        were = (
            "file was given twice and counts"
            if repeated == 1
            else "files were given twice and count"
        )
        print(f"lanescope: {repeated:,} trace {were} once.", file=sys.stderr)
    if args.sort == "time" and not data["times"]:
        print(
            "lanescope: no kernel times to sort by, therefore the kernels keep the order of "
            f"extra {summary_text.UNITS[unit][1]}.",
            file=sys.stderr,
        )
    for note in summary_text.notes(data):
        print(f"lanescope: {note}", file=sys.stderr)
    if len(paths) == summary.MAX_TRACES:
        limit = f"{summary.MAX_TRACES:,}"
        print(f"lanescope: summed only the first {limit} trace files", file=sys.stderr)
    return 0


def _read_facts(paths: list[pathlib.Path]) -> list[summary.TraceFacts | None]:
    """Return the facts of each trace, with the progress on a terminal for a large recording."""
    found = []
    shown = sys.stderr.isatty() and len(paths) > summary.PARALLEL_TRACES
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
    print(trace_reports.lanes(trace, pc, args.row))
    return 0
