import argparse
import pathlib

from lanescope import html_report, kernel_times
from lanescope.commands import argument_types, trace_views
from lanescope.trace import Trace


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare report."""
    report = commands.add_parser("report", help="write an HTML report with lane grids")
    report.add_argument("trace", type=pathlib.Path, help=trace_views.TRACE_HELP)
    report.add_argument("-o", "--out", type=pathlib.Path, required=True, help="HTML file")
    report.add_argument(
        "--limit",
        type=argument_types.nonnegative_count,
        default=20,
        help="most instructions to draw, %(default)s by default",
    )
    report.set_defaults(run=_report)


def _report(args: argparse.Namespace) -> int:
    if args.out.is_dir():
        raise ValueError(
            f"{args.out} is a folder. -o takes the HTML file to write, such as report.html"
        )
    path, _ = trace_views.pick_trace(args.trace, "report")
    trace = Trace.load(path)
    resources = kernel_times.trace_launch_resources(path, trace.metadata)
    page = html_report.render_trace_report(trace, args.limit, resources)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0
