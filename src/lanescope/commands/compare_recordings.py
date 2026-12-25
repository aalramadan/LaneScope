import argparse
import json
import pathlib
import sys

from lanescope import (
    comparison_text,
    html_comparison,
    line_changes,
    recording_comparison,
    summary_text,
)
from lanescope.commands import argument_types, trace_views

# The endings of the files that -o writes: a page and Markdown.
OUT_SUFFIXES = (".html", ".md")


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare compare."""
    comparing = commands.add_parser(
        "compare",
        help="extra passes and kernel times of two recordings, such as before and after a fix",
    )
    comparing.add_argument(
        "before", type=pathlib.Path, help="recording folder or trace file before the change"
    )
    comparing.add_argument(
        "after", type=pathlib.Path, help="recording folder or trace file after the change"
    )
    comparing.add_argument(
        "--global",
        dest="global_memory",
        action="store_true",
        help="compare the extra sectors of global memory in place of the passes of shared memory",
    )
    comparing.add_argument(
        "--limit",
        type=argument_types.positive_count,
        default=10,
        help="most kernels to list, %(default)s by default",
    )
    trace_views.add_output_options(comparing)
    comparing.add_argument(
        "-o",
        "--out",
        type=pathlib.Path,
        help="write the comparison into this .html or .md file in place of the terminal",
    )
    comparing.set_defaults(run=_compare)


def _compare(args: argparse.Namespace) -> int:
    if args.out is not None:
        _check_out(args.out, args.json, args.markdown)
    before = recording_comparison.read_side(args.before, processes=True)
    after = recording_comparison.read_side(args.after, processes=True)
    data = recording_comparison.compare_summaries(before, after)
    data |= recording_comparison.recording_differences(args.before, args.after)
    unit = "sectors" if args.global_memory else "wavefronts"
    sides = (("before", before), ("after", after))
    notes = [f"{side}: {note}" for side, found in sides for note in summary_text.notes(found)]
    notes += comparison_text.difference_warnings(data, args.before)
    view = comparison_text.comparison_view(data, args.before, args.after, unit, args.limit)
    if args.out is not None:
        if args.out.suffix.lower() == ".html":
            lines = line_changes.compare_lines(before, after)
            text = html_comparison.render_comparison_page(
                data, lines, view, notes, unit, args.limit
            )
        else:
            text = summary_text.render_markdown(view)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(f"{text}\n", encoding="utf-8")
        print(f"wrote {args.out}")
    elif args.json:
        print(json.dumps({"before": str(args.before), "after": str(args.after)} | data, indent=2))
    elif args.markdown:
        print(summary_text.render_markdown(view))
    else:
        print(summary_text.render_text(view))
    for note in notes:
        print(f"lanescope: {note}", file=sys.stderr)
    return 0


def _check_out(out: pathlib.Path, as_json: bool, as_markdown: bool) -> None:
    """Refuse a file that -o cannot write before the recordings are read."""
    if out.is_dir():
        raise ValueError(f"{out} is a folder. -o takes the file to write, such as comparison.html")
    suffix = out.suffix.lower()
    if suffix not in OUT_SUFFIXES:
        raise ValueError(
            f"-o writes a page into a name that ends in .html and Markdown into one that ends in "
            f".md, and {out} ends in neither"
        )
    if as_json or (as_markdown and suffix != ".md"):
        option = "--json" if as_json else "--markdown"
        raise ValueError(f"{option} does not go with -o {out}, whose name sets the format")
