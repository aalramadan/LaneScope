import argparse
import json
import pathlib
import shlex
import sys

from lanescope import kernel_times, recording_comparison
from lanescope.commands import argument_types, trace_views
from lanescope.summary_text import (
    UNITS,
    Code,
    Column,
    Part,
    Sentence,
    Table,
    View,
    duration,
    duration_range,
    notes,
    partial_recording_lines,
    quoted,
    render_markdown,
    render_text,
)
from lanescope.text_view import listed, plural, printable

WITHIN_SPREAD = "within spread"
TOO_FEW_ROUNDS = "too few rounds"
# The rounds that the next step proposes for a timing of too few rounds, as lanescope time takes.
ROUNDS = 5
# Enough rounds for the rank test to find a difference of a few percent.
MANY_ROUNDS = 15
# How a row names the instances it adds up, by its matched_instances.
INSTANCE_MARKS = {"all": "", "some": "(shared instances)", "none": "(instances differ)"}
# The longest command that the header of a side shows whole, and the most kernels that the
# warning on the kernels of one side alone names per side.
COMMAND_WIDTH = 100
NAMED_KERNELS = 5
INSTANCE_NOTES = {
    "some": "shared instances: the row adds up only the instances of the template that both "
    "sides hold. The others are listed under the kernels of one side alone.",
    "none": "instances differ: the two sides hold different instances of the template, such as "
    "after a change of a template argument, and the row adds up all of them.",
}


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
    comparing.set_defaults(run=_compare)


def _compare(args: argparse.Namespace) -> int:
    before = recording_comparison.read_side(args.before, processes=True)
    after = recording_comparison.read_side(args.after, processes=True)
    data = recording_comparison.compare_summaries(before, after)
    data |= recording_comparison.recording_differences(args.before, args.after)
    unit = "sectors" if args.global_memory else "wavefronts"
    if args.json:
        print(json.dumps({"before": str(args.before), "after": str(args.after)} | data, indent=2))
    elif args.markdown:
        print(render_markdown(comparison_view(data, args.before, args.after, unit, args.limit)))
    else:
        print(render_comparison(data, args.before, args.after, unit, args.limit))
    for side, summary in (("before", before), ("after", after)):
        for note in notes(summary):
            print(f"lanescope: {side}: {note}", file=sys.stderr)
    for warning in difference_warnings(data, args.before):
        print(f"lanescope: {warning}", file=sys.stderr)
    return 0


def difference_warnings(data: dict, before: pathlib.Path) -> list[str]:
    """Return the warnings on two sides that do not run the same work, or on one side twice.

    Two commands that differ, such as two builds of one program or a flag that turns a fix
    on, are the normal use of a comparison and give no warning.
    """
    if data["same_recording"]:
        return [
            f"before and after name the same recording, {before}, therefore every count and time "
            "matches. Record the program again into another folder after the change, such as "
            "lanescope record --out after -- ./my_app."
        ]
    found = _one_sided_warnings(data)
    if data["options"]:
        changed = ", ".join(
            f"{_option_text(item['option'], item['before'])} before and "
            f"{_option_text(item['option'], item['after'])} after"
            for item in data["options"]
        )
        found.append(
            f"the two recordings used different record options: {changed}. Their counts "
            "compare only over the same kernels, CTAs, and launches."
        )
    return found


def _one_sided_warnings(data: dict) -> list[str]:
    """Return the warning that names the kernels that only one side launched, if any."""
    sides = [
        (entries, side)
        for entries, side in ((data["only_before"], "before"), (data["only_after"], "after"))
        if entries
    ]
    if not sides:
        return []
    count = sum(len(entries) for entries, _ in sides)
    named = []
    for entries, side in sides:
        names = [printable(entry["name"]) for entry in entries[:NAMED_KERNELS]]
        if len(entries) > NAMED_KERNELS:
            names.append(f"{len(entries) - NAMED_KERNELS:,} more")
        named.append(f"{listed(names)} {side}")
    return [
        f"{plural(count, 'kernel')} ran on one side alone: {', and '.join(named)}. The totals "
        "of each side include them."
    ]


def _option_text(name: str, value: object) -> str:
    """Return a record option as lanescope record takes it, such as --ctas 0:8."""
    if isinstance(value, list):
        value = ":".join(str(item) for item in value)
    if value in ("", 0, None):
        return f"no --{name}"
    return f"--{name} {value}"


def render_comparison(
    data: dict,
    before: pathlib.Path,
    after: pathlib.Path,
    unit: str = "wavefronts",
    limit: int = 10,
) -> str:
    """Return a comparison as text: the totals, the counts and the times of each kernel."""
    return render_text(comparison_view(data, before, after, unit, limit))


def comparison_view(
    data: dict,
    before: pathlib.Path,
    after: pathlib.Path,
    unit: str = "wavefronts",
    limit: int = 10,
) -> View:
    """Return what the text and the Markdown of a comparison show."""
    memory, noun, cause = UNITS[unit]
    timed = data["timed"]
    total = data["total"]
    first, second = total["before"][unit], total["after"][unit]
    view = View(
        [
            ("before: ", Code(str(before)), _rounds_suffix(timed["before"])),
            *_command_line(data, "before"),
            *_partial_lines(data, "before"),
            ("after: ", Code(str(after)), _rounds_suffix(timed["after"])),
            *_command_line(data, "after"),
            *_partial_lines(data, "after"),
            (
                f"{memory}: {first['achieved']:,} {noun} before and {second['achieved']:,} after. "
                f"{cause} add {first['excessive']:,} before and {second['excessive']:,} after.",
            ),
        ]
    )
    if total["time"]["speedup"] is not None:
        view.opening.append((f"Kernel time: {_time_change_words(total)}",))
    counted = [
        row
        for row in data["kernels"]
        if row["before"][unit]["achieved"] or row["after"][unit]["achieved"]
    ]
    rows = sorted(
        counted,
        key=lambda row: (-row["before"][unit]["excessive"], -row["after"][unit]["excessive"]),
    )
    view.tables.append(_counts_table(rows, total, unit, limit))
    if timed["before"] and timed["after"]:
        view.tables.append(_times_table(data, limit, before, after))
    alone = _one_sided_table(data, unit)
    if alone is not None:
        view.tables.append(alone)
    partial = data.get("partial_times", {})
    untimed = [
        (side, recording_comparison.times_folder(path))
        for side, path in (("before", before), ("after", after))
        if not timed[side] and not partial.get(side)
    ]
    if untimed:
        view.closing += _timing_steps(untimed, before, after)
    return view


def _command_line(data: dict, side: str) -> list[Sentence]:
    """Return the line that names the stored command of one side, shortened in its middle."""
    command = (data.get("commands") or {}).get(side)
    if not command:
        return []
    return [("command: ", Code(shortened_command(command, COMMAND_WIDTH - len("command: "))))]


def shortened_command(command: list[str], width: int) -> str:
    """Return a command in at most `width` characters, with … in place of its middle.

    The program and the last arguments stay whole, and a program longer than the width
    loses the middle of its text.
    """
    words = [printable(shlex.quote(word)) for word in command]
    text = " ".join(words)
    if len(text) <= width:
        return text
    tail: list[str] = []
    room = width - len(words[0]) - len(" …")
    for word in reversed(words[1:]):
        if len(word) + 1 > room:
            break
        tail.insert(0, word)
        room -= len(word) + 1
    if room >= 0 and tail:
        return " ".join([words[0], "…", *tail])
    kept = (width - len(" … ")) // 2
    return f"{text[:kept]} … {text[-kept:]}"


def _partial_lines(data: dict, side: str) -> list[Sentence]:
    """Return the line that says what the recording of one side left out, if anything."""
    scopes, dropped = data["partial_recordings"][side], data["dropped"][side]
    times = [{"run": scope["run"]} for scope in scopes] if data["timed"][side] else []
    return partial_recording_lines(
        {"runs": [side], "partial_recordings": scopes, "dropped": dropped, "times": times}
    )


def _counts_table(rows: list[dict], total: dict, unit: str, limit: int) -> Table:
    noun = UNITS[unit][1]
    table = Table(
        f"Extra {noun} by kernel",
        f"The {noun} of each kernel before and after the change, by extra {noun} before.",
        [
            Column("launches", 9),
            Column(f"{noun} before", 14),
            Column(f"{noun} after", 14),
            Column("extra before", 13),
            Column("extra after", 13),
            Column("kernel"),
        ],
    )
    for row in rows[:limit]:
        table.rows.append(_counts_row(row, unit, _row_name(row)))
        table.rows += [
            _counts_row(found, unit, Code(found["name"], nested=True)) for found in row["instances"]
        ]
    table.under += _hidden_kernels(len(rows) - limit)
    table.total = _counts_row(total, unit, "all kernels")
    found = {row["matched_instances"] for row in rows[:limit]}
    table.footnotes += [(INSTANCE_NOTES[match],) for match in ("some", "none") if match in found]
    table.footnotes += _launches_note([*rows[:limit], total])
    return table


def _launches_note(rows: list[dict]) -> list[Sentence]:
    """Return the line that explains a launch count of the form before/after, when one shows."""
    differing = next(
        (row for row in rows if row["before"]["launches"] != row["after"]["launches"]), None
    )
    if differing is None:
        return []
    first, second = differing["before"]["launches"], differing["after"]["launches"]
    return [
        (
            f"launches {first:,}/{second:,}: {plural(first, 'launch')} before the change and "
            f"{second:,} after it. One number stands for the same count on the two sides.",
        )
    ]


def _timing_steps(
    untimed: list[tuple[str, pathlib.Path]], before: pathlib.Path, after: pathlib.Path
) -> list[Sentence]:
    """Return the next step that gives each untimed side its kernel times.

    lanescope time runs the stored command of a folder, which a folder without run.json
    lacks, and times the two sides in turns whenever each of them has one, since times of
    separate calls do not compare. Two sides in one folder, or a side whose folder holds
    other traces, need folders of their own, since kernel times cover a whole folder.
    """
    folders = [recording_comparison.times_folder(path) for path in (before, after)]
    if folders[0] == folders[1] and before != after:
        return [
            (
                "Next step: ",
                Code(str(folders[0])),
                " holds both sides, and its kernel times would not tell them apart. ",
                Code("lanescope record --out before -- ./my_app"),
                " and ",
                Code("lanescope record --out after -- ./my_app"),
                " record each build into a folder of its own, and ",
                Code("lanescope time before after"),
                " then times the two in turns.",
            )
        ]
    if all(_has_command(folder) for folder in folders):
        shown = " ".join(quoted(folder) for folder in folders)
        return [
            (
                "Next step: ",
                Code(f"lanescope time {shown}"),
                " times the kernels of the two sides in turns, and ",
                Code("lanescope compare"),
                " then gives their times.",
            )
        ]
    steps: list[Sentence] = []
    paths = {"before": before, "after": after}
    for side, folder in untimed:
        shown = quoted(folder)
        if _holds_other_traces(folder, paths[side]):
            steps.append(
                (
                    f"Next step for the {side} side: ",
                    Code(str(folder)),
                    " holds other traces beside ",
                    Code(paths[side].name),
                    ", whose kernel times would mix with its own. ",
                    Code(f"lanescope record --out {side} -- ./my_app"),
                    " records the program into a folder of its own, and ",
                    Code(f"lanescope time {side}"),
                    " then times its kernels.",
                )
            )
        elif _has_command(folder):
            steps.append(
                (
                    f"Next step for the {side} side: ",
                    Code(f"lanescope time {shown}"),
                    " times its kernels with the command of its recording, and ",
                    Code("lanescope compare"),
                    " then gives their times.",
                )
            )
        else:
            steps.append(
                (
                    f"Next step for the {side} side: ",
                    Code(str(folder)),
                    f" holds no {kernel_times.RUN_FILE} with the command of its recording. ",
                    Code(f"lanescope time {shown} -- ./my_app"),
                    " times the kernels of the program given after --, and a new recording with ",
                    Code(f"lanescope record --out {shown}"),
                    " keeps its command for lanescope time.",
                )
            )
    return steps


def _has_command(folder: pathlib.Path) -> bool:
    return (folder / kernel_times.RUN_FILE).is_file()


def _holds_other_traces(folder: pathlib.Path, path: pathlib.Path) -> bool:
    """Return whether a side given as a trace file shares its folder with other traces."""
    return not path.is_dir() and any(found != path for found in folder.glob("*.npz"))


def _row_name(row: dict) -> Code:
    return Code(row["name"], INSTANCE_MARKS[row["matched_instances"]])


def _times_table(data: dict, limit: int, before: pathlib.Path, after: pathlib.Path) -> Table:
    rows = sorted(data["kernels"], key=lambda row: -(row["before"]["time_ns"] or 0))
    table = Table(
        "Kernel time by kernel",
        "The kernel time of each kernel before and after the change, longest first.",
        [
            Column("time before", 11),
            Column("range over rounds", 17),
            Column("time after", 11),
            Column("range over rounds", 17),
            Column("speedup", 14),
            Column("kernel"),
        ],
    )
    for row in rows[:limit]:
        table.rows.append(_times_row(row, _row_name(row)))
        table.rows += [
            _times_row(found, Code(found["name"], nested=True)) for found in row["instances"]
        ]
    table.under += _hidden_kernels(len(rows) - limit)
    table.total = _times_row(data["total"], "all kernels")
    changes = [row["time"] for row in [*rows[:limit], data["total"]]]
    folders = " ".join(quoted(recording_comparison.times_folder(path)) for path in (before, after))
    if any(change["within_spread"] and change["enough_rounds"] for change in changes):
        table.footnotes.append(
            (
                f"{WITHIN_SPREAD}: the rounds of the two sides lie apart by less than the larger "
                "of their spreads, the slowest round of a side minus its fastest, and a rank test "
                "of the rounds, the Mann-Whitney U test, finds no difference at the 5% level. The "
                "difference can then come from the noise of the rounds, and it counts as neither "
                "a speedup nor a slowdown. More rounds let the test find a smaller difference. ",
                Code(f"lanescope time --rounds {MANY_ROUNDS} {folders}"),
                " times the two sides again.",
            )
        )
    if any(change["enough_rounds"] is False for change in changes):
        table.footnotes.append(
            (
                f"{TOO_FEW_ROUNDS}: a side has kernel times of fewer than "
                f"{recording_comparison.MIN_ROUNDS} rounds, whose spread says nothing of the "
                "noise. ",
                Code(f"lanescope time --rounds {ROUNDS} {folders}"),
                " times the two sides again.",
            )
        )
    return table


def _one_sided_table(data: dict, unit: str) -> Table | None:
    alone = [("before only", entry) for entry in data["only_before"]]
    alone += [("after only", entry) for entry in data["only_after"]]
    if not alone:
        return None
    noun = UNITS[unit][1]
    table = Table(
        "Kernels of one side alone",
        "The kernels that only one side launched.",
        [
            Column("side", 11),
            Column("launches", 9),
            Column(f"extra {noun}", 13),
            Column("time", 11),
            Column("kernel"),
        ],
    )
    for side, entry in alone:
        spent = "-" if entry["time_ns"] is None else duration(entry["time_ns"])
        table.rows.append(
            [
                side,
                f"{entry['launches']:,}",
                f"{entry[unit]['excessive']:,}",
                spent,
                Code(entry["name"]),
            ]
        )
    return table


def _counts_row(row: dict, unit: str, name: Part) -> list[Part]:
    first, second = row["before"], row["after"]
    launches = (
        f"{first['launches']:,}"
        if first["launches"] == second["launches"]
        else f"{first['launches']:,}/{second['launches']:,}"
    )
    return [
        launches,
        f"{first[unit]['achieved']:,}",
        f"{second[unit]['achieved']:,}",
        f"{first[unit]['excessive']:,}",
        f"{second[unit]['excessive']:,}",
        name,
    ]


def _times_row(row: dict, name: Part) -> list[Part]:
    first, second = row["before"], row["after"]
    return [
        _time_text(first),
        _range_text(first),
        _time_text(second),
        _range_text(second),
        _speedup(row["time"]),
        name,
    ]


def _time_change_words(row: dict) -> str:
    """Return the change of the time of a row in words."""
    first, second = row["before"]["time_ns"], row["after"]["time_ns"]
    times = f"{duration(first)} before and {duration(second)} after"
    if not row["time"]["enough_rounds"]:
        return (
            f"{times}. Times of fewer than {recording_comparison.MIN_ROUNDS} rounds claim no "
            "speedup."
        )
    if row["time"]["within_spread"]:
        return f"{times}. The difference lies within the spread of the rounds."
    return f"{times}, a speedup of {row['time']['speedup']:.2f}x."


def _speedup(change: dict) -> str:
    if change["speedup"] is None:
        return "-"
    if not change["enough_rounds"]:
        return TOO_FEW_ROUNDS
    return WITHIN_SPREAD if change["within_spread"] else f"{change['speedup']:.2f}x"


def _time_text(side: dict) -> str:
    return "-" if side["time_ns"] is None else duration(side["time_ns"])


def _range_text(side: dict) -> str:
    if side["time_range_ns"] is None:
        return "-"
    fastest, slowest = side["time_range_ns"]
    return duration_range(fastest, slowest, side["time_ns"])


def _rounds_suffix(rounds: int | None) -> str:
    if rounds is None:
        return ", no kernel times"
    return f", kernel times of {plural(rounds, 'round')}"


def _hidden_kernels(count: int) -> list[Sentence]:
    return [(f"and {plural(count, 'more kernel')}",)] if count > 0 else []
