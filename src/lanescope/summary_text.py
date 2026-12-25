import dataclasses
import math
import pathlib
import re
import shlex
from collections.abc import Sequence
from typing import NamedTuple

from lanescope.text_view import (
    GUESSED_MARK,
    GUESSED_ZERO_FILL,
    PLAIN_RULES_MARK,
    WITHOUT_OPCODE_RULES,
    plural,
    printable,
    recorded_elsewhere_note,
)

# The memory, the counted unit, and the cause of the extra units of each unit.
UNITS = {
    "wavefronts": ("Shared memory", "passes", "Bank conflicts"),
    "sectors": ("Global memory", "sectors", "Scattered accesses"),
}
MARK = "*"
DROPPED_REMEDY = (
    " Record again with a larger --capacity or with fewer thread blocks, such as --ctas 0:8."
)
CROWDED_REMEDY = (
    " Record again with --kernel or with fewer thread blocks, such as --ctas 0:8, since the "
    "kernels of a CUDA graph share one record buffer."
)
BLOCKS_TIMED = " The kernel times cover all thread blocks, and the counts only those recorded."
# Marks the time of a kernel name that lanescope time found in several modules.
MODULES_MARK = "^"
MODULES_NOTE = (
    f"{MODULES_MARK} lanescope time found kernels of this name in several modules, such as "
    "copies of one library, and the time adds up all of them."
)
# How the table of kernels can be ordered: by the extra units or by the kernel time.
ORDERS = ("extra", "time")
DURATION_UNITS = ((1e9, "s"), (1e6, "ms"), (1e3, "us"))
# Markdown gives these characters a meaning of their own in plain text.
MARKDOWN_SPECIAL = "\\`*_[]<>|+~"
BACKTICKS = re.compile("`+")


class Code(NamedTuple):
    """Text that Markdown shows as code, such as a command or a kernel name, with a plain mark."""

    text: str
    mark: str = ""
    nested: bool = False


Part = str | Code
Sentence = tuple[Part, ...]


@dataclasses.dataclass(frozen=True)
class Column:
    """A column of a table: its title and its width in text, negative for a left-aligned one."""

    title: str
    width: int = 0


@dataclasses.dataclass
class Table:
    """A table with its title in text, its lead sentence in Markdown, and the lines under it.

    The text puts the lines under the rows, such as and 3 more kernels, before the total row.
    """

    title: str
    lead: str
    columns: Sequence[Column]
    rows: list[list[Part]] = dataclasses.field(default_factory=list)
    under: list[Sentence] = dataclasses.field(default_factory=list)
    total: list[Part] | None = None
    footnotes: list[Sentence] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class View:
    """What a summary or a comparison shows: its opening lines, its tables, and its next steps."""

    opening: list[Sentence]
    tables: list[Table] = dataclasses.field(default_factory=list)
    closing: list[Sentence] = dataclasses.field(default_factory=list)


def render_summary_text(
    data: dict,
    unit: str = "wavefronts",
    limit: int = 10,
    order: str = "extra",
    full_names: bool = False,
) -> str:
    """Return a summary as text: the totals, the worst kernels, the worst lines, and a next step.

    With kernel times, the table of kernels gives the time of each and its part of the
    kernel time of its run, and `order` "time" ranks the kernels by their time.
    `full_names` names each kernel with its template arguments in full.
    """
    return render_text(summary_view(data, unit, limit, order, full_names))


def render_summary_markdown(
    data: dict,
    unit: str = "wavefronts",
    limit: int = 10,
    order: str = "extra",
    full_names: bool = False,
) -> str:
    """Return a summary as GitHub Markdown with the numbers of its text."""
    return render_markdown(summary_view(data, unit, limit, order, full_names))


def summary_view(data: dict, unit: str, limit: int, order: str, full_names: bool = False) -> View:
    """Return what the text and the Markdown of a summary show."""
    name = "full_name" if full_names else "name"
    memory, noun, cause = UNITS[unit]
    kernels = data["kernels"]
    instances = sum(len(kernel["instances"]) for kernel in kernels)
    templates = len({(kernel["run"], kernel["template"]) for kernel in kernels})
    grouped = f" in {plural(templates, 'template')}" if templates < instances else ""
    measured = f", measured by {data['measured_by']}" if "measured_by" in data else ""
    text = data.get("name_holds")
    named = (" with ", Code(text), " in the name") if text else ()
    view = View(
        [
            (
                *(_listed([Code(run) for run in data["runs"]]) or ("no run",)),
                f": {plural(data['traces'], 'launch')} of {plural(instances, 'kernel')}{grouped}",
                *named,
                measured,
            )
        ]
    )
    view.opening += partial_recording_lines(data)
    run_totals = {timed["run"]: timed["total_ns"] for timed in data["times"]}
    for timed in data["times"]:
        of_run = (" of ", Code(timed["run"])) if len(data["runs"]) > 1 else ()
        view.opening.append(
            (
                "Kernel time",
                *of_run,
                f": {duration(timed['total_ns'])}, the median of "
                f"{plural(timed['rounds'], 'round')} without the recorder.",
            )
        )
    by_time = order == "time" and bool(run_totals)
    timing = _timing_step(data)
    total = data["totals"][unit]
    if total["achieved"] == 0:
        view.opening.append((f"{memory}: no accesses",))
        # A table of kernels by time still says where the time goes.
        if not by_time:
            view.closing += timing
            return view
    else:
        share = percent(total["excessive"], total["achieved"])
        view.opening.append(
            (
                f"{memory}: {total['achieved']:,} {noun} where {total['ideal']:,} would do. "
                f"{cause} add {total['excessive']:,} of them ({share}).",
            )
        )
    view.tables.append(_kernel_table(data, unit, limit, by_time, run_totals, name))
    lines = [line for line in data["lines"] if line["unit"] == unit]
    if not lines:
        view.closing += [(f"No line adds extra {noun}.",), *timing]
        return view
    view.tables.append(_line_table(data, lines, unit, limit, name))
    if "record_commands" in data:
        view.closing += _recording_steps(data["record_commands"][:limit])
        return view
    worst = lines[0]
    step = "lanes" if unit == "sectors" else "suggest"
    action = "shows its threads" if step == "lanes" else "ranks its fixes"
    if step == "suggest" and worst["data_dependent"]:
        action = "counts each layout change on its recorded values"
    view.closing.append(
        (
            "Worst line: ",
            Code(f"lanescope {step} {quoted(worst['worst']['id'])} --pc {worst['worst']['pc']}"),
            f" {action}, and ",
            Code(f"lanescope gui {quoted(worst['run'])}"),
            " opens it in the browser.",
        )
    )
    view.closing += timing
    return view


def _recording_steps(commands: Sequence[str]) -> list[Sentence]:
    """Return the next step after a report of Nsight Compute, which holds no addresses."""
    records = (
        "this command records the worst kernel"
        if len(commands) == 1
        else "these commands record the worst kernels"
    )
    return [
        (
            "A report of Nsight Compute holds no addresses. A recording shows the lanes of each "
            f"access and ranks the fixes, and {records}:",
        ),
        *((Code(command),) for command in commands),
    ]


def _kernel_table(
    data: dict, unit: str, limit: int, by_time: bool, run_totals: dict[str, int], name: str
) -> Table:
    memory, noun, _ = UNITS[unit]
    if by_time:
        ranked = sorted(data["kernels"], key=lambda kernel: -(kernel["time_ns"] or -1))
        table = Table("Kernels by time", "The kernels by time, longest first.", [])
    else:
        counted = [kernel for kernel in data["kernels"] if kernel["totals"][unit]["achieved"]]
        ranked = sorted(counted, key=lambda kernel: -kernel["totals"][unit]["excessive"])
        table = Table(
            f"Kernels by extra {noun}", f"The kernels with the most extra {noun}, worst first.", []
        )
    columns = [Column(f"extra {noun}", 14), Column("of kernel", 9), Column("launches", 8)]
    if run_totals:
        columns += [Column("time", 10), Column("of run", 6)]
    table.columns = [*columns, Column("kernel")]
    for kernel in ranked[:limit]:
        counts = kernel["totals"][unit]
        several = len(kernel["instances"])
        row: list[Part] = [
            f"{counts['excessive']:,}",
            percent(counts["excessive"], counts["achieved"]),
            f"{kernel['launches']:,}",
        ]
        if run_totals:
            time_ns = kernel["time_ns"]
            row += [
                "-" if time_ns is None else duration(time_ns) + modules_mark(kernel),
                "-" if time_ns is None else percent(time_ns, run_totals.get(kernel["run"], 0)),
            ]
        mark = f"({several:,} instances)" if several > 1 else ""
        table.rows.append([*row, Code(kernel[name], mark)])
    if len(ranked) > limit:
        table.under.append((f"and {plural(len(ranked) - limit, 'more kernel')}",))
    if not by_time:
        table.footnotes += _left_out_kernels(data["kernels"], unit, memory)
    if run_totals and any(modules_mark(kernel) for kernel in ranked[:limit]):
        table.footnotes.append((MODULES_NOTE,))
    return table


def modules_mark(entry: dict) -> str:
    """Return the mark beside the time of a kernel whose name several modules share, or ""."""
    return f" {MODULES_MARK}" if (entry.get("time_modules") or 1) > 1 else ""


def _left_out_kernels(kernels: list[dict], unit: str, memory: str) -> list[Sentence]:
    """Return the line that counts the kernels without accesses of a unit, which a table omits."""
    missing = [kernel for kernel in kernels if not kernel["totals"][unit]["achieved"]]
    if not missing:
        return []
    other = next(name for name in UNITS if name != unit)
    count = sum(len(kernel["instances"]) for kernel in missing)
    sentence: Sentence = (
        f"The table leaves out {plural(count, 'kernel')} without {memory.lower()} accesses.",
    )
    if any(kernel["totals"][other]["achieved"] for kernel in missing):
        command = "lanescope summary --global" if other == "sectors" else "lanescope summary"
        whose = "its" if count == 1 else "their"
        sentence += (" ", Code(command), f" ranks {whose} {UNITS[other][0].lower()} accesses.")
    return [sentence]


def _line_table(data: dict, lines: list[dict], unit: str, limit: int, name: str) -> Table:
    noun = UNITS[unit][1]
    table = Table(
        f"Lines by extra {noun}",
        f"The source lines with the most extra {noun}, worst first.",
        [
            Column(f"extra {noun}", 14),
            Column("ratio", 6),
            Column("of kernel", 9),
            Column("launches", 8),
            Column("line", -32),
            Column("kernel"),
        ],
    )
    for line in lines[:limit]:
        ratio = f"{line['achieved'] / line['ideal']:.1f}x" if line["ideal"] else "-"
        table.rows.append(
            [
                f"{line['excessive']:,}",
                ratio,
                percent(line["excessive"], line["kernel_achieved"]),
                f"{line['launches']:,}",
                Code(_place(line), line_marks(line)),
                Code(line[name]),
            ]
        )
    found = data["line_counts"][unit]
    if found > limit:
        table.under.append(_more_lines(found - limit, limit, len(lines)))
    if any(line["data_dependent"] for line in lines[:limit]):
        table.footnotes.append(data_dependent_note("line"))
    table.footnotes += [(note,) for note in estimate_notes(lines[:limit])]
    return table


def data_dependent_note(place: str) -> Sentence:
    """Return the footnote of a line or an instruction whose conflicts follow the input values."""
    return (
        f"{MARK} The conflicts of this {place} follow the values that the kernel reads, such as "
        "the bins of a histogram. A layout change may remove a part of them, and ",
        Code("lanescope suggest"),
        " ranks each change on the recorded values with the warps whose conflicts it lowers.",
    )


def line_marks(row: dict) -> str:
    """Return the marks of a line or an instruction: input values first, then each guess."""
    return "".join(
        mark
        for mark, flag in (
            (MARK, "data_dependent"),
            (GUESSED_MARK, "guessed_zero_fill"),
            (PLAIN_RULES_MARK, "without_opcode_rules"),
        )
        if row[flag]
    )


def estimate_notes(rows: Sequence[dict]) -> list[str]:
    """Return the footnote of each kind of guess that the counts of some row rest on."""
    return [
        f"{mark} {note}"
        for mark, flag, note in (
            (GUESSED_MARK, "guessed_zero_fill", GUESSED_ZERO_FILL),
            (PLAIN_RULES_MARK, "without_opcode_rules", WITHOUT_OPCODE_RULES),
        )
        if any(row[flag] for row in rows)
    ]


def _more_lines(more: int, limit: int, kept: int) -> Sentence:
    """Return the line under the table of lines that counts the lines it leaves out.

    The line names the --limit that lists them, up to the `kept` lines of the summary.
    """
    listed = "them" if limit + more <= kept else f"{kept - limit:,} of them"
    return (
        f"and {plural(more, 'more line')} (",
        Code(f"--limit {min(limit + more, kept)}"),
        f" lists {listed})",
    )


def _timing_step(data: dict) -> list[Sentence]:
    """Return the next step that gives kernel times to a summary of runs without any."""
    untimed = data.get("untimed", [])
    if data["times"] or not untimed:
        return []
    folders = list(dict.fromkeys(run["folder"] for run in untimed))
    then = (", and ", Code("lanescope summary"), " then gives the time of each.")
    if all(run["stored_command"] for run in untimed):
        whose = "its recording" if len(folders) == 1 else "each recording"
        command = Code(f"lanescope time {' '.join(quoted(folder) for folder in folders)}")
        return [
            (
                "Kernel times: ",
                command,
                f" times each kernel with the command of {whose}, without the recorder",
                *then,
            )
        ]
    shown = quoted(folders[0]) if len(folders) == 1 else "FOLDER"
    whose = "the program" if len(folders) == 1 else "a program"
    return [
        (
            "Kernel times: ",
            Code(f"lanescope time {shown} -- ./my_app"),
            f" times each kernel of {whose} without the recorder",
            *then,
        )
    ]


def partial_recording_lines(data: dict) -> list[Sentence]:
    """Return one line for each run of a summary that its recording holds only in part.

    The line names what the recording left out: kernels, thread blocks, launches, and the
    accesses that a full record buffer dropped, with the remedy for the last. Blocks left
    out of a timed run add that its kernel times cover every block. A whole recording gives
    no line.
    """
    scopes = data.get("partial_recordings", [])
    timed = {found["run"] for found in data.get("times", [])}
    dropped = data["dropped"]
    lost: list[Sentence] = []
    if dropped["traces"]:
        lost.append(
            (
                f"a full record buffer left out {plural(dropped['records'], 'access')} of "
                f"{plural(dropped['traces'], 'launch')}",
            )
        )
    remedy = (_dropped_remedy(dropped),) if lost else ()
    if len(data["runs"]) > 1:
        lines: list[Sentence] = [
            (
                "Partial recording of ",
                Code(scope["run"]),
                ": ",
                *_clause_list(_scope_clauses(scope)),
                *_blocks_notes(scope, timed),
            )
            for scope in scopes
        ]
        return lines + [("Partial counts: ", *_clause_list(lost), *remedy)] if lost else lines
    clauses = [clause for scope in scopes for clause in _scope_clauses(scope)] + lost
    notes = tuple(part for scope in scopes for part in _blocks_notes(scope, timed))
    return [("Partial recording: ", *_clause_list(clauses), *remedy, *notes)] if clauses else []


def _blocks_notes(scope: dict, timed: set[str]) -> Sentence:
    """Return what a recording that left thread blocks out adds: the times and the remedy."""
    if not scope.get("beyond_ctas"):
        return ()
    covered = (BLOCKS_TIMED,) if scope["run"] in timed else ()
    return (*covered, " Record again with ", Code("--ctas"), " to choose other blocks.")


def partial_recording_notes(data: dict) -> list[str]:
    """Return the lines of partial_recording_lines as plain text, as the page shows them."""
    return [plain_sentence(line) for line in partial_recording_lines(data)]


def _scope_clauses(scope: dict) -> list[Sentence]:
    """Return what one partial recording left out, one clause each."""
    clauses: list[Sentence] = []
    if scope["kernel"]:
        other = f" ({plural(scope['filtered'], 'launch')} of others left out)"
        clauses.append(
            (
                "only the kernels whose name holds ",
                Code(scope["kernel"]),
                other if scope["filtered"] else "",
            )
        )
    if scope["ctas"]:
        first, count = scope["ctas"]
        ctas = (
            f"{_first(count, 'thread block')} of each launch"
            if first == 0
            else f"thread blocks {first:,} to {first + count - 1:,} of each launch"
        )
        if beyond := scope.get("beyond_ctas"):
            more = "has" if beyond == 1 else "have up to"
            ctas += f" ({plural(beyond, 'launch')} {more} {scope['largest_grid']:,})"
        clauses.append((ctas,))
    if scope["beyond_limit"]:
        clauses.append(
            (
                f"{_first(scope['launch_limit'], 'launch')} of each kernel "
                f"({plural(scope['beyond_limit'], 'later one')} left out)",
            )
        )
    counted = (
        ("memory_limit", "left out by the memory limit of the recorder"),
        ("allocation_failed", "left out for want of a record buffer"),
        ("without_patches", "left out in modules that the recorder could not patch"),
        ("graph_not_recorded", "of CUDA graphs not recorded"),
        ("unfinished", "unfinished when the program ended"),
    )
    clauses += [
        (f"{plural(scope[name], 'launch')} {words}",) for name, words in counted if scope[name]
    ]
    return clauses


def _dropped_remedy(dropped: dict) -> str:
    """Return the remedy for lost records: another launch that lost none, or a new recording
    with the capacity that the other launches need if known."""
    elsewhere = dropped.get("recorded_elsewhere", 0)
    effect = f" Their counts are low.{recorded_elsewhere_note(elsewhere, dropped['traces'])}"
    if elsewhere == dropped["traces"]:
        return effect
    if elsewhere + dropped.get("crowded_out", 0) == dropped["traces"]:
        return effect + CROWDED_REMEDY
    if dropped.get("capacity") is None:
        return effect + DROPPED_REMEDY
    return (
        f"{effect} Record again with --capacity {dropped['capacity']} or with fewer thread "
        "blocks, such as --ctas 0:8."
    )


def _first(count: int, noun: str) -> str:
    """Return the first `count` of a noun, such as the first launch or the first 8 CTAs."""
    return f"the first {noun}" if count == 1 else f"the first {plural(count, noun)}"


def _clause_list(clauses: list[Sentence]) -> Sentence:
    """Return clauses as one list that ends in a period, such as a, b, and c."""
    joined: list[Part] = []
    for index, clause in enumerate(clauses):
        if index:
            last = index == len(clauses) - 1
            joined.append((" and " if len(clauses) == 2 else ", and ") if last else ", ")
        joined += clause
    return (*joined, ".")


def notes(data: dict) -> list[str]:
    """Return the warnings of a summary: launches without lines, bad files, and partial times."""
    found = []
    traces = plural(data["traces"], "launch")
    if data["without_lines"]:
        found.append(
            f"No source lines in {data['without_lines']} of {traces}. For kernels that you "
            "build, -lineinfo, such as nvcc -lineinfo, gives the line of each instruction."
        )
    if data["unreadable"]:
        found.append(unreadable_files_note(data))
    for partial in data.get("partial_times", []):
        folder = printable(partial["folder"])
        found.append(
            f"The kernel times of {folder} cover its whole run, and this summary holds only "
            f"part of it. lanescope summary {quoted(partial['folder'])} gives the counts and the "
            "times of the whole run."
        )
    found += [unreadable_times_note(unread) for unread in data["unreadable_times"]]
    found += _timed_beyond_recorded(data)
    return found


def _timed_beyond_recorded(data: dict) -> list[str]:
    """Return the note on the kernels whose timed launches outnumber their recorded ones."""
    kernels = [
        instance
        for kernel in data["kernels"]
        for instance in kernel["instances"]
        if (instance.get("timed_launches") or 0) > instance["launches"]
    ]
    if not kernels:
        return []
    first = kernels[0]
    which = (
        f"{plural(len(kernels), 'kernel')}, such as {printable(first['name'])}"
        if len(kernels) > 1
        else printable(first["name"])
    )
    return [
        f"The kernel times count more launches than the recording holds for {which}: "
        f"{first['timed_launches']:,} timed and {first['launches']:,} recorded. The counts "
        "cover only the recorded launches, while the time covers all of them."
    ]


def unreadable_files_note(data: dict) -> str:
    """Return the note on the files of a summary without a trace, with the reasons of the first."""
    return f"skipped {plural(data['unreadable'], 'file')} without a trace{_reasons(data)}"


def missing_path(path: object) -> str:
    """Return the error of a path that names nothing, with the commands that give a trace."""
    return (
        f"no such file or folder: {path}. lanescope record --out FOLDER -- ./my_app records "
        "a program, and lanescope demo writes a trace to try."
    )


def no_trace_files(*paths: object) -> str:
    """Return the error of folders without a trace file, with the command that fills the first."""
    return (
        f"found no trace files in {', '.join(map(str, paths))}. lanescope record --out "
        f"{quoted(paths[0])} -- ./my_app records a program into it."
    )


def no_readable_trace(data: dict) -> str:
    """Return the error of a summary whose files hold no readable trace."""
    return f"found no readable trace{_reasons(data)}"


def _reasons(data: dict) -> str:
    """Return why the first files of a summary hold no trace, such as ": a.npz is no ...", or ""."""
    named = data.get("unreadable_files", [])
    if not named:
        return ""
    reasons = "; ".join(printable(entry["reason"] or entry["file"]) for entry in named)
    rest = data["unreadable"] - len(named)
    return f": {reasons}{f', and {rest:,} more' if rest else ''}."


def unreadable_times_note(unread: dict) -> str:
    """Return the note on a file of kernel times that a summary could not read."""
    run = printable(unread["run"])
    return (
        f"{printable(unread['reason']).rstrip('.')}. The counts of {run} stay, without its "
        "kernel times."
    )


def quoted(path: object) -> str:
    """Return a path as one word of a shell command, quoted where it holds a space or the like."""
    return shlex.quote(printable(path))


def render_text(view: View) -> str:
    """Return a view as text, with its tables in columns of fixed width."""
    out = [plain_sentence(sentence) for sentence in view.opening]
    for table in view.tables:
        out += ["", table.title, _text_row([column.title for column in table.columns], table)]
        out += [_text_row([_plain_part(cell) for cell in row], table) for row in table.rows]
        indent = " " * (abs(table.columns[0].width) + 2)
        out += [indent + plain_sentence(sentence) for sentence in table.under]
        if table.total is not None:
            out.append(_text_row([_plain_part(cell) for cell in table.total], table))
        if table.footnotes:
            out += ["", *(plain_sentence(sentence) for sentence in table.footnotes)]
    if view.closing:
        out += ["", *(plain_sentence(sentence) for sentence in view.closing)]
    return "\n".join(out)


def render_markdown(view: View) -> str:
    """Return a view as GitHub Markdown: a paragraph per line and a table per block."""
    paragraphs = [_markdown_sentence(sentence) for sentence in view.opening]
    for table in view.tables:
        header = [_markdown_cell(column.title) for column in table.columns]
        markers = ["---:" if column.width > 0 else "---" for column in table.columns]
        rows = [_markdown_row(header), _markdown_row(markers)]
        shown = [*table.rows, *([table.total] if table.total is not None else [])]
        rows += [_markdown_row([_markdown_cell(cell) for cell in row]) for row in shown]
        paragraphs += [table.lead, "\n".join(rows)]
        paragraphs += [_markdown_sentence(line) for line in [*table.under, *table.footnotes]]
    paragraphs += [_markdown_sentence(sentence) for sentence in view.closing]
    return "\n\n".join(paragraphs)


def _text_row(cells: Sequence[str], table: Table) -> str:
    parts = []
    for cell, column in zip(cells, table.columns, strict=True):
        width = column.width
        parts.append(f"{cell:>{width}}" if width > 0 else f"{cell:{-width}}" if width else cell)
    return "  ".join(parts)


def _plain_part(part: Part) -> str:
    if isinstance(part, str):
        return part
    text = ("  " if part.nested else "") + printable(part.text)
    return f"{text} {part.mark}" if part.mark else text


def plain_sentence(sentence: Sentence) -> str:
    """Return a sentence as plain text, as the text of a summary shows it."""
    return "".join(_plain_part(part) for part in sentence)


def _markdown_sentence(sentence: Sentence) -> str:
    return "".join(_markdown_part(part) for part in sentence)


def _markdown_part(part: Part, in_table: bool = False) -> str:
    if isinstance(part, str):
        return _escaped(part)
    text = printable(part.text)
    if in_table:
        # GitHub splits the cells of a table at each pipe that no backslash escapes.
        text = text.replace("|", "\\|")
    longest = max((len(run) for run in BACKTICKS.findall(text)), default=0)
    fence = "`" * (longest + 1)
    padding = " " if text.startswith("`") or text.endswith("`") else ""
    shown = f"{fence}{padding}{text}{padding}{fence}"
    prefix = "↳ " if part.nested else ""
    return f"{prefix}{shown} {_escaped(part.mark)}" if part.mark else prefix + shown


def _markdown_cell(cell: Part) -> str:
    return _markdown_part(cell, in_table=True) if isinstance(cell, Code) else _escaped(cell)


def _markdown_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _escaped(text: str) -> str:
    return "".join(f"\\{char}" if char in MARKDOWN_SPECIAL else char for char in printable(text))


def _listed(parts: Sequence[Part]) -> Sentence:
    """Return parts separated by commas, such as the runs of a summary."""
    sentence: list[Part] = []
    for index, part in enumerate(parts):
        sentence += [", ", part] if index else [part]
    return tuple(sentence)


def _place(line: dict) -> str:
    """Return where a line is, such as kernel.cu:25 load, or its PC without a line table.

    A line inlined from another file, such as a header, is where it comes from.
    """
    if line["origin"] is not None:
        origin = line["origin"]
        return f"{pathlib.PurePath(printable(origin['file'])).name}:{origin['line']} {line['kind']}"
    if line["line"] is None:
        return f"pc {line['pc']} {line['kind']}"
    name = pathlib.PurePath(printable(line["file"])).name
    where = f"{name}:{line['line']}" if name else f"line {line['line']}"
    return f"{where} {line['kind']}"


def percent(part: int, whole: int) -> str:
    """Return a part of a whole as a percentage with one decimal, or a dash for no whole."""
    if whole == 0:
        return "-"
    share = 100 * part / whole
    return "<0.1%" if 0 < share < 0.1 else f"{share:.1f}%"


def duration(nanoseconds: float) -> str:
    """Return a time with three significant digits in the largest unit it fills, such as 1.34 ms."""
    scale, name, digits = _time_unit(nanoseconds)
    return f"{nanoseconds / scale:,.{digits}f} {name}"


def duration_range(fastest: float, slowest: float, median: float | None = None) -> str:
    """Return a range of times in the unit and the decimals of its median, such as 18.3-20.3 us.

    Without a median, the range takes those of its slowest end.
    """
    scale, name, digits = _time_unit(slowest if median is None else median)
    return f"{fastest / scale:,.{digits}f}-{slowest / scale:,.{digits}f} {name}"


def _time_unit(nanoseconds: float) -> tuple[float, str, int]:
    """Return the scale, the name, and the decimals that give a time three significant digits."""
    # The rounding comes first, since 999.6 ns rounds up to 1.00 us.
    rounded = float(f"{nanoseconds:.3g}")
    scale, name = next(
        ((scale, name) for scale, name in DURATION_UNITS if rounded >= scale), (1.0, "ns")
    )
    value = rounded / scale
    return scale, name, max(0, 2 - math.floor(math.log10(value))) if value else 0
