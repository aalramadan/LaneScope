import html
from collections.abc import Sequence

from lanescope import __version__, comparison_text
from lanescope.html_report import DARK, LIGHT, style_sheet
from lanescope.summary_text import UNITS, Code, Part, Sentence, Table, View
from lanescope.text_view import plural, printable

SIDES = ("before", "after")
LINES_NOTE = (
    "The extra {noun} of each source line, largest change first. A line matches by its kernel "
    "and its text, since a fix can move it. A line that the fix rewrote therefore shows as two "
    "rows, one per text."
)
# The columns that the tables of kernels and lines share, each of which holds a number.
CHANGE_COLUMNS = (("Extra before", True), ("Extra after", True), ("Change", True))


def render_comparison_page(
    data: dict,
    lines: Sequence[dict],
    view: View,
    notes: Sequence[str],
    unit: str = "wavefronts",
    limit: int = 10,
) -> str:
    """Return a self-contained page of a comparison, with bars for each kernel and line.

    `view` gives the texts and the tables that the text of the comparison shows, `lines`
    the source lines of compare_lines, and `notes` the warnings on the two recordings.
    """
    noun = UNITS[unit][1]
    counts, *others = view.tables
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>LaneScope comparison of two recordings</title>",
        f"<style>{style_sheet()}{_bar_styles()}</style></head>",
        '<body><main class="viz-root">',
        "<h1>Comparison of two recordings</h1>",
        f'<p class="sub">LaneScope {__version__}</p>',
        *(f"<p>{_sentence(sentence)}</p>" for sentence in view.opening),
    ]
    if notes:
        items = "".join(f"<li>{html.escape(printable(note))}</li>" for note in notes)
        parts.append(f'<ul class="notes">{items}</ul>')
    parts += [
        f"<h2>Extra {noun} of the whole run</h2>",
        _totals(data["total"], unit),
        f"<h2>{html.escape(counts.title)}</h2>",
        _kernel_table(data, counts, unit, limit),
        f"<h2>Lines whose extra {noun} changed most</h2>",
        _line_table(lines, unit, limit),
    ]
    for table in others:
        parts += [f"<h2>{html.escape(table.title)}</h2>", _view_table(table)]
    parts += [f"<p>{_sentence(sentence)}</p>" for sentence in view.closing]
    parts.append(
        '<p class="sub">Counts follow the LaneScope model of Nsight Compute Source page '
        "counters. Compare them with Nsight Compute before relying on them.</p>"
    )
    parts.append("</main></body></html>")
    return "\n".join(parts)


def _totals(total: dict, unit: str) -> str:
    before, after = total["before"][unit]["excessive"], total["after"][unit]["excessive"]
    peak = max(before, after)
    rows = "".join(
        f'<tr><td>{side}</td><td class="wide">{_bar(value, peak)}</td>'
        f'<td class="num total">{value:,}</td></tr>'
        for side, value in (("before", before), ("after", after))
    )
    return (
        f'<div class="scroll"><table class="totals">{rows}</table></div>'
        f"<p>Change: {change_text(before, after)}</p>"
    )


def _kernel_table(data: dict, counts: Table, unit: str, limit: int) -> str:
    noun = UNITS[unit][1]
    rows = comparison_text.counted_rows(data, unit)[:limit]
    peak = max((row[side][unit]["excessive"] for row in rows for side in SIDES), default=0)
    cells = []
    for row in rows:
        mark = comparison_text.INSTANCE_MARKS[row["matched_instances"]]
        name = _name(row["name"], row["full_name"], mark)
        cells.append(_kernel_cells(row, unit, peak, name))
        for instance in row["instances"]:
            nested = f'<span class="nested">{_name(instance["name"], instance["full_name"])}</span>'
            cells.append(_kernel_cells(instance, unit, peak, nested))
    cells.append(_kernel_cells(data["total"], unit, None, "all kernels"))
    head = [
        ("Kernel", False), *CHANGE_COLUMNS, (f"{noun.capitalize()} before", True),
        (f"{noun.capitalize()} after", True), ("Launches", True),
    ]  # fmt: skip
    return _table(head, cells) + _paragraphs(counts.under) + _paragraphs(counts.footnotes)


def _kernel_cells(row: dict, unit: str, peak: int | None, name: str) -> list[str]:
    first, second = row["before"], row["after"]
    launches = f"{first['launches']:,}"
    if first["launches"] != second["launches"]:
        launches += f"/{second['launches']:,}"
    before, after = first[unit]["excessive"], second[unit]["excessive"]
    return [
        name,
        f"{before:,}{'' if peak is None else _bar(before, peak)}",
        f"{after:,}{'' if peak is None else _bar(after, peak)}",
        change_text(before, after),
        f"{first[unit]['achieved']:,}",
        f"{second[unit]['achieved']:,}",
        launches,
    ]


def _line_table(lines: Sequence[dict], unit: str, limit: int) -> str:
    noun = UNITS[unit][1]
    changed = [
        row
        for row in lines
        if row["unit"] == unit and row["before"]["excessive"] != row["after"]["excessive"]
    ]
    if not changed:
        return f"<p>No line changed its extra {noun}.</p>"
    shown = changed[:limit]
    peak = max(row[side]["excessive"] for row in shown for side in SIDES)
    cells = []
    for row in shown:
        before, after = row["before"]["excessive"], row["after"]["excessive"]
        source = html.escape(printable(row["source"]))
        cells.append(
            [
                f"{html.escape(printable(line_places(row)))}<br><code>{source}</code>",
                _name(row["name"], row["template"]),
                f"{before:,}{_bar(before, peak)}",
                f"{after:,}{_bar(after, peak)}",
                change_text(before, after),
            ]
        )
    more = len(changed) - len(shown)
    under = f"<p>and {plural(more, 'more line')}</p>" if more else ""
    note = f'<p class="sub">{html.escape(LINES_NOTE.format(noun=noun))}</p>'
    return _table([("Line", False), ("Kernel", False), *CHANGE_COLUMNS], cells) + under + note


def line_places(row: dict) -> str:
    """Return where a line stands, such as sum.cu:12, or both places of a line that moved."""
    first, second = (", ".join(row[side]["places"]) for side in SIDES)
    return f"{first} → {second}" if first and second and first != second else first or second


def _bar(value: int, peak: int) -> str:
    share = 100 * value / peak if peak else 0
    return f'<span class="meter"><span style="width:{share:.1f}%"></span></span>'


def change_text(before: int, after: int) -> str:
    """Return the change of a count with its percentage in HTML, such as −3,968 (−100%)."""
    if before == after:
        return "none"
    sign, css = ("−", "better") if after < before else ("+", "worse")
    share = f" ({sign}{_change_percent(before, after)})" if before else ""
    return f'<span class="{css}">{sign}{abs(after - before):,}{share}</span>'


def _change_percent(before: int, after: int) -> str:
    """Return the size of a change, 100% only for a count that fell to zero."""
    share = 100 * abs(after - before) / before
    if share < 1:
        return "&lt;1%"
    return f"{min(99, int(share)) if 0 < after < before else round(share):,}%"


def _name(name: str, full_name: str, mark: str = "") -> str:
    title, text = (html.escape(printable(value)) for value in (full_name, name))
    shown = f'<code title="{title}">{text}</code>'
    return f"{shown} {html.escape(mark)}" if mark else shown


def _view_table(table: Table) -> str:
    """Return a table of the text of a comparison in HTML, its total last."""
    head = [(html.escape(column.title), column.width > 0) for column in table.columns]
    rows = [*table.rows, *([table.total] if table.total is not None else [])]
    cells = [[_part(cell) for cell in row] for row in rows]
    return _table(head, cells) + _paragraphs(table.under) + _paragraphs(table.footnotes)


def _table(head: Sequence[tuple[str, bool]], rows: Sequence[Sequence[str]]) -> str:
    """Return a table of cells in HTML, whose head names each column and whether it is a number."""
    css = [' class="num"' if numeric else "" for _, numeric in head]
    header = "".join(f"<th{kind}>{name}</th>" for kind, (name, _) in zip(css, head, strict=True))
    body = "".join(
        f"<tr>{''.join(f'<td{kind}>{cell}</td>' for kind, cell in zip(css, row, strict=True))}</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><tr>{header}</tr>{body}</table></div>'


def _paragraphs(sentences: Sequence[Sentence]) -> str:
    return "".join(f'<p class="sub">{_sentence(sentence)}</p>' for sentence in sentences)


def _sentence(sentence: Sentence) -> str:
    return "".join(_part(part) for part in sentence)


def _part(part: Part) -> str:
    if not isinstance(part, Code):
        return html.escape(printable(part))
    shown = f"<code>{html.escape(printable(part.text))}</code>"
    if part.nested:
        shown = f'<span class="nested">{shown}</span>'
    return f"{shown} {html.escape(part.mark)}" if part.mark else shown


def _bar_styles() -> str:
    """Return the styles of the bars and the notes, which the report of one trace lacks."""
    return (
        ".meter{display:block;height:4px;margin-top:4px;border-radius:2px;overflow:hidden;"
        f"background:{LIGHT['empty']}}}"
        f".meter span{{display:block;height:100%;border-radius:2px;background:{LIGHT['bar']}}}"
        ".totals{width:100%;max-width:640px}.totals td{border:0}.wide{width:100%}"
        ".totals .meter{height:14px;margin:0;border-radius:4px}.total{font-weight:600}"
        ".nested{padding-left:20px}td{vertical-align:top}p,li{overflow-wrap:anywhere}"
        f".worse,.notes{{color:{LIGHT['warning']}}}"
        "@media (prefers-color-scheme:dark){"
        f".meter{{background:{DARK['empty']}}}.meter span{{background:{DARK['bar']}}}"
        f".worse,.notes{{color:{DARK['warning']}}}}}"
    )
