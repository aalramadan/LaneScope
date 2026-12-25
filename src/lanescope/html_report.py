import html
from collections.abc import Mapping, Sequence
from typing import Any

from lanescope import __version__, summary_text, text_view, trace_reports
from lanescope.fixes import ranking
from lanescope.model import global_memory, shared_memory
from lanescope.model.counters import InstructionCounters, count_instructions, worst_first
from lanescope.trace import WARP_SIZE, Space, Trace

CELL = 14
STEP = CELL + 2
LEFT = 56
BAR_AREA = 48
BAR_WIDTH = 10
TOP = 16
AXIS = 18
SVG_NS = "http://www.w3.org/2000/svg"
# The launch outcomes of a change that the report shows as a warning.
WARNED_OUTCOMES = ("fewer blocks", "over the limit")

# Five ordinal blue steps for the distinct words of a bank (1, 2, 3-4, 5-8, 9 or more).
# Each step keeps at least 2:1 contrast against its surface in the light and dark themes.
DEGREE_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 32))
LIGHT_RAMP = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")
DARK_RAMP = ("#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4")
LIGHT = {
    "surface": "#fcfcfb",
    "page": "#f9f9f7",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "empty": "#f0efec",
    "bar": "#2a78d6",
    "warning": "#8a5200",
}
DARK = {
    "surface": "#1a1a19",
    "page": "#0d0d0d",
    "ink": "#f0efec",
    "ink2": "#c3c2b7",
    "muted": "#898781",
    "grid": "#2c2c2a",
    "empty": "#262624",
    "bar": "#3987e5",
    "warning": "#f0b955",
}


def render_trace_report(
    trace: Trace, limit: int = 20, launch_resources: Sequence[Mapping[str, Any]] = ()
) -> str:
    """Return the HTML report of a trace, with grids for at most `limit` instructions.

    The `launch_resources` that lanescope time measured make the launch of each fix exact.
    """
    if limit < 0:
        raise ValueError("the report needs a limit of zero or more instructions")
    counters = worst_first(count_instructions(trace))
    worst = [counter for counter in counters if counter.excessive > 0]
    drawn = {_anchor(counter) for counter in worst[:limit]}
    recorded = trace_reports.explain(trace)
    kernel = html.escape(recorded["name"] or "kernel")
    full_name = html.escape(recorded["full_name"] or "")
    arch = html.escape(str(trace.metadata.get("arch", "unknown architecture")))
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>LaneScope report of {kernel}</title>",
        f"<style>{style_sheet()}</style></head>",
        '<body><main class="viz-root">',
        f'<h1 title="{full_name}">{kernel}</h1>',
        f'<p class="sub">{arch}, {len(trace)} warp-level accesses, LaneScope {__version__}</p>',
        "<h2>Memory instructions</h2>",
        _instruction_table(trace, counters, drawn, recorded["instructions"]),
        "<h2>Worst accesses</h2>",
    ]
    if not worst:
        parts.append("<p>No instruction exceeds its ideal count.</p>")
    searches = ranking.SearchCache()
    for counter in worst[:limit]:
        parts.append(_instruction_section(trace, counter, searches, launch_resources))
    if len(worst) > limit:
        parts.append(
            f"<p>{len(worst) - limit} more instructions exceed their ideal count. "
            "The table above lists them.</p>"
        )
    parts.append(
        '<p class="sub">Counts follow the LaneScope model of Nsight Compute Source page '
        "counters. Compare them with Nsight Compute before relying on them.</p>"
    )
    parts.append("</main></body></html>")
    return "\n".join(parts)


def degree_class(degree: int) -> int:
    """Return the ordinal step, from 0 to 4, for the distinct words of a bank."""
    for step, (low, high) in enumerate(DEGREE_BINS):
        if low <= degree <= high:
            return step
    raise ValueError(f"a bank serves 1 to 32 distinct words, not {degree}")


def _instruction_table(
    trace: Trace,
    counters: list[InstructionCounters],
    drawn: set[str],
    records: list[dict],
) -> str:
    """Return the table of the counters, with the marks that explain gives each in `records`."""
    head = "".join(
        f'<th class="num">{name}</th>' if numeric else f"<th>{name}</th>"
        for name, numeric in (
            ("PC", False), ("Excessive", True), ("Bank conflicts", True), ("Line", False),
            ("Source", False), ("Space", False), ("Kind", False), ("Width", True),
            ("Requests", True), ("Unit", False), ("Achieved", True), ("Ideal", True),
        )
    )  # fmt: skip
    rows = []
    for counter, record in zip(counters, records, strict=True):
        line = trace.source_line(counter.pc)
        pc = f"{counter.pc:#06x}"
        # Only the worst instructions up to the limit get a section to link to.
        if _anchor(counter) in drawn:
            pc = f'<a href="#{_anchor(counter)}">{pc}</a>'
        if marks := summary_text.line_marks(record):
            pc += f" {marks}"
        conflicts = counter.conflicts if counter.space == Space.SHARED else ""
        origin = text_view.describe_origin(trace, counter.pc)
        cells = [
            f"<td>{pc}</td>",
            f'<td class="num">{counter.excessive}</td>',
            f'<td class="num">{conflicts}</td>',
            f"<td>{line[0] if line else ''}</td>",
            f"<td><code>{html.escape(line[1]) if line else ''}</code>"
            + (f'<br><span class="sub">{html.escape(origin)}</span>' if origin else "")
            + "</td>",
            f"<td>{counter.space.name.lower()}</td>",
            f"<td>{counter.kind.name.lower()}</td>",
            f'<td class="num">{counter.width}</td>',
            f'<td class="num">{counter.requests}</td>',
            f"<td>{counter.unit}</td>",
            f'<td class="num">{counter.achieved}</td>',
            f'<td class="num">{counter.ideal}</td>',
        ]
        rows.append(f"<tr>{''.join(cells)}</tr>")
    notes = summary_text.estimate_notes(records)
    if any(record["data_dependent"] for record in records):
        note = summary_text.data_dependent_note("instruction")
        notes.insert(0, summary_text.plain_sentence(note))
    footnotes = "".join(f'<p class="sub">{html.escape(note)}</p>' for note in notes)
    return f'<div class="scroll"><table><tr>{head}</tr>{"".join(rows)}</table></div>{footnotes}'


def _instruction_section(
    trace: Trace,
    counter: InstructionCounters,
    searches: ranking.SearchCache,
    launch_resources: Sequence[Mapping[str, Any]] = (),
) -> str:
    access = trace.access(counter.worst_row)
    line = trace.source_line(counter.pc)
    title = (
        f"{counter.pc:#06x}{f', line {line[0]}' if line else ''}, "
        f"{counter.space.name.lower()} {counter.kind.name.lower()} of {counter.width} bytes"
    )
    parts = [f'<section id="{_anchor(counter)}"><h3>{title}</h3>']
    if line and line[1]:
        parts.append(f"<p><code>{html.escape(line[1])}</code></p>")
    if origin := text_view.describe_origin(trace, counter.pc):
        parts.append(f'<p class="sub">{html.escape(origin)}</p>')
    if access.space == Space.SHARED:
        result = shared_memory.analyze_row(trace, counter.worst_row)
        note = text_view.phases_note(result)
        parts.append(
            f"<p>Warp {access.warp} of CTA {access.cta} takes {result.wavefronts} wavefronts "
            f"against an ideal of {result.ideal}, with {result.conflicts} bank conflicts."
            f"{f' {note[0].upper()}{note[1:]}.' if note else ''}</p>"
        )
        for number, phase in enumerate(result.phases, start=1):
            parts.append(
                f'<p class="phase">Phase {number}, lanes {text_view.lane_ranges(phase.lanes)}, '
                f"{phase.wavefronts} wavefronts</p>"
            )
            grid = f"{_anchor(counter)}-phase-{number}"
            parts.append(_bank_svg(phase, access.addresses, access.width, grid))
        parts.append(_legend())
        parts.append(_suggestions(trace, counter.pc, searches, launch_resources))
        text = text_view.bank_grid(result, access.addresses)
    else:
        sectors = global_memory.analyze_row(trace, counter.worst_row)
        parts.append(
            f"<p>Warp {access.warp} of CTA {access.cta} touches {sectors.sectors} sectors in "
            f"{sectors.lines} lines against an ideal of {sectors.ideal}.</p>"
        )
        parts.append(_sector_svg(sectors, f"{_anchor(counter)}-sectors"))
        text = text_view.sector_table(sectors)
    parts.append(f"<details><summary>Text view</summary><pre>{html.escape(text)}</pre></details>")
    parts.append("</section>")
    return "\n".join(parts)


def _suggestions(
    trace: Trace,
    pc: int,
    searches: ranking.SearchCache,
    launch_resources: Sequence[Mapping[str, Any]] = (),
    limit: int = 3,
) -> str:
    data = trace_reports.suggest(
        trace, pc=pc, limit=limit, launch_resources=launch_resources, searches=searches
    )
    if not data["changes"]:
        none = f"<p>{html.escape(data['note'][0].upper() + data['note'][1:])}.</p>"
        if data["data_dependent"] and not (data["dependent_fewest"] or {}).get("layout_helps"):
            none += f"<p>{html.escape(text_view.DATA_DEPENDENT)}</p>"
        return none
    # The global sectors of the copies into the buffer get a column only when a change
    # moves them.
    sectors = any(
        item["excessive_sectors_before"] != item["excessive_sectors_after"]
        for item in data["changes"]
    )
    rows = "".join(
        f"<tr><td>{html.escape(item['change'])}{_recorded_values(item)}</td>"
        f'<td class="num">{item["excessive_before"]}</td>'
        f'<td class="num">{item["excessive_after"]}</td>'
        + (
            f'<td class="num">{item["excessive_sectors_before"]} → '
            f"{item['excessive_sectors_after']}</td>"
            if sectors
            else ""
        )
        + f'<td class="num">{item["extra_bytes"]}</td></tr>'
        + _split_row(item["split_accesses"], 5 if sectors else 4)
        + _storage_order_row(item["storage_order"], 5 if sectors else 4)
        + _launch_row(item["launch"], 5 if sectors else 4)
        for item in data["changes"]
    )
    buffer = data["buffer"]
    sector_header = '<th class="num">Excess sectors</th>' if sectors else ""
    caution = (
        f"<p>{html.escape(text_view.DATA_DEPENDENT_FIX)}</p>" if data["ranks_dependent"] else ""
    )
    notes = text_view.buffer_notes(data)
    if data["screened"]:
        notes.append(text_view.sample_note(data["screened"], data["tried"]))
    footnotes = "".join(f'<p class="sub">{html.escape(note)}</p>' for note in notes)
    return (
        f"<p>Predicted changes for the buffer at {buffer['start']:#x} of {buffer['size']} bytes, "
        f"from the recorded addresses of its accesses.</p>{caution}"
        '<div class="scroll"><table><tr><th>Change</th><th class="num">Excess before</th>'
        f'<th class="num">Excess after</th>{sector_header}<th class="num">Extra bytes</th></tr>'
        f"{rows}</table></div>{footnotes}"
    )


def _recorded_values(item: dict) -> str:
    """Return the warps that a change ranked on the recorded values lowers, or nothing."""
    if item["warps_with_excess"] is None:
        return ""
    return (
        f", on the recorded input lower in {item['warps_lowered']} of "
        f"{item['warps_with_excess']} warps"
    )


def _split_row(split: dict | None, columns: int) -> str:
    """Return the row under a change that names the accesses it needs split, or nothing."""
    if split is None:
        return ""
    note = text_view.split_accesses_note(split["pcs"], split["into_bytes"])
    sentence = html.escape(f"{note[0].upper()}{note[1:]}.")
    return f'<tr class="split"><td colspan="{columns}">{sentence}</td></tr>'


def _storage_order_row(kept: dict | None, columns: int) -> str:
    """Return the row under a change that names the stores it leaves in place, or nothing."""
    if kept is None:
        return ""
    return f'<tr class="split"><td colspan="{columns}">{html.escape(kept["sentence"])}</td></tr>'


def _launch_row(launch: dict | None, columns: int) -> str:
    """Return the row under a change that says what it does to the launch, or nothing."""
    if launch is None:
        return ""
    css = "launch warn" if launch["outcome"] in WARNED_OUTCOMES else "launch"
    return f'<tr class="{css}"><td colspan="{columns}">{html.escape(launch["sentence"])}</td></tr>'


def _bank_svg(
    phase: shared_memory.Phase, addresses: tuple[int | None, ...], width: int, grid: str
) -> str:
    degrees = [len(words) for words in phase.bank_words]
    peak = max(degrees)
    grid_top = TOP + BAR_AREA + AXIS
    label = (
        f"Bank grid of {len(phase.lanes)} lanes. Bank {phase.worst_bank} serves "
        f"{peak} distinct words, which takes {peak} wavefronts."
    )
    parts = [
        _svg_open(label, shared_memory.BANKS, grid_top + len(phase.lanes) * STEP + 4),
        _label(LEFT + phase.worst_bank * STEP + CELL / 2, TOP - 4, str(peak), css="ink"),
        _label(LEFT - 6, TOP + BAR_AREA + 13, "bank", anchor="end"),
        _empty_grid(grid, grid_top, shared_memory.BANKS, len(phase.lanes)),
    ]
    for bank, degree in enumerate(degrees):
        if degree:
            x = LEFT + bank * STEP + (CELL - BAR_WIDTH) / 2
            path = _bar_path(x, TOP + BAR_AREA, max(2.0, BAR_AREA * degree / peak))
            parts.append(
                f'<path class="bar" fill="{LIGHT["bar"]}" d="{path}">'
                f"<title>bank {bank}, {degree} distinct words</title></path>"
            )
    for bank in (0, 8, 16, 24, shared_memory.BANKS - 1):
        parts.append(_label(LEFT + bank * STEP + CELL / 2, TOP + BAR_AREA + 13, str(bank)))
    for row, lane in enumerate(phase.lanes):
        y = grid_top + row * STEP
        if row % 4 == 0 or row == len(phase.lanes) - 1:
            parts.append(_label(LEFT - 6, y + 11, f"lane {lane}", anchor="end"))
        address = addresses[lane]
        assert address is not None
        for word in shared_memory.words(address, width):
            bank = word % shared_memory.BANKS
            step = degree_class(degrees[bank])
            tip = (
                f"lane {lane}, bank {bank}, byte offset {word * shared_memory.WORD_BYTES:#x}, "
                f"word {phase.bank_words[bank].index(word) + 1} of {degrees[bank]} distinct "
                "words in this bank"
            )
            parts.append(_cell(LEFT + bank * STEP, y, f"cell d{step}", LIGHT_RAMP[step], tip))
    parts.append("</svg></div>")
    return "".join(parts)


def _sector_svg(result: global_memory.GlobalAccess, grid: str) -> str:
    columns = [sector for sector, _ in result.sector_lanes]
    grid_top = TOP + AXIS
    label = f"Sector grid of {WARP_SIZE} lanes and {len(columns)} sectors."
    parts = [
        _svg_open(label, len(columns), grid_top + WARP_SIZE * STEP + 4),
        _label(LEFT - 6, TOP + 13, "sector", anchor="end"),
        _empty_grid(grid, grid_top, len(columns), WARP_SIZE),
    ]
    for column in range(0, len(columns), 4):
        parts.append(_label(LEFT + column * STEP + CELL / 2, TOP + 13, str(column)))
    touched = {(lane, sector) for sector, lanes in result.sector_lanes for lane in lanes}
    for lane in range(WARP_SIZE):
        y = grid_top + lane * STEP
        if lane % 4 == 0 or lane == WARP_SIZE - 1:
            parts.append(_label(LEFT - 6, y + 11, f"lane {lane}", anchor="end"))
        for column, sector in enumerate(columns):
            x = LEFT + column * STEP
            if (lane, sector) in touched:
                tip = f"lane {lane}, sector at {result.sector_address(sector):#x}"
                parts.append(_cell(x, y, "cell touched", LIGHT["bar"], tip))
    parts.append("</svg></div>")
    return "".join(parts)


def _anchor(counter: InstructionCounters) -> str:
    # One PC of a generic instruction may hold counters for two spaces.
    return f"pc-{counter.pc:x}-{counter.space.name.lower()}"


def _svg_open(label: str, columns: int, height: int) -> str:
    width = LEFT + columns * STEP + 8
    return (
        f'<div class="scroll"><svg xmlns="{SVG_NS}" role="img" aria-label="{html.escape(label)}" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'font-family="system-ui, sans-serif" font-size="10">'
    )


def _empty_grid(grid: str, top: float, columns: int, rows: int) -> str:
    """Return the empty cells of a grid as one rectangle that repeats a cell, with id `grid`."""
    return (
        f'<defs><pattern id="{grid}" x="{LEFT}" y="{top}" width="{STEP}" height="{STEP}" '
        f'patternUnits="userSpaceOnUse"><rect class="empty" fill="{LIGHT["empty"]}" '
        f'width="{CELL}" height="{CELL}" rx="2"/></pattern></defs>'
        f'<rect fill="url(#{grid})" x="{LEFT}" y="{top}" width="{columns * STEP}" '
        f'height="{rows * STEP}"/>'
    )


def _label(x: float, y: float, text: str, anchor: str = "middle", css: str = "muted") -> str:
    return (
        f'<text class="{css}" fill="{LIGHT["ink" if css == "ink" else "muted"]}" '
        f'x="{x}" y="{y}" text-anchor="{anchor}">{html.escape(text)}</text>'
    )


def _cell(x: float, y: float, css: str, fill: str, tip: str | None = None) -> str:
    shape = (
        f'<rect class="{css}" fill="{fill}" x="{x}" y="{y}" width="{CELL}" height="{CELL}" rx="2"'
    )
    return f"{shape}><title>{html.escape(tip)}</title></rect>" if tip else f"{shape}/>"


def _legend() -> str:
    items = []
    for step, (low, high) in enumerate(DEGREE_BINS):
        text = str(low) if low == high else f"{low} to {high}"
        items.append(
            f'<span class="key"><svg width="12" height="12" aria-hidden="true">'
            f'<rect class="d{step}" fill="{LIGHT_RAMP[step]}" width="12" height="12" rx="2"/>'
            f"</svg>{text}</span>"
        )
    return f'<p class="legend">Distinct words in the bank of each cell: {"".join(items)}</p>'


def _bar_path(x: float, baseline: float, height: float) -> str:
    # Rounded data end at the top, square end at the baseline.
    radius = min(4.0, height / 2, BAR_WIDTH / 2)
    top = baseline - height
    right = x + BAR_WIDTH
    return (
        f"M{x},{baseline} V{top + radius} Q{x},{top} {x + radius},{top} "
        f"H{right - radius} Q{right},{top} {right},{top + radius} V{baseline} Z"
    )


def style_sheet() -> str:
    """Return the style sheet that the HTML pages of the command line share."""
    ramp = "".join(f".d{step}{{fill:{color}}}" for step, color in enumerate(DARK_RAMP))
    dark = (
        f"body{{background:{DARK['page']};color:{DARK['ink']}}}"
        f".viz-root{{background:{DARK['surface']}}}"
        f"th,td{{border-color:{DARK['grid']}}}.sub,.phase,.legend{{color:{DARK['ink2']}}}"
        f".ink{{fill:{DARK['ink']}}}.muted{{fill:{DARK['muted']}}}"
        f".empty{{fill:{DARK['empty']}}}.bar,.touched{{fill:{DARK['bar']}}}{ramp}"
        f"a{{color:{DARK['bar']}}}.warn td{{color:{DARK['warning']}}}"
    )
    return (
        ":root{color-scheme:light dark}"
        f"body{{margin:0;background:{LIGHT['page']};color:{LIGHT['ink']};"
        "font:14px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif}"
        ".viz-root{max-width:1000px;margin:0 auto;padding:24px 16px;"
        f"background:{LIGHT['surface']}}}"
        "h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}"
        "h3{font-size:15px;margin:24px 0 4px}"
        f".sub,.phase,.legend{{color:{LIGHT['ink2']}}}.phase{{margin:12px 0 2px}}"
        ".scroll{overflow-x:auto}"
        "table{border-collapse:collapse;font-variant-numeric:tabular-nums}"
        f"th,td{{border-bottom:1px solid {LIGHT['grid']};padding:4px 8px;text-align:left;"
        "white-space:nowrap}"
        ".num{text-align:right}code{font-size:12px}"
        f".launch td,.split td{{white-space:normal;color:{LIGHT['ink2']}}}"
        f".warn td{{color:{LIGHT['warning']}}}"
        ".key{display:inline-flex;align-items:center;gap:4px;margin-left:12px}"
        "rect.cell:hover,path.bar:hover{opacity:.75}"
        f"a{{color:{LIGHT['bar']}}}"
        f"@media (prefers-color-scheme:dark){{{dark}}}"
    )
