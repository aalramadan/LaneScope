import pathlib
from collections.abc import Generator, Sequence

from lanescope import kernel_names, summary
from lanescope.nsight import counter_comparison
from lanescope.summary_text import UNITS, quoted
from lanescope.text_view import listed, plural, printable

# Newer releases of ncu compress a report into .ncu-repz unless its name says otherwise.
SUFFIXES = (".ncu-rep", ".ncu-repz")
MEASURED_BY = "Nsight Compute"
# The memory of each unit, and the quantity that counts it.
QUANTITIES = {
    "wavefronts": ("shared", "shared_wavefronts"),
    "sectors": ("global", "global_sectors"),
}
# The metrics that a summary reads, which are few of those in a report.
EXECUTED = "inst_executed"
WANTED = frozenset({EXECUTED}).union(*counter_comparison.KNOWN_NAMES.values())
COLLECT = "ncu --section SourceCounters -o report ./my_app"
# A summary names the commands that record this many kernels, worst first.
RECORDED_KERNELS = 3


def summarize_reports(
    paths: Sequence[pathlib.Path],
    unit: str = "wavefronts",
    by_template: bool = True,
    kernel: str = "",
) -> dict:
    """Return the summary of the launches in reports of Nsight Compute, as summarize gives it.

    Each report is a run, and the id of a launch is its report with its number from 0, such
    as app.ncu-rep#3. `without_counters` names the reports with launches that hold no counts
    of `unit`, which the summary leaves out, and `record_commands` gives the commands that
    record the worst kernels. `kernel` keeps only the kernels whose name holds this text.
    """
    without_counters: list[dict] = []

    def items() -> Generator[tuple[str, str, summary.TraceFacts], None, None]:
        for path in paths:
            launches = missing = 0
            for action in counter_comparison.report_launches(path):
                if _holds_counts(action, unit):
                    yield f"{path}#{launches}", str(path), launch_facts(action)
                else:
                    missing += 1
                launches += 1
            if not launches:
                raise ValueError(
                    f"{path} holds no kernel launch that Nsight Compute profiled. "
                    f"{COLLECT} writes a report."
                )
            if missing:
                without_counters.append(
                    {"report": str(path), "launches": launches, "missing": missing}
                )

    kept = summary.of_named_kernels(items(), kernel) if kernel else items()
    data = summary.summarize(kept, by_template=by_template)
    if not data["traces"]:
        memory, noun, _ = UNITS[unit]
        raise ValueError(
            f"{listed([str(path) for path in paths])} {'hold' if len(paths) > 1 else 'holds'} "
            f"no {noun} of {memory.lower()} per instruction. {_collection_advice()}"
        )
    return data | {
        "name_holds": kernel,
        "measured_by": MEASURED_BY,
        "without_counters": without_counters,
        "record_commands": _record_commands(data["kernels"], unit),
    }


def without_counters_notes(data: dict) -> list[str]:
    """Return the note on each report of a summary with launches that it had to leave out."""
    return [
        f"{printable(found['report'])} holds no counts per instruction for {found['missing']:,} "
        f"of its {plural(found['launches'], 'launch')}, which this summary leaves out. "
        f"{_collection_advice()}"
        for found in data["without_counters"]
    ]


def launch_facts(action) -> summary.TraceFacts:
    """Return what a summary keeps of one launch of a report, with its instructions that ran.

    The requests of an instruction count every warp that ran it, also those whose lanes its
    predicate all switched off, which a recording leaves out.
    """
    counters = counter_comparison.kernel_counters(action, WANTED)
    entry = action.source_info(counters.start)
    kernel_file = entry.file_name() if entry else ""
    # Only a report collected with --import-source yes holds the text of its files.
    texts = {name: text.splitlines() for name, text in action.source_files().items()}
    executed = counters.metrics.get(EXECUTED, {})
    instructions = []
    for unit, (space, quantity) in QUANTITIES.items():
        ideals = counters.quantity(f"{quantity}_ideal")[1]
        for offset, measured in counters.quantity(quantity)[1].items():
            if not measured:
                continue
            achieved, ideal = round(measured), round(ideals.get(offset, 0))
            opcode = counter_comparison.opcode(counters.sass.get(offset, ""))
            place = _source_place(action, counters.start + offset, texts)
            inlined = place is not None and place[0] != kernel_file
            instructions.append(
                summary.Instruction(
                    pc=offset,
                    space=space,
                    unit=unit,
                    kind=_kind(opcode, space),
                    width=None,
                    line=None if place is None or inlined else place[1],
                    source="" if place is None or inlined else place[2],
                    instruction=opcode,
                    requests=round(executed.get(offset, 0)),
                    achieved=achieved,
                    ideal=ideal,
                    excessive=max(0, achieved - ideal),
                    data_dependent=False,
                    fewest=0,
                    most=0,
                    patterns=None,
                    origin=place if inlined else None,
                )
            )
    return summary.TraceFacts(
        kernel=counters.mangled or counters.kernel,
        source_file=kernel_file,
        dropped=0,
        has_lines=bool(entry),
        instructions=tuple(instructions),
    )


def _collection_advice() -> str:
    return (
        f"{COLLECT} collects them, and --section SourceCounters also adds them to other "
        "options of ncu."
    )


def _holds_counts(action, unit: str) -> bool:
    """Return whether a launch was profiled with the measured and the ideal counts of a unit.

    A launch without accesses of the unit keeps the names of both metrics, without values.
    """
    names = set(action.metric_names())
    quantity = QUANTITIES[unit][1]
    return all(
        not names.isdisjoint(counter_comparison.KNOWN_NAMES[name])
        for name in (quantity, f"{quantity}_ideal")
    )


def _source_place(action, address: int, texts: dict[str, list[str]]) -> tuple[str, int, str] | None:
    """Return the file, the line, and the text of an instruction, or None without -lineinfo."""
    found = action.source_info(address)
    if not found:
        return None
    file, line = found.file_name(), found.line()
    lines = texts.get(file, [])
    return file, line, lines[line - 1].strip() if 0 < line <= len(lines) else ""


def _kind(opcode: str, space: str) -> str:
    """Return the kind of access of an opcode in one memory, as the recorder names it."""
    # A cp.async loads from global memory and stores into shared memory.
    if opcode.startswith("LDGSTS"):
        return "store" if space == "shared" else "load"
    if opcode.startswith(("ATOM", "RED")):
        return "atomic"
    return "store" if opcode.startswith("ST") else "load"


def _record_commands(kernels: list[dict], unit: str) -> list[str]:
    """Return the command that records each of the worst kernels of a summary."""
    worst = sorted(
        (kernel for kernel in kernels if kernel["totals"][unit]["excessive"]),
        key=lambda kernel: -kernel["totals"][unit]["excessive"],
    )
    names = [instance["full_name"] for kernel in kernels for instance in kernel["instances"]]
    texts = dict.fromkeys(
        kernel_names.filter_text([entry["full_name"] for entry in kernel["instances"]], names)
        for kernel in worst
    )
    return [
        f"lanescope record --out FOLDER --kernel {quoted(text)} -- ./my_app"
        for text in list(texts)[:RECORDED_KERNELS]
    ]
