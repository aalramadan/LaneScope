import dataclasses
import pathlib
from collections.abc import Mapping, Sequence

from lanescope import comparison_text, line_changes, recording_comparison, summary, summary_text

# One trace file of a page: its id, its path, and the name of its run.
TraceFile = tuple[str, pathlib.Path, str]
# The facts of each trace file by its id, None for a file without a trace.
KnownFacts = dict[str, summary.TraceFacts | None]


@dataclasses.dataclass(frozen=True)
class Recording:
    """A folder or a trace file that the page can compare, with the traces that it adds up.

    `separate` marks the recordings whose totals the start page shows on their own.
    """

    id: str
    name: str
    path: pathlib.Path
    trace_ids: tuple[str, ...]
    trace_paths: tuple[pathlib.Path, ...]
    separate: bool


def find_recordings(
    files: Sequence[TraceFile],
    roots: Sequence[pathlib.Path],
    labels: Sequence[str],
) -> list[Recording]:
    """Return the recordings among the trace files of a page, in the order of the page.

    Each folder or file opened beside others is a recording, and each run below a folder is
    one too. The runs of one opened folder count as separate when each is a folder.
    """
    by_root: dict[int, dict[str, list[TraceFile]]] = {}
    for file in files:
        trace_id, path, _ = file
        run_id = trace_id if summary.run_of(path) == path else trace_id.rpartition("/")[0]
        runs = by_root.setdefault(int(trace_id.partition("/")[0]), {})
        runs.setdefault(run_id, []).append(file)
    several = len(by_root) > 1
    found = []
    for root, runs in by_root.items():
        if several:
            path = roots[root]
            name = f"{labels[root]}/{path.name}" if path.is_file() else labels[root]
            members = [file for run in runs.values() for file in run]
            found.append(_recording(str(root), name, path, members, separate=True))
            if len(runs) == 1:
                continue
        folders = all(run_id != run[0][0] for run_id, run in runs.items())
        for run_id, members in runs.items():
            # The traces at the top of an opened folder share its id, and the folder holds them.
            if several and run_id == str(root):
                continue
            path = summary.run_of(members[0][1])
            separate = not several and folders and len(runs) > 1
            found.append(_recording(run_id, members[0][2], path, members, separate))
    return found


def _recording(
    recording_id: str,
    name: str,
    path: pathlib.Path,
    members: Sequence[TraceFile],
    separate: bool,
) -> Recording:
    ids, paths, _ = zip(*members, strict=True)
    return Recording(recording_id, name, path, ids, paths, separate)


def recording_totals(recordings: Sequence[Recording], facts: KnownFacts) -> list[dict]:
    """Return the id, the name, the launches, and the counts of each recording with a trace."""
    found = []
    for recording in recordings:
        known = [item for name in recording.trace_ids if (item := facts[name]) is not None]
        if not known:
            continue
        totals = {unit: dict.fromkeys(recording_comparison.COUNTS, 0) for unit in summary.UNITS}
        for item in known:
            for instruction in item.instructions:
                for name in recording_comparison.COUNTS:
                    totals[instruction.unit][name] += getattr(instruction, name)
        found.append(
            {
                "id": recording.id,
                "name": recording.name,
                "separate": recording.separate,
                "launches": len(known),
                "totals": totals,
            }
        )
    return found


def compare_pair(
    recordings: Sequence[Recording],
    facts: KnownFacts,
    before: str | None,
    after: str | None,
) -> dict:
    """Return the comparison of two recordings by their ids, or of a likely pair without ids.

    Each kernel and line names on each side the access that opens its worst launch.
    """
    listed = recording_totals(recordings, facts)
    readable = {entry["id"] for entry in listed}
    choices = {item.id: item for item in recordings if item.id in readable}
    if len(choices) < 2:
        raise ValueError("a comparison needs two recordings, such as lanescope gui before after")
    if before is None or after is None:
        before, after = _likely_pair(list(choices.values()), facts)
    for name in (before, after):
        if name not in choices:
            raise ValueError(f"no recording of this page has the id {name}")
    pair = (choices[before], choices[after])
    first, second = (_side(recording, facts) for recording in pair)
    paths = (pair[0].path, pair[1].path)
    data = recording_comparison.compare_summaries(first, second)
    data |= recording_comparison.recording_differences(*paths)
    lines = _worst_lines(line_changes.compare_lines(first, second))
    for side, found, recording in (("before", first, pair[0]), ("after", second, pair[1])):
        _add_worst_places(data, lines, side, found, _busiest_places(recording, facts))
    for row in data["kernels"]:
        for item in (row, *row["instances"]):
            item["time"]["verdict"] = comparison_text.speedup_text(item["time"])
    shown = max(1, len(data["kernels"]))
    views = {
        unit: comparison_text.comparison_view(data, *paths, unit, shown) for unit in summary.UNITS
    }
    either = views["wavefronts"]
    timed = data["timed"]["before"] and data["timed"]["after"]
    has_verdict = data["total"]["time"]["speedup"] is not None
    return {
        "recordings": listed,
        "before": before,
        "after": after,
        "comparison": data,
        "lines": lines,
        "notes": _notes(data, first, second, paths[0]),
        "kernel_notes": {unit: _plain(view.tables[0].footnotes) for unit, view in views.items()},
        "time_notes": _plain(either.tables[1].footnotes) if timed else [],
        "verdict": comparison_text.time_change_words(data["total"]) if has_verdict else None,
        "next_steps": _plain(either.closing),
    }


def _likely_pair(recordings: Sequence[Recording], facts: KnownFacts) -> tuple[str, str]:
    """Return the first two recordings that share a kernel, or else the first two of all.

    The recordings that the start page shows on their own come before the runs inside them.
    """
    offered = [recording for recording in recordings if recording.separate]
    if len(offered) < 2:
        offered = list(recordings)
    first_with: dict[str, str] = {}
    for recording in offered:
        kernels = {item.kernel for name in recording.trace_ids if (item := facts[name])}
        shared = [first_with[kernel] for kernel in kernels if kernel in first_with]
        if shared:
            order = [other.id for other in offered]
            return min(shared, key=order.index), recording.id
        first_with |= dict.fromkeys(kernels, recording.id)
    return offered[0].id, offered[1].id


def _side(recording: Recording, facts: KnownFacts) -> dict:
    return summary.summarize_files(
        recording.trace_paths,
        [facts[name] for name in recording.trace_ids],
        run=recording.path,
        ids=recording.trace_ids,
        every_line=True,
    )


def _busiest_places(recording: Recording, facts: KnownFacts) -> dict[tuple[str, str, str], dict]:
    """Return the access with the most passes or sectors of each kernel, unit, and line text.

    An empty text stands for the whole kernel. The places open a kernel or a line without
    extra passes, such as after its fix.
    """
    most: dict[tuple[str, str, str], int] = {}
    places = {}
    for name in recording.trace_ids:
        found = facts[name]
        if found is None:
            continue
        for item in found.instructions:
            text = _one_spaced(item.origin[2] if item.origin else item.source)
            for key in {(found.kernel, item.unit, text), (found.kernel, item.unit, "")}:
                if item.achieved > most.get(key, 0):
                    most[key] = item.achieved
                    places[key] = {"id": name, "pc": f"{item.pc:#x}", "space": item.space}
    return places


def _one_spaced(text: str) -> str:
    return " ".join(text.split())


def _add_worst_places(
    data: dict, lines: Sequence[dict], side: str, found: dict, busiest: Mapping[tuple, dict]
) -> None:
    """Give one side of each row the access that opens the worst launch of its kernel.

    A kernel or a line without extra passes on this side opens on the line that changed most.
    """
    changed: dict[tuple[str, str], str] = {}
    for line in lines:
        changed.setdefault((line["template"], line["unit"]), _one_spaced(line["source"]))

    def busy(entries: Sequence[dict], unit: str, text: str) -> dict | None:
        keys = [(entry["kernel"], unit, text) for entry in entries]
        return next((busiest[key] for key in keys if key in busiest), None)

    def worst(template: str, entries: Sequence[dict]) -> dict:
        places = {}
        for unit in summary.UNITS:
            most = max(entries, key=lambda entry: entry["totals"][unit]["excessive"])
            text = changed.get((template, unit), "")
            places[unit] = (
                most["worst"][unit] or busy(entries, unit, text) or busy(entries, unit, "")
            )
        return places

    instances = {entry["template"]: entry["instances"] for entry in found["kernels"]}
    alone = {(entry["template"], entry["kernel"]) for entry in data[f"only_{side}"]}
    for row in data["kernels"]:
        template = row["template"]
        shared = [item for item in instances[template] if (template, item["kernel"]) not in alone]
        row[side]["worst"] = worst(template, shared)
        by_name = {item["kernel"]: item for item in shared}
        for instance in row["instances"]:
            instance[side]["worst"] = worst(template, [by_name[instance["kernel"]]])
    for row in data[f"only_{side}"]:
        members = instances[row["template"]]
        if row["kernel"] is not None:
            members = [item for item in members if item["kernel"] == row["kernel"]]
        row["worst"] = worst(row["template"], members)
    for line in lines:
        entries, unit = instances[line["template"]], line["unit"]
        line[side]["worst"] = (
            line[side]["worst"]
            or busy(entries, unit, _one_spaced(line["source"]))
            or worst(line["template"], entries)[unit]
        )


def _worst_lines(lines: Sequence[dict]) -> list[dict]:
    """Return the first lines of each unit, up to the count that a summary keeps."""
    return [
        line
        for unit in summary.UNITS
        for line in [line for line in lines if line["unit"] == unit][: summary.MAX_LINES]
    ]


def _notes(data: dict, before: dict, after: dict, path: pathlib.Path) -> list[str]:
    """Return what keeps the counts of the two sides from the whole run or from the same work."""
    found = comparison_text.difference_warnings(data, path)
    for side, entry in (("before", before), ("after", after)):
        lines = comparison_text.partial_lines(data, side)
        found += [f"{side}: {note}" for note in [*_plain(lines), *summary_text.notes(entry)]]
    return found


def _plain(sentences: Sequence[summary_text.Sentence]) -> list[str]:
    return [summary_text.plain_sentence(sentence) for sentence in sentences]
