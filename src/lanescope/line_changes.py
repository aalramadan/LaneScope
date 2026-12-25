import pathlib
from collections.abc import Iterable


def compare_lines(before: dict, after: dict) -> list[dict]:
    """Return the source lines of two summaries with their extra counts, largest change first.

    A line matches by its kernel template and its text, since a fix above it moves its
    number. The lines of one kernel with the same text add up, and a line without text
    matches by its file and number. A side without a place took no extra passes or sectors
    on the line. The kernels that only one side launched have no lines here.
    """
    shared = {entry["template"] for entry in before["kernels"]}
    shared &= {entry["template"] for entry in after["kernels"]}
    grouped: dict[tuple, dict[str, list[dict]]] = {}
    for side, data in (("before", before), ("after", after)):
        for line in data["lines"]:
            if line["template"] in shared:
                sides = grouped.setdefault(_line_key(line), {"before": [], "after": []})
                sides[side].append(line)
    rows = [_line_row(sides["before"], sides["after"]) for sides in grouped.values()]
    return sorted(rows, key=_change_order)


def _line_key(line: dict) -> tuple:
    kernel = (line["template"], line["unit"], line["space"])
    if text := " ".join(_source_text(line).split()):
        return (*kernel, "text", text)
    if line["line"] is None and not line["origin"]:
        return (*kernel, "instruction", line["instruction"])
    return (*kernel, "place", *_place(line))


def _source_text(line: dict) -> str:
    return line["origin"]["text"] if line["origin"] else line["source"]


def _place(line: dict) -> tuple[str, int | str]:
    """Return the file name and the number of a line, or its PC without a line table."""
    if line["origin"]:
        return _file_name(line["origin"]["file"]), line["origin"]["line"]
    if line["line"] is None:
        return "", line["pc"]
    return _file_name(line["file"]), line["line"]


def _file_name(path: str) -> str:
    # A recording from Windows can reach this machine, and this class splits both slashes.
    return pathlib.PureWindowsPath(path).name


def _line_row(before: list[dict], after: list[dict]) -> dict:
    first = (before or after)[0]
    return {
        "template": first["template"],
        "name": first["name"],
        "unit": first["unit"],
        "space": first["space"],
        "source": _source_text(first).strip(),
        "before": _side(before),
        "after": _side(after),
    }


def _side(lines: list[dict]) -> dict:
    """Return the extra count of a line on one side, its places, and its worst access."""
    worst = max(lines, key=lambda line: line["excessive"], default=None)
    return {
        "excessive": sum(line["excessive"] for line in lines),
        "places": _place_names({_place(line) for line in lines}),
        "worst": worst["worst"] if worst else None,
    }


def _place_names(places: Iterable[tuple[str, int | str]]) -> list[str]:
    """Return places in order, such as sum.cu:12, line 12 without a file, or PC 0x120."""
    names = []
    for file, line in sorted(places, key=lambda place: (place[0], str(place[1]).zfill(20))):
        if isinstance(line, str):
            names.append(f"PC {line}")
        else:
            names.append(f"{file}:{line}" if file else f"line {line}")
    return names


def _change_order(row: dict) -> tuple:
    before, after = row["before"]["excessive"], row["after"]["excessive"]
    return -abs(after - before), -before, row["name"], row["source"]
