import collections
import math
import pathlib
from collections.abc import Sequence

from lanescope import kernel_names, summary, summary_text

# The counts of each unit that a row of a comparison gives for each side.
COUNTS = ("achieved", "ideal", "excessive")
# Times of fewer rounds than this on a side claim no speedup, since their spread says
# nothing of the noise.
MIN_ROUNDS = 3
# A rank test of the rounds that gives at most this two-sided p-value finds a difference.
SIGNIFICANCE = 0.05
# The rank test takes its exact distribution for samples without ties up to this size.
EXACT_ROUNDS = 25


def read_side(path: pathlib.Path, processes: bool = False) -> dict:
    """Return the summary of one side of a comparison, a recording folder or a trace file.

    Every trace of the side adds up as one run, which takes its kernel times from the
    folder, or from beside a trace file that is alone in its folder.
    """
    if not path.exists():
        raise ValueError(summary_text.missing_path(path))
    paths = summary.trace_files(path, summary.MAX_TRACES)
    if not paths:
        raise ValueError(summary_text.no_trace_files(path))
    facts = summary.read_many(paths, processes=processes)
    data = summary.summarize_files(paths, facts, run=path, every_line=True)
    if not data["traces"]:
        raise ValueError(summary_text.no_readable_trace(data))
    return data


def times_folder(path: pathlib.Path) -> pathlib.Path:
    """Return the folder whose kernel times belong to a side: the folder, or that of the file."""
    return path if path.is_dir() else path.parent


def compare_summaries(before: dict, after: dict) -> dict:
    """Return two summaries of one run each, compared by kernel template.

    Each row gives the launches, the counts, and the time of each side, with the speedup
    of the time before over the time after. A row adds up only the instances of its
    template that both sides hold, and the others join the kernels of one side alone. A
    template whose instances differ on each side, such as after a change of a template
    argument, adds up all of them. A template with several shared instances also compares
    each of them. A total row adds up every kernel of each side. Times of fewer than
    MIN_ROUNDS rounds on a side give each row enough_rounds false.
    """
    enough = _enough_rounds(before, after)
    first = {entry["template"]: entry for entry in before["kernels"]}
    second = {entry["template"]: entry for entry in after["kernels"]}
    rows = []
    only_before = [_unmatched(entry) for name, entry in first.items() if name not in second]
    only_after = [_unmatched(entry) for name, entry in second.items() if name not in first]
    for template, entry in first.items():
        if template not in second:
            continue
        other = second[template]
        names = {instance["kernel"] for instance in entry["instances"]}
        shared = names & {instance["kernel"] for instance in other["instances"]}
        if not shared or len(shared) == len(names) == len(other["instances"]):
            matched = "all" if shared else "none"
            row = _kernel_row(entry, other, enough)
        else:
            matched = "some"
            row = _kernel_row(_shared_part(entry, shared), _shared_part(other, shared), enough)
            only_before += _unshared_instances(entry, shared)
            only_after += _unshared_instances(other, shared)
        rows.append(
            {"template": template}
            | row
            | {
                "matched_instances": matched,
                "instances": _instances(entry, other, shared, enough),
            }
        )
    rows.sort(key=_row_order)
    return {
        "timed": {"before": _timed_rounds(before), "after": _timed_rounds(after)},
        "kernels": rows,
        "only_before": only_before,
        "only_after": only_after,
        "total": _total_row(before, after, enough),
        "unreadable": {"before": before["unreadable"], "after": after["unreadable"]},
        "unreadable_times": before["unreadable_times"] + after["unreadable_times"],
        "partial_times": {
            "before": before.get("partial_times", []),
            "after": after.get("partial_times", []),
        },
        "partial_recordings": {
            "before": before.get("partial_recordings", []),
            "after": after.get("partial_recordings", []),
        },
        "dropped": {"before": before["dropped"], "after": after["dropped"]},
    }


def recording_differences(before: pathlib.Path, after: pathlib.Path) -> dict:
    """Return what the two sides of a comparison ran and what keeps them from the same work.

    `same_recording` is true when the two sides name one folder or file. `commands` gives the
    stored command of each side, or None for a side without one, and `options` each record
    option, such as ctas, whose value differs, with its value on each side.
    """
    first = summary.recording_settings(times_folder(before))
    second = summary.recording_settings(times_folder(after))
    commands = {"before": first.get("command"), "after": second.get("command")}
    options = [
        {"option": name, "before": first.get(name), "after": second.get(name)}
        for name in summary.RECORD_OPTIONS
        if name in first and name in second and first[name] != second[name]
    ]
    return {
        "same_recording": before.resolve() == after.resolve(),
        "commands": commands,
        "options": options,
    }


def _enough_rounds(before: dict, after: dict) -> bool:
    """Return whether every side with kernel times has at least MIN_ROUNDS rounds."""
    return all(timed["rounds"] >= MIN_ROUNDS for data in (before, after) for timed in data["times"])


def _instances(before: dict, after: dict, shared: set[str], enough: bool) -> list[dict]:
    """Return the rows of the instances of a template that both sides share, when several."""
    if len(shared) < 2:
        return []
    second = {instance["kernel"]: instance for instance in after["instances"]}
    return [
        {"kernel": instance["kernel"]} | _kernel_row(instance, second[instance["kernel"]], enough)
        for instance in before["instances"]
        if instance["kernel"] in shared
    ]


def _shared_part(entry: dict, shared: set[str]) -> dict:
    """Return a template entry that adds up only its instances of the shared names."""
    instances = [instance for instance in entry["instances"] if instance["kernel"] in shared]
    if len(instances) == 1:
        name, full_name = instances[0]["name"], instances[0]["full_name"]
    else:
        name, full_name = kernel_names.short_name(entry["template"]), entry["template"]
    return {
        "name": name,
        "full_name": full_name,
        "launches": sum(instance["launches"] for instance in instances),
        "totals": {
            unit: {name: sum(item["totals"][unit][name] for item in instances) for name in COUNTS}
            for unit in summary.UNITS
        },
        **summary.template_time(instances),
    }


def _unshared_instances(entry: dict, shared: set[str]) -> list[dict]:
    return [
        _unmatched(instance, entry["template"])
        for instance in entry["instances"]
        if instance["kernel"] not in shared
    ]


def _kernel_row(before: dict, after: dict, enough: bool) -> dict:
    """Return the row of one template or one instance, named as both sides name it."""
    first, second = _side_summary(before), _side_summary(after)
    rounds = (before["round_ns"], after["round_ns"])
    same = before["full_name"] == after["full_name"]
    template = kernel_names.template_name(before["full_name"])
    return {
        "name": before["name"] if same else kernel_names.short_name(template),
        "full_name": before["full_name"] if same else template,
        "before": first,
        "after": second,
        "time": _time_change(first, second, enough, rounds),
    }


def _side_summary(entry: dict) -> dict:
    """Return what a row gives of one side: the launches, the counts, and the time."""
    rounds = entry["round_ns"]
    return {
        "launches": entry["launches"],
        **{unit: {name: entry["totals"][unit][name] for name in COUNTS} for unit in summary.UNITS},
        "time_ns": entry["time_ns"],
        "time_range_ns": [min(rounds), max(rounds)] if rounds else None,
    }


def _unmatched(entry: dict, template: str | None = None) -> dict:
    """Return a template of one side alone, or an instance of `template` that one side holds."""
    return {
        "template": entry["template"] if template is None else template,
        "kernel": None if template is None else entry["kernel"],
        "name": entry["name"],
        "full_name": entry["full_name"],
    } | _side_summary(entry)


def _time_change(
    before: dict,
    after: dict,
    enough: bool,
    rounds: tuple[Sequence[float] | None, Sequence[float] | None],
) -> dict:
    """Return the speedup of a row, whether it lies within the spread, and whether rounds suffice.

    A difference counts as a change when the ranges of the rounds lie apart by at least the
    larger spread of the two sides, its slowest round minus its fastest, or when a rank test
    of the rounds finds it. The test gains power with more rounds, which widen the ranges.
    """
    if before["time_ns"] is None or after["time_ns"] is None:
        return {"speedup": None, "within_spread": None, "enough_rounds": None}
    (low, high), (other_low, other_high) = before["time_range_ns"], after["time_range_ns"]
    gap = max(other_low - high, low - other_high)
    apart = gap > 0 and gap >= max(high - low, other_high - other_low)
    first, second = rounds
    tested = bool(first and second) and rank_test_p(first, second) <= SIGNIFICANCE
    return {
        "speedup": before["time_ns"] / after["time_ns"] if after["time_ns"] else None,
        "within_spread": not (apart or tested),
        "enough_rounds": enough,
    }


def rank_test_p(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the two-sided p-value of the Mann-Whitney U test of two samples.

    Samples without ties of up to EXACT_ROUNDS values take the exact distribution, and the
    others the normal approximation with the corrections for ties and continuity.
    """
    n1, n2 = len(first), len(second)
    u = sum((x > y) + 0.5 * (x == y) for x in first for y in second)
    ties = [count for count in collections.Counter([*first, *second]).values() if count > 1]
    if not ties and max(n1, n2) <= EXACT_ROUNDS:
        counts = _u_counts(n1, n2)
        below, above = sum(counts[: int(u) + 1]), sum(counts[int(u) :])
        return min(1.0, 2 * min(below, above) / sum(counts))
    n = n1 + n2
    variance = n1 * n2 / 12 * (n + 1 - sum(tie**3 - tie for tie in ties) / (n * (n - 1)))
    if variance <= 0:
        return 1.0
    z = max(abs(u - n1 * n2 / 2) - 0.5, 0.0) / math.sqrt(variance)
    return math.erfc(z / math.sqrt(2))


def _u_counts(n1: int, n2: int) -> list[int]:
    """Return how many orders of two samples without ties give each value of U, from 0 up."""
    # The counts are the coefficients of the Gaussian binomial coefficient (n1 + n2, n1),
    # the product over i of (1 - q^(n2 + i)) / (1 - q^i).
    counts = [1] + [0] * (n1 * n2)
    for i in range(1, n1 + 1):
        for k in range(len(counts) - 1, n2 + i - 1, -1):
            counts[k] -= counts[k - n2 - i]
        for k in range(i, len(counts)):
            counts[k] += counts[k - i]
    return counts


def _total_row(before: dict, after: dict, enough: bool) -> dict:
    sides = {}
    rounds_of = {}
    for name, data in (("before", before), ("after", after)):
        timed = data["times"][0] if data["times"] else None
        rounds = timed["round_ns"] if timed else None
        rounds_of[name] = rounds
        sides[name] = {
            "launches": data["traces"],
            **{unit: {key: data["totals"][unit][key] for key in COUNTS} for unit in summary.UNITS},
            "time_ns": timed["total_ns"] if timed else None,
            "time_range_ns": [min(rounds), max(rounds)] if rounds else None,
        }
    change = _time_change(
        sides["before"], sides["after"], enough, (rounds_of["before"], rounds_of["after"])
    )
    return sides | {"time": change}


def _timed_rounds(data: dict) -> int | None:
    return data["times"][0]["rounds"] if data["times"] else None


def _row_order(row: dict) -> tuple:
    return (
        -row["before"]["wavefronts"]["excessive"],
        -row["before"]["sectors"]["excessive"],
        -(row["before"]["time_ns"] or 0),
        row["name"],
    )
