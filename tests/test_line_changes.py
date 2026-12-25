import dataclasses

import pytest

from lanescope import demos, line_changes, summary
from lanescope.trace import Access, Kind, Space, Trace

COLUMN = tuple(128 * lane for lane in range(32))


def side(*traces):
    items = [
        (f"0/trace-{index}.npz", "run", summary.trace_facts(trace))
        for index, trace in enumerate(traces)
    ]
    return summary.summarize(items, every_line=True)


def column_reads(lines, sources, kernel="sums", file="sums.cu", slots=COLUMN):
    """Return a trace with one shared load per entry of `lines`, the number of its line."""
    accesses = [
        Access(0x10 * (index + 1), Space.SHARED, Kind.LOAD, 4, slots) for index in range(len(lines))
    ]
    metadata = {"kernel": kernel, "source": sources, "source_file": file}
    metadata["lines"] = {f"{0x10 * (index + 1):#x}": line for index, line in enumerate(lines)}
    return Trace.from_accesses(accesses, metadata)


def test_a_line_that_a_fix_moved_matches_by_its_text_and_names_both_places():
    before = side(column_reads([1], ["sum += tile[i][j];"], file="/a/sums.cu"))
    after = side(column_reads([2], ["int pad;", "  sum +=  tile[i][j];"], file="b\\sums.cu"))
    (row,) = line_changes.compare_lines(before, after)
    assert row["before"]["places"] == ["sums.cu:1"]
    assert row["after"]["places"] == ["sums.cu:2"]
    assert (row["before"]["excessive"], row["after"]["excessive"]) == (31, 31)
    assert row["before"]["worst"] == {"id": "0/trace-0.npz", "pc": "0x10", "space": "shared"}


def test_a_fixed_line_counts_zero_after_and_has_no_place_there():
    before = side(column_reads([1], ["sum += tile[i][j];"]))
    rows = tuple(4 * lane for lane in range(32))
    after = side(column_reads([1], ["sum += tile[i][j];"], slots=rows))
    (row,) = line_changes.compare_lines(before, after)
    assert row["after"] == {"excessive": 0, "places": [], "worst": None}


def test_lines_of_one_kernel_with_the_same_text_add_up():
    text = "sum += tile[i][j];"
    before = side(column_reads([9, 10], [""] * 8 + [text, text]))
    (row,) = line_changes.compare_lines(before, side(column_reads([1], [text])))
    assert row["before"]["places"] == ["sums.cu:9", "sums.cu:10"]
    assert (row["before"]["excessive"], row["after"]["excessive"]) == (62, 31)


def test_the_largest_change_comes_first_and_kernels_of_one_side_stay_out():
    texts = ["a += tile[i][0];", "b += tile[i][1];"]
    before = side(column_reads([1, 2, 2], texts), column_reads([1], ["x;"], kernel="alone"))
    after = side(column_reads([1], texts))
    rows = line_changes.compare_lines(before, after)
    assert [row["source"] for row in rows] == [texts[1], texts[0]]


@pytest.mark.parametrize(
    ("metadata", "places"),
    [({"kernel": "sums"}, ["PC 0x10"]), ({"kernel": "sums", "lines": {"0x10": 7}}, ["line 7"])],
)
def test_a_line_without_its_text_still_matches(metadata, places):
    access = Access(0x10, Space.SHARED, Kind.LOAD, 4, COLUMN)
    data = side(Trace.from_accesses([access], metadata))
    (row,) = line_changes.compare_lines(data, data)
    assert row["before"]["places"] == row["after"]["places"] == places


def test_an_inlined_line_matches_by_the_line_it_comes_from():
    trace = demos.transpose_trace()
    facts = summary.trace_facts(trace)
    inlined = tuple(
        dataclasses.replace(item, origin=("lib/tile.h", 12, "return data[i];"))
        for item in facts.instructions
    )
    items = [("0/trace-0.npz", "run", dataclasses.replace(facts, instructions=inlined))]
    data = summary.summarize(items, every_line=True)
    (row,) = line_changes.compare_lines(data, data)
    assert (row["source"], row["before"]["places"]) == ("return data[i];", ["tile.h:12"])
