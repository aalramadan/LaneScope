import json

import pytest
from conftest import padded_transpose

from lanescope import demos
from lanescope.gui import server as gui


def named(trace, kernel):
    trace.metadata["kernel"] = kernel
    return trace


def record(folder, *traces):
    folder.mkdir(parents=True)
    for index, trace in enumerate(traces):
        trace.save(folder / f"trace-{index}.npz")
    return folder


def write_times(folder, nanoseconds):
    times = {"launches": [1] * 3, "nanoseconds": nanoseconds, "shortest": 1, "longest": 1}
    result = {"format": 1, "rounds": 3, "kernels": {"transpose": times}}
    (folder / "kernel-times.json").write_text(json.dumps(result))


def library(*paths):
    return gui.Library(list(paths), background=False)


def recordings(found):
    return [(item["id"], item["name"], item["separate"]) for item in found["recordings"]]


@pytest.fixture
def pair(tmp_path):
    """Return two recordings: the transpose twice, then the fixed one and a histogram."""
    before = record(
        tmp_path / "before", demos.transpose_trace(tiles_per_side=1), demos.transpose_trace()
    )
    return before, record(tmp_path / "after", padded_transpose(), demos.histogram_trace())


def test_the_summary_gives_the_totals_of_each_opened_folder(pair):
    found = library(*pair).summary()
    assert recordings(found) == [("0", "before", True), ("1", "after", True)]
    first, second = found["recordings"]
    assert first["totals"]["wavefronts"]["excessive"] == 3968 + 992
    assert (first["launches"], second["launches"]) == (2, 2)
    both = sum(item["totals"]["wavefronts"]["achieved"] for item in found["recordings"])
    assert both == found["totals"]["wavefronts"]["achieved"]


def test_the_runs_below_one_folder_are_recordings_of_their_own(pair):
    root = pair[0].parent
    found = library(root).summary()
    assert recordings(found) == [
        ("0/after", f"{root.name}/after", True),
        ("0/before", f"{root.name}/before", True),
    ]


def test_trace_files_of_one_folder_can_be_compared_without_totals_of_their_own(tmp_path):
    demos.transpose_trace().save(tmp_path / "a.npz")
    padded_transpose().save(tmp_path / "b.npz")
    found = library(tmp_path)
    assert [item["separate"] for item in found.summary()["recordings"]] == [False, False]
    answer = found.comparison("0/a.npz", "0/b.npz")
    assert answer["comparison"]["total"]["after"]["wavefronts"]["excessive"] == 0


def test_opened_folders_of_several_runs_offer_each_run_beside_the_whole(tmp_path):
    for side in ("before", "after"):
        for run in ("a", "b"):
            record(tmp_path / side / run, demos.histogram_trace())
    found = library(tmp_path / "before", tmp_path / "after").summary()
    assert recordings(found) == [
        ("0", "before", True), ("0/a", "before/a", False), ("0/b", "before/b", False),
        ("1", "after", True), ("1/a", "after/a", False), ("1/b", "after/b", False),
    ]  # fmt: skip


def test_two_opened_files_of_one_folder_carry_their_own_names(tmp_path):
    folder = record(tmp_path / "run", demos.transpose_trace(), padded_transpose())
    found = library(folder / "trace-0.npz", folder / "trace-1.npz").summary()
    names = [("0", "run/trace-0.npz", True), ("1", "run/trace-1.npz", True)]
    assert recordings(found) == names


def test_each_side_of_a_kernel_and_a_line_opens_its_worst_launch(pair):
    answer = library(*pair).comparison("0", "1")
    (kernel,) = answer["comparison"]["kernels"]
    worst = {"id": "0/trace-1.npz", "pc": "0x120", "space": "shared"}
    assert kernel["before"]["worst"]["wavefronts"] == worst
    assert kernel["after"]["worst"]["wavefronts"] == worst | {"id": "1/trace-0.npz"}
    line = answer["lines"][0]
    assert (line["before"]["excessive"], line["after"]["excessive"]) == (4960, 0)
    assert line["before"]["worst"] == worst
    assert line["after"]["worst"] == worst | {"id": "1/trace-0.npz"}
    (alone,) = answer["comparison"]["only_after"]
    assert alone["worst"]["wavefronts"]["id"] == "1/trace-1.npz"


def test_the_instances_of_a_template_open_launches_of_their_own(tmp_path):
    small, large = "void tile<4>(float*)", "void tile<8>(float*)"
    before = record(
        tmp_path / "before",
        named(demos.transpose_trace(tiles_per_side=1), small),
        named(demos.transpose_trace(), large),
        named(demos.transpose_trace(), "void tile<16>(float*)"),
    )
    after = record(
        tmp_path / "after",
        named(padded_transpose(), large),
        named(demos.transpose_trace(tiles_per_side=1), small),
    )
    comparison = library(before, after).comparison("0", "1")["comparison"]
    (row,) = comparison["kernels"]
    assert row["matched_instances"] == "some"
    assert row["before"]["worst"]["wavefronts"]["id"] == "0/trace-1.npz"
    assert row["after"]["worst"]["wavefronts"]["id"] == "1/trace-1.npz"
    opened = {
        item["kernel"]: (
            item["before"]["worst"]["wavefronts"]["id"],
            item["after"]["worst"]["wavefronts"]["id"],
        )
        for item in row["instances"]
    }
    assert opened == {
        small: ("0/trace-0.npz", "1/trace-1.npz"),
        large: ("0/trace-1.npz", "1/trace-0.npz"),
    }
    (alone,) = comparison["only_before"]
    assert alone["worst"]["wavefronts"]["id"] == "0/trace-2.npz"


def test_a_comparison_gives_the_verdict_on_the_times_or_the_next_step(pair):
    before, after = pair
    untimed = library(*pair).comparison("0", "1")
    assert untimed["verdict"] is None
    assert any("lanescope time" in step for step in untimed["next_steps"])
    write_times(before, [1_600_000, 1_700_000, 1_650_000])
    write_times(after, [410_000, 420_000, 400_000])
    timed = library(*pair).comparison("0", "1")
    assert timed["verdict"] == "1.65 ms before and 410 us after, a speedup of 4.02x."
    assert timed["comparison"]["kernels"][0]["time"]["verdict"] == "4.02x"
    assert timed["next_steps"] == []


def test_a_comparison_warns_about_the_kernels_of_one_side_alone(pair):
    notes = library(*pair).comparison("0", "1")["notes"]
    assert any(note.startswith("1 kernel ran on one side alone: histogram after") for note in notes)


def test_a_comparison_without_ids_takes_the_first_recordings_that_share_a_kernel(tmp_path):
    demos.row_sums_trace().save(tmp_path / "1.npz")
    demos.transpose_trace().save(tmp_path / "2.npz")
    padded_transpose().save(tmp_path / "3.npz")
    answer = library(tmp_path).comparison(None, None)
    assert (answer["before"], answer["after"]) == ("0/2.npz", "0/3.npz")


def test_a_comparison_refuses_an_unknown_id_and_a_page_of_one_recording(pair):
    with pytest.raises(ValueError, match="no recording of this page has the id 7"):
        library(*pair).comparison("0", "7")
    (pair[1] / "trace-0.npz").write_bytes(b"not a trace")
    (pair[1] / "trace-1.npz").write_bytes(b"not a trace")
    with pytest.raises(ValueError, match="a comparison needs two recordings"):
        library(*pair).comparison(None, None)
