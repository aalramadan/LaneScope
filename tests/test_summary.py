import concurrent.futures
import dataclasses
import json
import re

import numpy as np
import pytest

from lanescope import demos, summary, summary_text
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace

TILE_4 = "void ns::tile<4>(float*)"
TILE_8 = "void ns::tile<8>(float*)"


def facts(trace):
    return summary.trace_facts(trace)


def shared_lines(data):
    return [line for line in data["lines"] if line["unit"] == "wavefronts"]


def instance(trace, kernel):
    return dataclasses.replace(facts(trace), kernel=kernel)


def two_instances():
    """Return the items of one run: a small transpose as tile<4>, two large ones as tile<8>."""
    small = instance(demos.transpose_trace(tiles_per_side=1), TILE_4)
    large = instance(demos.transpose_trace(), TILE_8)
    return [
        ("r/trace-0.npz", "r", small),
        ("r/trace-1.npz", "r", large),
        ("r/trace-2.npz", "r", large),
    ]


def scattered_bins(seed, accesses=24):
    """Return the facts of a launch of shared atomics whose lanes add to random bins."""
    rng = np.random.default_rng(seed)
    rows = [
        Access(
            0x40,
            Space.SHARED,
            Kind.ATOMIC,
            4,
            tuple(4 * int(v) for v in rng.integers(0, 1024, WARP_SIZE)),
            index % 2,
            index % 8,
        )
        for index in range(accesses)
    ]
    return facts(Trace.from_accesses(rows, {"kernel": "bins"}))


def test_the_launches_of_one_kernel_in_a_run_add_up():
    one = facts(demos.transpose_trace())
    data = summary.summarize([("a/trace-0.npz", "a", one), ("a/trace-1.npz", "a", one)])
    (kernel,) = data["kernels"]
    assert kernel["launches"] == 2
    assert kernel["totals"]["wavefronts"]["excessive"] == 2 * 3968
    (line,) = shared_lines(data)
    assert (line["line"], line["launches"], line["excessive"]) == (10, 2, 2 * 3968)
    assert line["kernel_achieved"] == kernel["totals"]["wavefronts"]["achieved"]
    assert data["totals"]["wavefronts"]["excessive"] == 2 * 3968


def test_kernels_of_the_same_name_in_two_runs_stay_apart():
    one = facts(demos.transpose_trace())
    data = summary.summarize([("x.npz", "x.npz", one), ("y.npz", "y.npz", one)])
    assert [kernel["run"] for kernel in data["kernels"]] == ["x.npz", "y.npz"]
    assert data["runs"] == ["x.npz", "y.npz"]


def test_lines_come_worst_first_and_keep_only_extra_passes_or_sectors():
    items = [
        ("t.npz", "t.npz", facts(demos.transpose_trace())),
        ("r.npz", "r.npz", facts(demos.row_sums_trace())),
        ("c.npz", "c.npz", facts(demos.column_sums_trace())),
    ]
    data = summary.summarize(items)
    shared = shared_lines(data)
    assert [line["excessive"] for line in shared] == sorted(
        (line["excessive"] for line in shared), reverse=True
    )
    assert all(line["excessive"] > 0 for line in data["lines"])
    sectors = [line for line in data["lines"] if line["unit"] == "sectors"]
    assert sectors and sectors[0]["name"] == "column_sums"


def test_each_line_names_the_trace_and_the_pc_of_its_worst_access():
    small = facts(demos.transpose_trace(tiles_per_side=1))
    large = facts(demos.transpose_trace(tiles_per_side=2))
    data = summary.summarize([("s/trace-0.npz", "s", small), ("s/trace-1.npz", "s", large)])
    (line,) = shared_lines(data)
    assert line["worst"] == {
        "id": "s/trace-1.npz",
        "pc": hex(demos.PC_LOAD_TILE),
        "space": "shared",
    }
    (kernel,) = data["kernels"]
    assert kernel["worst"]["wavefronts"]["id"] == "s/trace-1.npz"
    assert kernel["worst"]["sectors"] is None


def test_a_line_that_follows_the_input_values_carries_the_spread_of_its_warps():
    data = summary.summarize([("h.npz", "h.npz", facts(demos.histogram_trace()))])
    (line,) = shared_lines(data)
    assert line["data_dependent"] is True
    assert line["kind"] == "atomic"
    fewest, most = line["excess_range"]
    assert fewest < most


def test_instructions_without_a_source_line_group_by_their_pc():
    rows = [
        Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(32))),
        Access(0x20, Space.SHARED, Kind.LOAD, 4, tuple(256 * lane for lane in range(32))),
    ]
    data = summary.summarize([("p.npz", "p.npz", facts(Trace.from_accesses(rows, {})))])
    assert [(line["line"], line["pc"]) for line in shared_lines(data)] == [
        (None, "0x10"),
        (None, "0x20"),
    ]
    assert data["without_lines"] == 1


def test_files_without_a_trace_and_launches_with_lost_records_count_apart():
    lossy = dataclasses.replace(facts(demos.transpose_trace()), dropped=12)
    data = summary.summarize([("bad.npz", "bad.npz", None), ("l.npz", "l.npz", lossy)])
    assert data["unreadable"] == 1
    assert data["traces"] == 1
    assert data["dropped"] == {
        "traces": 1, "records": 12, "recorded_elsewhere": 0, "crowded_out": 0, "capacity": None,
    }  # fmt: skip


def test_a_summary_keeps_only_the_worst_lines_of_each_unit(monkeypatch):
    monkeypatch.setattr(summary, "MAX_LINES", 1)
    items = [(name, name, facts(trace)) for name, trace in demos.demo_traces().items()]
    data = summary.summarize(items)
    assert len(shared_lines(data)) == 1
    assert len([line for line in data["lines"] if line["unit"] == "sectors"]) == 1


def test_kernel_names_in_a_summary_are_short_with_the_full_name_beside():
    long_name = "ns::detail::kernel<" + ", ".join(f"ns::T{index}<int>" for index in range(9)) + ">"
    renamed = dataclasses.replace(facts(demos.transpose_trace()), kernel=long_name)
    (kernel,) = summary.summarize([("k.npz", "k.npz", renamed)])["kernels"]
    assert kernel["name"] == "kernel<…>"
    assert kernel["full_name"] == long_name


def test_trace_files_skip_hidden_and_cache_folders_and_stop_at_the_limit(tmp_path):
    for folder in ("run", "run/.hidden", "run/__pycache__", "run/deeper"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        (tmp_path / folder / "trace-0.npz").write_bytes(b"")
    (tmp_path / "run" / "notes.txt").write_text("")
    found = summary.trace_files(tmp_path / "run", 10)
    assert [path.relative_to(tmp_path).as_posix() for path in found] == [
        "run/trace-0.npz",
        "run/deeper/trace-0.npz",
    ]
    assert len(summary.trace_files(tmp_path / "run", 1)) == 1
    assert summary.trace_files(tmp_path / "run" / "trace-0.npz", 5) == [
        tmp_path / "run" / "trace-0.npz"
    ]


@pytest.mark.parametrize(
    ("name", "run"), [("trace-12.npz", "folder"), ("transpose.npz", "folder/transpose.npz")]
)
def test_a_recorded_trace_belongs_to_its_folder_and_any_other_file_to_itself(tmp_path, name, run):
    path = tmp_path / "folder" / name
    assert summary.run_of(path) == tmp_path / run


def test_read_facts_gives_none_for_a_file_that_holds_no_trace(tmp_path):
    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"not a trace")
    assert summary.read_facts(broken) is None
    assert summary.read_facts(tmp_path / "missing.npz") is None


def test_the_text_of_a_summary_ranks_kernels_and_lines_and_names_the_next_command():
    items = [
        ("run/trace-0.npz", "run", facts(demos.transpose_trace())),
        ("run/trace-1.npz", "run", facts(demos.histogram_trace())),
    ]
    text = summary_text.render_summary_text(summary.summarize(items))
    assert "run: 2 launches of 2 kernels" in text
    assert "Bank conflicts add" in text
    lines = text.splitlines()
    first = lines[lines.index("Lines by extra passes") + 2]
    assert "transpose" in first and "line 10 load" in first
    assert any("line 6 atomic *" in line for line in lines)
    assert (
        "* The conflicts of this line follow the values that the kernel reads, such as the bins "
        "of a histogram. A layout change may remove a part of them, and lanescope suggest ranks "
        "each change on the recorded values with the warps whose conflicts it lowers." in text
    )
    assert text.endswith(
        "Worst line: lanescope suggest run/trace-0.npz --pc 0x120 ranks its fixes, and "
        "lanescope gui run opens it in the browser."
    )


def test_the_text_of_a_summary_points_a_worst_line_that_follows_the_input_to_suggest():
    items = [("h.npz", "h.npz", facts(demos.histogram_trace()))]
    text = summary_text.render_summary_text(summary.summarize(items))
    assert (
        "Worst line: lanescope suggest h.npz --pc 0x170 counts each layout change on its " in text
    )
    assert "recorded values, and lanescope gui h.npz opens it in the browser." in text


def test_the_text_of_global_memory_points_to_the_lanes_of_the_worst_line():
    items = [("c.npz", "c.npz", facts(demos.column_sums_trace()))]
    text = summary_text.render_summary_text(summary.summarize(items), "sectors")
    assert "Scattered accesses add" in text
    assert "Worst line: lanescope lanes c.npz --pc 0xc0 shows its threads" in text


def test_the_notes_of_a_summary_name_missing_lines_and_bad_files():
    lossy = dataclasses.replace(facts(demos.transpose_trace()), dropped=5, has_lines=False)
    notes = summary_text.notes(summary.summarize([("a", "a", lossy), ("b", "b", None)]))
    assert notes[0] == (
        "No source lines in 1 of 1 launch. For kernels that you build, -lineinfo, such as nvcc "
        "-lineinfo, gives the line of each instruction."
    )
    assert notes[1] == "skipped 1 file without a trace"


def test_the_header_of_a_summary_with_lost_records_says_the_counts_are_partial():
    lossy = dataclasses.replace(facts(demos.transpose_trace()), dropped=5)
    text = summary_text.render_summary_text(summary.summarize([("a", "a", lossy)]))
    assert text.splitlines()[1] == (
        "Partial recording: a full record buffer left out 5 accesses of 1 launch. Their counts "
        "are low. Record again with a larger --capacity or with fewer thread blocks, such as "
        "--ctas 0:8."
    )


def test_lost_records_give_the_capacity_that_the_largest_of_their_launches_needs():
    base = facts(demos.transpose_trace())
    items = [
        ("r/a.npz", "r", dataclasses.replace(base, records=1000, dropped=300)),
        ("r/b.npz", "r", dataclasses.replace(base, records=1200, dropped=50)),
        ("r/c.npz", "r", dataclasses.replace(base, records=4000, shape=("other",))),
    ]
    data = summary.summarize(items)
    assert data["dropped"] == {
        "traces": 2, "records": 350, "recorded_elsewhere": 0, "crowded_out": 0, "capacity": 1300,
    }  # fmt: skip
    text = summary_text.render_summary_text(data)
    assert text.splitlines()[1] == (
        "Partial recording: a full record buffer left out 350 accesses of 2 launches. Their "
        "counts are low. Record again with --capacity 1300 or with fewer thread blocks, such "
        "as --ctas 0:8."
    )


def test_launches_that_lost_their_room_to_a_graph_advise_no_larger_capacity():
    trace = demos.transpose_trace()
    lossy = {"records": 1000, "dropped": 300, "capacity": 262_144}
    crowded = facts(dataclasses.replace(trace, metadata=trace.metadata | lossy))
    text = summary_text.render_summary_text(summary.summarize([("r/a.npz", "r", crowded)]))
    assert text.splitlines()[1] == (
        "Partial recording: a full record buffer left out 300 accesses of 1 launch. Their counts "
        "are low. Record again with --kernel or with fewer thread blocks, such as --ctas 0:8, "
        "since the kernels of a CUDA graph share one record buffer."
    )


def lossy_run(*launches):
    """Return a summary of launches, each as its kernel, its kept records, and its lost ones."""
    base = facts(demos.transpose_trace())
    items = [
        dataclasses.replace(base, shape=(kernel,), records=kept, dropped=lost)
        for kernel, kept, lost in launches
    ]
    return summary.summarize([(f"r/{at}.npz", "r", item) for at, item in enumerate(items)])


def test_launches_with_lost_records_need_no_new_recording_where_another_one_kept_them_all():
    data = lossy_run(("a", 1000, 300), ("a", 1300, 0))
    assert data["dropped"] == {
        "traces": 1, "records": 300, "recorded_elsewhere": 1, "crowded_out": 0, "capacity": None,
    }  # fmt: skip
    text = summary_text.render_summary_text(data)
    assert text.splitlines()[1] == (
        "Partial recording: a full record buffer left out 300 accesses of 1 launch. Their "
        "counts are low. Another launch of the same kernel recorded every access."
    )


def test_lost_records_advise_the_capacity_of_the_launches_that_no_other_one_kept():
    data = lossy_run(("a", 1000, 3000), ("b", 1000, 200), ("a", 4000, 0), ("c", 1000, 100))
    assert data["dropped"]["capacity"] == 1200
    text = summary_text.render_summary_text(data)
    assert text.splitlines()[1] == (
        "Partial recording: a full record buffer left out 3,300 accesses of 3 launches. Their "
        "counts are low. For 1 of them, another launch of the same kernel recorded every "
        "access, and none did for the rest. Record again with --capacity 1200 or with fewer "
        "thread blocks, such as --ctas 0:8."
    )


def test_percentages_keep_one_decimal_and_mark_a_sliver():
    assert summary_text.percent(3968, 4096) == "96.9%"
    assert summary_text.percent(1, 100_000) == "<0.1%"
    assert summary_text.percent(1, 0) == "-"


class FakePool:
    """Stand in for a pool of processes: keep the traces it takes and how it shuts down."""

    made: list["FakePool"] = []

    def __init__(self, workers, mp_context=None):
        self.submitted = []
        self.cancelled = False
        FakePool.made.append(self)

    def submit(self, function, path):
        self.submitted.append(path)
        future = concurrent.futures.Future()
        future.set_result(f"facts of {path.name}")
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        self.cancelled |= cancel_futures


def test_reading_in_processes_holds_a_bounded_window_and_cancels_the_rest_when_closed(
    tmp_path, monkeypatch
):
    FakePool.made = []
    monkeypatch.setattr(summary.concurrent.futures, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(summary.os, "cpu_count", lambda: 2)
    monkeypatch.setattr(summary, "BYTES_PER_WORKER", 1)
    paths = [tmp_path / f"trace-{index}.npz" for index in range(40)]
    reader = summary.read_many(paths, processes=True)
    first = [next(reader) for _ in range(3)]
    assert first == ["facts of trace-0.npz", "facts of trace-1.npz", "facts of trace-2.npz"]
    (pool,) = FakePool.made
    assert len(pool.submitted) == summary.WINDOW_PER_WORKER * 2 + 3
    reader.close()
    assert pool.cancelled


def sized_traces(folder, count, size):
    """Return `count` trace files of `size` bytes each, sparse, as a pool weighs them."""
    folder.mkdir(exist_ok=True)
    paths = [folder / f"trace-{index}.npz" for index in range(count)]
    for path in paths:
        with path.open("wb") as file:
            file.truncate(size)
    return paths


@pytest.mark.parametrize(
    ("count", "size", "workers"),
    [(8, 7_600, 0), (100, 17_000, 0), (1_051, 17_000, 0), (16, 7_200_000, 4), (48, 7_200_000, 8)],
)
def test_a_pool_reads_only_traces_that_give_each_worker_its_share_of_work(
    tmp_path, monkeypatch, count, size, workers
):
    monkeypatch.setattr(summary.os, "cpu_count", lambda: 24)
    assert summary.pool_workers(sized_traces(tmp_path / "run", count, size)) == workers


def test_a_pool_takes_no_more_workers_than_processors(tmp_path, monkeypatch):
    monkeypatch.setattr(summary.os, "cpu_count", lambda: 2)
    assert summary.pool_workers(sized_traces(tmp_path / "run", 48, 7_200_000)) == 2


def test_many_small_traces_read_in_one_process(tmp_path, monkeypatch):
    FakePool.made = []
    monkeypatch.setattr(summary.concurrent.futures, "ProcessPoolExecutor", FakePool)
    paths = sized_traces(tmp_path / "run", 200, 100)
    assert list(summary.read_many(paths, processes=True)) == [None] * 200
    assert FakePool.made == []


def test_the_instances_of_a_template_add_up_in_one_entry_that_lists_them():
    data = summary.summarize(two_instances())
    (entry,) = data["kernels"]
    assert (entry["template"], entry["name"], entry["full_name"]) == (
        "ns::tile",
        "tile",
        "ns::tile",
    )
    assert [found["full_name"] for found in entry["instances"]] == [TILE_8, TILE_4]
    assert [found["launches"] for found in entry["instances"]] == [2, 1]
    assert entry["launches"] == 3
    excess = [found["totals"]["wavefronts"]["excessive"] for found in entry["instances"]]
    assert entry["totals"]["wavefronts"]["excessive"] == sum(excess)
    assert entry["worst"]["wavefronts"] == {
        "id": "r/trace-1.npz",
        "pc": hex(demos.PC_LOAD_TILE),
        "space": "shared",
    }


def test_the_instances_of_a_generic_kernel_of_cutlass_stay_apart():
    gemms = [
        f"void cutlass::Kernel2<{operator}>({operator}::Params)"
        for operator in (
            "cutlass_80_tensorop_s1688gemm_64x64_32x6_nn_align4",
            "cutlass_80_wmma_tensorop_s161616gemm_f16_32x32_128x2_tn_align8",
        )
    ]
    trace = demos.transpose_trace()
    data = summary.summarize([(f"{name}.npz", "r", instance(trace, name)) for name in gemms])
    assert sorted(entry["full_name"] for entry in data["kernels"]) == sorted(gemms)
    assert all(len(entry["instances"]) == 1 for entry in data["kernels"])


def test_an_entry_of_one_instance_keeps_the_names_of_its_kernel():
    data = summary.summarize([("t.npz", "t.npz", instance(demos.transpose_trace(), TILE_4))])
    (entry,) = data["kernels"]
    assert (entry["template"], entry["name"], entry["full_name"]) == ("ns::tile", "tile<4>", TILE_4)
    (only,) = entry["instances"]
    assert (only["kernel"], only["name"], only["launches"]) == (TILE_4, "tile<4>", 1)


def test_a_source_line_adds_up_over_the_instances_of_its_template():
    data = summary.summarize(two_instances())
    (line,) = shared_lines(data)
    (entry,) = data["kernels"]
    assert (line["line"], line["template"], line["instances"], line["launches"]) == (
        10,
        "ns::tile",
        2,
        3,
    )
    assert line["excessive"] == entry["totals"]["wavefronts"]["excessive"]
    assert (line["kernel"], line["name"]) == (TILE_8, "tile")
    assert line["kernel_achieved"] == entry["totals"]["wavefronts"]["achieved"]
    assert line["worst"]["id"] == "r/trace-1.npz"


def test_lines_without_a_line_table_stay_apart_per_instance():
    rows = [Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(32)))]
    trace = Trace.from_accesses(rows, {})
    items = [("a.npz", "r", instance(trace, TILE_4)), ("b.npz", "r", instance(trace, TILE_8))]
    data = summary.summarize(items)
    assert len(data["kernels"]) == 1
    lines = shared_lines(data)
    assert sorted(line["kernel"] for line in lines) == [TILE_4, TILE_8]
    assert all((line["pc"], line["instances"]) == ("0x10", 1) for line in lines)


def test_without_templates_each_instance_stands_alone():
    data = summary.summarize(two_instances(), by_template=False)
    assert [(entry["name"], entry["template"]) for entry in data["kernels"]] == [
        ("tile<8>", "ns::tile"),
        ("tile<4>", "ns::tile"),
    ]
    assert all(len(entry["instances"]) == 1 for entry in data["kernels"])
    assert [line["name"] for line in shared_lines(data)] == ["tile<8>", "tile<4>"]


def test_the_text_lists_a_template_once_with_the_count_of_its_instances():
    text = summary_text.render_summary_text(summary.summarize(two_instances()))
    lines = text.splitlines()
    assert lines[0] == "r: 3 launches of 2 kernels in 1 template"
    kernels = lines[lines.index("Kernels by extra passes") + 2 :]
    assert kernels[0].endswith("  tile (2 instances)")
    assert not kernels[1].strip()


def test_the_text_of_the_instances_view_lists_each_instance_as_its_own_kernel():
    text = summary_text.render_summary_text(summary.summarize(two_instances(), by_template=False))
    lines = text.splitlines()
    assert lines[0] == "r: 3 launches of 2 kernels in 1 template"
    kernels = lines[lines.index("Kernels by extra passes") + 2 :][:2]
    assert [row.split()[-1] for row in kernels] == ["tile<8>", "tile<4>"]


def test_a_line_of_few_accesses_per_launch_follows_the_input_when_its_patterns_differ_each_time():
    launches = [scattered_bins(seed) for seed in (1, 2, 3)]
    assert not any(item.data_dependent for found in launches for item in found.instructions)
    data = summary.summarize((f"b/trace-{n}.npz", "b", found) for n, found in enumerate(launches))
    (line,) = shared_lines(data)
    assert line["data_dependent"] is True
    fewest, most = line["excess_range"]
    assert fewest < most


def test_a_line_whose_launches_repeat_their_patterns_does_not_follow_the_input():
    same = scattered_bins(1)
    data = summary.summarize((f"b/trace-{n}.npz", "b", same) for n in range(3))
    (line,) = shared_lines(data)
    assert line["data_dependent"] is False
    assert line["excess_range"] is None


def one_warp_stride_sweep():
    """Return the facts of one launch whose single warp reads tile[lane * stride] for 16 strides."""
    rows = [
        Access(
            0x40, Space.SHARED, Kind.LOAD, 4, tuple(4 * stride * lane for lane in range(WARP_SIZE))
        )
        for stride in range(1, 17)
    ]
    return facts(Trace.from_accesses(rows, {"kernel": "stride_sweep"}))


def test_a_stride_sweep_of_one_warp_recorded_in_two_launches_does_not_follow_the_input():
    sweep = one_warp_stride_sweep()
    (item,) = sweep.instructions
    assert len(item.excess_counts) >= 3 and not item.data_dependent
    data = summary.summarize((f"s/trace-{n}.npz", "s", sweep) for n in range(2))
    (line,) = shared_lines(data)
    assert line["data_dependent"] is False
    assert line["excess_range"] is None


def test_a_launch_with_too_many_patterns_to_keep_leaves_the_line_unmarked():
    launches = [scattered_bins(seed) for seed in (1, 2, 3)]
    (item,) = launches[0].instructions
    launches[0] = dataclasses.replace(
        launches[0], instructions=(dataclasses.replace(item, patterns=None),)
    )
    data = summary.summarize((f"b/trace-{n}.npz", "b", found) for n, found in enumerate(launches))
    assert shared_lines(data)[0]["data_dependent"] is False


def test_a_line_that_one_trace_marks_stays_marked_over_all_launches():
    marked = facts(demos.histogram_trace())
    unkept = tuple(dataclasses.replace(item, patterns=None) for item in marked.instructions)
    items = [
        ("h/trace-0.npz", "h", marked),
        ("h/trace-1.npz", "h", dataclasses.replace(marked, instructions=unkept)),
    ]
    (line,) = shared_lines(summary.summarize(items))
    assert line["data_dependent"] is True


def fixed_strides(kernel, first_stride):
    """Return the facts of one launch whose 20 warps store with 10 fixed strides in turn."""
    rows = [
        Access(
            0x10,
            Space.SHARED,
            Kind.STORE,
            4,
            tuple(4 * (first_stride + warp % 10) * lane for lane in range(WARP_SIZE)),
            warp // 4,
            warp % 4,
        )
        for warp in range(20)
    ]
    metadata = {
        "kernel": kernel,
        "source_file": "/src/k.cu",
        "lines": {"0x10": 10},
        "source": ["x"] * 20,
        "opcodes": {"0x10": "STS"},
    }
    return facts(Trace.from_accesses(rows, metadata))


def test_two_instances_with_fixed_layouts_of_their_own_leave_their_line_unmarked():
    items = [
        ("r/trace-0.npz", "r", fixed_strides("void k<1>(int*)", 1)),
        ("r/trace-1.npz", "r", fixed_strides("void k<2>(int*)", 11)),
    ]
    (line,) = shared_lines(summary.summarize(items))
    assert (line["instances"], line["data_dependent"], line["excess_range"]) == (2, False, None)


def test_a_template_line_is_marked_when_the_launches_of_one_instance_follow_the_input():
    def on_line_5(found, kernel):
        lined = tuple(dataclasses.replace(item, line=5) for item in found.instructions)
        return dataclasses.replace(found, kernel=kernel, instructions=lined)

    items = [
        (f"r/trace-{n}.npz", "r", on_line_5(scattered_bins(seed), TILE_4))
        for n, seed in enumerate((1, 2, 3))
    ]
    items.append(("r/trace-3.npz", "r", on_line_5(scattered_bins(1), TILE_8)))
    (line,) = shared_lines(summary.summarize(items))
    assert (line["instances"], line["data_dependent"]) == (2, True)


def column_loads(origins):
    """Return the facts of two conflicted loads on call line 7, with the origins they are given."""
    rows = [
        Access(pc, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(WARP_SIZE)))
        for pc in (0x10, 0x20)
    ]
    metadata = {
        "kernel": "sort",
        "source_file": "/src/sort.cu",
        "source": [""] * 6 + ["    block_sort(keys);"],
        "lines": {"0x10": 7, "0x20": 7},
        "opcodes": {"0x10": "LDS", "0x20": "LDS"},
    }
    if origins:
        metadata |= {
            "origin_files": ["/src/include/block_sort.cuh"],
            "origins": {pc: [0, line] for pc, line in origins.items()},
            "origin_text": [{"41": "  a = keys[i];", "58": "  b = keys[j];"}],
        }
    return facts(Trace.from_accesses(rows, metadata))


def test_instructions_inlined_from_two_lines_of_a_header_stay_apart_under_their_origins():
    data = summary.summarize([("s.npz", "s.npz", column_loads({"0x10": 41, "0x20": 58}))])
    lines = shared_lines(data)
    assert [line["origin"] for line in lines] == [
        {"file": "/src/include/block_sort.cuh", "line": 41, "text": "a = keys[i];"},
        {"file": "/src/include/block_sort.cuh", "line": 58, "text": "b = keys[j];"},
    ]
    assert all(
        (line["file"], line["line"], line["source"]) == ("/src/sort.cu", 7, "block_sort(keys);")
        for line in lines
    )


def test_instructions_inlined_from_one_line_of_a_header_add_up_in_one_line():
    data = summary.summarize([("s.npz", "s.npz", column_loads({"0x10": 41, "0x20": 41}))])
    (line,) = shared_lines(data)
    assert line["origin"]["line"] == 41
    assert line["excessive"] == 2 * 31


def test_instructions_of_one_call_line_without_origins_add_up_in_the_call_line():
    data = summary.summarize([("s.npz", "s.npz", column_loads({}))])
    (line,) = shared_lines(data)
    assert (line["file"], line["line"], line["origin"]) == ("/src/sort.cu", 7, None)
    assert line["excessive"] == 2 * 31


def test_an_inlined_line_of_one_template_adds_up_over_its_instances():
    loads = column_loads({"0x10": 41, "0x20": 58})
    items = [
        ("r/trace-0.npz", "r", dataclasses.replace(loads, kernel=TILE_4)),
        ("r/trace-1.npz", "r", dataclasses.replace(loads, kernel=TILE_8)),
    ]
    lines = shared_lines(summary.summarize(items))
    assert [(line["origin"]["line"], line["instances"]) for line in lines] == [(41, 2), (58, 2)]


def test_the_text_names_the_header_line_that_an_inlined_line_comes_from():
    text = summary_text.render_summary_text(
        summary.summarize([("s.npz", "s.npz", column_loads({"0x10": 41, "0x20": 58}))])
    )
    lines = text.splitlines()
    rows = lines[lines.index("Lines by extra passes") + 2 :][:2]
    assert [row.split()[4:6] for row in rows] == [
        ["block_sort.cuh:41", "load"],
        ["block_sort.cuh:58", "load"],
    ]


@pytest.mark.parametrize(
    ("nanoseconds", "text"),
    [
        (768, "768 ns"),
        (19_000, "19.0 us"),
        (1_342_000, "1.34 ms"),
        (12_340_000, "12.3 ms"),
        (123_400_000, "123 ms"),
        (1_234_000_000, "1.23 s"),
        (999_600, "1.00 ms"),
        (5, "5.00 ns"),
        (0, "0 ns"),
    ],
)
def test_durations_keep_three_significant_digits(nanoseconds, text):
    assert summary_text.duration(nanoseconds) == text


@pytest.mark.parametrize(
    ("fastest", "slowest", "median", "text"),
    [
        (750, 1_000, 768, "750-1,000 ns"),
        (18_300, 20_300, 19_000, "18.3-20.3 us"),
        (1_301_000, 1_349_000, 1_342_000, "1.30-1.35 ms"),
    ],
)
def test_a_range_takes_the_unit_and_the_decimals_of_its_median(fastest, slowest, median, text):
    assert summary_text.duration_range(fastest, slowest, median) == text


def test_a_range_without_its_median_takes_the_unit_of_its_slowest_round():
    assert summary_text.duration_range(900, 1_200) == "0.90-1.20 us"


def timing(**kernels):
    """Return the kernel times of lanescope time, with the nanoseconds of each kernel per round."""
    rounds = len(next(iter(kernels.values())))
    return {
        "format": 1,
        "rounds": rounds,
        "kernels": {
            name: {
                "launches": [1] * rounds,
                "nanoseconds": list(values),
                "shortest": 1,
                "longest": 9,
            }
            for name, values in kernels.items()
        },
    }


def test_each_kernel_of_a_timed_run_takes_its_median_time_over_the_rounds():
    items = [("r/trace-0.npz", "r", facts(demos.transpose_trace()))]
    times = {"r": timing(transpose=[400, 500, 460], copy=[100, 100, 100])}
    data = summary.summarize(items, times=times)
    (kernel,) = data["kernels"]
    assert (kernel["time_ns"], kernel["timed_launches"], kernel["round_ns"]) == (
        460,
        1,
        [400, 500, 460],
    )
    assert kernel["instances"][0]["time_ns"] == 460
    assert data["times"] == [
        {"run": "r", "rounds": 3, "total_ns": 560, "round_ns": [500, 600, 560]}
    ]


def test_a_template_takes_the_median_of_the_rounds_of_its_instances_added_up():
    times = {"r": timing(**{TILE_4: [10, 30, 20], TILE_8: [300, 100, 200]})}
    (entry,) = summary.summarize(two_instances(), times=times)["kernels"]
    assert entry["round_ns"] == [310, 130, 220]
    assert (entry["time_ns"], entry["timed_launches"]) == (220, 2)
    assert [found["time_ns"] for found in entry["instances"]] == [200, 20]


def test_a_kernel_without_a_time_and_a_run_without_times_give_none():
    items = [
        ("a/trace-0.npz", "a", facts(demos.transpose_trace())),
        ("b/trace-0.npz", "b", facts(demos.histogram_trace())),
    ]
    data = summary.summarize(items, times={"a": timing(other=[5])})
    assert all(kernel["time_ns"] is None for kernel in data["kernels"])
    assert [timed["run"] for timed in data["times"]] == ["a"]
    assert summary.summarize(items)["times"] == []


def test_the_text_of_a_timed_run_gives_the_time_of_each_kernel_and_its_part_of_the_run():
    items = [
        ("r/trace-0.npz", "r", facts(demos.transpose_trace())),
        ("r/trace-1.npz", "r", facts(demos.histogram_trace())),
    ]
    times = {"r": timing(transpose=[1_500_000], histogram=[2_500_000], scale=[1_000_000])}
    lines = summary_text.render_summary_text(summary.summarize(items, times=times)).splitlines()
    assert lines[1] == "Kernel time: 5.00 ms, the median of 1 round without the recorder."
    table = lines[lines.index("Kernels by extra passes") + 1 :]
    assert table[0].split() == "extra passes of kernel launches time of run kernel".split()
    assert table[1].split()[-4:] == ["1.50", "ms", "30.0%", "transpose"]
    assert table[2].split()[-4:] == ["2.50", "ms", "50.0%", "histogram"]


def test_the_text_orders_the_kernels_by_time_on_request():
    items = [
        ("r/trace-0.npz", "r", facts(demos.transpose_trace())),
        ("r/trace-1.npz", "r", facts(demos.histogram_trace())),
        ("r/trace-2.npz", "r", facts(demos.column_sums_trace())),
    ]
    times = {"r": timing(transpose=[1_000], histogram=[3_000])}
    lines = summary_text.render_summary_text(
        summary.summarize(items, times=times), order="time"
    ).splitlines()
    table = lines[lines.index("Kernels by time") + 2 :][:3]
    assert [row.split()[-1] for row in table] == ["histogram", "transpose", "column_sums"]
    assert table[2].split()[-3:] == ["-", "-", "column_sums"]


def test_the_text_of_an_untimed_run_has_no_time_column():
    data = summary.summarize([("t.npz", "t.npz", facts(demos.transpose_trace()))])
    text = summary_text.render_summary_text(data)
    assert "Kernel time" not in text
    assert "of run" not in text


def test_the_times_of_a_recording_lie_in_its_folder_and_those_of_a_trace_file_beside_it(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "kernel-times.json").write_text(json.dumps(timing(k=[7])))
    found, unreadable = summary.run_times(
        {"run": tmp_path / "run", "demo": tmp_path / "run" / "demo.npz", "bare": tmp_path}
    )
    assert (sorted(found), unreadable) == (["demo", "run"], [])
    assert found["run"]["kernels"]["k"]["nanoseconds"] == [7]


def test_a_summary_of_files_takes_one_run_for_all_on_request(tmp_path):
    folder = tmp_path / "side"
    (folder / "nested").mkdir(parents=True)
    demos.transpose_trace().save(folder / "trace-0.npz")
    demos.transpose_trace().save(folder / "nested" / "trace-0.npz")
    (folder / "kernel-times.json").write_text(json.dumps(timing(transpose=[9])))
    paths = summary.trace_files(folder, 10)
    found = [summary.read_facts(path) for path in paths]
    apart = summary.summarize_files(paths, found)
    assert apart["runs"] == [str(folder), str(folder / "nested")]
    together = summary.summarize_files(paths, found, run=folder)
    assert together["runs"] == [str(folder)]
    assert together["kernels"][0]["launches"] == 2
    assert together["kernels"][0]["time_ns"] == 9


def test_a_broken_times_file_leaves_out_the_times_of_its_run_and_keeps_its_counts(tmp_path):
    for name in ("good", "broken"):
        (tmp_path / name).mkdir()
        demos.transpose_trace().save(tmp_path / name / "trace-0.npz")
    (tmp_path / "good" / "kernel-times.json").write_text(json.dumps(timing(transpose=[9])))
    broken = tmp_path / "broken" / "kernel-times.json"
    broken.write_text('{"format": 1, "rounds": 2, "kern')
    paths = summary.trace_files(tmp_path, 10)
    data = summary.summarize_files(paths, [summary.read_facts(path) for path in paths])
    assert [timed["run"] for timed in data["times"]] == [str(tmp_path / "good")]
    assert [kernel["launches"] for kernel in data["kernels"]] == [1, 1]
    (unread,) = data["unreadable_times"]
    assert (unread["run"], unread["file"]) == (str(tmp_path / "broken"), str(broken))
    (note,) = summary_text.notes(data)
    assert note.startswith(f"{broken} holds no kernel times (")
    assert note.endswith(f"The counts of {tmp_path / 'broken'} stay, without its kernel times.")


def test_trace_files_come_in_launch_order_with_numbers_compared_as_numbers(tmp_path):
    for index in range(12):
        (tmp_path / "run" / f"part{index}").mkdir(parents=True)
        (tmp_path / "run" / f"trace-{index}.npz").write_bytes(b"")
    found = summary.trace_files(tmp_path / "run", 4)
    assert [path.name for path in found] == [f"trace-{index}.npz" for index in range(4)]
    (tmp_path / "run" / "part10" / "trace-0.npz").write_bytes(b"")
    (tmp_path / "run" / "part2" / "trace-0.npz").write_bytes(b"")
    nested = [path.parent.name for path in summary.trace_files(tmp_path / "run", 20)[12:]]
    assert nested == ["part2", "part10"]


def test_the_text_of_global_memory_ranks_the_kernels_by_extra_sectors():
    items = [
        ("r/trace-0.npz", "r", facts(demos.transpose_trace())),
        ("r/trace-1.npz", "r", facts(demos.column_sums_trace())),
    ]
    lines = summary_text.render_summary_text(summary.summarize(items), "sectors", 1).splitlines()
    table = lines[lines.index("Kernels by extra sectors") + 2 :]
    assert table[0].split()[0] == "1,792"
    assert table[0].split()[-1] == "column_sums"
    assert table[1].split() == ["and", "1", "more", "kernel"]


def test_the_text_counts_the_lines_beyond_the_kept_ones_as_more_lines(monkeypatch):
    monkeypatch.setattr(summary, "MAX_LINES", 2)
    items = [
        (f"r/trace-{index}.npz", "r", instance(demos.transpose_trace(), f"k{index}"))
        for index in range(5)
    ]
    data = summary.summarize(items)
    assert data["line_counts"] == {"wavefronts": 5, "sectors": 0}
    text = summary_text.render_summary_text(data, limit=1)
    assert "and 4 more kernels" in text
    assert "and 4 more lines" in text


def test_two_templates_of_one_short_name_show_the_namespaces_that_tell_them_apart():
    items = [
        ("r/trace-0.npz", "r", instance(demos.transpose_trace(), "void ns::a::k<int>(int*)")),
        ("r/trace-1.npz", "r", instance(demos.transpose_trace(1), "void ns::b::k<int>(int*)")),
        ("r/trace-2.npz", "r", instance(demos.histogram_trace(), "void ns::c::h<int>(int*)")),
    ]
    data = summary.summarize(items)
    assert [kernel["name"] for kernel in data["kernels"]] == ["a::k<int>", "b::k<int>", "h<int>"]
    assert {line["name"] for line in shared_lines(data)} >= {"a::k<int>", "b::k<int>"}


def test_the_text_says_how_many_kernels_the_table_leaves_out_and_which_option_shows_them():
    items = [
        ("r/trace-0.npz", "r", facts(demos.transpose_trace())),
        ("r/trace-1.npz", "r", facts(demos.column_sums_trace())),
        ("r/trace-2.npz", "r", instance(demos.column_sums_trace(), "other_sums")),
    ]
    data = summary.summarize(items)
    text = summary_text.render_summary_text(data)
    assert (
        "The table leaves out 2 kernels without shared memory accesses. "
        "lanescope summary --global ranks their global memory accesses."
    ) in text
    shown = summary_text.render_summary_text(data, "sectors")
    assert "leaves out" not in shown


def test_the_worst_line_quotes_paths_that_hold_spaces():
    items = [("my run/trace-0.npz", "my run", facts(demos.transpose_trace()))]
    text = summary_text.render_summary_text(summary.summarize(items))
    assert text.endswith(
        "Worst line: lanescope suggest 'my run/trace-0.npz' --pc 0x120 ranks its fixes, and "
        "lanescope gui 'my run' opens it in the browser."
    )


def test_the_notes_name_the_first_files_without_a_trace_with_their_reasons(tmp_path):
    good = tmp_path / "trace-0.npz"
    demos.transpose_trace().save(good)
    broken = [tmp_path / f"trace-{index}.npz" for index in range(1, 6)]
    for path in broken:
        path.write_bytes(b"not a trace")
    paths = [good, *broken]
    data = summary.summarize_files(paths, [summary.read_facts(path) for path in paths])
    assert [entry["file"] for entry in data["unreadable_files"]] == list(map(str, broken[:3]))
    assert data["unreadable_files"][0]["reason"].startswith(f"{broken[0]} is no ")
    (note,) = summary_text.notes(data)
    assert note.startswith(f"skipped 5 files without a trace: {broken[0]} is no ")
    assert note.endswith("and 2 more.")


def test_a_trace_file_alone_takes_no_times_of_the_run_whose_part_it_holds(tmp_path):
    for index in range(3):
        demos.transpose_trace().save(tmp_path / f"trace-{index}.npz")
    (tmp_path / "kernel-times.json").write_text(json.dumps(timing(transpose=[9])))
    one = [tmp_path / "trace-1.npz"]
    data = summary.summarize_files(one, [summary.read_facts(path) for path in one])
    assert data["times"] == []
    assert data["kernels"][0]["time_ns"] is None
    assert data["partial_times"] == [{"run": str(tmp_path), "folder": str(tmp_path)}]
    (note,) = summary_text.notes(data)
    assert note == (
        f"The kernel times of {tmp_path} cover its whole run, and this summary holds only part "
        f"of it. lanescope summary {tmp_path} gives the counts and the times of the whole run."
    )
    every = summary.trace_files(tmp_path, 10)
    whole = summary.summarize_files(every, [summary.read_facts(path) for path in every])
    assert (whole["kernels"][0]["time_ns"], whole["partial_times"]) == (9, [])


def test_two_trace_files_of_one_folder_take_no_times_from_it(tmp_path):
    for name in ("before.npz", "after.npz"):
        demos.transpose_trace().save(tmp_path / name)
    (tmp_path / "kernel-times.json").write_text(json.dumps(timing(transpose=[9])))
    paths = [tmp_path / "before.npz"]
    data = summary.summarize_files(paths, [summary.read_facts(path) for path in paths])
    assert data["times"] == []
    assert data["partial_times"] == [{"run": str(tmp_path / "before.npz"), "folder": str(tmp_path)}]


def test_a_summary_without_times_names_lanescope_time_as_the_next_step(tmp_path):
    (tmp_path / "run").mkdir()
    demos.transpose_trace().save(tmp_path / "run" / "trace-0.npz")
    paths = [tmp_path / "run" / "trace-0.npz"]
    data = summary.summarize_files(paths, [summary.read_facts(path) for path in paths])
    folder = tmp_path / "run"
    assert data["untimed"] == [{"run": str(folder), "folder": str(folder), "stored_command": False}]
    for order in summary_text.ORDERS:
        text = summary_text.render_summary_text(data, order=order)
        assert "Kernels by extra passes" in text
        assert text.endswith(
            f"Kernel times: lanescope time {folder} -- ./my_app times each kernel of the program "
            "without the recorder, and lanescope summary then gives the time of each."
        )
    (folder / "run.json").write_text(json.dumps({"format": 1, "command": ["./a"], "cwd": "/"}))
    data = summary.summarize_files(paths, [summary.read_facts(path) for path in paths])
    assert summary_text.render_summary_text(data).endswith(
        f"Kernel times: lanescope time {folder} times each kernel with the command of its "
        "recording, without the recorder, and lanescope summary then gives the time of each."
    )


def test_the_worst_place_of_a_summary_is_its_worst_line_of_shared_memory_then_global():
    items = [
        ("r/trace-0.npz", "r", facts(demos.column_sums_trace())),
        ("r/trace-1.npz", "r", facts(demos.transpose_trace())),
    ]
    assert summary.worst_place(summary.summarize(items)) == ("r/trace-1.npz", "0x120")
    only_global = [("c/trace-0.npz", "c", facts(demos.column_sums_trace()))]
    assert summary.worst_place(summary.summarize(only_global)) == ("c/trace-0.npz", "0xc0")
    assert summary.worst_place(summary.summarize([])) is None


NUMBER = re.compile(r"\d[\d,.]*\d|\d")
UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


def table_widths(markdown):
    """Return the cell counts of the rows of each table of a Markdown text, one list per table."""
    tables, current = [], []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|"):
            current.append(len(UNESCAPED_PIPE.findall(line)))
        elif current:
            tables.append(current)
            current = []
    return tables


def timed_summary():
    items = [
        ("my run/trace-0.npz", "my run", facts(demos.transpose_trace())),
        ("my run/trace-1.npz", "my run", facts(demos.histogram_trace())),
        ("my run/trace-2.npz", "my run", instance(demos.transpose_trace(1), "a|b`c")),
        ("my run/trace-3.npz", "my run", instance(demos.column_sums_trace(), "`edge`")),
    ]
    times = {"my run": timing(transpose=[1_500_000], histogram=[2_500_000], other=[10])}
    return summary.summarize(items, times=times)


@pytest.mark.parametrize(("unit", "order"), [("wavefronts", "extra"), ("sectors", "time")])
def test_the_markdown_of_a_summary_gives_every_number_of_its_text(unit, order):
    data = timed_summary()
    text = summary_text.render_summary_text(data, unit, 2, order)
    markdown = summary_text.render_summary_markdown(data, unit, 2, order)
    assert set(NUMBER.findall(text)) <= set(NUMBER.findall(markdown))
    assert "---:" in markdown


def test_the_markdown_of_a_summary_keeps_its_tables_whole_for_names_with_pipes_and_backticks():
    markdown = summary_text.render_summary_markdown(timed_summary(), limit=10)
    tables = table_widths(markdown)
    assert len(tables) == 2
    for widths in tables:
        assert len(set(widths)) == 1
    assert "``a\\|b`c``" in markdown
    global_memory = summary_text.render_summary_markdown(timed_summary(), "sectors")
    assert all(len(set(widths)) == 1 for widths in table_widths(global_memory))
    assert "`` `edge` ``" in global_memory
    assert "`lanescope suggest 'my run/trace-0.npz' --pc 0x120`" in markdown
    assert "| extra passes | of kernel | launches | time | of run | kernel |" in markdown
    assert "| ---: | ---: | ---: | ---: | ---: | --- |" in markdown


def test_a_line_flags_the_guesses_of_any_of_its_launches(zero_fill_copy, unlisted_transpose):
    copy = summary.summarize([("a", "run", summary.trace_facts(zero_fill_copy))])
    (shared,) = [line for line in copy["lines"] if line["space"] == "shared"]
    assert (shared["guessed_zero_fill"], shared["without_opcode_rules"]) == (True, False)
    plain = summary.summarize([("b", "run", summary.trace_facts(unlisted_transpose))])
    assert all(
        line["without_opcode_rules"] == (line["space"] == "shared") for line in plain["lines"]
    )


def write_recording(folder, run=None, **manifest):
    """Write a recording of the transpose with its recording.json and its run.json."""
    folder.mkdir(parents=True, exist_ok=True)
    demos.transpose_trace().save(folder / "trace-0.npz")
    complete = {"format": 1, "kernel": "", "ctas": [0, 64], "launch_limit": 0, "unfinished": []}
    (folder / "recording.json").write_text(json.dumps(complete | manifest))
    stored = {"format": 1, "command": ["./app"], "cwd": "/", "kernel": "", "ctas": [0, 64]}
    (folder / "run.json").write_text(json.dumps(stored | (run or {})))
    return folder


def summary_of(folder):
    paths = summary.trace_files(folder, summary.MAX_TRACES)
    return summary.summarize_files(paths, summary.read_many(paths))


def test_a_complete_recording_has_no_scope_and_adds_no_line_to_the_summary(tmp_path):
    folder = write_recording(tmp_path / "run", seen=1, saved=1)
    assert summary.recording_scope(folder) is None
    data = summary_of(folder)
    assert data["partial_recordings"] == []
    assert "Partial" not in summary_text.render_summary_text(data)


def test_the_scope_of_a_recording_names_each_part_that_it_left_out(tmp_path):
    folder = write_recording(
        tmp_path / "run",
        kernel="gemm",
        filtered=4,
        ctas=[8, 16],
        launch_limit=2,
        beyond_limit=12,
        memory_limit=3,
        graph_not_recorded=5,
        unfinished=[{"kernel": "gemm"}],
    )
    scope = summary.recording_scope(folder)
    assert scope is not None
    assert (scope["kernel"], scope["filtered"], scope["ctas"]) == ("gemm", 4, [8, 16])
    assert (scope["beyond_limit"], scope["memory_limit"], scope["unfinished"]) == (12, 3, 1)
    text = summary_text.render_summary_text(summary_of(folder))
    assert text.splitlines()[1] == (
        "Partial recording: only the kernels whose name holds gemm (4 launches of others left "
        "out), thread blocks 8 to 23 of each launch, the first 2 launches of each kernel (12 "
        "later ones left out), 3 launches left out by the memory limit of the recorder, 5 "
        "launches of CUDA graphs not recorded, and 1 launch unfinished when the program ended."
    )


def test_the_scope_of_a_recording_counts_one_left_out_launch_in_the_singular(tmp_path):
    folder = write_recording(tmp_path / "run", launch_limit=1, beyond_limit=1)
    text = summary_text.render_summary_text(summary_of(folder))
    assert "the first launch of each kernel (1 later one left out)" in text


def gridded_transpose(blocks):
    """Return the transpose as a launch of a grid of `blocks` thread blocks."""
    trace = demos.transpose_trace()
    return dataclasses.replace(trace, metadata=trace.metadata | {"grid": [blocks, 1, 1]})


def test_a_default_recording_of_launches_beyond_its_blocks_says_what_its_counts_cover(tmp_path):
    folder = write_recording(tmp_path / "run")
    gridded_transpose(3_125).save(folder / "trace-0.npz")
    gridded_transpose(2_048).save(folder / "trace-1.npz")
    gridded_transpose(16).save(folder / "trace-2.npz")
    data = summary_of(folder)
    (scope,) = data["partial_recordings"]
    assert (scope["ctas"], scope["beyond_ctas"], scope["largest_grid"]) == ([0, 64], 2, 3_125)
    assert summary_text.render_summary_text(data).splitlines()[1] == (
        "Partial recording: the first 64 thread blocks of each launch (2 launches have up to "
        "3,125). Record again with --ctas to choose other blocks."
    )


def test_a_default_recording_whose_launches_fit_its_blocks_stays_complete(tmp_path):
    folder = write_recording(tmp_path / "run")
    gridded_transpose(64).save(folder / "trace-0.npz")
    assert summary_of(folder)["partial_recordings"] == []


def test_a_chosen_block_range_that_holds_every_block_keeps_a_recording_complete(tmp_path):
    folder = write_recording(tmp_path / "run", ctas=[0, 8])
    gridded_transpose(8).save(folder / "trace-0.npz")
    assert summary_of(folder)["partial_recordings"] == []


def test_the_note_on_left_out_blocks_merges_with_the_other_limits_of_a_recording(tmp_path):
    folder = write_recording(tmp_path / "run", ctas=[0, 8], launch_limit=1, beyond_limit=1)
    gridded_transpose(100).save(folder / "trace-0.npz")
    assert summary_text.render_summary_text(summary_of(folder)).splitlines()[1] == (
        "Partial recording: the first 8 thread blocks of each launch (1 launch has 100) and "
        "the first launch of each kernel (1 later one left out). Record again with --ctas to "
        "choose other blocks."
    )


def test_the_note_on_left_out_blocks_says_that_the_kernel_times_cover_every_block(tmp_path):
    folder = write_recording(tmp_path / "run")
    gridded_transpose(3_125).save(folder / "trace-0.npz")
    times = {
        "format": 1,
        "rounds": 1,
        "kernels": {
            "transpose": {"launches": [1], "nanoseconds": [5_000], "shortest": 1, "longest": 1}
        },
    }
    (folder / "kernel-times.json").write_text(json.dumps(times))
    lines = summary_text.render_summary_text(summary_of(folder)).splitlines()
    assert lines[1] == (
        "Partial recording: the first 64 thread blocks of each launch (1 launch has 3,125). The "
        "kernel times cover all thread blocks, and the counts only those recorded. Record again "
        "with --ctas to choose other blocks."
    )


def test_a_kernel_filter_that_left_nothing_out_keeps_a_recording_complete(tmp_path):
    folder = write_recording(tmp_path / "run", kernel="transpose", filtered=0)
    assert summary.recording_scope(folder) is None


def test_the_scope_of_a_recording_without_recording_json_comes_from_run_json(tmp_path):
    folder = write_recording(tmp_path / "run", run={"kernel": "gemm", "ctas": [0, 8]})
    (folder / "recording.json").unlink()
    scope = summary.recording_scope(folder)
    assert scope is not None and (scope["kernel"], scope["ctas"]) == ("gemm", [0, 8])
    assert "the first 8 thread blocks of each launch" in summary_text.render_summary_text(
        summary_of(folder)
    )


def test_the_markdown_of_a_partial_recording_shows_its_filter_as_code(tmp_path):
    folder = write_recording(tmp_path / "run", kernel="gemm", filtered=1)
    markdown = summary_text.render_summary_markdown(summary_of(folder))
    assert "Partial recording: only the kernels whose name holds `gemm` (1 launch of" in markdown


def test_a_summary_of_two_runs_names_the_run_of_each_partial_recording(tmp_path):
    write_recording(tmp_path / "a", ctas=[0, 8])
    write_recording(tmp_path / "b")
    paths = summary.trace_files(tmp_path, summary.MAX_TRACES)
    data = summary.summarize_files(paths, summary.read_many(paths))
    lines = summary_text.partial_recording_notes(data)
    assert lines == [
        f"Partial recording of {tmp_path / 'a'}: the first 8 thread blocks of each launch."
    ]


def timed_transpose(launches, modules=1):
    """Return the summary of one transpose launch with its kernel times."""
    times = {
        "run": {
            "rounds": 1,
            "kernels": {
                "transpose": {"launches": [launches], "nanoseconds": [900], "modules": modules}
            },
        }
    }
    return summary.summarize([("t", "run", facts(demos.transpose_trace()))], times=times)


def test_a_summary_says_when_the_timed_launches_of_a_kernel_outnumber_its_recorded_ones():
    (note,) = summary_text.notes(timed_transpose(launches=6))
    assert note == (
        "The kernel times count more launches than the recording holds for transpose: 6 timed "
        "and 1 recorded. The counts cover only the recorded launches, while the time covers all "
        "of them."
    )
    assert summary_text.notes(timed_transpose(launches=1)) == []


def test_the_time_of_a_kernel_name_that_several_modules_share_carries_a_note():
    text = summary_text.render_summary_text(timed_transpose(launches=1, modules=3))
    row = next(line for line in text.splitlines() if line.endswith("transpose"))
    assert "900 ns ^" in row
    assert summary_text.MODULES_NOTE in text
    plain = summary_text.render_summary_text(timed_transpose(launches=1))
    assert "^" not in plain
