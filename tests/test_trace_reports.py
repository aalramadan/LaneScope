import dataclasses
import json
import pathlib

import numpy as np
import pytest
from conftest import lane_exchange

from lanescope import demos, trace_reports
from lanescope.fixes import layouts, ranking
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace

TRANSPOSE = demos.transpose_trace()


def test_explain_lists_the_worst_instruction_first():
    data = trace_reports.explain(demos.transpose_trace())
    assert data["instructions"][0]["pc"] == "0x120"
    assert data["kernel"] == "transpose"


def test_lanes_shows_the_bank_grid_of_the_worst_access():
    assert "32 wavefronts against an ideal of 1" in trace_reports.lanes(
        demos.transpose_trace(), 0x120
    )


def test_whatif_reports_both_counts_and_the_shift():
    data = trace_reports.whatif(
        demos.transpose_trace(), layouts.Buffer(0, 4096), layouts.Padding(128, 4)
    )
    assert (data["extra_bytes"], data["later_shift"]) == (128, 128)
    worst = [item for item in data["instructions"] if item["before"]["pc"] == "0x120"][0]
    assert worst["after"]["excessive"] == 0


def test_suggest_infers_the_buffer_of_the_worst_instruction():
    data = trace_reports.suggest(demos.transpose_trace(), limit=2)
    assert data["buffer"] == {"start": 0, "size": 4096}
    assert [change["excessive_after"] for change in data["changes"]] == [0, 0]


def test_suggest_rejects_a_negative_limit():
    with pytest.raises(ValueError, match="limit must be zero or more"):
        trace_reports.suggest(TRANSPOSE, limit=-1)


def test_lanes_rejects_an_unknown_pc():
    with pytest.raises(ValueError, match="no access at pc 0x999"):
        trace_reports.lanes(demos.transpose_trace(), 0x999)


def test_overview_adds_the_source_and_the_totals_of_each_unit():
    data = trace_reports.overview(TRANSPOSE)
    assert data["source"][1].strip() == "__shared__ float tile[32][32];"
    assert data["rows"] == len(TRANSPOSE)
    assert data["totals"]["wavefronts"]["excessive"] == 3968
    assert data["totals"]["sectors"]["excessive"] == 0


def test_patterns_groups_repeated_rows_and_puts_the_worst_first():
    data = trace_reports.patterns(TRANSPOSE, demos.PC_LOAD_TILE, Space.SHARED)
    assert data["rows"] == 128
    assert sum(item["repeats"] for item in data["patterns"]) == 128
    worst = data["patterns"][0]
    assert (worst["achieved"], worst["ideal"], worst["excessive"]) == (32, 1, 31)


def test_patterns_stops_at_the_limit_but_counts_every_pattern():
    data = trace_reports.patterns(TRANSPOSE, demos.PC_LOAD_TILE, Space.SHARED, limit=3)
    assert len(data["patterns"]) == 3
    assert data["count"] == 32


def test_patterns_of_a_copy_keep_apart_reads_that_write_different_rows():
    lanes = range(WARP_SIZE)
    paired = tuple(16 * lane for lane in lanes)
    split = tuple(512 + 16 * (lane % 2 * 16 + lane // 2) for lane in lanes)
    accesses = [
        Access(0x40, Space.GLOBAL, Kind.LOAD, 16, tuple(1 << 32 | 16 * lane for lane in lanes)),
        Access(0x40, Space.SHARED, Kind.STORE, 16, paired),
        Access(
            0x40,
            Space.GLOBAL,
            Kind.LOAD,
            16,
            tuple(1 << 32 | 512 + 16 * lane for lane in lanes),
            warp=1,
        ),
        Access(0x40, Space.SHARED, Kind.STORE, 16, split, warp=1),
    ]
    trace = Trace.from_accesses(accesses, {"opcodes": {"0x40": "LDGSTS.E.BYPASS.128"}})
    data = trace_reports.patterns(trace, 0x40, Space.GLOBAL)
    assert sorted(item["achieved"] for item in data["patterns"]) == [16, 32]


def test_patterns_rejects_an_instruction_of_another_space():
    with pytest.raises(ValueError, match="no global access at pc 0x120"):
        trace_reports.patterns(TRANSPOSE, demos.PC_LOAD_TILE, Space.GLOBAL)


def test_access_gives_each_word_of_a_column_read_its_own_slot_in_bank_zero():
    row = trace_reports.patterns(TRANSPOSE, demos.PC_LOAD_TILE, Space.SHARED)["patterns"][0]["row"]
    data = trace_reports.access(TRANSPOSE, row)
    phase = data["phases"][0]
    assert (data["achieved"], data["conflicts"], phase["worst_bank"]) == (32, 31, 0)
    assert phase["degrees"][0] == 32
    assert sorted(cell[3] for cell in phase["cells"]) == list(range(32))
    assert {cell[1] for cell in phase["cells"]} == {0}
    assert "32 wavefronts against an ideal of 1" in data["text"]


def test_access_splits_a_16_byte_access_into_four_phases():
    access = Access(0x10, Space.SHARED, Kind.LOAD, 16, tuple(16 * lane for lane in range(32)))
    data = trace_reports.access(Trace.from_accesses([access]), 0)
    assert [phase["lanes"][0] for phase in data["phases"]] == [0, 8, 16, 24]
    assert all(len(phase["cells"]) == 32 for phase in data["phases"])


def test_access_of_global_memory_sends_addresses_as_text():
    data = trace_reports.access(TRANSPOSE, 0)
    assert data["unit"] == "sectors"
    assert data["base"] == f"{demos.INPUT_BASE:#x}"
    assert data["lanes"][1] == {"address": f"{demos.INPUT_BASE + 4:#x}", "offset": 4}
    assert [sector["lanes"][0] for sector in data["sectors"]] == [0, 8, 16, 24]
    json.dumps(data)


def test_access_rejects_a_row_outside_the_trace():
    with pytest.raises(ValueError, match="no row 512"):
        trace_reports.access(TRANSPOSE, len(TRANSPOSE))


LINES_PARAMS = {
    "kind": "lines", "row_bytes": 36, "element_bytes": 4, "rows": 32, "columns": 8,
    "by_columns": True, "masks": [2, 4, 16],
}  # fmt: skip


def test_change_params_round_trip_through_json():
    for change in (
        layouts.Padding(128, 4),
        layouts.XorSwizzle(5, 2, 5),
        layouts.ColumnMajor(128, 4, 32),
        layouts.LineXor(36, 4, 32, 8, True, (2, 4, 16)),
    ):
        params = json.loads(json.dumps(trace_reports.change_params(change)))
        assert trace_reports.change_from_params(params) == change


@pytest.mark.parametrize(
    "params",
    [
        None,
        {"kind": "rotate"},
        {"kind": "padding", "row_bytes": 128},
        {"kind": "swizzle", "bits": 5, "base": 2, "shift": "5"},
        {"kind": "padding", "row_bytes": True, "pad_bytes": 4},
        {"kind": []},
        {"kind": "columns", "row_bytes": 128, "element_bytes": 4},
        LINES_PARAMS | {"masks": 3},
        LINES_PARAMS | {"masks": [1, "2"]},
        LINES_PARAMS | {"by_columns": 1},
        LINES_PARAMS | {"columns": None},
    ],
)
def test_change_from_params_rejects_malformed_parameters(params):
    with pytest.raises(ValueError):
        trace_reports.change_from_params(params)


def test_suggest_and_whatif_give_the_parameters_of_each_change():
    changes = trace_reports.suggest(TRANSPOSE, limit=1)["changes"]
    assert changes[0]["params"] == {"kind": "swizzle", "bits": 5, "base": 2, "shift": 5}
    data = trace_reports.whatif(TRANSPOSE, layouts.Buffer(0, 4096), layouts.Padding(128, 4))
    assert data["params"] == {"kind": "padding", "row_bytes": 128, "pad_bytes": 4}


def test_suggest_names_the_accesses_that_a_change_needs_split(vector_filled_transpose):
    changes = trace_reports.suggest(vector_filled_transpose, limit=50)["changes"]
    assert changes[0]["split_accesses"] == {"pcs": ["0x10"], "into_bytes": 4}
    whole = [change for change in changes if change["split_accesses"] is None]
    assert whole[0]["change"] == "XOR swizzle Swizzle<3,4,3> on byte offsets"


def test_suggest_names_the_wide_accesses_that_code_for_narrow_elements_can_split(vector_row_sums):
    data = trace_reports.suggest(vector_row_sums)
    assert data["changes"][0]["params"]["kind"] == "swizzle"
    assert data["changes"][0]["excessive_after"] == 0
    assert data["wide_accesses"] == {"pcs": ["0x20"], "bytes": 16}
    # Code for whole 16-byte elements keeps each access, and so does a padding.
    assert trace_reports.suggest(vector_row_sums, element_bytes=16)["wide_accesses"] is None
    assert trace_reports.suggest(TRANSPOSE)["wide_accesses"] is None


def test_suggest_names_the_sample_of_a_search_of_many_distinct_accesses(monkeypatch):
    assert trace_reports.suggest(demos.transpose_trace())["screened"] is None
    monkeypatch.setattr(ranking, "EXACT_FIXED_ROWS", 32)
    monkeypatch.setattr(ranking, "FIXED_SAMPLE_ROWS", 64)
    monkeypatch.setattr(ranking, "FIXED_COUNTED", 4)
    data = trace_reports.suggest(demos.transpose_trace())
    assert data["screened"] == {"sample": 64, "distinct": 64, "counted": 4}


def test_suggest_gives_the_excess_global_sectors_of_each_change():
    data = trace_reports.suggest(demos.matmul_tile_trace(), limit=50)
    padding = next(c for c in data["changes"] if c["change"] == "pad each 128-byte row by 16 bytes")
    assert (padding["excessive_sectors_before"], padding["excessive_sectors_after"]) == (0, 256)


def test_explain_gives_the_origin_of_an_inlined_instruction_beside_its_line(inlined_transpose):
    data = trace_reports.explain(inlined_transpose)
    records = {item["pc"]: item for item in data["instructions"]}
    assert records["0x120"]["line"] == 10
    assert records["0x120"]["origin"] == {
        "file": "/src/include/tile_copy.cuh",
        "line": 3,
        "text": "return tile[c][r];",
    }
    assert records["0xa0"]["origin"] is None


def test_explain_of_a_bundled_recording_without_origins_gives_none():
    path = pathlib.Path(trace_reports.__file__).parent / "recordings" / "llama_cpp_indexer.npz"
    records = trace_reports.explain(Trace.load(path))["instructions"]
    assert records and all(record["origin"] is None for record in records)


def transpose_accesses(tile_start, ctas):
    """Return the tile store and the column load of a 32 by 32 float transpose at a byte offset."""
    found = []
    for cta in range(ctas):
        for warp in range(8):
            for row in range(warp, 32, 8):
                for pc, kind, words in (
                    (demos.PC_STORE_TILE, Kind.STORE, [row * 32 + lane for lane in range(32)]),
                    (demos.PC_LOAD_TILE, Kind.LOAD, [lane * 32 + row for lane in range(32)]),
                ):
                    lanes = tuple(tile_start + 4 * word for word in words)
                    found.append(Access(pc, Space.SHARED, kind, 4, lanes, cta, warp))
    return found


def carved_transpose():
    """Return a transpose whose tile starts at byte 132 of dynamic memory, after 33 floats."""
    counts = []
    for cta in range(4):
        first = tuple(4 * lane for lane in range(WARP_SIZE))
        last = tuple(128 if lane == 0 else None for lane in range(WARP_SIZE))
        counts += [Access(0x40, Space.SHARED, Kind.STORE, 4, lanes, cta) for lanes in (first, last)]
    return Trace.from_accesses([*counts, *transpose_accesses(132, 4)], {"arch": "sm_89"})


def transpose_with_init_loop():
    """Return a transpose whose tile and a 100-float array after it one loop clears together."""
    cleared = [
        Access(
            0x60,
            Space.SHARED,
            Kind.STORE,
            4,
            tuple(
                4 * (32 * step + lane) if 32 * step + lane < 1124 else None for lane in range(32)
            ),
        )
        for step in range(36)
    ]
    lanes = tuple(4096 + 4 * lane for lane in range(WARP_SIZE))
    neighbor = Access(0x140, Space.SHARED, Kind.LOAD, 4, lanes)
    return Trace.from_accesses([*cleared, *transpose_accesses(0, 4), neighbor], {"arch": "sm_89"})


def transpose_with_random_scatter():
    """Return a transpose and a store into the same tile whose conflicts follow random keys."""
    keys = np.random.default_rng(7).integers(0, 1024, (16, 8, WARP_SIZE))
    scatter = [
        Access(
            0x150,
            Space.SHARED,
            Kind.STORE,
            4,
            tuple(4 * int(k) for k in keys[cta, warp]),
            cta,
            warp,
        )
        for cta in range(16)
        for warp in range(8)
    ]
    return Trace.from_accesses([*transpose_accesses(0, 16), *scatter], {"arch": "sm_89"})


def test_suggest_keeps_a_tile_carved_at_a_four_byte_offset_apart_from_the_array_before_it():
    data = trace_reports.suggest(carved_transpose())
    best = data["changes"][0]
    assert data["buffer"] == {"start": 132, "size": 4096}
    assert (best["excessive_before"], best["excessive_after"]) == (3968, 0)


def test_suggest_keeps_the_tile_apart_from_an_array_that_one_init_loop_clears_with_it():
    data = trace_reports.suggest(transpose_with_init_loop())
    assert data["buffer"] == {"start": 0, "size": 4096}
    assert data["changes"][0]["excessive_after"] == 0
    assert [(item["start"], item["size"]) for item in data["passed_over"]] == [(0, 4496)]


def test_suggest_of_an_inferred_buffer_warns_about_any_instruction_that_follows_the_input():
    trace = transpose_with_random_scatter()
    inferred = trace_reports.suggest(trace)
    given = trace_reports.suggest(trace, layouts.Buffer(0, 4096))
    assert inferred["buffer"] == {"start": 0, "size": 4096}
    assert inferred["data_dependent"] and given["data_dependent"]
    assert [item["pc"] for item in inferred["dependent_instructions"]] == ["0x150"]


def test_suggest_ranks_the_changes_on_the_instructions_with_fixed_lane_patterns():
    data = trace_reports.suggest(transpose_with_random_scatter())
    assert data["changes"][0]["params"] == {"kind": "swizzle", "bits": 5, "base": 2, "shift": 5}
    assert data["changes"][0]["excessive_after"] == 0
    (scatter,) = data["dependent_instructions"]
    assert scatter["excessive_before"] > 0
    assert scatter["excessive_after"] > 0


@pytest.mark.parametrize(
    ("buffer", "split"),
    [(layouts.Buffer(4, 4096), ["0xb0", "0x120"]), (layouts.Buffer(0, 2048), ["0x120"])],
)
def test_whatif_and_suggest_name_the_instructions_whose_lanes_a_buffer_splits(buffer, split):
    whatif = trace_reports.whatif(TRANSPOSE, buffer, layouts.Padding(128, 4))
    assert whatif["split_pcs"] == split
    assert trace_reports.suggest(TRANSPOSE, buffer)["split_pcs"] == split


def test_whatif_of_a_whole_tile_splits_no_instruction():
    data = trace_reports.whatif(TRANSPOSE, layouts.Buffer(0, 4096), layouts.Padding(128, 4))
    assert data["split_pcs"] == []


def test_suggest_says_how_many_changes_it_tried_when_none_helps():
    lanes = tuple(4 * lane for lane in range(WARP_SIZE))
    trace = Trace.from_accesses([Access(0x10, Space.SHARED, Kind.LOAD, 4, lanes)])
    data = trace_reports.suggest(trace)
    assert (data["found"], data["changes"]) == (0, [])
    assert data["tried"] > 0
    assert data["note"] == (
        f"none of the {data['tried']} paddings, swizzles, column layouts, and packings of rows "
        "tried lowers the excess wavefronts of this buffer"
    )


def test_suggest_gives_the_code_of_each_change_for_the_width_most_accesses_use():
    data = trace_reports.suggest(TRANSPOSE, limit=1)
    labels = [form["label"] for form in data["changes"][0]["forms"]]
    assert data["element_bytes"] == 4
    assert "Index i of 4-byte elements" in labels


def test_suggest_gives_the_code_for_a_chosen_element_size():
    data = trace_reports.suggest(demos.matmul_tile_trace(), limit=1, element_bytes=2)
    codes = {form["label"]: form["code"] for form in data["changes"][0]["forms"]}
    assert data["element_bytes"] == 2
    assert codes["CuTe"] == "Swizzle<3, 3, 3>"


def test_suggest_names_the_instruction_and_the_line_of_an_inferred_buffer():
    data = trace_reports.suggest(TRANSPOSE)
    line = TRANSPOSE.source_line(demos.PC_LOAD_TILE)
    assert line is not None
    assert data["inferred"] == {
        "pc": "0x120",
        "instruction": "shared load",
        "grown": False,
        "line": 10,
        "source": line[1],
        "passed_dependent": None,
    }
    assert trace_reports.suggest(TRANSPOSE, layouts.Buffer(0, 4096))["inferred"] is None


def test_the_recorded_launch_of_a_kernel_with_many_registers_is_set_by_registers(
    rtx_5070_launch,
):
    trace = rtx_5070_launch(demos.transpose_trace(), 4096, block=(256, 1, 1))
    trace = dataclasses.replace(trace, metadata=trace.metadata | {"compiled_registers": 56})
    launch = trace_reports.recorded_launch(trace)
    assert launch is not None
    assert launch["limited_by"] == ["registers"]
    assert launch["blocks"]["by_registers"] == 4
    assert launch["sentence"].endswith("the SM holds at most 4 blocks, set by registers.")


def test_the_allocated_registers_that_lanescope_time_measured_set_the_register_limit(
    rtx_5070_launch,
):
    trace = rtx_5070_launch(demos.transpose_trace(), 4096, block=(256, 1, 1))
    measured = {"block": [256, 1, 1], "static_shared_bytes": 4096, "dynamic_shared_bytes": 0}
    launch = trace_reports.recorded_launch(trace, [measured | {"registers": 128}])
    assert launch is not None
    assert launch["sentence"] == (
        "256 threads and 4,096 bytes of shared memory per block; the SM holds 2 blocks, set by "
        "registers."
    )


def test_the_recorded_launch_takes_the_fewer_blocks_that_the_driver_allows(rtx_5070_launch):
    # The driver also counts the block barriers of a kernel, which the model leaves out.
    trace = rtx_5070_launch(demos.transpose_trace(), 4096, block=(256, 1, 1))
    for allowed, blocks, limited_by in ((2, 2, ["driver"]), (6, 6, ["threads"])):
        found = dataclasses.replace(trace, metadata=trace.metadata | {"max_active_blocks": allowed})
        launch = trace_reports.recorded_launch(found)
        assert launch is not None
        assert (launch["blocks"]["blocks"], launch["limited_by"]) == (blocks, limited_by)
    assert launch["blocks"]["by_driver"] is None
    found = dataclasses.replace(trace, metadata=trace.metadata | {"max_active_blocks": 2})
    launch = trace_reports.recorded_launch(found)
    assert launch is not None
    assert launch["sentence"].endswith(
        "the SM holds at most 2 blocks, set by the occupancy that the driver gives, which also "
        "counts block barriers."
    )
    padded = trace_reports.suggest(found, layouts.Buffer(0, 4096), limit=20)["changes"]
    padding = next(change for change in padded if change["params"]["kind"] == "padding")
    assert padding["launch"]["blocks_before"]["blocks"] == 2


def test_explain_gives_the_recorded_launch_and_the_limits_that_set_it(crowded_transpose):
    launch = trace_reports.explain(crowded_transpose)["launch"]
    assert (launch["threads"], launch["shared_bytes"], launch["lower_bound"]) == (256, 16_000, True)
    assert launch["blocks"] == {
        "blocks": 6,
        "by_shared": 6,
        "by_threads": 6,
        "by_device": 24,
        "by_registers": 8,
        "by_driver": None,
    }
    assert launch["limited_by"] == ["shared", "threads"]
    assert launch["sentence"] == (
        "256 threads and at least 16,000 bytes of shared memory per block; the SM holds at "
        "most 6 blocks, set by shared memory and the thread limit."
    )
    assert trace_reports.explain(TRANSPOSE)["launch"] is None


def test_suggest_gives_each_change_what_it_does_to_the_launch(crowded_transpose):
    data = trace_reports.suggest(crowded_transpose, limit=2)
    swizzle, padding = (change["launch"] for change in data["changes"])
    assert swizzle["outcome"] == "same launch"
    assert padding["outcome"] == "fewer blocks"
    assert (padding["bytes_before"], padding["bytes_after"], padding["lower_bound"]) == (
        16_000,
        16_128,
        True,
    )
    assert padding["blocks_before"]["blocks"] == 6
    assert padding["blocks_after"] == {
        "blocks": 5,
        "by_shared": 5,
        "by_threads": 6,
        "by_device": 24,
        "by_registers": 8,
        "by_driver": None,
    }
    assert (padding["limit_before"], padding["limit_after"]) == ("default", "default")
    assert padding["sentence"].endswith("the SM holds at most 5 blocks in place of 6.")
    assert data["launch"]["blocks"]["blocks"] == 6


def test_suggest_without_device_facts_gives_no_launch():
    data = trace_reports.suggest(TRANSPOSE, limit=2)
    assert data["launch"] is None
    assert [change["launch"] for change in data["changes"]] == [None, None]


def test_suggest_names_a_padding_past_48_kb_over_the_limit(rtx_5070_launch):
    trace = rtx_5070_launch(TRANSPOSE, 49_100)
    data = trace_reports.suggest(trace, limit=2)
    padding = data["changes"][1]["launch"]
    assert padding["outcome"] == "over the limit"
    assert padding["limit_after"] == "opt-in"
    assert "passes the 48 KB that the static arrays of a block can take" in padding["sentence"]


def test_suggest_same_launch_lists_only_the_changes_that_keep_the_launch(crowded_transpose):
    every = trace_reports.suggest(crowded_transpose, limit=1000)
    kept = trace_reports.suggest(crowded_transpose, limit=1000, same_launch=True)
    outcomes = {change["launch"]["outcome"] for change in kept["changes"]}
    assert outcomes <= {"same launch", "fits"}
    assert kept["launch_left_out"] == len(every["changes"]) - len(kept["changes"]) > 0
    assert every["launch_left_out"] == 0


def test_suggest_same_launch_needs_the_device_facts_of_the_trace():
    with pytest.raises(ValueError, match="--same-launch needs the block size and the device"):
        trace_reports.suggest(TRANSPOSE, same_launch=True)


def test_whatif_gives_what_the_extra_bytes_do_to_the_launch(crowded_transpose):
    data = trace_reports.whatif(crowded_transpose, layouts.Buffer(0, 4096), layouts.Padding(128, 4))
    assert data["launch"]["outcome"] == "fewer blocks"
    plain = trace_reports.whatif(TRANSPOSE, layouts.Buffer(0, 4096), layouts.Padding(128, 4))
    assert plain["launch"] is None


def test_suggest_names_the_kernel_of_the_trace():
    data = trace_reports.suggest(TRANSPOSE, limit=1)
    assert (data["kernel"], data["name"]) == ("transpose", "transpose")


def test_explain_flags_a_count_that_rests_on_the_guessed_address_of_a_zero_lane(zero_fill_copy):
    records = trace_reports.explain(zero_fill_copy)["instructions"]
    flags = {(r["space"], r["guessed_zero_fill"], r["without_opcode_rules"]) for r in records}
    assert flags == {("shared", True, False), ("global", False, False)}


def test_explain_flags_the_shared_counts_of_a_kernel_without_its_listing(unlisted_transpose):
    records = trace_reports.explain(unlisted_transpose)["instructions"]
    assert {r["space"] for r in records if r["without_opcode_rules"]} == {"shared"}
    assert not any(
        r["without_opcode_rules"] for r in trace_reports.explain(TRANSPOSE)["instructions"]
    )


def test_suggest_declares_a_padding_of_dynamic_shared_memory_through_a_pointer():
    # The workspace of nvForest is extern __shared__, and the kernel has no static array.
    trace = demos.recorded_traces()["8_nvforest_infer.npz"]
    data = trace_reports.suggest(trace, pc=0x17B0, limit=10)
    change = next(item for item in data["changes"] if item["change"].startswith("pad "))
    assert change["launch"]["sentence"].endswith(
        "The launch must also ask for 64 more bytes of dynamic shared memory."
    )
    forms = {form["label"]: form["code"] for form in change["forms"]}
    assert "reinterpret_cast<T (*)[32 + 1]>(base);" in forms["Declaration"]
    assert "__shared__" not in forms["Declaration"]


def test_suggest_of_a_trace_takes_the_worst_line_that_a_layout_can_fix():
    # The tree walk of nvForest at 0xbe0 has more excess, which follows the input values.
    trace = demos.recorded_traces()["8_nvforest_infer.npz"]
    data = trace_reports.suggest(trace, limit=1)
    assert (data["inferred"]["pc"], data["inferred"]["line"]) == ("0x17b0", 163)
    assert data["inferred"]["passed_dependent"] == {"pc": "0xbe0", "line": 145, "excessive": 11196}
    assert data["changes"][0]["excessive_after"] < data["changes"][0]["excessive_before"]


def test_suggest_names_the_line_that_keeps_its_storage_order_and_whatif_counts_it_in_place(
    coarse_bin_mask,
):
    changes = trace_reports.suggest(coarse_bin_mask, pc=0x5920, limit=50)["changes"]
    assert changes[0]["storage_order"] is None
    item = next(item for item in changes if item["storage_order"])
    kept = item["storage_order"]
    assert item["params"] == {"kind": "columns", "row_bytes": 64, "element_bytes": 4, "rows": 256}
    assert kept["pcs"] == ["0x930", "0x1110"]
    assert kept["lines"] == [
        {"file": "bitmask.cuh", "line": 29, "source": "data[i] = 0;", "pcs": ["0x930", "0x1110"]}
    ]
    assert kept["sentence"] == (
        "Line 29 of bitmask.cuh (pcs 0x930 and 0x1110) keeps its index and clears the buffer in "
        "storage order, which holds only where it writes the same value everywhere. The trace "
        "holds no stored values, therefore check this in the source."
    )
    buffer, change = layouts.Buffer(0x400, 16384), layouts.ColumnMajor(64, 4, 256)
    pcs = [0x930, 0x1110]
    data = trace_reports.whatif(coarse_bin_mask, buffer, change, kept_pcs=pcs)
    assert data["storage_order"] == kept
    assert sum(pair["after"]["excessive"] for pair in data["instructions"]) == 0
    row = int(np.flatnonzero(coarse_bin_mask.pc == 0x930)[1])
    before = trace_reports.access(coarse_bin_mask, row)
    assert trace_reports.access_after(coarse_bin_mask, buffer, change, row, pcs) == before
    assert trace_reports.access_after(coarse_bin_mask, buffer, change, row)["achieved"] == 16


def test_suggest_names_a_store_without_a_source_line_by_its_pc(coarse_bin_mask):
    trace = dataclasses.replace(coarse_bin_mask, metadata={"arch": "sm_120", "listing": True})
    changes = trace_reports.suggest(trace, pc=0x5920, limit=50)["changes"]
    kept = next(item["storage_order"] for item in changes if item["storage_order"])
    assert [line["pcs"] for line in kept["lines"]] == [["0x930"], ["0x1110"]]
    assert kept["sentence"].startswith(
        "The store (pc 0x930) and the store (pc 0x1110) keep their index and clear the buffer in "
        "storage order, which holds only where each writes the same value everywhere."
    )


def test_suggest_and_whatif_agree_on_the_packed_rows_of_a_lane_exchange():
    trace = lane_exchange(3, 0b10110)
    best = trace_reports.suggest(trace, pc=0x20, limit=1)["changes"][0]
    assert best["params"]["kind"] == "lines" and best["excessive_after"] == 0
    change = trace_reports.change_from_params(json.loads(json.dumps(best["params"])))
    data = trace_reports.whatif(trace, layouts.Buffer(0x600, 1148), change)
    assert data["params"] == best["params"]
    assert sum(item["before"]["excessive"] for item in data["instructions"]) > 0
    assert sum(item["after"]["excessive"] for item in data["instructions"]) == 0
