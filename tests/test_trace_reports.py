import json
import pathlib

import numpy as np
import pytest

from lanescope import demos, trace_reports
from lanescope.fixes import layouts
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


def test_change_params_round_trip_through_json():
    for change in (
        layouts.Padding(128, 4),
        layouts.XorSwizzle(5, 2, 5),
        layouts.ColumnMajor(128, 4, 32),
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
        f"none of the {data['tried']} paddings, swizzles, and column layouts tried lowers the "
        "excess wavefronts of this buffer"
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
    assert data["inferred"] == {"pc": "0x120", "grown": False, "line": 10, "source": line[1]}
    assert trace_reports.suggest(TRANSPOSE, layouts.Buffer(0, 4096))["inferred"] is None
