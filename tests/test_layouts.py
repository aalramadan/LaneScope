import numpy as np
import pytest

from lanescope import demos
from lanescope.fixes import layouts
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace

TILE_BYTES = demos.TILE * demos.TILE * demos.FLOAT_BYTES
ROW_BYTES = demos.TILE * demos.FLOAT_BYTES
TILE_BUFFER = layouts.Buffer(0, TILE_BYTES)


def after_change(change):
    return {
        item.before.pc: item
        for item in layouts.compare_layout_counters(demos.transpose_trace(), TILE_BUFFER, change)
    }


def shared_trace(*accesses):
    return Trace.from_accesses(
        [
            Access(pc, Space.SHARED, Kind.LOAD, width, tuple(addresses))
            for pc, width, addresses in accesses
        ]
    )


def test_split_accesses_turn_a_16_byte_access_into_four_of_4_bytes_in_turn():
    lanes = tuple(16 * lane if lane % 2 == 0 else None for lane in range(WARP_SIZE))
    others = tuple(4 * lane for lane in range(WARP_SIZE))
    trace = Trace.from_accesses(
        [
            Access(0x10, Space.SHARED, Kind.STORE, 16, lanes),
            Access(0x20, Space.SHARED, Kind.LOAD, 4, others),
        ]
    )
    split, origin = layouts.split_accesses(trace, layouts.AccessSplit(4, (0x10,)))
    assert split.pc.tolist() == [0x10] * 4 + [0x20]
    assert split.width.tolist() == [4, 4, 4, 4, 4]
    assert origin.tolist() == [0, 0, 0, 0, 1]
    for part in range(4):
        moved = tuple(None if lane is None else lane + 4 * part for lane in lanes)
        assert split.lane_addresses(part) == moved
    assert split.lane_addresses(4) == others


def one_access(opcodes=None, listing=None, kind=Kind.STORE):
    metadata = {"opcodes": opcodes} if opcodes is not None else {}
    if listing is not None:
        metadata["listing"] = listing
    lanes = tuple(16 * lane for lane in range(WARP_SIZE))
    return Trace.from_accesses([Access(0x10, Space.SHARED, kind, 16, lanes)], metadata)


@pytest.mark.parametrize(
    ("trace", "splits"),
    [
        (one_access({"0x10": "STS.128"}), True),
        (one_access(listing=True), True),
        (one_access({"0x10": "LDSM.16.M88.4"}, listing=True), False),
        (one_access({"0x10": "LDGSTS.E.BYPASS.128"}, listing=True), False),
        (one_access(listing=True, kind=Kind.ATOMIC), False),
        (one_access(listing=False), False),
        (one_access(), False),
    ],
)
def test_only_plain_loads_and_stores_of_a_listed_kernel_split(trace, splits):
    assert layouts.splittable(trace, 0x10) is splits


def test_a_change_needs_the_wide_plain_accesses_that_it_would_split_issued_as_narrower_ones(
    vector_filled_transpose,
):
    trace, buffer = vector_filled_transpose, TILE_BUFFER
    assert layouts.needed_split(trace, buffer, layouts.XorSwizzle(5, 2, 5)) == layouts.AccessSplit(
        4, (0x10,)
    )
    assert layouts.needed_split(trace, buffer, layouts.XorSwizzle(3, 4, 3)) is None
    assert layouts.needed_split(trace, buffer, layouts.Padding(128, 2)) is None


@pytest.mark.parametrize(
    "change",
    [layouts.XorSwizzle(4, 3, 4), layouts.Padding(128, 8), layouts.Padding(128, 4)],
    ids=["swizzle-of-8-byte-parts", "pad-of-8-bytes", "pad-of-4-bytes"],
)
def test_a_change_that_breaks_the_alignment_of_wide_accesses_counts_them_as_4_byte_ones(
    vector_filled_transpose, change
):
    split = layouts.needed_split(vector_filled_transpose, TILE_BUFFER, change)
    assert split == layouts.AccessSplit(4, (0x10,))


def test_comparison_counts_the_split_accesses_after_the_change_and_the_wide_ones_before(
    vector_filled_transpose,
):
    trace, change = vector_filled_transpose, layouts.XorSwizzle(5, 2, 5)
    split = layouts.needed_split(trace, TILE_BUFFER, change)
    found = layouts.compare_layout_counters(trace, TILE_BUFFER, change, split)
    store = next(item for item in found if item.before.pc == 0x10)
    assert (store.before.width, store.after.width) == (16, 4)
    assert store.after.excessive == 0
    assert int(trace.pc[store.after.worst_row]) == 0x10
    assert sum(item.after.excessive for item in found) == 0


def test_padding_one_float_per_row_removes_the_column_conflicts():
    result = after_change(layouts.Padding(ROW_BYTES, 4))
    assert result[demos.PC_LOAD_TILE].before.excessive == 3968
    assert result[demos.PC_LOAD_TILE].after.excessive == 0
    assert result[demos.PC_STORE_TILE].after.excessive == 0


def test_xor_swizzle_removes_the_column_conflicts_without_extra_bytes():
    change = layouts.XorSwizzle(5, 2, 5)
    result = after_change(change)
    assert result[demos.PC_LOAD_TILE].after.achieved == 128
    assert result[demos.PC_STORE_TILE].after.achieved == 128
    assert change.extra_bytes(TILE_BUFFER) == 0


def test_comparison_covers_only_instructions_on_the_buffer():
    result = after_change(layouts.Padding(ROW_BYTES, 4))
    assert set(result) == {demos.PC_STORE_TILE, demos.PC_LOAD_TILE}


def test_comparison_includes_the_global_side_of_a_copy_into_the_buffer():
    # A 16-byte padding splits the lane pairs of the copy, and each lane then reads a sector.
    trace = demos.matmul_tile_trace()
    result = layouts.compare_layout_counters(
        trace, layouts.Buffer(0, 8192), layouts.Padding(128, 16)
    )
    reads = [item for item in result if item.before.space == Space.GLOBAL]
    assert [(item.before.achieved, item.after.achieved) for item in reads] == [(512, 768)]


def test_worst_rows_of_a_comparison_point_into_the_full_trace():
    trace = demos.transpose_trace()
    for item in layouts.compare_layout_counters(trace, TILE_BUFFER, layouts.XorSwizzle(5, 2, 5)):
        assert int(trace.pc[item.before.worst_row]) == item.before.pc
        assert int(trace.pc[item.after.worst_row]) == item.after.pc


def test_global_accesses_stay_in_place():
    trace = Trace.from_accesses(
        [Access(0x20, Space.GLOBAL, Kind.LOAD, 4, tuple(4 * lane for lane in range(WARP_SIZE)))]
    )
    moved = layouts.apply_layout_change(trace, TILE_BUFFER, layouts.Padding(ROW_BYTES, 4))
    assert np.array_equal(moved.addr, trace.addr)


def test_padding_moves_each_row_by_its_pad():
    trace = shared_trace((0x10, 4, [ROW_BYTES * lane for lane in range(WARP_SIZE)]))
    moved = layouts.apply_layout_change(trace, TILE_BUFFER, layouts.Padding(ROW_BYTES, 4))
    assert moved.lane_addresses(0)[:3] == (0, 132, 264)


def test_padding_moves_later_buffers_up_by_the_rounded_extra_bytes():
    trace = shared_trace((0x10, 4, [TILE_BYTES + 4 * lane for lane in range(WARP_SIZE)]))
    change = layouts.Padding(ROW_BYTES, 4)
    moved = layouts.apply_layout_change(trace, TILE_BUFFER, change)
    assert layouts.later_shift(TILE_BUFFER, change) == 128
    assert moved.lane_addresses(0)[0] == TILE_BYTES + 128


def test_comparison_includes_instructions_on_moved_later_buffers():
    trace = shared_trace(
        (0x10, 4, [ROW_BYTES * lane for lane in range(WARP_SIZE)]),
        (0x20, 4, [TILE_BYTES + 8 * lane for lane in range(WARP_SIZE)]),
    )
    pcs = [
        item.before.pc
        for item in layouts.compare_layout_counters(
            trace, TILE_BUFFER, layouts.Padding(ROW_BYTES, 4)
        )
    ]
    assert pcs == [0x10, 0x20]


def test_padding_reports_the_bytes_the_buffer_gains():
    assert layouts.Padding(ROW_BYTES, 4).extra_bytes(TILE_BUFFER) == 128


def test_swizzle_is_a_permutation_of_the_buffer():
    offsets = np.arange(0, TILE_BYTES, 4, dtype=np.uint64)
    moved = layouts.XorSwizzle(5, 2, 5).move(offsets)
    assert sorted(moved.tolist()) == offsets.tolist()


def test_cute_swizzle_on_elements_equals_the_byte_swizzle_with_a_larger_base():
    elements = np.arange(1024, dtype=np.uint64)
    on_elements = layouts.XorSwizzle(3, 3, 3).move(elements)
    on_bytes = layouts.XorSwizzle(3, 4, 3).move(elements * np.uint64(2))
    assert np.array_equal(on_elements * np.uint64(2), on_bytes)


def test_padding_that_misaligns_wide_accesses_names_the_change():
    trace = shared_trace((0x10, 8, [8 * lane for lane in range(WARP_SIZE)]))
    with pytest.raises(ValueError, match="pad each 128-byte row by 4 bytes misaligns the 8-byte"):
        layouts.apply_layout_change(trace, layouts.Buffer(0, 1024), layouts.Padding(128, 4))


def test_padding_that_splits_wide_accesses_is_rejected():
    trace = shared_trace((0x10, 16, [16 * lane for lane in range(WARP_SIZE)]))
    with pytest.raises(ValueError, match="splits the 16-byte accesses of pc 0x10"):
        layouts.apply_layout_change(trace, layouts.Buffer(0, 960), layouts.Padding(40, 16))


def test_swizzle_below_the_access_width_is_rejected():
    trace = shared_trace((0x10, 16, [16 * lane for lane in range(WARP_SIZE)]))
    with pytest.raises(ValueError, match="splits the 16-byte accesses"):
        layouts.apply_layout_change(trace, layouts.Buffer(0, 4096), layouts.XorSwizzle(3, 2, 3))


def test_access_across_the_buffer_edge_is_rejected():
    trace = shared_trace((0x10, 16, [16 * lane for lane in range(WARP_SIZE)]))
    with pytest.raises(ValueError, match="cross the edge of the buffer"):
        layouts.apply_layout_change(trace, layouts.Buffer(8, 256), layouts.Padding(8, 8))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (layouts.XorSwizzle(3, 4, 2), "shift"),
        (layouts.XorSwizzle(5, 8, 5), "multiple of 8192"),
        (layouts.XorSwizzle(8, 30, 20), "below 2\\*\\*48"),
        (layouts.Padding(100, 4), "whole number"),
        (layouts.Padding(0, 4), "positive row size"),
        (layouts.Padding(128, 1 << 60), "padded row"),
    ],
)
def test_changes_that_do_not_fit_the_buffer_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        change.check(TILE_BUFFER)


@pytest.mark.parametrize(("start", "size"), [(0, 0), (-4, 16), (0, 1 << 60)])
def test_buffer_needs_a_valid_range(start, size):
    with pytest.raises(ValueError, match="buffer"):
        layouts.Buffer(start, size)


def test_infer_buffer_covers_the_accesses_of_one_pc_in_whole_lines():
    trace = demos.transpose_trace()
    assert layouts.infer_buffer(trace, demos.PC_LOAD_TILE) == layouts.Buffer(0, 4096)


def test_infer_buffer_needs_a_shared_access():
    trace = demos.transpose_trace()
    with pytest.raises(ValueError, match="no shared access"):
        layouts.infer_buffer(trace, demos.PC_LOAD_INPUT)


def test_infer_buffer_stops_at_the_array_and_not_at_a_line():
    # Twenty rows of 80 bytes fill 1,600 bytes, and a second array starts right after them.
    edges = [
        Access(
            0x20,
            Space.SHARED,
            Kind.LOAD,
            4,
            tuple(80 * lane + column if lane < 20 else None for lane in range(WARP_SIZE)),
        )
        for column in (0, 76)
    ]
    neighbor = Access(
        0x40, Space.SHARED, Kind.LOAD, 4, tuple(1600 + 4 * lane for lane in range(WARP_SIZE))
    )
    trace = Trace.from_accesses([*edges, neighbor])
    assert layouts.infer_buffer(trace, 0x20) == layouts.Buffer(0, 1600)


def test_infer_buffer_takes_in_the_stores_that_fill_what_one_load_reads_in_part():
    # A load reads the first 32 bytes of 16 rows of 128 bytes. One store fills the whole
    # 2,048 bytes of that tile, and another store fills the tile after it.
    rows = tuple(128 * (lane % 16) + 16 * (lane // 16) for lane in range(WARP_SIZE))
    load = Access(0x80, Space.SHARED, Kind.LOAD, 16, rows)
    fill = [
        Access(pc, Space.SHARED, Kind.STORE, 16, tuple(base + 16 * lane for lane in range(32)))
        for pc, start in ((0x40, 0), (0x50, 2048))
        for base in range(start, start + 2048, 512)
    ]
    trace = Trace.from_accesses([*fill, load])
    assert layouts.infer_buffer(trace, 0x80) == layouts.Buffer(0, 2048)


def test_padding_that_would_move_addresses_past_the_window_is_refused():
    with pytest.raises(ValueError, match="padded buffer must end below"):
        layouts.Padding(16, (1 << 47) - 16).check(layouts.Buffer(0, 1 << 47))


def test_infer_buffer_rounds_only_to_the_widest_access_of_the_range():
    # A tile carved at byte 132 of dynamic memory, after an array of 33 floats.
    counts = shared_trace((0x40, 4, [4 * lane for lane in range(WARP_SIZE)]))
    tile = shared_trace(
        *[(0x120, 4, [132 + 128 * lane + 4 * c for lane in range(32)]) for c in range(32)]
    )
    trace = Trace.from_accesses([counts.access(0), *(tile.access(row) for row in range(len(tile)))])
    assert layouts.infer_buffer(trace, 0x120) == layouts.Buffer(132, 4096)


def test_infer_buffer_of_wide_accesses_rounds_to_their_width():
    trace = shared_trace(
        (0x10, 4, [4 + 4 * lane for lane in range(WARP_SIZE)]),
        (0x20, 16, [16 * lane for lane in range(WARP_SIZE)]),
    )
    assert layouts.infer_buffer(trace, 0x10) == layouts.Buffer(0, 512)


def test_infer_buffer_of_byte_accesses_ends_on_a_whole_word(byte_transpose):
    assert layouts.infer_buffer(byte_transpose, 0x20) == layouts.Buffer(0x400, 1056)


def test_infer_buffer_of_byte_accesses_stops_before_a_neighbor_in_its_last_word(byte_transpose):
    flag = Access(0x30, Space.SHARED, Kind.STORE, 1, (0x400 + 1055,) + (None,) * (WARP_SIZE - 1))
    trace = Trace.from_accesses([*map(byte_transpose.access, range(len(byte_transpose))), flag])
    assert layouts.infer_buffer(trace, 0x20) == layouts.Buffer(0x400, 1055)


def test_buffer_choices_give_the_range_of_the_pc_and_the_range_grown_through_an_init_loop():
    cleared = [
        (0x60, 4, [4 * (32 * step + lane) for lane in range(WARP_SIZE)]) for step in range(35)
    ]
    trace = shared_trace(*cleared, (0x120, 4, [128 * lane for lane in range(WARP_SIZE)]))
    assert layouts.buffer_choices(trace, 0x120) == [
        layouts.Buffer(0, 3972),
        layouts.Buffer(0, 4480),
    ]


def test_buffer_choices_grow_over_the_half_that_another_store_of_the_same_line_fills():
    # float[16][32]: two stores of one source line fill the upper and the lower 1,024 bytes.
    halves = [
        Access(pc, Space.SHARED, Kind.STORE, 8, tuple(base + 8 * lane for lane in range(32)))
        for pc, start in ((0x1210, 0), (0x1220, 1024))
        for base in range(start, start + 1024, 256)
    ]
    neighbor = Access(
        0x1300, Space.SHARED, Kind.LOAD, 4, tuple(2048 + 4 * lane for lane in range(32))
    )
    lines = {"0x1210": 129, "0x1220": 129, "0x1300": 140}
    trace = Trace.from_accesses([*halves, neighbor], {"lines": lines})
    assert layouts.buffer_choices(trace, 0x1210) == [
        layouts.Buffer(0, 1024),
        layouts.Buffer(0, 2048),
    ]


def test_buffer_choices_of_a_pc_that_nothing_overlaps_give_one_buffer():
    assert layouts.buffer_choices(demos.transpose_trace(), demos.PC_LOAD_TILE) == [TILE_BUFFER]


def test_split_pcs_name_the_rows_with_lanes_on_both_sides_of_the_buffer():
    trace = shared_trace(
        (0x10, 4, [4 * lane for lane in range(WARP_SIZE)]),
        (0x20, 4, [64 + 4 * lane for lane in range(WARP_SIZE)]),
        (0x30, 4, [256 + 4 * lane for lane in range(WARP_SIZE)]),
    )
    assert layouts.split_pcs(trace, layouts.Buffer(0, 128)) == [0x20]


def test_split_pcs_name_the_rows_that_reach_across_the_buffer():
    trace = shared_trace(
        (0x10, 4, [256 * (lane % 2) + 4 * (lane // 2) for lane in range(WARP_SIZE)]),
        (0x20, 4, [256 + 4 * lane for lane in range(WARP_SIZE)]),
    )
    assert layouts.split_pcs(trace, layouts.Buffer(128, 128)) == [0x10]


def test_buffer_lanes_move_every_access_inside_the_buffer_and_shift_those_above():
    trace = shared_trace(
        (0x10, 4, [ROW_BYTES * lane for lane in range(WARP_SIZE)]),
        (0x20, 4, [TILE_BYTES + 4 * lane for lane in range(WARP_SIZE)]),
    )
    lanes = layouts.BufferLanes(trace, TILE_BUFFER)
    moved = lanes.moved(layouts.Padding(ROW_BYTES, 4))
    assert moved[0, :3].tolist() == [0, 132, 264]
    assert moved[1, 0] == TILE_BYTES + 128
    assert np.array_equal(lanes.moved(layouts.XorSwizzle(5, 2, 5))[1], trace.addr[1])


def test_column_major_moves_each_element_to_its_column():
    change = layouts.ColumnMajor(96, 4, 32)
    elements = [(row, column) for row in range(32) for column in range(24)]
    offsets = np.array([96 * row + 4 * column + 2 for row, column in elements], dtype=np.uint64)
    expected = [4 * (32 * column + row) + 2 for row, column in elements]
    assert change.move(offsets).tolist() == expected
    assert sorted(change.move(np.arange(3072, dtype=np.uint64)).tolist()) == list(range(3072))
    assert change.extra_bytes(layouts.Buffer(0, 3072)) == 0


def test_column_major_keeps_whole_only_the_accesses_inside_one_element():
    change = layouts.ColumnMajor(128, 8, 32)
    assert [change.keeps_whole(width) for width in (4, 8, 16)] == [True, True, False]


def test_column_major_of_a_buffer_takes_the_rows_that_fill_it():
    assert layouts.ColumnMajor.of_buffer(TILE_BUFFER, 128, 4) == layouts.ColumnMajor(128, 4, 32)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (layouts.ColumnMajor(100, 4, 40), "whole number of 100-byte rows"),
        (layouts.ColumnMajor(128, 12, 32), "whole number of 12-byte elements"),
        (layouts.ColumnMajor(128, 4, 16), "do not fill a buffer of 4096 bytes"),
        (layouts.ColumnMajor(128, 0, 32), "positive sizes of rows and elements"),
    ],
)
def test_column_layouts_that_do_not_fill_the_buffer_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        change.check(TILE_BUFFER)


def test_column_layout_of_a_transpose_moves_the_conflicts_to_the_store():
    result = after_change(layouts.ColumnMajor(ROW_BYTES, 4, demos.TILE))
    assert result[demos.PC_LOAD_TILE].after.excessive == 0
    assert result[demos.PC_STORE_TILE].after.excessive == 3968


def test_column_layout_of_rows_wider_than_the_buffer_names_the_row_size():
    change = layouts.ColumnMajor.of_buffer(TILE_BUFFER, 8192, 4)
    with pytest.raises(ValueError, match="no whole number of 8192-byte rows"):
        change.check(TILE_BUFFER)


def test_a_padding_keeps_no_store_in_place():
    with pytest.raises(ValueError, match="keeps none in place"):
        layouts.apply_layout_change(
            demos.transpose_trace(), layouts.Buffer(0, 4096), layouts.Padding(128, 4), [0x100]
        )


SHORT_BUFFER = layouts.Buffer(0x600, 1148)
PACKED = layouts.LineXor(36, 4, 32, 8, True, (2, 4, 16))


@pytest.mark.parametrize("columns", [1, 4, 8, 9, 12])
@pytest.mark.parametrize("by_columns", [True, False])
def test_packed_rows_move_the_whole_buffer_one_to_one(columns, by_columns):
    row = 12 if columns == 12 else columns + 1
    change = layouts.LineXor(4 * row, 4, 32, columns, by_columns, (3, 30, 9, 17))
    buffer = layouts.Buffer(0, 128 * row - 4 * (row - columns))
    change.check(buffer)
    offsets = np.arange(buffer.size, dtype=np.uint64)
    assert sorted(change.move(offsets).tolist()) == offsets.tolist()
    used = change.move(offsets[~change.leaves_out(offsets)])
    assert sorted(used.tolist()) == list(range(128 * columns))


def test_packed_rows_describe_the_columns_they_leave_out_and_the_bits_of_the_xor():
    assert PACKED.describe() == (
        "store the 32 rows of 36 bytes by columns of 4-byte elements without the last column, "
        "which no recorded access uses, with the place in each line k of 32 elements XORed with "
        "((k & 0x3) << 1) ^ ((k & 0x4) << 2)"
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (layouts.LineXor(36, 2, 32, 8, True, ()), "elements of 4, 8, 16, 32, or 64 bytes"),
        (layouts.LineXor(38, 4, 32, 8, True, ()), "rows of whole elements"),
        (layouts.LineXor(36, 4, 32, 10, True, ()), "needs 1 or more used columns"),
        (layouts.LineXor(36, 4, 30, 8, True, ()), "do not fill a buffer of 1148 bytes"),
        (layouts.LineXor(36, 4, 32, 9, True, ()), "do not fill a buffer of 1148 bytes"),
        (layouts.LineXor(164, 4, 7, 40, True, ()), "fill whole 128-byte lines"),
        (layouts.LineXor(36, 4, 32, 8, True, (32,)), "must stay below 32"),
        (layouts.LineXor(36, 4, 32, 8, True, (1,) * 100), "a line number has at most"),
    ],
)
def test_packed_rows_that_do_not_fit_the_buffer_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        change.check(SHORT_BUFFER)


def test_packed_rows_refuse_to_leave_out_a_column_that_an_access_uses():
    lanes = tuple(0x600 + 36 * lane for lane in range(32))
    last = tuple(address + 32 for address in lanes[:31]) + (None,)
    rows = [Access(pc, Space.SHARED, Kind.LOAD, 4, row) for pc, row in ((1, lanes), (2, last))]
    layouts.apply_layout_change(Trace.from_accesses(rows[:1]), SHORT_BUFFER, PACKED)
    with pytest.raises(ValueError, match="uses more than the first 8 columns"):
        layouts.apply_layout_change(Trace.from_accesses(rows), SHORT_BUFFER, PACKED)
    with pytest.raises(ValueError, match="cannot stay in place"):
        layouts.apply_layout_change(Trace.from_accesses(rows[:1]), SHORT_BUFFER, PACKED, {1})
