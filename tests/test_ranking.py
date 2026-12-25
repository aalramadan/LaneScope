import dataclasses

import numpy as np
import pytest

from lanescope import demos
from lanescope.fixes import layouts, ranking
from lanescope.model import batch_counts, counters, data_dependence, launch_limits
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace

TILE_BUFFER = layouts.Buffer(0, 4096)
LANES = np.arange(WARP_SIZE)


def ranked_by_counting_every_row(trace, buffer):
    """Rank the candidates by moving and counting every access of the buffer for each one.

    The ranking counts the instructions with fixed lane patterns, or all of them when each
    follows the input values. The global side of each copy into the buffer counts too, as
    its sectors follow the shared rows that the copy writes.
    """
    on_buffer = layouts.lanes_inside(trace, buffer).any(axis=1)
    keys = data_dependence.data_dependent(trace, counters.count_instructions(trace))
    dependent = np.array(
        [counters.instruction_key(trace, row) in keys for row in range(len(trace))]
    )
    inside = on_buffer & ~dependent if (on_buffer & ~dependent).any() else on_buffer
    partners = trace.copy_partners
    picked = inside.copy()
    picked[[partners[row] for row in np.flatnonzero(inside).tolist() if row in partners]] = True
    accesses = trace.select(picked)

    def totals(rows):
        found = counters.count_instructions(rows)
        shared = [c for c in found if c.space == Space.SHARED]
        reads = [c for c in found if c.space == Space.GLOBAL]
        return (
            sum(c.achieved for c in shared),
            sum(c.excessive for c in shared),
            sum(c.excessive for c in reads),
        )

    wavefronts, excessive, sectors = totals(accesses)
    found = []
    for change in ranking.layout_candidates(buffer, int(accesses.width.max())):
        try:
            after = totals(layouts.apply_layout_change(accesses, buffer, change))
        except ValueError:
            continue
        extra = change.extra_bytes(buffer)
        found.append(
            ranking.Suggestion(
                change, wavefronts, after[0], excessive, after[1], sectors, after[2], extra
            )
        )
    better = [s for s in found if s.excessive_after < s.excessive_before]
    kept = [
        s
        for s in better
        if not any(
            isinstance(s.change, layouts.Padding)
            and isinstance(other.change, layouts.Padding)
            and other.change.row_bytes == s.change.row_bytes
            and other.change.pad_bytes < s.change.pad_bytes
            and other.excessive_after <= s.excessive_after
            and other.excessive_sectors_after <= s.excessive_sectors_after
            for other in better
        )
    ]
    return tuple(sorted(kept, key=ranking.suggestion_sort_key))


def random_trace(seed, widths, arch, rows=4000):
    """Return repeats of random lane patterns on the tile buffer and the buffer above it.

    Each of twelve shared instructions gets one width and one direction and 20
    patterns, such as strides, random words, lane pairs, and lanes split between
    the two buffers. Some rows leave lanes inactive, and a global load adds rows
    that no layout change moves.
    """
    rng = np.random.default_rng(seed)
    patterns = []
    for pc in range(0x10, 0xD0, 0x10):
        width, kind = int(rng.choice(widths)), int(rng.integers(2))
        slots = TILE_BUFFER.size // width
        for shape in range(20):
            start = int(rng.integers(slots))
            if shape % 4 == 0:
                slot = (start + LANES * int(rng.choice([1, 2, 3, 8, 32, 33]))) % slots
            elif shape % 4 == 1:
                slot = rng.integers(0, slots, WARP_SIZE)
            elif shape % 4 == 2:
                slot = (start + LANES // 2 * int(rng.choice([1, 8, 32]))) % slots
            else:
                slot = rng.integers(0, slots, WARP_SIZE) + np.where(LANES < 16, 0, slots)
            mask = 0xFFFFFFFF if rng.random() < 0.7 else int(rng.integers(1, 1 << 32))
            patterns.append((pc, Space.SHARED, kind, width, mask, slot * width))
    for _ in range(10):
        lines = demos.INPUT_BASE + rng.integers(0, 1 << 20, WARP_SIZE) * 128
        patterns.append((0xF0, Space.GLOBAL, Kind.LOAD, 4, 0xFFFFFFFF, lines))
    picked = [patterns[index] for index in rng.integers(0, len(patterns), rows)]
    active = np.array([[mask >> lane & 1 for lane in range(WARP_SIZE)] for *_, mask, _ in picked])
    return Trace(
        pc=np.array([row[0] for row in picked]),
        space=np.array([int(row[1]) for row in picked]),
        kind=np.array([int(row[2]) for row in picked]),
        width=np.array([row[3] for row in picked]),
        mask=np.array([row[4] for row in picked]),
        cta=rng.integers(0, 64, rows),
        warp=rng.integers(0, 8, rows),
        addr=np.where(active == 1, np.stack([row[5] for row in picked]), 0).astype(np.uint64),
        metadata={"arch": arch},
    )


@pytest.mark.parametrize(
    ("name", "buffer"),
    [
        ("1_transpose.npz", TILE_BUFFER),
        ("1_transpose.npz", layouts.Buffer(0, 2048)),
        ("2_row_sums.npz", layouts.Buffer(0, 8192)),
        ("2_row_sums.npz", layouts.Buffer(4096, 4096)),
        ("4_matmul_tile.npz", layouts.Buffer(0, 8192)),
    ],
)
def test_search_ranks_the_demo_traces_as_counting_every_row_does(name, buffer):
    trace = demos.demo_traces()[name]
    expected = ranked_by_counting_every_row(trace, buffer)
    assert expected
    assert ranking.search(trace, buffer).suggestions == expected


@pytest.mark.parametrize(
    ("seed", "widths", "arch"),
    [(1, (4,), "sm_89"), (2, (4, 8, 16), "sm_89"), (3, (8, 16), "sm_90"), (4, (4, 8), "")],
)
def test_search_ranks_a_large_random_trace_as_counting_every_row_does(seed, widths, arch):
    trace = random_trace(seed, widths, arch)
    expected = ranked_by_counting_every_row(trace, TILE_BUFFER)
    assert expected
    assert ranking.search(trace, TILE_BUFFER).suggestions == expected


def test_search_moves_each_distinct_access_once_per_change(monkeypatch):
    sizes = []

    moved = layouts.BufferLanes.moved

    def move(lanes, change):
        sizes.append(len(lanes.trace))
        return moved(lanes, change)

    monkeypatch.setattr(layouts.BufferLanes, "moved", move)
    trace = demos.transpose_trace()
    ranking.search(trace, TILE_BUFFER)
    shared = trace.select(trace.space == Space.SHARED)
    assert set(sizes) == {len(np.unique(counters.row_keys(shared), axis=0))}


def test_search_counts_the_equal_accesses_of_several_instructions_once(monkeypatch):
    sizes = set()
    shapes = batch_counts.RowShapes

    def count(trace):
        sizes.add(len(trace))
        return shapes(trace)

    monkeypatch.setattr(ranking.batch_counts, "RowShapes", count)
    columns = [tuple(128 * lane + 4 * column for lane in LANES.tolist()) for column in range(32)]
    unrolled = Trace.from_accesses(
        [
            Access(pc, Space.SHARED, Kind.LOAD, 4, column, cta)
            for cta in range(3)
            for pc in (0x10, 0x20, 0x30)
            for column in columns
        ],
        {"arch": "sm_89", "opcodes": {}, "listing": True},
    )
    found = ranking.search(unrolled, TILE_BUFFER)
    assert (found.excessive_before, found.suggestions[0].excessive_after) == (9 * 32 * 31, 0)
    assert sizes == {32}


def test_search_reads_the_distinct_accesses_of_a_trace_alone(monkeypatch):
    sizes = set()
    inside = layouts.lanes_inside

    def read(trace, buffer):
        sizes.add(len(trace))
        return inside(trace, buffer)

    monkeypatch.setattr(ranking, "lanes_inside", read)
    trace = demos.transpose_trace()
    shared = trace.select(trace.space == Space.SHARED)
    repeated = shared.select(np.tile(np.arange(len(shared)), 5))
    found = ranking.search(repeated, TILE_BUFFER)
    assert found.excessive_before == 5 * ranking.search(shared, TILE_BUFFER).excessive_before
    assert sizes == {len(np.unique(counters.row_keys(shared), axis=0))}


@pytest.mark.parametrize("seed", [5, 6])
def test_search_counts_the_split_accesses_of_repeated_rows_as_counting_every_row_does(seed):
    trace = dataclasses.replace(
        random_trace(seed, (4, 8, 16), "sm_120"),
        metadata={"arch": "sm_120", "opcodes": {}, "listing": True},
    )
    found = ranking.search(trace, TILE_BUFFER)
    split = [item for item in found.suggestions if item.split is not None]
    on_buffer = trace.select(layouts.lanes_inside(trace, TILE_BUFFER).any(axis=1))
    follows = {(item.pc, item.width) for item in found.dependent}
    assert split
    for item in split[:: len(split) // 6 + 1]:
        after = layouts.compare_layout_counters(on_buffer, TILE_BUFFER, item.change, item.split)
        assert item.excessive_after == sum(
            pair.after.excessive
            for pair in after
            if (pair.before.pc, pair.before.width) not in follows
        )


def test_search_finds_the_swizzle_and_the_pad_of_the_transpose():
    found = ranking.search(demos.transpose_trace(), TILE_BUFFER).suggestions
    best, second = found[:2]
    assert best.change == layouts.XorSwizzle(5, 2, 5)
    assert second.change == layouts.Padding(128, 4)
    assert (best.excessive_after, second.excessive_after, second.extra_bytes) == (0, 0, 128)


def test_every_suggestion_lowers_the_excess():
    found = ranking.search(demos.transpose_trace(), TILE_BUFFER).suggestions
    assert all(s.excessive_after < s.excessive_before for s in found)


def test_candidates_keep_16_byte_accesses_whole():
    for change in ranking.layout_candidates(layouts.Buffer(0, 8192), 16):
        assert change.keeps_whole(16)
        if isinstance(change, layouts.Padding):
            assert change.pad_bytes % 16 == 0


def test_search_lists_a_layout_that_needs_the_wide_accesses_split_when_it_removes_more(
    vector_filled_transpose,
):
    found = ranking.search(vector_filled_transpose, TILE_BUFFER).suggestions
    best = found[0]
    assert best.change == layouts.XorSwizzle(5, 2, 5)
    assert best.split == ranking.AccessSplit(4, (0x10,))
    assert (best.excessive_before, best.excessive_after) == (992, 0)
    whole = next(item for item in found if item.split is None)
    assert (whole.change, whole.excessive_after) == (layouts.XorSwizzle(3, 4, 3), 96)


def test_search_counts_every_change_that_breaks_the_wide_alignment_with_4_byte_accesses(
    vector_filled_transpose,
):
    found = ranking.search(vector_filled_transpose, TILE_BUFFER).suggestions
    split = [item for item in found if item.split is not None]
    assert layouts.XorSwizzle(4, 3, 4) in {item.change for item in split}
    assert {item.split for item in split} == {ranking.AccessSplit(4, (0x10,))}
    for item in split[:5]:
        after = layouts.compare_layout_counters(
            vector_filled_transpose, TILE_BUFFER, item.change, item.split
        )
        assert item.excessive_after == sum(found.after.excessive for found in after)


def test_search_tries_no_split_when_a_whole_layout_removes_every_excess():
    # 16-byte stores fill a float tile by rows, 16-byte loads read four columns at once, and a
    # 4-byte load reads the first row, which makes layouts of 4-byte pieces candidates.
    stores = [
        Access(0x10, Space.SHARED, Kind.STORE, 16, tuple(512 * warp + 16 * lane for lane in LANES))
        for warp in range(8)
    ]
    loads = [
        Access(0x20, Space.SHARED, Kind.LOAD, 16, tuple(128 * lane + 16 * c for lane in LANES))
        for c in range(8)
    ]
    row = Access(0x30, Space.SHARED, Kind.LOAD, 4, tuple(4 * lane for lane in LANES))
    opcodes = {"0x10": "STS.128", "0x20": "LDS.128", "0x30": "LDS"}
    metadata = {"arch": "sm_89", "opcodes": opcodes}
    trace = Trace.from_accesses([*stores, *loads, row], metadata)
    found = ranking.search(trace, TILE_BUFFER)
    assert found.suggestions[0].excessive_after == 0
    assert all(item.split is None for item in found.suggestions)


def test_search_splits_no_ldmatrix_and_no_access_of_unknown_opcode(vector_filled_transpose):
    trace = vector_filled_transpose
    for opcodes in ({"0x10": "LDSM.16.M88.4", "0x20": "LDS"}, {}):
        changed = dataclasses.replace(trace, metadata={"arch": "sm_89", "opcodes": opcodes})
        found = ranking.search(changed, TILE_BUFFER).suggestions
        assert all(item.split is None for item in found)


def test_buffer_without_shared_accesses_is_rejected():
    trace = Trace.from_accesses(
        [Access(0x10, Space.GLOBAL, Kind.LOAD, 4, tuple(4 * lane for lane in range(WARP_SIZE)))]
    )
    with pytest.raises(ValueError, match="inside the buffer"):
        ranking.search(trace, TILE_BUFFER)


def test_buffer_cutting_through_accesses_names_the_crossing():
    with pytest.raises(ValueError, match="cross the edge of the buffer"):
        ranking.search(demos.transpose_trace(), layouts.Buffer(2, 1024))


def test_rows_that_are_no_power_of_two_are_tried():
    accesses = [
        Access(
            0x20,
            Space.SHARED,
            Kind.LOAD,
            4,
            tuple(192 * lane + 4 * column for lane in range(WARP_SIZE)),
        )
        for column in range(48)
    ]
    found = ranking.search(Trace.from_accesses(accesses), layouts.Buffer(0, 6144)).suggestions
    assert any(s.change == layouts.Padding(192, 4) and s.excessive_after == 0 for s in found)


def test_divisors_come_in_ascending_order_once_each():
    assert ranking.divisors(36) == [1, 2, 3, 4, 6, 9, 12, 18, 36]
    assert ranking.divisors(4096) == [1 << power for power in range(13)]
    assert ranking.divisors(1) == [1]


def test_candidates_of_a_huge_buffer_come_from_its_divisors_alone():
    found = ranking.layout_candidates(layouts.Buffer(0, 1 << 40), 4)
    rows = {change.row_bytes for change in found if isinstance(change, layouts.Padding)}
    assert rows == {1 << power for power in range(4, 40)}


def test_search_reports_the_global_sectors_that_a_padding_adds_to_a_copy():
    # Rows of 144 bytes split the lane pairs of the 16-byte copy that fills the tile.
    found = ranking.search(demos.matmul_tile_trace(), layouts.Buffer(0, 8192)).suggestions
    by_change = {item.change: item for item in found}
    best, padding = found[0], by_change[layouts.Padding(128, 16)]
    assert best.change == layouts.XorSwizzle(3, 4, 3)
    assert (best.excessive_sectors_before, best.excessive_sectors_after) == (0, 0)
    assert (padding.excessive_sectors_before, padding.excessive_sectors_after) == (0, 256)


def test_search_ranks_equal_wavefronts_by_the_global_sectors_they_add():
    found = ranking.search(demos.matmul_tile_trace(), layouts.Buffer(0, 8192)).suggestions
    keys = [(item.excessive_after, item.excessive_sectors_after) for item in found]
    assert keys == sorted(keys)


def tile_walk(block_x, columns=32, element=4):
    """Return a store and a load of tile[ty][tx + c] by a block of block_x by 32 // block_x lanes.

    Each warp spans 32 // block_x rows of a tile of 32 rows of `columns` elements.
    """
    rows_per_warp = WARP_SIZE // block_x
    accesses = []
    for pc, kind in ((0x10, Kind.STORE), (0x20, Kind.LOAD)):
        for warp in range(32 // rows_per_warp):
            for first in range(0, columns, block_x):
                lanes = tuple(
                    element
                    * ((warp * rows_per_warp + lane // block_x) * columns + first + lane % block_x)
                    for lane in range(WARP_SIZE)
                )
                accesses.append(Access(pc, Space.SHARED, kind, element, lanes, 0, warp))
    return Trace.from_accesses(accesses, {"arch": "sm_89"})


@pytest.mark.parametrize(
    ("block_x", "columns", "element", "fixes"),
    [
        (16, 32, 4, [layouts.XorSwizzle(1, 6, 1), layouts.Padding(128, 64)]),
        (8, 32, 4, [layouts.XorSwizzle(2, 5, 2), layouts.Padding(128, 32)]),
        (8, 16, 8, [layouts.XorSwizzle(1, 6, 1), layouts.Padding(128, 64)]),
    ],
)
def test_search_finds_the_wide_pads_and_swizzles_of_warps_that_span_several_rows(
    block_x, columns, element, fixes
):
    trace = tile_walk(block_x, columns, element)
    found = {
        item.change: item for item in ranking.search(trace, layouts.Buffer(0, 4096)).suggestions
    }
    for change in fixes:
        assert found[change].excessive_after == 0


def column_reads(row_bytes, rows):
    """Return a store and a load of each column of a float tile, one lane per row."""
    return Trace.from_accesses(
        [
            Access(
                pc,
                Space.SHARED,
                kind,
                4,
                tuple(row_bytes * lane + 4 * column for lane in range(rows)),
            )
            for pc, kind in ((0x10, Kind.STORE), (0x20, Kind.LOAD))
            for column in range(row_bytes // 4)
        ],
        {"arch": "sm_89"},
    )


def scatter_trace(seed=7):
    """Return stores into a 4096-byte tile whose words follow random keys."""
    keys = np.random.default_rng(seed).integers(0, 1024, (16, 8, WARP_SIZE))
    return Trace.from_accesses(
        [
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
        ],
        {"arch": "sm_89"},
    )


def test_column_layout_of_a_tile_with_rows_of_96_bytes_removes_the_conflicts_without_bytes():
    found = ranking.search(column_reads(96, 32), layouts.Buffer(0, 3072)).suggestions
    best = found[0]
    assert best.change == layouts.ColumnMajor(96, 4, 32)
    assert (best.excessive_before, best.excessive_after, best.extra_bytes) == (336, 0, 0)
    assert all(s.extra_bytes > 0 for s in found if isinstance(s.change, layouts.Padding))


def test_column_layout_comes_before_an_equal_swizzle():
    found = ranking.search(column_reads(96, 32), layouts.Buffer(0, 3072)).suggestions
    zero = [s.change for s in found if s.excessive_after == 0 and s.extra_bytes == 0]
    kinds = [type(change) for change in zero]
    assert kinds == sorted(kinds, key=lambda kind: ranking.KIND_ORDER[kind])
    assert layouts.XorSwizzle(3, 2, 5) in zero


def test_search_ranks_paddings_of_equal_bytes_by_the_larger_row():
    found = ranking.search(tile_walk(8), layouts.Buffer(0, 4096)).suggestions
    pads = [s.change for s in found if s.excessive_after == 0 and s.extra_bytes == 1024]
    assert pads == [layouts.Padding(128, 32), layouts.Padding(64, 16), layouts.Padding(32, 8)]


def test_search_drops_a_padding_that_a_smaller_pad_of_its_row_matches():
    found = ranking.search(demos.transpose_trace(), TILE_BUFFER).suggestions
    pads = [
        s.change.pad_bytes
        for s in found
        if s.change in {layouts.Padding(128, p) for p in range(4, 128, 4)}
    ]
    assert pads == [4]


def test_candidates_pad_by_every_multiple_of_the_access_width_up_to_124_bytes():
    found = ranking.layout_candidates(TILE_BUFFER, 8)
    pads = {c.pad_bytes for c in found if isinstance(c, layouts.Padding) and c.row_bytes == 128}
    assert pads == set(range(8, 125, 8))


def test_candidates_of_byte_accesses_pad_rows_of_any_length_by_every_byte_up_to_124():
    found = ranking.layout_candidates(layouts.Buffer(0, 1056), 1)
    pads = {c.pad_bytes for c in found if isinstance(c, layouts.Padding) and c.row_bytes == 33}
    assert pads == set(range(1, 125))


def test_search_of_a_byte_tile_with_rows_of_33_bytes_finds_the_pitch_of_36_bytes(byte_transpose):
    found = ranking.search(byte_transpose, layouts.infer_buffer(byte_transpose, 0x20))
    pitch = next(item for item in found.suggestions if item.change == layouts.Padding(33, 3))
    assert (pitch.excessive_before, pitch.excessive_after) == (24, 0)


def small_screen(monkeypatch):
    """Screen buffers of more than 32 distinct accesses on 64 rows and count the best 4."""
    monkeypatch.setattr(ranking, "EXACT_FIXED_ROWS", 32)
    monkeypatch.setattr(ranking, "FIXED_SAMPLE_ROWS", 64)
    monkeypatch.setattr(ranking, "FIXED_COUNTED", 4)


def test_search_of_many_distinct_accesses_counts_the_best_estimates_in_full(monkeypatch):
    trace = demos.transpose_trace()
    full = {item.change: item for item in ranking.search(trace, TILE_BUFFER).suggestions}
    small_screen(monkeypatch)
    found = ranking.search(trace, TILE_BUFFER)
    assert found.screen == ranking.Screen(sample=64, distinct=64, counted=4)
    assert found.suggestions == tuple(full[item.change] for item in found.suggestions)
    assert [item.change for item in found.suggestions[:2]] == [
        layouts.XorSwizzle(5, 2, 5),
        layouts.Padding(128, 4),
    ]


def test_search_without_an_estimate_below_the_layout_counts_only_the_surest_in_full(
    monkeypatch,
):
    trace = demos.transpose_trace()
    stores = trace.select((trace.space == Space.SHARED) & (trace.kind == Kind.STORE))
    small_screen(monkeypatch)
    monkeypatch.setattr(ranking, "EXACT_FIXED_ROWS", 16)
    monkeypatch.setattr(ranking, "FIXED_SURE", 2)
    found = ranking.search(stores, TILE_BUFFER)
    assert (found.screen.counted, found.suggestions) == (2, ())


def test_search_of_few_distinct_accesses_counts_every_change_in_full():
    found = ranking.search(demos.transpose_trace(), TILE_BUFFER)
    assert found.screen is None
    assert len(found.suggestions) == 143


def test_candidates_reach_swizzle_base_7_and_shift_10_and_skip_swizzles_that_move_nothing():
    found = [
        c
        for c in ranking.layout_candidates(layouts.Buffer(0, 1 << 16), 4)
        if isinstance(c, layouts.XorSwizzle)
    ]
    assert max(c.base for c in found) == 7
    assert max(c.shift for c in found) == 10
    small = [
        c for c in ranking.layout_candidates(TILE_BUFFER, 4) if isinstance(c, layouts.XorSwizzle)
    ]
    assert all(c.base + c.shift < 12 for c in small)


def test_candidates_store_by_columns_of_every_element_from_the_access_width_to_16_bytes():
    found = ranking.layout_candidates(TILE_BUFFER, 8)
    columns = {(c.row_bytes, c.element_bytes) for c in found if isinstance(c, layouts.ColumnMajor)}
    assert {element for _, element in columns} == {8, 16}
    assert (128, 8) in columns
    assert all(c.rows * c.row_bytes == 4096 for c in found if isinstance(c, layouts.ColumnMajor))


def test_search_counts_the_changes_it_tried():
    result = ranking.search(demos.matmul_tile_trace(), layouts.Buffer(0, 8192))
    fits = 0
    for change in ranking.layout_candidates(layouts.Buffer(0, 8192), 16):
        try:
            layouts.apply_layout_change(demos.matmul_tile_trace(), layouts.Buffer(0, 8192), change)
        except ValueError:
            continue
        fits += 1
    assert result.tried == fits


def test_search_of_a_buffer_whose_instructions_all_follow_random_values_lists_no_change():
    trace = scatter_trace()
    result = ranking.search(trace, TILE_BUFFER)
    assert result.ranks_dependent
    assert result.suggestions == ()
    (scatter,) = result.dependent
    assert scatter.pc == 0x150 and not scatter.layout_helps
    assert scatter.fewest_excessive == fewest_by_counting_every_change(
        trace, TILE_BUFFER, trace.pc == 0x150
    )


def test_search_gives_the_excess_of_an_instruction_that_follows_the_input_under_the_best_change():
    transpose = demos.transpose_trace()
    scatter = scatter_trace()
    trace = Trace.from_accesses(
        [transpose.access(row) for row in range(len(transpose))]
        + [scatter.access(row) for row in range(len(scatter))]
    )
    result = ranking.search(trace, TILE_BUFFER)
    best = result.suggestions[0].change
    moved = layouts.apply_layout_change(scatter, TILE_BUFFER, best)
    (after,) = counters.count_instructions(moved)
    (before,) = counters.count_instructions(scatter)
    assert not result.ranks_dependent
    (scatter,) = result.dependent
    assert (scatter.pc, scatter.kind, scatter.width) == (0x150, Kind.STORE, 4)
    assert (scatter.excessive_before, scatter.excessive_after) == (
        before.excessive,
        after.excessive,
    )


def test_search_of_a_pc_keeps_the_grown_buffer_when_it_removes_as_much():
    found = ranking.search_instruction(demos.matmul_tile_trace(), demos.PC_READ_TILE)
    assert found.own is not None and found.grown is not None
    assert found.own.removed == found.grown.removed
    assert found.best is found.grown


def test_search_of_a_pc_keeps_its_own_buffer_when_the_grown_one_removes_less():
    # One loop clears the tile and 100 floats after it, 4,496 bytes in all.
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
    transpose = demos.transpose_trace()
    trace = Trace.from_accesses(
        [*cleared, *(transpose.access(row) for row in range(len(transpose)))]
    )
    found = ranking.search_instruction(trace, demos.PC_LOAD_TILE)
    assert found.best is found.own
    assert found.best.buffer == TILE_BUFFER
    assert found.grown is not None and found.grown.buffer == layouts.Buffer(0, 4496)


def test_search_of_a_pc_grows_over_the_half_that_another_store_of_its_line_fills():
    # float[16][32]: two stores of one source line fill the upper and the lower 1,024 bytes.
    halves = [
        Access(pc, Space.SHARED, Kind.STORE, 4, tuple(base + 128 * lane for lane in range(8)) * 4)
        for pc, start in ((0x1210, 0), (0x1220, 1024))
        for base in range(start, start + 128, 4)
    ]
    trace = Trace.from_accesses(halves, {"lines": {"0x1210": 129, "0x1220": 129}})
    found = ranking.search_instruction(trace, 0x1210)
    assert found.grown is not None and found.grown.buffer == layouts.Buffer(0, 2048)


@pytest.mark.parametrize(
    ("trace", "buffer"),
    [
        (column_reads(96, 32), layouts.Buffer(0, 3072)),
        (tile_walk(8), TILE_BUFFER),
        (column_reads(160, 32), layouts.Buffer(0, 5120)),
        (random_trace(5, (4, 8), "sm_89", rows=1000), TILE_BUFFER),
    ],
)
def test_search_predicts_the_counts_of_the_rebuilt_trace_for_every_kind_of_change(trace, buffer):
    expected = ranked_by_counting_every_row(trace, buffer)
    kinds = {type(s.change) for s in expected}
    assert kinds == {layouts.Padding, layouts.XorSwizzle, layouts.ColumnMajor}
    assert ranking.search(trace, buffer).suggestions == expected


def suggestion_with_launch(change, excessive_after, outcome_bytes, crowded_launch):
    """Return a suggestion of the transpose whose extra bytes give the launch a verdict."""
    return ranking.Suggestion(
        change, 4096, 128 + excessive_after, 3968, excessive_after, 0, 0,
        change.extra_bytes(TILE_BUFFER), crowded_launch.verdict(outcome_bytes),
    )  # fmt: skip


def test_search_without_device_facts_judges_no_launch():
    found = ranking.search(demos.transpose_trace(), TILE_BUFFER).suggestions
    assert all(item.launch is None and item.keeps_launch for item in found)


def test_search_gives_each_change_what_it_does_to_the_launch(crowded_transpose):
    found = {
        item.change: item for item in ranking.search(crowded_transpose, TILE_BUFFER).suggestions
    }
    swizzle, padding = found[layouts.XorSwizzle(5, 2, 5)], found[layouts.Padding(128, 4)]
    assert swizzle.launch is not None and padding.launch is not None
    assert swizzle.launch.outcome is launch_limits.Outcome.SAME_LAUNCH and swizzle.keeps_launch
    assert padding.launch.outcome is launch_limits.Outcome.FEWER_BLOCKS
    assert (padding.launch.blocks_before.blocks, padding.launch.blocks_after.blocks) == (6, 5)
    assert not padding.keeps_launch


def test_launch_check_is_exact_with_the_resources_that_lanescope_time_measured(crowded_transpose):
    resources = [{"block": [32, 8, 1], "static_shared_bytes": 16_000, "dynamic_shared_bytes": 512}]
    check = ranking.launch_check(crowded_transpose, resources)
    assert check is not None
    assert check.shared == launch_limits.BlockShared(16_512, lower_bound=False)
    lower = ranking.launch_check(crowded_transpose)
    assert lower is not None and lower.shared.lower_bound


def test_launch_check_needs_the_block_size_and_the_device_facts(crowded_transpose):
    without_block = {
        key: value for key, value in crowded_transpose.metadata.items() if key != "block"
    }
    assert ranking.launch_check(Trace.from_accesses([], without_block)) is None
    assert ranking.launch_check(demos.transpose_trace()) is None


def test_among_equal_counts_a_change_that_keeps_the_launch_ranks_before_one_that_lowers_it(
    crowded_transpose,
):
    check = ranking.launch_check(crowded_transpose)
    assert check is not None
    over = suggestion_with_launch(layouts.Padding(128, 4), 0, 40_000, check)
    fewer = suggestion_with_launch(layouts.Padding(256, 4), 0, 128, check)
    kept = suggestion_with_launch(layouts.Padding(512, 4), 0, 0, check)
    ranked = sorted([over, fewer, kept], key=ranking.suggestion_sort_key)
    assert [item.launch.outcome for item in ranked if item.launch] == [
        launch_limits.Outcome.SAME_LAUNCH,
        launch_limits.Outcome.FEWER_BLOCKS,
        launch_limits.Outcome.OVER_LIMIT,
    ]


def test_a_change_that_removes_more_excess_ranks_first_whatever_it_does_to_the_launch(
    crowded_transpose,
):
    check = ranking.launch_check(crowded_transpose)
    assert check is not None
    padding = suggestion_with_launch(layouts.Padding(128, 4), 0, 128, check)
    swizzle = suggestion_with_launch(layouts.XorSwizzle(4, 3, 4), 128, 0, check)
    assert sorted([swizzle, padding], key=ranking.suggestion_sort_key) == [padding, swizzle]


def test_a_search_cache_ranks_each_buffer_once_per_trace(monkeypatch):
    ranked = []
    search = ranking._search
    monkeypatch.setattr(ranking, "_search", lambda *args: ranked.append(args[1]) or search(*args))
    cache = ranking.SearchCache()
    trace = demos.transpose_trace()
    first = ranking.search_instruction(trace, demos.PC_LOAD_TILE, searches=cache)
    again = ranking.search_instruction(trace, demos.PC_STORE_TILE, searches=cache)
    assert again.best is first.best
    assert ranked == [TILE_BUFFER]
    ranking.search(demos.transpose_trace(), TILE_BUFFER, searches=cache)
    assert ranked == [TILE_BUFFER, TILE_BUFFER]


def test_a_search_cache_keeps_the_failure_of_a_buffer():
    cache = ranking.SearchCache()
    trace = demos.transpose_trace()
    for _ in range(2):
        with pytest.raises(ValueError, match="cross the edge of the buffer"):
            ranking.search(trace, layouts.Buffer(2, 1024), searches=cache)


def test_a_search_with_a_cache_ranks_as_one_without(crowded_transpose):
    cached = ranking.search(crowded_transpose, TILE_BUFFER, searches=ranking.SearchCache())
    assert cached == ranking.search(crowded_transpose, TILE_BUFFER)


def test_the_stacked_counts_of_many_changes_match_one_count_per_change(monkeypatch):
    trace = demos.matmul_tile_trace()
    buffer = layouts.Buffer(0, 8192)
    expected = ranking.search(trace, buffer).suggestions
    monkeypatch.setattr(ranking, "STACKED_ROWS", 1)
    assert ranking.search(trace, buffer).suggestions == expected


def fewest_by_counting_every_change(trace, buffer, rows):
    """Return the lowest excess of the rows under any candidate change, counting each in full."""
    accesses = trace.select(rows)
    fewest = sum(c.excessive for c in counters.count_instructions(accesses))
    for change in ranking.layout_candidates(buffer, int(accesses.width.max())):
        try:
            moved = layouts.apply_layout_change(accesses, buffer, change)
        except ValueError:
            continue
        fewest = min(fewest, sum(c.excessive for c in counters.count_instructions(moved)))
    return fewest


def test_search_counts_every_change_on_an_instruction_that_follows_the_input(value_driven):
    trace = value_driven()
    buffer = layouts.buffer_choices(trace, 0x110)[-1]
    result = ranking.search(trace, buffer)
    assert not result.ranks_dependent
    before, fewest, change = result.fewest_dependent({0x110})
    assert before == 163
    assert fewest == fewest_by_counting_every_change(trace, buffer, trace.pc == 0x110)
    assert change is not None and fewest * 10 < before * 9


def test_search_from_an_instruction_that_follows_the_input_ranks_on_the_recorded_values(
    value_driven,
):
    trace = value_driven()
    best = ranking.search_instruction(trace, 0x110).best
    on_buffer = layouts.lanes_inside(trace, best.buffer).any(axis=1)
    assert best.ranks_dependent
    first = best.suggestions[0]
    assert first.excessive_before == 992 + 163
    assert first.excessive_after == fewest_by_counting_every_change(trace, best.buffer, on_buffer)


def test_search_of_a_tree_walk_counts_the_warps_whose_excess_a_change_lowers(tree_reads):
    best = ranking.search_instruction(tree_reads, 0x100).best
    first = best.suggestions[0]
    assert best.ranks_dependent
    assert first.excessive_after * 5 < first.excessive_before
    assert first.warps == ranking.WarpSpread(16, 16)


def test_a_search_on_a_sample_of_the_rows_gives_exact_counts_of_the_changes_it_lists(
    tree_reads, monkeypatch
):
    full = ranking.search_instruction(tree_reads, 0x100).best
    monkeypatch.setattr(ranking, "EXACT_VALUE_ROWS", 16)
    monkeypatch.setattr(ranking, "SAMPLE_ROWS", 48)
    sampled = ranking.search_instruction(tree_reads, 0x100).best
    assert sampled.suggestions[0] == full.suggestions[0]
    rows = tree_reads.select(layouts.lanes_inside(tree_reads, sampled.buffer).any(axis=1))
    for item in sampled.suggestions:
        moved = layouts.apply_layout_change(rows, sampled.buffer, item.change)
        assert item.excessive_after == sum(c.excessive for c in counters.count_instructions(moved))


def test_launch_check_judges_a_dynamic_buffer_past_48_kb_by_the_limit_that_the_kernel_set(
    rtx_5070_launch,
):
    trace = rtx_5070_launch(demos.transpose_trace(), 0, block=(128, 1, 1))
    trace = dataclasses.replace(
        trace, metadata=trace.metadata | {"max_dynamic_shared_bytes": 101376}
    )
    measured = {"block": [128, 1, 1], "static_shared_bytes": 0, "dynamic_shared_bytes": 48000}
    check = ranking.launch_check(trace, [measured | {"registers": 32}])
    assert check is not None
    verdict = check.verdict(2048, layouts.Buffer(1024, 4096))
    assert verdict.outcome is launch_limits.Outcome.FITS
    assert check.verdict(2048).outcome is launch_limits.Outcome.FITS


def test_launch_check_tells_a_static_buffer_from_a_dynamic_one(rtx_5070_launch):
    trace = rtx_5070_launch(demos.transpose_trace(), 48000, block=(128, 1, 1))
    trace = dataclasses.replace(trace, metadata=trace.metadata | {"max_dynamic_shared_bytes": 1152})
    check = ranking.launch_check(trace)
    assert check is not None
    assert check.verdict(2048, layouts.Buffer(1024, 4096)).sentence.startswith(
        "Shared memory per block grows from at least 48,000 to at least 50,048 bytes, which "
        "passes the 48 KB that the static arrays"
    )


def test_the_counts_of_a_padding_cover_the_copy_above_the_buffer_that_it_moves(
    tile_with_a_copy_above,
):
    trace = tile_with_a_copy_above()
    buffer = layouts.Buffer(1024, 36 * 128)
    found = ranking.search(trace, buffer)
    padding = next(item for item in found.suggestions if item.change == layouts.Padding(128, 4))
    moved = counters.count_instructions(layouts.apply_layout_change(trace, buffer, padding.change))
    assert padding.excessive_after == sum(
        item.excessive for item in moved if item.space is Space.SHARED
    )
    assert padding.excessive_sectors_after - padding.excessive_sectors_before == sum(
        item.excessive for item in moved if item.space is Space.GLOBAL
    )
    assert padding.excessive_after == 32
    assert found.counts_above
    assert found.suggestions[0].change == layouts.XorSwizzle(5, 2, 5)
    places = [item.change for item in found.suggestions]
    assert places.index(layouts.XorSwizzle(4, 3, 4)) < places.index(padding.change)


def test_a_search_leaves_the_counts_of_arrays_above_alone_when_no_change_alters_them(
    tile_with_a_copy_above,
):
    trace = tile_with_a_copy_above(rows=32)
    found = ranking.search(trace, layouts.Buffer(1024, 32 * 128))
    assert found.suggestions[0].excessive_before == 992
    assert found.suggestions[0].excessive_sectors_before == 0


MASK_COLUMNS = layouts.ColumnMajor(64, 4, 256)


def test_search_keeps_the_storage_order_of_the_loops_that_clear_a_transposed_bin_mask(
    coarse_bin_mask,
):
    buffer = layouts.Buffer(0x400, 16384)
    moved = layouts.compare_layout_counters(coarse_bin_mask, buffer, MASK_COLUMNS)
    assert sum(item.after.excessive for item in moved) == 19200
    found = ranking.search_instruction(coarse_bin_mask, 0x5920).best
    assert found.buffer == buffer
    columns = next(item for item in found.suggestions if item.change == MASK_COLUMNS)
    assert columns.kept_pcs == (0x930, 0x1110)
    assert (columns.excessive_before, columns.excessive_after) == (3840, 0)
    assert (columns.wavefronts_after, columns.extra_bytes) == (1280 + 256, 0)
    kept = layouts.compare_layout_counters(
        coarse_bin_mask, buffer, MASK_COLUMNS, kept_pcs=columns.kept_pcs
    )
    assert sum(item.after.achieved for item in kept) == columns.wavefronts_after


def test_among_equal_counts_a_change_that_keeps_stores_in_place_ranks_last(coarse_bin_mask):
    found = ranking.search_instruction(coarse_bin_mask, 0x5920).best.suggestions
    free = [bool(item.kept_pcs) for item in found if item.excessive_after == 0]
    assert free == sorted(free)
    assert set(free) == {False, True}


def test_search_keeps_stores_in_place_only_where_the_moved_stores_conflict(coarse_bin_mask):
    found = ranking.search_instruction(coarse_bin_mask, 0x5920).best.suggestions
    moved = {item.change: item.excessive_after for item in found if not item.kept_pcs}
    kept = [item for item in found if item.kept_pcs]
    assert not any(isinstance(item.change, layouts.Padding) for item in kept)
    assert all(item.excessive_after < moved.get(item.change, 3840) for item in kept)


def test_search_keeps_no_store_that_alone_fills_the_buffer():
    found = ranking.search(demos.transpose_trace(), TILE_BUFFER).suggestions
    assert not any(item.kept_pcs for item in found)
