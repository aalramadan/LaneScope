import itertools
import random

import pytest
from conftest import lane_exchange

from lanescope.fixes import layouts, ranking
from lanescope.model.counters import count_instructions
from lanescope.trace import Access, Kind, Space, Trace

EXCHANGE_LOAD = 0x20


def low_target_masks(gate_qubits):
    """Return the masks of the gate qubits with one or more among the five lane bits."""
    return [
        sum(1 << bit for bit in bits)
        for bits in itertools.combinations(range(5 + gate_qubits), gate_qubits)
        if min(bits) < 5
    ]


@pytest.mark.parametrize("gate_qubits", [1, 2, 3, 4])
def test_the_best_fix_of_a_lane_exchange_leaves_no_conflict_for_any_low_target(gate_qubits):
    masks = low_target_masks(gate_qubits)
    conflicting = 0
    for mask in masks:
        trace = lane_exchange(gate_qubits, mask)
        found = ranking.search_instruction(trace, EXCHANGE_LOAD).best
        conflicting += found.excessive_before > 0
        if found.excessive_before:
            best = found.suggestions[0]
            assert best.excessive_after == 0, bin(mask)
            # A new trace with the moved addresses gives the same count.
            changed = layouts.apply_layout_change(trace, found.buffer, best.change)
            assert sum(counter.excessive for counter in count_instructions(changed)) == 0
    assert conflicting > len(masks) // 2


def test_the_fix_of_a_lane_exchange_drops_the_unused_column():
    found = ranking.search_instruction(lane_exchange(3, 0b10110), EXCHANGE_LOAD).best
    assert found.buffer == layouts.Buffer(0x600, 1148)
    change = found.suggestions[0].change
    assert isinstance(change, layouts.LineXor)
    assert (change.row_bytes, change.rows, change.columns, change.by_columns) == (36, 32, 8, True)


def test_a_column_that_only_input_dependent_accesses_use_is_never_left_out():
    rng = random.Random(3)
    exchange = lane_exchange(3, 0b10110)
    fixed = [
        Access(int(exchange.pc[row]), Space.SHARED, Kind(int(exchange.kind[row])), 4,
               exchange.lane_addresses(row), warp=warp)
        for warp in range(8)
        for row in range(len(exchange))
    ]  # fmt: skip
    spread = [
        Access(0x50, Space.SHARED, Kind.LOAD, 4,
               tuple(0x600 + 4 * rng.randrange(287) for _ in range(32)), warp=warp)
        for warp in range(8)
        for _ in range(8)
    ]  # fmt: skip
    trace = Trace.from_accesses([*fixed, *spread], exchange.metadata)
    searches, buffer = ranking.SearchCache(), layouts.Buffer(0x600, 1148)
    accesses = searches.distinct_rows(trace).accesses
    follows = searches.dependent_accesses(layouts.lanes_inside(accesses, buffer).any(axis=1))
    assert set(accesses.pc[follows].tolist()) == {0x50}
    for item in searches.search(trace, buffer, ()).suggestions:
        if isinstance(item.change, layouts.LineXor):
            assert item.change.columns == item.change.row_elements


def test_a_packing_that_removes_little_more_than_a_plain_change_is_not_listed():
    rng = random.Random(2)
    rows = [
        Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(4 * rng.randrange(1024) for _ in range(32)))
        for _ in range(400)
    ]
    found = ranking.search(Trace.from_accesses(rows, {"arch": "sm_89"}), layouts.Buffer(0, 4096))
    assert found.excessive_before > 0
    assert not any(isinstance(item.change, layouts.LineXor) for item in found.suggestions)
