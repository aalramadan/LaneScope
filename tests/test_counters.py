import random

import numpy as np
import pytest

from lanescope import demos
from lanescope.model import counters, equal_rows
from lanescope.model.counters import count_instructions, count_row, instruction_key, worst_first
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace


def by_pc(counters):
    return {counter.pc: counter for counter in counters}


def test_column_reads_of_the_transpose_sum_31_excess_wavefronts_per_request():
    counters = by_pc(count_instructions(demos.transpose_trace()))
    column_reads = counters[demos.PC_LOAD_TILE]
    assert column_reads.requests == 128
    assert (column_reads.achieved, column_reads.ideal) == (4096, 128)
    assert (column_reads.excessive, column_reads.conflicts) == (3968, 3968)
    assert column_reads.unit == "wavefronts"


def test_row_writes_of_the_transpose_have_no_excess():
    row_writes = by_pc(count_instructions(demos.transpose_trace()))[demos.PC_STORE_TILE]
    assert (row_writes.achieved, row_writes.excessive) == (128, 0)


def test_coalesced_global_accesses_count_four_sectors_per_request():
    loads = by_pc(count_instructions(demos.transpose_trace()))[demos.PC_LOAD_INPUT]
    assert (loads.unit, loads.achieved, loads.ideal, loads.excessive) == ("sectors", 512, 512, 0)


def test_worst_row_is_the_access_with_the_largest_excess():
    accesses = [
        Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(4 * lane for lane in range(WARP_SIZE))),
        Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(WARP_SIZE))),
        Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(8 * lane for lane in range(WARP_SIZE))),
    ]
    (counter,) = count_instructions(Trace.from_accesses(accesses))
    assert counter.worst_row == 1
    assert counter.achieved == 1 + 32 + 2


def test_one_pc_in_two_spaces_gives_two_counters():
    addresses = tuple(4 * lane for lane in range(WARP_SIZE))
    accesses = [
        Access(0x40, Space.SHARED, Kind.STORE, 4, addresses),
        Access(0x40, Space.GLOBAL, Kind.STORE, 4, addresses),
    ]
    counters = count_instructions(Trace.from_accesses(accesses))
    assert [(counter.pc, counter.space) for counter in counters] == [
        (0x40, Space.SHARED),
        (0x40, Space.GLOBAL),
    ]


def test_empty_trace_has_no_counters():
    assert count_instructions(Trace.from_accesses([])) == []


def test_instruction_excess_adds_the_excess_of_each_access():
    paired = tuple(16 * (lane // 2) for lane in range(WARP_SIZE))
    conflicting = [16 * lane for lane in range(WARP_SIZE)]
    conflicting[1], conflicting[2] = 128, 256
    accesses = [
        Access(0x10, Space.SHARED, Kind.LOAD, 16, paired),
        Access(0x10, Space.SHARED, Kind.LOAD, 16, tuple(conflicting)),
    ]
    (counter,) = count_instructions(Trace.from_accesses(accesses))
    assert (counter.achieved, counter.ideal, counter.excessive) == (8, 6, 2)
    assert counter.worst_row == 1


def test_global_broadcast_does_not_hide_the_excess_of_a_column_access():
    accesses = [
        Access(0x20, Space.GLOBAL, Kind.LOAD, 4, (4096,) * WARP_SIZE),
        Access(0x20, Space.GLOBAL, Kind.LOAD, 4, tuple(4096 * lane for lane in range(WARP_SIZE))),
    ]
    (counter,) = count_instructions(Trace.from_accesses(accesses))
    assert counter.excessive == 28


def test_worst_first_orders_by_excess_then_pc():
    counters = worst_first(count_instructions(demos.transpose_trace()))
    assert [counter.pc for counter in counters] == [
        demos.PC_LOAD_TILE,
        demos.PC_LOAD_INPUT,
        demos.PC_STORE_TILE,
        demos.PC_STORE_OUTPUT,
    ]


def reference_count(trace):
    totals = {}
    for row in range(len(trace)):
        achieved, ideal, excessive, conflicts = count_row(trace, row)
        total = totals.setdefault(instruction_key(trace, row), [0, 0, 0, 0, 0, row, excessive])
        total[0] += 1
        total[1] += achieved
        total[2] += ideal
        total[3] += excessive
        total[4] += conflicts
        if excessive > total[6]:
            total[5], total[6] = row, excessive
    return {key: tuple(total[:6]) for key, total in totals.items()}


def random_trace(seed):
    rng = random.Random(seed)
    accesses = []
    for _ in range(400):
        width = rng.choice([1, 2, 4, 8, 16])
        space = rng.choice([Space.SHARED, Space.GLOBAL])
        base = 0 if space == Space.SHARED else rng.choice([0x7F00_0000_0000, 0x7F00_0000_1080])
        stride = rng.choice([1, 2, 4, 32]) * width
        addresses = [
            base + (stride * lane if rng.random() < 0.8 else width * rng.randrange(64))
            if rng.random() < 0.9
            else None
            for lane in range(WARP_SIZE)
        ]
        if all(a is None for a in addresses):
            addresses[0] = base
        pc = rng.choice([0x10, 0x20, 0x30])
        accesses.append(
            Access(pc, space, rng.choice([Kind.LOAD, Kind.STORE]), width, tuple(addresses))
        )
    return Trace.from_accesses(accesses)


def test_counting_distinct_rows_once_gives_the_counts_of_a_row_by_row_sum():
    for seed in range(5):
        trace = random_trace(seed)
        found = {
            (c.pc, int(c.space), int(c.kind), c.width): (
                c.requests,
                c.achieved,
                c.ideal,
                c.excessive,
                c.conflicts,
                c.worst_row,
            )
            for c in count_instructions(trace)
        }
        assert found == reference_count(trace)


def test_count_keeps_two_copies_apart_when_only_their_global_addresses_differ():
    pc, rows = 0x40, tuple(16 * lane for lane in range(WARP_SIZE))
    together = tuple(16 * lane for lane in range(WARP_SIZE))
    apart = tuple(32 * lane for lane in range(WARP_SIZE))
    accesses = [
        Access(pc, Space.GLOBAL, Kind.LOAD, 16, together, warp=0),
        Access(pc, Space.SHARED, Kind.STORE, 16, rows, warp=0),
        Access(pc, Space.GLOBAL, Kind.LOAD, 16, apart, warp=1),
        Access(pc, Space.SHARED, Kind.STORE, 16, rows, warp=1),
    ]
    trace = Trace.from_accesses(accesses, {"opcodes": {"0x40": "LDGSTS.E.BYPASS.128"}})
    found = {
        counter.space: (counter.achieved, counter.ideal) for counter in count_instructions(trace)
    }
    assert found[Space.SHARED] == (4 + 32, 8)
    assert found[Space.GLOBAL] == (16 + 32, 32)


def test_distinct_rows_stay_exact_when_every_row_hash_collides(monkeypatch):
    trace = random_trace(0)
    expected = counters.distinct_rows(trace)
    monkeypatch.setattr(equal_rows, "row_hashes", lambda keys: np.zeros(len(keys), np.uint64))
    found = counters.distinct_rows(trace)
    assert all(np.array_equal(a, b) for a, b in zip(found, expected, strict=True))
    assert len(found[0]) > 1


def test_count_gives_the_counters_of_a_row_by_row_sum_on_every_gallery_trace():
    for name, trace in demos.gallery_traces().items():
        expected = {}
        for row in range(len(trace)):
            achieved, ideal, excessive, conflicts = count_row(trace, row)
            total = expected.setdefault(instruction_key(trace, row), [0, 0, 0, 0, 0, row, set()])
            for column, value in enumerate((1, achieved, ideal, excessive, conflicts)):
                total[column] += value
            if excessive > max(total[6], default=-1):
                total[5] = row
            total[6].add(excessive)
        found = {
            (c.pc, int(c.space), int(c.kind), c.width): (
                c.requests,
                c.achieved,
                c.ideal,
                c.excessive,
                c.conflicts,
                c.worst_row,
                c.fewest,
                c.most,
                c.levels,
            )
            for c in count_instructions(trace)
        }
        assert found == {
            key: (*total[:6], min(total[6]), max(total[6]), len(total[6]))
            for key, total in expected.items()
        }, name
        assert list(found) == sorted(found)


@pytest.mark.parametrize(
    ("kind", "width", "lacking"),
    [
        (Kind.LOAD, 4, False),
        (Kind.LOAD, 8, False),
        (Kind.LOAD, 16, True),
        (Kind.STORE, 4, True),
        (Kind.ATOMIC, 4, True),
    ],
)
def test_a_trace_without_its_listing_lacks_opcode_rules_only_where_an_opcode_changes_a_count(
    kind, width, lacking
):
    rows = tuple(width * lane for lane in range(WARP_SIZE))
    trace = Trace.from_accesses([Access(0x40, Space.SHARED, kind, width, rows)], {"listing": False})
    assert counters.lacks_opcode_rules(trace) is lacking


@pytest.mark.parametrize(
    ("space", "metadata", "lacking"),
    [
        (Space.SHARED, {"listing": False}, True),
        (Space.SHARED, {"listing": True, "opcodes": {"0x40": "LDSM.16.M88.4"}}, False),
        (Space.SHARED, {}, False),
        (Space.GLOBAL, {"listing": False}, False),
    ],
)
def test_a_trace_without_its_listing_counts_its_shared_accesses_without_the_opcode_rules(
    space, metadata, lacking
):
    rows = tuple(16 * lane for lane in range(WARP_SIZE))
    trace = Trace.from_accesses([Access(0x40, space, Kind.LOAD, 16, rows)], metadata)
    assert counters.lacks_opcode_rules(trace) is lacking


def copy_trace(arch, opcode, reads):
    """Return the global and shared rows of one 16-byte cp.async into consecutive rows."""
    rows = tuple(16 * lane for lane in range(WARP_SIZE))
    accesses = [Access(0x40, Space.SHARED, Kind.STORE, 16, rows)]
    if reads is not None:
        accesses.insert(0, Access(0x40, Space.GLOBAL, Kind.LOAD, 16, reads))
    return Trace.from_accesses(accesses, {"arch": arch, "opcodes": {"0x40": opcode}})


def narrow_copy_trace(arch, opcode, width, reads):
    """Return one cp.async of `width` bytes into a column of a padded tile, lane by lane."""
    rows = tuple(width * 33 * lane for lane in range(WARP_SIZE))
    accesses = [Access(0x40, Space.SHARED, Kind.STORE, width, rows)]
    if reads is not None:
        accesses.insert(0, Access(0x40, Space.GLOBAL, Kind.LOAD, width, reads))
    return Trace.from_accesses(accesses, {"arch": arch, "opcodes": {"0x40": opcode}})


DATA_LANES = tuple(4096 + 16 * lane for lane in range(WARP_SIZE))
ZERO_LANE_0 = (None, *DATA_LANES[1:])


@pytest.mark.parametrize(
    ("arch", "opcode", "reads", "guessed"),
    [
        ("sm_120", "LDGSTS.E.BYPASS.128", ZERO_LANE_0, True),
        ("sm_120", "LDGSTS.E.BYPASS.LTC128B.128", ZERO_LANE_0, True),
        ("sm_120", "LDGSTS.E.BYPASS.128", None, True),
        ("sm_120", "LDGSTS.E.BYPASS.128", DATA_LANES, False),
        ("sm_120", "LDGSTS.E.128", ZERO_LANE_0, False),
        ("sm_120", "LDGSTS.E.128", None, True),
        ("sm_120", "LDGSTS.E.128", DATA_LANES, False),
        ("sm_89", "LDGSTS.E.BYPASS.128", ZERO_LANE_0, False),
        ("sm_89", "LDGSTS.E.BYPASS.128", None, False),
        ("sm_89", "LDGSTS.E.128", ZERO_LANE_0, True),
    ],
)
def test_the_counts_of_a_copy_rest_on_a_guess_where_the_rtx_5070_hides_a_zero_lane_address(
    arch, opcode, reads, guessed
):
    trace = copy_trace(arch, opcode, reads)
    found = counters.guessed_source_instructions(trace)
    shared = (0x40, int(Space.SHARED), int(Kind.STORE), 16)
    assert found == ({shared} if guessed else set())


@pytest.mark.parametrize("arch", ["sm_120", "sm_89"])
@pytest.mark.parametrize(("opcode", "width"), [("LDGSTS.E", 4), ("LDGSTS.E.64", 8)])
@pytest.mark.parametrize("zero_lanes", [(), (5, 6), tuple(range(WARP_SIZE))])
def test_the_counts_of_a_narrow_copy_rest_on_a_guess_wherever_a_lane_fills_zeros(
    arch, opcode, width, zero_lanes
):
    reads = tuple(
        None if lane in zero_lanes else 0x7F0000001000 + width * lane for lane in range(WARP_SIZE)
    )
    trace = narrow_copy_trace(arch, opcode, width, reads if len(zero_lanes) < WARP_SIZE else None)
    found = counters.guessed_source_instructions(trace)
    shared = (0x40, int(Space.SHARED), int(Kind.STORE), width)
    assert found == ({shared} if zero_lanes else set())


def test_pattern_classes_join_equal_accesses_of_one_opcode_at_any_pc():
    lanes = tuple(range(0, 128, 4))
    kinds = [(0x10, Kind.LOAD), (0x20, Kind.LOAD), (0x30, Kind.LOAD), (0x40, Kind.STORE)]
    trace = Trace.from_accesses(
        [Access(pc, Space.SHARED, kind, 4, lanes) for pc, kind in kinds],
        {"opcodes": {"0x30": "LDSM.16.M88"}, "listing": True},
    )
    first, classes = counters.pattern_classes(trace)
    assert (first.tolist(), classes.tolist()) == ([0, 2, 3], [0, 0, 1, 2])
    assert counters.row_classes(trace)[0].tolist() == [0, 1, 2, 3]
