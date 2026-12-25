import numpy as np
import pytest

from lanescope.fixes.layouts import Buffer
from lanescope.fixes.repeated_rows import RepeatedRows
from lanescope.fixes.storage_sweeps import storage_order_stores
from lanescope.trace import Access, Kind, Space, Trace

BUFFER = Buffer(0x40, 2048)
STEPS = range(0, 512, 64)
WRITER = Access(0x90, Space.SHARED, Kind.ATOMIC, 4, (0x40,) + (None,) * 31)


def clear(pcs=(0x10,), steps=STEPS, block=0, kind=Kind.STORE):
    """Return a loop of two warps that writes 512 words, with one store per PC in each step."""
    return [
        Access(
            pcs[number % len(pcs)],
            Space.SHARED,
            kind,
            4,
            tuple(BUFFER.start + 4 * (first + 32 * warp + lane) for lane in range(32)),
            block,
            warp,
        )
        for warp in range(2)
        for number, first in enumerate(steps)
    ]


def found_stores(accesses, loads=(), **metadata):
    rows = RepeatedRows.of_trace(Trace.from_accesses(accesses, metadata))
    return storage_order_stores(rows, BUFFER, np.ones(len(rows.accesses), dtype=bool), loads)


def test_a_loop_that_writes_the_whole_buffer_in_storage_order_is_found():
    assert found_stores([*clear(), WRITER]) == (0x10,)


def test_a_loop_may_sweep_the_buffer_a_different_number_of_times_in_each_block():
    assert found_stores([*clear(), *clear(block=1), *clear(block=1), WRITER]) == (0x10,)


def test_the_unrolled_stores_of_one_line_count_as_one_loop():
    pcs = (0x10, 0x20, 0x30, 0x40)
    lines = {f"{pc:#x}": 7 for pc in pcs}
    assert found_stores([*clear(pcs), WRITER], lines=lines) == pcs
    assert found_stores([*clear(pcs), WRITER]) == ()


def test_two_loops_that_each_sweep_the_buffer_count_as_writers_of_one_another():
    assert found_stores([*clear(), *clear((0x20,))]) == (0x10, 0x20)


@pytest.mark.parametrize(
    "accesses",
    [
        [*clear(steps=STEPS[::-1]), WRITER],
        [*clear(steps=STEPS[:-1]), WRITER],
        [*clear(steps=STEPS[1:]), WRITER],
        [*clear(), *clear(steps=STEPS[:4]), WRITER],
        [*clear(), *clear(block=1, steps=STEPS[:4]), WRITER],
        [*clear(kind=Kind.ATOMIC), WRITER],
        clear(),
    ],
    ids=["descending", "short", "late", "uneven", "one block short", "atomic", "only writer"],
)
def test_other_stores_are_no_sweep(accesses):
    assert found_stores(accesses) == ()


def test_stores_that_run_down_the_columns_are_no_sweep():
    columns = [
        Access(
            0x10,
            Space.SHARED,
            Kind.STORE,
            4,
            tuple(BUFFER.start + 64 * lane + 4 * column for lane in range(32)),
        )
        for column in range(16)
    ]
    assert found_stores([*columns, WRITER]) == ()


def test_a_line_that_also_loads_copies_data_and_is_no_sweep():
    lines = {"0x8": 3, "0x10": 3}
    assert found_stores([*clear(), WRITER], loads=[0x8], lines=lines) == ()
    assert found_stores([*clear(), WRITER], loads=[0x8], lines=lines | {"0x8": 2}) == (0x10,)


def test_a_cp_async_is_no_sweep():
    opcodes = {"0x10": "LDGSTS.E.LTC128B"}
    assert found_stores([*clear(), WRITER], opcodes=opcodes, listing=True) == ()
