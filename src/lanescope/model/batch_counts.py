import copy
import dataclasses
import functools
from collections.abc import Callable

import numpy as np

from lanescope.model import async_copy, shared_memory
from lanescope.model.equal_rows import key_classes
from lanescope.model.global_memory import SECTOR_BYTES
from lanescope.model.shared_memory import BANKS, WAVEFRONT_BYTES, WORD_BYTES
from lanescope.trace import WARP_SIZE, WIDTHS, Kind, Space, Trace

_NO_WORD = np.uint64(np.iinfo(np.uint64).max)
# Rows counted in one NumPy pass, which bounds the memory of the word arrays of 16-byte rows.
_CHUNK_ROWS = 4096
# The lanes that one bank phase serves: the whole warp, half-warps for 8 bytes, and quarters
# for 16 bytes, as the groups of a shared store, atomic, or narrow load in shared_memory.
_GROUP_LANES = {width: len(groups[0]) for width, groups in shared_memory._GROUPS.items()}
# The lanes of each span inside which a load of 8 or 16 bytes merges its groups into one.
_SPAN_LANES = {width: len(spans[0]) for width, spans in shared_memory._MERGE_SPANS.items()}
_MATRIX_LANES = len(shared_memory._QUARTERS[0])
_BYPASS = "BYPASS"
_LANES = np.arange(WARP_SIZE)
_FIRST_HALF = np.array(shared_memory._HALVES[0])
_SECOND_HALF = np.array(shared_memory._HALVES[1])
_LANES_PER_BLOCK = len(shared_memory._FOURS[0])
_FIRST_HALF_BLOCKS = len(shared_memory._HALVES[0]) // _LANES_PER_BLOCK
# The most phases of one row: the quarters of a 16-byte access or the matrices of an ldmatrix.
_MOST_GROUPS = WARP_SIZE // _MATRIX_LANES
# Copy rows compare every two lanes, which takes 32 times the memory of the row.
_COPY_CHUNK_ROWS = 1024
_LANE_NUMBERS = _LANES.astype(np.uint64)
# _EARLIER[i, j] tells whether lane j comes before lane i.
_EARLIER = _LANES[None, :] < _LANES[:, None]
_EIGHT = async_copy.GROUP_LANES
# The lanes of the eight of each lane from the nearest, the later one first on a tie, as
# shared_memory._nearest_reader picks a lane with data.
_NEAREST_IN_EIGHT = np.array(
    [
        sorted(
            range(lane // _EIGHT * _EIGHT, lane // _EIGHT * _EIGHT + _EIGHT),
            key=lambda other, lane=lane: (abs(other - lane), other < lane),
        )
        for lane in _LANES.tolist()
    ]
)
# Bit k of _SECTOR_MAP_BITS[s, t] tells whether sector map k of async_copy takes sector s to t.
_SECTOR_MAP_BITS = np.array(
    [
        [
            sum(1 << k for k, mapping in enumerate(async_copy.SECTOR_MAPS) if mapping[s] == t)
            for t in range(async_copy.SECTORS)
        ]
        for s in range(async_copy.SECTORS)
    ],
    dtype=np.uint8,
)


# The arrays of RowShapes that the counts of shared rows read.
_ROW_ARRAYS = (
    "active", "width", "codes", "bypass", "swap", "increment", "spin", "matrices", "atomic",
    "distinct", "loads", "matrix", "copies", "sources", "sourced", "writes", "sectors",
)  # fmt: skip


@dataclasses.dataclass(frozen=True)
class RowCounts:
    """Achieved, ideal, and excess counts and bank conflicts of many rows, one array each."""

    achieved: np.ndarray
    ideal: np.ndarray
    excessive: np.ndarray
    conflicts: np.ndarray


class RowShapes:
    """What the counts of some rows of a trace read besides their lane addresses.

    These are the space, kind, width, and active lanes of each row, the rule of its opcode,
    and the other side of each copy. The counts follow from them and the addresses alone,
    therefore one RowShapes counts its rows under many layouts.
    """

    def __init__(self, trace: Trace, rows: np.ndarray | None = None) -> None:
        picked = np.arange(len(trace)) if rows is None else np.asarray(rows, dtype=np.intp)
        self.addresses = trace.addr[picked]
        self.active = trace.active()[picked]
        self.width = trace.width[picked]
        self.arch = str(trace.metadata.get("arch", ""))
        opcodes = _row_opcodes(trace, picked)
        self.opcode_names, codes = np.unique(np.array(opcodes, dtype=str), return_inverse=True)
        self.codes = codes.reshape(-1)
        names = self.opcode_names.tolist()

        def flags(test: Callable[[str], bool]) -> np.ndarray:
            return np.array([test(name) for name in names], dtype=bool)[self.codes]

        matrix = flags(lambda code: _opcode_base(code) in shared_memory._MATRIX_OPCODES)
        atomic_code = flags(lambda code: _opcode_base(code) == shared_memory._ATOMIC_OPCODE)
        copy_code = flags(lambda code: _opcode_base(code) == shared_memory._ASYNC_COPY_OPCODE)
        self.bypass = flags(lambda code: _BYPASS in code)
        self.zero_fill = flags(lambda code: shared_memory._ZERO_FILL_SUFFIX in code)
        self.swap = flags(lambda code: shared_memory._SWAP_SUFFIX in code)
        self.increment = flags(lambda code: shared_memory._INCREMENT_SUFFIX in code)
        self.spin = flags(lambda code: shared_memory._SPIN_SUFFIX in code)
        self.matrices = np.select(
            [flags(lambda code: code.endswith(".4")), flags(lambda code: code.endswith(".2"))],
            [4, 2],
            1,
        )
        space, kind = trace.space[picked], trace.kind[picked]
        shared = space == Space.SHARED
        self.atomic = shared & ~matrix & ((kind == Kind.ATOMIC) | atomic_code)
        merging = np.isin(self.width, list(shared_memory._MERGE_SPANS)) & (kind == Kind.LOAD)
        stores = copy_code & (kind == Kind.STORE)
        self.distinct = shared & ~matrix & ~self.atomic & ~stores & ~merging
        self.loads = shared & ~matrix & ~self.atomic & merging
        self.matrix = shared & matrix
        self.copies = shared & ~matrix & ~self.atomic & stores
        self.sources, self.sourced = _lane_columns(trace.copy_sources, picked)
        self.copy_rows = shared & np.isin(picked, list(trace.copy_sources))
        self.destinations, self.destined = _lane_columns(trace.copy_destinations, picked)
        # Only the global side of a 16-byte cp.async that bypasses L1 counts from its writes.
        self.writes = (
            ~shared
            & self.bypass
            & (self.width == async_copy.ROW_BYTES)
            & np.isin(picked, list(trace.copy_destinations))
        )
        self.sectors = ~shared & ~self.writes
        # The shared row of each global row of a copy among the picked rows, else -1.
        self.partners = np.full(picked.size, -1, dtype=np.intp)
        copy_rows = np.flatnonzero(self.copy_rows)
        place = dict(zip(picked[copy_rows].tolist(), copy_rows.tolist(), strict=True))
        partners = trace.copy_partners
        for index in np.flatnonzero(self.writes).tolist():
            self.partners[index] = place.get(partners.get(int(picked[index]), -1), -1)
        self._repeats: dict[int, RowShapes] = {}

    def __len__(self) -> int:
        return len(self.width)

    def counts(self, addresses: np.ndarray | None = None) -> RowCounts:
        """Return the counts of the rows at their recorded addresses or at the ones given.

        The addresses given may hold several layouts of the rows one after another, the
        rows of each layout in their order. Each of several layouts must keep apart the lanes
        that the recorded addresses keep apart, as every layout change does.
        """
        if addresses is None:
            return self._count(self.addresses)
        times = len(addresses) // max(len(self), 1)
        if times > 1 and self._counts_by_pattern:
            return self._count_patterns(addresses, times)
        return self._repeated(times)._count(addresses)

    def copy_read_excess(self, addresses: np.ndarray | None = None) -> np.ndarray:
        """Return the excess sectors of the global reads of each cp.async that writes a shared row.

        Every other row gets zero, as global_memory.copy_reads gives it no reads. The
        addresses are those that counts takes.
        """
        if addresses is not None:
            return self._repeated(len(addresses) // max(len(self), 1))._read_excess(addresses)
        return self._read_excess(self.addresses)

    @functools.cached_property
    def _counts_by_pattern(self) -> bool:
        """Return whether every row counts from the banks of its lanes and their equalities.

        A turn of all banks alike then keeps the counts. The compare-and-swaps of spin loops
        count lines, 16-byte copies that bypass L1 count rows, and narrow lanes share words.
        """
        copies = self.copies & self.bypass & (self.width == async_copy.ROW_BYTES)
        plain = (self.distinct | self.loads | self.matrix | self.atomic | self.copies) & ~self.spin
        return bool((plain & ~copies & (self.width >= WORD_BYTES)).all())

    @functools.cached_property
    def _pattern_rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a class per row of equal rules, copies, and equal lanes, with its first lane.

        The third array holds a byte of ones for each active lane.
        """
        lead = self.active.argmax(axis=1)
        same = np.where(self.active, self.addresses, _NO_WORD)
        order = np.argsort(same, axis=1)
        ordered = np.take_along_axis(same, order, axis=1)
        steps = np.zeros(order.shape, dtype=np.uint64)
        steps[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
        # The rank of each address among the distinct ones of its row marks the equal lanes.
        equal = np.empty_like(steps)
        np.put_along_axis(equal, order, np.cumsum(steps, axis=1, dtype=np.uint64), axis=1)
        shared = self.copies[:, None]
        columns = [self.codes, self.width, self.loads, self.atomic, self.copies]
        keys = np.column_stack(
            [
                *(column.astype(np.uint64) for column in columns),
                self.active.astype(np.uint64),
                equal,
                np.where(shared, self.sources, np.uint64(0)),
                (shared & self.sourced).astype(np.uint64),
            ]
        )
        ones = np.where(self.active, 0xFF, 0).astype(np.uint8)
        return key_classes(keys)[1], lead, ones

    def _count_patterns(self, addresses: np.ndarray, times: int) -> RowCounts:
        """Return the counts of several layouts of the rows, each distinct pattern counted once."""
        classes, lead, ones = self._pattern_rows
        first = addresses[np.arange(len(addresses)), np.tile(lead, times)]
        banks = ((addresses - first[:, None]) // np.uint64(WORD_BYTES)).astype(np.uint8)
        banks &= np.tile(ones, (times, 1)) & np.uint8(BANKS - 1)
        # The banks of 32 lanes, a byte each, fill four words of the key.
        keys = np.column_stack([np.tile(classes, times).astype(np.uint64), banks.view(np.uint64)])
        distinct, inverse = key_classes(keys)
        counted = self._taken(distinct % len(self))._count(addresses[distinct])
        return RowCounts(
            counted.achieved[inverse],
            counted.ideal[inverse],
            counted.excessive[inverse],
            counted.conflicts[inverse],
        )

    def _taken(self, rows: np.ndarray) -> "RowShapes":
        """Return the shapes of these rows, none of which pairs with another row."""
        taken = copy.copy(self)
        for name in _ROW_ARRAYS:
            setattr(taken, name, getattr(self, name)[rows])
        return taken

    @functools.cached_property
    def reads_follow_writes(self) -> bool:
        """Return whether copy_read_excess depends on the shared addresses of some copy."""
        return bool((self.copy_rows & self.bypass & (self.width == async_copy.ROW_BYTES)).any())

    @functools.cached_property
    def counts_by_banks(self) -> bool:
        """Return whether bank_counts counts every row.

        That holds for plain, atomic, and matrix accesses of four bytes or more on shared memory,
        but for the compare-and-swaps of spin loops, which count lines.
        """
        atomic = self.atomic & ~self.spin
        plain = (self.distinct | atomic | self.matrix) & (self.width >= WORD_BYTES)
        return bool(plain.all())

    def bank_counts(self, addresses: np.ndarray) -> RowCounts:
        """Return what counts gives for addresses that keep the lanes of a layout change apart.

        The counts then follow from the bank of the first word of each lane alone, which is
        faster. The addresses may hold several layouts of the rows one after another. Each
        must move whole accesses and keep apart the lanes that the recorded addresses keep
        apart, as every layout change does, and counts_by_banks must hold.
        """
        # The repeated shapes take the phases of these rows in place of finding them again.
        _ = self._bank_groups
        return self._repeated(len(addresses) // max(len(self), 1))._count_banks(addresses)

    def _count_banks(self, addresses: np.ndarray) -> RowCounts:
        _, _, _, needed = self._bank_groups
        lanes, cells, phases = self._bank_cells
        flat = addresses.reshape(-1)
        found = [
            cells[word]
            + ((flat[at] // np.uint64(WORD_BYTES) + np.uint64(word)) % np.uint64(BANKS)).astype(
                np.intp
            )
            for word, at in enumerate(lanes)
        ]
        count = len(self)
        passes = np.bincount(np.concatenate(found), minlength=count * phases * BANKS)
        passes = passes.reshape(count, phases, BANKS).max(axis=2)
        achieved = passes.sum(axis=1)
        ideal = np.where(
            self.atomic,
            needed,
            np.minimum(needed, np.where(self.matrix, (passes > 0).sum(axis=1), achieved)),
        )
        conflicts = np.maximum(passes - 1, 0).sum(axis=1)
        # A compare-and-swap repeats every pass, its ideal included.
        repeats = np.where(self.atomic & self.swap, 2, 1)
        achieved, ideal, conflicts = achieved * repeats, ideal * repeats, conflicts * repeats
        return RowCounts(achieved, ideal, np.maximum(achieved - ideal, 0), conflicts)

    @functools.cached_property
    def _bank_cells(self) -> tuple[list[np.ndarray], list[np.ndarray], int]:
        """Return the lanes of each word that count, the cell of their phase, and the phases."""
        groups, live, words, _ = self._bank_groups
        phases = int(groups.max(initial=0)) + 1
        cells = ((np.arange(len(self))[:, None] * phases + groups) * BANKS).reshape(-1)
        lanes = [
            np.flatnonzero(live & (word < words)[:, None])
            for word in range(int(words.max(initial=0)))
        ]
        return lanes, [cells[at] for at in lanes], phases

    @functools.cached_property
    def _bank_groups(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the phase of each lane, the lanes that count, the words of a lane, and the ideal.

        These are what _bank_counts, _atomic_counts, and _matrix_counts find. A lane that
        shares the address of another lane of its phase adds no word, except in an atomic
        other than an increment.
        """
        width = self.width.astype(np.int64)
        lanes = np.where(self.matrix, _MATRIX_LANES, phase_lanes(width))
        groups = _LANES[None, :] // lanes[:, None]
        moving = self.active & ~(
            self.matrix[:, None] & (_LANES // _MATRIX_LANES >= self.matrices[:, None])
        )
        # Idle lanes sort into a phase of their own past every real one.
        phases = np.where(moving, groups, _MOST_GROUPS)
        order = np.lexsort((self.addresses, phases), axis=-1)
        ordered = np.take_along_axis(self.addresses, order, axis=1)
        sorted_phases = np.take_along_axis(phases, order, axis=1)
        repeat = np.zeros(order.shape, dtype=bool)
        repeat[:, 1:] = (ordered[:, 1:] == ordered[:, :-1]) & (
            sorted_phases[:, 1:] == sorted_phases[:, :-1]
        )
        repeated = np.empty_like(repeat)
        np.put_along_axis(repeated, order, repeat, axis=1)
        live = moving & ~(repeated & ~(self.atomic & ~self.increment)[:, None])
        words = np.maximum(width // WORD_BYTES, 1)
        needed = -(-self.active.sum(axis=1) * width // WAVEFRONT_BYTES)
        return groups, live, words, needed

    def _repeated(self, times: int) -> "RowShapes":
        """Return these shapes repeated for `times` layouts of the rows, one after another."""
        if times == 1:
            return self
        if times not in self._repeats:
            repeated = copy.copy(self)
            # The arrays of rows repeat, and the cells of the banks follow the rows anew.
            for name, value in vars(self).items():
                if isinstance(value, np.ndarray):
                    setattr(repeated, name, _tiled(value, times))
            if "_bank_groups" in vars(self):
                groups, live, words, needed = self._bank_groups
                repeated._bank_groups = (
                    _tiled(groups, times),
                    _tiled(live, times),
                    _tiled(words, times),
                    _tiled(needed, times),
                )
            vars(repeated).pop("_bank_cells", None)
            # Each layout pairs the rows of its own copies.
            offsets = np.repeat(np.arange(times) * len(self), len(self))
            repeated.partners = np.where(repeated.partners >= 0, repeated.partners + offsets, -1)
            repeated._repeats = {}
            self._repeats[times] = repeated
        return self._repeats[times]

    def _count(self, addresses: np.ndarray) -> RowCounts:
        found = np.zeros((4, len(self)), dtype=np.int64)
        active, width = self.active, self.width
        zero_pass = shared_memory._zero_pass(self.arch)
        for positions, chunk_rows, counted in (
            (
                self.distinct,
                _CHUNK_ROWS,
                lambda at: _bank_counts(addresses[at], active[at], width[at]),
            ),
            (
                self.atomic & self.spin,
                _CHUNK_ROWS,
                lambda at: _spin_counts(addresses[at], active[at], width[at]),
            ),
            (
                self.atomic & ~self.spin,
                _CHUNK_ROWS,
                lambda at: _atomic_counts(
                    addresses[at], active[at], width[at], self.swap[at], self.increment[at]
                ),
            ),
            (
                self.sectors,
                _CHUNK_ROWS,
                lambda at: _sector_counts(addresses[at], active[at], width[at]),
            ),
            (
                self.loads,
                _CHUNK_ROWS,
                lambda at: _load_counts(addresses[at], active[at], width[at], self.arch),
            ),
            (
                self.matrix,
                _CHUNK_ROWS,
                lambda at: _matrix_counts(addresses[at], active[at], width[at], self.matrices[at]),
            ),
            (
                self.copies,
                _COPY_CHUNK_ROWS,
                lambda at: self._copy_store_counts(addresses, at, zero_pass),
            ),
            (
                self.writes,
                _COPY_CHUNK_ROWS,
                lambda at: _write_sector_counts(
                    addresses[at], active[at], *self._written(addresses, at)
                ),
            ),
        ):
            rows = np.flatnonzero(positions)
            for start in range(0, rows.size, chunk_rows):
                at = rows[start : start + chunk_rows]
                found[:, at] = counted(at)
        return RowCounts(*found)

    def _written(self, addresses: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the shared address of each lane of the global copy rows, and its presence."""
        partners = self.partners[at]
        known = partners >= 0
        place = np.where(known, partners, 0)
        lanes = np.where(known[:, None], addresses[place], self.destinations[at])
        present = np.where(known[:, None], self.active[place], self.destined[at])
        return lanes, present

    def _copy_store_counts(self, addresses: np.ndarray, at: np.ndarray, zero_pass: bool):
        """Return the counts of the shared rows of a cp.async, on the scalar model where needed."""
        lanes, active, width = addresses[at], self.active[at], self.width[at]
        sources, sourced = self.sources[at], self.sourced[at]
        found = np.zeros((4, at.size), dtype=np.int64)
        rows = (width == async_copy.ROW_BYTES) & self.bypass[at]
        through = np.flatnonzero(~rows)
        if through.size:
            found[:, through] = _through_l1_counts(
                lanes[through],
                active[through],
                width[through],
                sources[through],
                sourced[through],
                zero_pass,
            )
        bypass = np.flatnonzero(rows)
        if bypass.size:
            counts, unknown = _bypass_copy_counts(
                lanes[bypass],
                active[bypass],
                sources[bypass],
                sourced[bypass],
                self.zero_fill[at[bypass]],
                zero_pass,
            )
            found[:, bypass] = counts
            scalar = bypass[unknown]
            if scalar.size:
                found[:, scalar] = self._scalar_copy_counts(addresses, at[scalar])
        return found

    def _scalar_copy_counts(self, addresses: np.ndarray, at: np.ndarray) -> np.ndarray:
        """Return the counts of copy rows on the scalar model, once per distinct row."""
        columns = (
            self.codes[at],
            addresses[at],
            self.active[at],
            self.sources[at],
            self.sourced[at],
        )
        keys = np.column_stack([column.astype(np.uint64) for column in columns])
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        counts = np.zeros((4, first.size), dtype=np.int64)
        for index, row in enumerate(at[first].tolist()):
            lanes = _lane_tuple(addresses[row], self.active[row])
            access = shared_memory.analyze(
                lanes,
                int(self.width[row]),
                store=True,
                arch=self.arch,
                opcode=str(self.opcode_names[self.codes[row]]),
                sources=_lane_tuple(self.sources[row], self.sourced[row]),
            )
            counts[:, index] = (access.wavefronts, access.ideal, access.excessive, access.conflicts)
        return counts[:, inverse.reshape(-1)]

    def _read_excess(self, addresses: np.ndarray) -> np.ndarray:
        found = np.zeros(len(self), dtype=np.int64)
        rows = np.flatnonzero(self.copy_rows)
        for start in range(0, rows.size, _COPY_CHUNK_ROWS):
            at = rows[start : start + _COPY_CHUNK_ROWS]
            sources, sourced = self.sources[at], self.sourced[at]
            writes = (self.width[at] == async_copy.ROW_BYTES) & self.bypass[at]
            by_writes = _write_sector_counts(sources, sourced, addresses[at], self.active[at])[2]
            by_sectors = _sector_counts(sources, sourced, self.width[at])[2]
            found[at] = np.where(writes, by_writes, np.where(sourced.any(axis=1), by_sectors, 0))
        return found


def phase_lanes(width: np.ndarray) -> np.ndarray:
    """Return the lanes that one bank phase of an access of each width serves."""
    return np.array([_GROUP_LANES.get(size, 1) for size in range(max(WIDTHS) + 1)])[width]


def _tiled(rows: np.ndarray, times: int) -> np.ndarray:
    return np.tile(rows, (times,) + (1,) * (rows.ndim - 1))


def row_counts(trace: Trace, rows: np.ndarray | None = None) -> RowCounts:
    """Return what counters.count_row gives for each of the rows, or for every row of the trace.

    Every row counts in NumPy but the shared row of a 16-byte cp.async that bypasses L1 on
    an RTX 5070 whose lanes that fill zeros follow no one stride of the lanes with data,
    which goes through the scalar model once per distinct row.
    """
    return RowShapes(trace, rows).counts()


def copy_read_excess(trace: Trace) -> np.ndarray:
    """Return the excess sectors of the global reads of each cp.async that writes a shared row.

    Every other row gets zero, as global_memory.copy_reads gives it no reads.
    """
    return RowShapes(trace).copy_read_excess()


def _bank_counts(
    addresses: np.ndarray,
    active: np.ndarray,
    width: np.ndarray,
    atomic: bool = False,
    increment: bool = False,
) -> np.ndarray:
    # Phases serve each distinct word of a bank once, but a shared atomic serves every lane,
    # unless it is an increment.
    found = np.zeros((4, width.size), dtype=np.int64)
    distinct = not atomic or increment
    for size in np.unique(width).tolist():
        at = np.flatnonzero(width == size)
        passes = _bank_passes(addresses[at], active[at], size, _GROUP_LANES[size], distinct)
        achieved = passes.sum(axis=1)
        needed = -(-active[at].sum(axis=1) * size // WAVEFRONT_BYTES)
        found[0, at] = achieved
        found[1, at] = needed if atomic else np.minimum(needed, achieved)
        found[3, at] = np.maximum(passes - 1, 0).sum(axis=1)
    found[2] = np.maximum(found[0] - found[1], 0)
    return found


def _atomic_counts(
    addresses: np.ndarray,
    active: np.ndarray,
    width: np.ndarray,
    swap: np.ndarray,
    increment: np.ndarray,
) -> np.ndarray:
    # A compare-and-swap repeats every pass, its ideal included.
    found = np.zeros((4, width.size), dtype=np.int64)
    for merged in (False, True):
        at = np.flatnonzero(increment == merged)
        found[:, at] = _bank_counts(addresses[at], active[at], width[at], True, merged)
    found[[0, 1, 3]] *= np.where(swap, 2, 1)
    found[2] = np.maximum(found[0] - found[1], 0)
    return found


def _spin_counts(addresses: np.ndarray, active: np.ndarray, width: np.ndarray) -> np.ndarray:
    # Each line of the words of a group of lanes takes a wavefront in each of two passes, and
    # a 64-bit access groups its lanes by half-warp.
    found = np.zeros((4, width.size), dtype=np.int64)
    half = ((width > WORD_BYTES)[:, None] & (_LANES >= WARP_SIZE // 2)).astype(np.uint64)
    lines = addresses // np.uint64(WAVEFRONT_BYTES) * np.uint64(2) + half
    keys = np.sort(np.where(active, lines, _NO_WORD), axis=1)
    distinct = keys != _NO_WORD
    distinct[:, 1:] &= keys[:, 1:] != keys[:, :-1]
    found[0] = 2 * distinct.sum(axis=1)
    found[1] = 2 * -(-active.sum(axis=1) * width // WAVEFRONT_BYTES)
    found[2] = np.maximum(found[0] - found[1], 0)
    return found


def _bank_passes(
    addresses: np.ndarray, active: np.ndarray, width: int, group_lanes: int, distinct: bool
) -> np.ndarray:
    # Lay out the words of each lane group in a row of its own, with idle lanes as _NO_WORD,
    # then count the words of each bank and take the busiest bank of each group.
    count = len(addresses)
    groups = WARP_SIZE // group_lanes
    word_count = max(width // WORD_BYTES, 1)
    first = addresses // np.uint64(WORD_BYTES)
    lanes = first[:, :, None] + np.arange(word_count, dtype=np.uint64)
    live = np.broadcast_to(active[:, :, None], lanes.shape)
    found = np.where(live, lanes, _NO_WORD).reshape(count, groups, -1)
    if distinct:
        found.sort(axis=2)
        live = found != _NO_WORD
        live[:, :, 1:] &= found[:, :, 1:] != found[:, :, :-1]
    else:
        live = found != _NO_WORD
    banks = (found % np.uint64(BANKS)).astype(np.intp)
    cells = np.arange(count * groups, dtype=np.intp).reshape(count, groups, 1) * BANKS + banks
    degrees = np.bincount(cells[live], minlength=count * groups * BANKS)
    return degrees.reshape(count, groups, BANKS).max(axis=2)


def _matrix_counts(
    addresses: np.ndarray, active: np.ndarray, width: np.ndarray, matrices: np.ndarray
) -> np.ndarray:
    # Each group of eight lanes gives the rows of one matrix, and the lanes past the last
    # matrix move nothing but still count toward the ideal.
    found = np.zeros((4, width.size), dtype=np.int64)
    moving = active & (_LANES // _MATRIX_LANES < matrices[:, None])
    for size in np.unique(width).tolist():
        at = np.flatnonzero(width == size)
        passes = _bank_passes(addresses[at], moving[at], size, _MATRIX_LANES, True)
        achieved = passes.sum(axis=1)
        needed = -(-active[at].sum(axis=1) * size // WAVEFRONT_BYTES)
        found[0, at] = achieved
        found[1, at] = np.minimum(needed, (passes > 0).sum(axis=1))
        found[3, at] = np.maximum(passes - 1, 0).sum(axis=1)
    found[2] = np.maximum(found[0] - found[1], 0)
    return found


def _load_counts(
    addresses: np.ndarray, active: np.ndarray, width: np.ndarray, arch: str
) -> np.ndarray:
    # A span that merges serves its lanes in one wavefront. The others keep their groups.
    found = np.zeros((4, width.size), dtype=np.int64)
    full_warp = shared_memory._full_warp_merge(arch)
    for size in np.unique(width).tolist():
        at = np.flatnonzero(width == size)
        lanes, on = addresses[at], active[at]
        groups = _bank_passes(lanes, on, size, _GROUP_LANES[size], True)
        spans = _bank_passes(lanes, on, size, _SPAN_LANES[size], True)
        merged = (spans == 1) & _spans_merge(lanes, on, size, full_warp, arch)
        per_span = groups.reshape(len(at), spans.shape[1], -1)
        achieved = np.where(merged, 1, per_span.sum(axis=2)).sum(axis=1)
        conflicts = np.where(merged, 0, np.maximum(per_span - 1, 0).sum(axis=2)).sum(axis=1)
        if size == async_copy.ROW_BYTES and not full_warp:
            broadcast = _broadcast(lanes, on)
            turns = -(-on.sum(axis=1) // shared_memory._BROADCAST_LANES)
            achieved = np.where(broadcast, turns, achieved)
            conflicts = np.where(broadcast, 0, conflicts)
        needed = -(-on.sum(axis=1) * size // WAVEFRONT_BYTES)
        found[0, at] = achieved
        found[1, at] = np.minimum(needed, achieved)
        found[3, at] = conflicts
    found[2] = np.maximum(found[0] - found[1], 0)
    return found


def _spans_merge(
    addresses: np.ndarray, active: np.ndarray, width: int, full_warp: bool, arch: str
) -> np.ndarray:
    # Whether the pairing of each span lets it merge, as shared_memory._merge decides, for
    # spans whose lanes fit one wavefront.
    if full_warp:
        every = active.all(axis=1) & _pairs(addresses, active, _LANES)
        return np.repeat(every[:, None], WARP_SIZE // _SPAN_LANES[width], axis=1)
    if width != async_copy.ROW_BYTES:
        return _agrees(addresses, active, _LANES)[:, None]
    if shared_memory._one_pairing(arch):
        first = _pairs(addresses, active, _FIRST_HALF)
    else:
        blocks = _block_slots(addresses, active)[:, :_FIRST_HALF_BLOCKS]
        first = (blocks <= shared_memory._SLOT_LIMIT).all(axis=1) & _strict(addresses, active)
    first |= ~active[:, shared_memory._LAST_LANE]
    return np.column_stack([first, _agrees(addresses, active, _SECOND_HALF)])


def _matching_partners(addresses: np.ndarray, active: np.ndarray, distance: int) -> np.ndarray:
    # The active lanes whose partner at the distance is active and reads the same address.
    partner = _LANES ^ distance
    return active & active[:, partner] & (addresses == addresses[:, partner])


def _agrees(addresses: np.ndarray, active: np.ndarray, lanes: np.ndarray) -> np.ndarray:
    # An idle lane agrees with any partner.
    found = np.zeros(len(addresses), dtype=bool)
    for distance in shared_memory._PAIR_DISTANCES:
        partner = _LANES ^ distance
        agree = ~active | ~active[:, partner] | (addresses == addresses[:, partner])
        found |= agree[:, lanes].all(axis=1)
    return found


def _pairs(addresses: np.ndarray, active: np.ndarray, lanes: np.ndarray) -> np.ndarray:
    found = np.zeros(len(addresses), dtype=bool)
    for distance in shared_memory._PAIR_DISTANCES:
        paired = ~active | _matching_partners(addresses, active, distance)
        found |= paired[:, lanes].all(axis=1)
    return found & active[:, lanes].any(axis=1)


def _block_slots(addresses: np.ndarray, active: np.ndarray) -> np.ndarray:
    # Within four lanes, the pairs at distance 1 and those at distance 2 exclude each other,
    # and the larger set saves the more slots.
    blocks = WARP_SIZE // _LANES_PER_BLOCK
    found = [
        _matching_partners(addresses, active, distance)
        .reshape(-1, blocks, _LANES_PER_BLOCK)
        .sum(axis=2)
        // 2
        for distance in shared_memory._PAIR_DISTANCES
    ]
    used = active.reshape(-1, blocks, _LANES_PER_BLOCK).sum(axis=2)
    return used - np.maximum(*found)


def _strict(addresses: np.ndarray, active: np.ndarray) -> np.ndarray:
    # Each block of the first half-warp leaves one lane over at most under its better
    # pairing, the one at distance 1 on a tie, and the lanes left over read one address.
    shape = (-1, WARP_SIZE // _LANES_PER_BLOCK, _LANES_PER_BLOCK)
    near, far = (
        (active & ~_matching_partners(addresses, active, distance)).reshape(shape)
        for distance in shared_memory._PAIR_DISTANCES
    )
    left = np.where((near.sum(axis=2) <= far.sum(axis=2))[:, :, None], near, far)
    left = left[:, :_FIRST_HALF_BLOCKS]
    blocks = addresses.reshape(shape)[:, :_FIRST_HALF_BLOCKS]
    single = left.sum(axis=2) == 1
    value = np.where(left, blocks, np.uint64(0)).max(axis=2)
    lowest = np.where(single, value, _NO_WORD).min(axis=1)
    highest = np.where(single, value, np.uint64(0)).max(axis=1)
    return (left.sum(axis=2) <= 1).all(axis=1) & ((lowest == _NO_WORD) | (lowest == highest))


def _broadcast(addresses: np.ndarray, active: np.ndarray) -> np.ndarray:
    lowest = np.where(active, addresses, _NO_WORD).min(axis=1)
    highest = np.where(active, addresses, np.uint64(0)).max(axis=1)
    return lowest == highest


def _sector_counts(addresses: np.ndarray, active: np.ndarray, width: np.ndarray) -> np.ndarray:
    # An aligned lane of up to 16 bytes falls inside one 32-byte sector.
    found = np.where(active, addresses // np.uint64(SECTOR_BYTES), _NO_WORD)
    found.sort(axis=1)
    live = found != _NO_WORD
    live[:, 1:] &= found[:, 1:] != found[:, :-1]
    sectors = live.sum(axis=1)
    needed = -(-active.sum(axis=1) * width.astype(np.int64) // SECTOR_BYTES)
    ideal = np.minimum(needed, sectors)
    return np.stack([sectors, ideal, np.maximum(sectors - ideal, 0), np.zeros_like(sectors)])


def _through_l1_counts(
    addresses: np.ndarray,
    active: np.ndarray,
    width: np.ndarray,
    sources: np.ndarray,
    sourced: np.ndarray,
    zero_pass: bool,
) -> np.ndarray:
    # As shared_memory._async_copy through L1: each lane goes one wavefront after the last
    # earlier lane of its group that reads or writes one of its two places in a line.
    joins = (width == async_copy.ROW_BYTES) & (active & sourced).any(axis=1) & (not zero_pass)
    readers = active & (sourced | ~joins[:, None])
    reads = np.where(sourced, sources, width.astype(np.uint64)[:, None] * _LANE_NUMBERS)
    found = np.zeros((4, width.size), dtype=np.int64)
    for size in np.unique(width).tolist():
        at = np.flatnonzero(width == size)
        unit = np.uint64(max(size, WORD_BYTES))
        froms, tos = (
            (side[at] % np.uint64(WAVEFRONT_BYTES) // unit).astype(np.intp)
            for side in (reads, addresses)
        )
        every = np.arange(at.size)
        for first in range(0, WARP_SIZE, _GROUP_LANES[size]):
            # The last turn at each place that the lanes read and at each that they write.
            read, written = np.zeros((2, at.size, BANKS), dtype=np.int64)
            for lane in range(first, first + _GROUP_LANES[size]):
                on, reading = active[at, lane], readers[at, lane]
                source, target = froms[:, lane], tos[:, lane]
                before = np.maximum(
                    np.where(reading, read[every, source], 0), written[every, target]
                )
                read[every, source] = np.where(reading, before + 1, read[every, source])
                written[every, target] = np.where(on, before + 1, written[every, target])
            turns = written.max(axis=1)
            found[0, at] += turns
            found[1, at] += turns > 0
            found[3, at] += np.maximum(turns - 1, 0)
        found[1, at] = np.minimum(
            -(-active[at].sum(axis=1) * size // WAVEFRONT_BYTES), found[1, at]
        )
    found[2] = np.maximum(found[0] - found[1], 0)
    return found


def _bypass_copy_counts(
    addresses: np.ndarray,
    active: np.ndarray,
    sources: np.ndarray,
    sourced: np.ndarray,
    zero_fill: np.ndarray,
    zero_pass: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the counts of 16-byte copies that bypass L1, and the rows left to the scalar model.

    As shared_memory._async_copy_rows, a GPU with a zero pass writes every active lane of a
    copy with a lane that fills zeros before the data, by global lines. Without one, such a
    lane takes the address of the stride of the lanes with data, and a copy that may fill part
    of its rows with zeros adds the counts of the same copy through L1.
    """
    left = np.zeros(len(addresses), dtype=bool)
    if zero_pass:
        zeros = active & ~sourced
    else:
        sources, sourced, left = _layout_sources(sources, sourced, active)
        zeros = np.zeros_like(active)
    same_address = (addresses[:, :, None] == addresses[:, None, :]) & active[:, None, :]
    first = same_address.argmax(axis=2)
    data = active & ~zeros & ~np.take_along_axis(zeros, first, axis=1)
    quads = addresses // np.uint64(async_copy.ROW_BYTES) % np.uint64(async_copy.ROWS_PER_LINE)
    found = np.zeros((4, len(addresses)), dtype=np.int64)
    with_zeros = zeros.any(axis=1)
    if with_zeros.any():
        nearest, near = _nearest_lanes(active & ~zeros)
        lines = sources // np.uint64(WAVEFRONT_BYTES)
        keys = np.where(
            zeros,
            np.where(
                near,
                np.take_along_axis(lines, nearest, axis=1) << np.uint64(1),
                _LANE_NUMBERS // np.uint64(_EIGHT) << np.uint64(1) | np.uint64(1),
            ),
            lines << np.uint64(1),
        )
        achieved, conflicts, _ = _unit_passes(
            keys, active & with_zeros[:, None], quads, async_copy.ROWS_PER_LINE
        )
        found[0] += achieved
        found[3] += conflicts
    achieved, conflicts, rows = _copy_wave_passes(addresses, data, sources, sourced)
    found[0] += achieved
    found[3] += conflicts
    every_row = (active & (first == _LANES)).sum(axis=1)
    found[1] = -(-rows // async_copy.ROWS_PER_LINE)
    found[1] += np.where(with_zeros, -(-every_row // async_copy.ROWS_PER_LINE), 0)
    fills = np.flatnonzero(zero_fill & (not zero_pass))
    if fills.size:
        width = np.full(fills.size, async_copy.ROW_BYTES)
        found[:, fills] += _through_l1_counts(
            addresses[fills], active[fills], width, sources[fills], sourced[fills], zero_pass
        )
    found[2] = np.maximum(found[0] - found[1], 0)
    return found, left


def _layout_sources(
    sources: np.ndarray, sourced: np.ndarray, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # As async_copy.layout_sources when the lanes with data follow one stride or one lane
    # alone has data. The rows whose lanes with data follow none come back as left.
    data = active & sourced
    count = data.sum(axis=1)
    missing = (active & ~sourced).any(axis=1) & (count > 0)
    every = np.arange(len(sources))
    first = data.argmax(axis=1)
    later = data.copy()
    later[every, first] = False
    second = later.argmax(axis=1)
    start = sources[every, first]
    gap = (sources[every, second] - start).view(np.int64)
    span = np.maximum(second - first, 1)
    lone = count == 1
    step = np.where(lone, async_copy.ROW_BYTES, gap // span)
    offsets = (step[:, None] * (_LANES - first[:, None])).view(np.uint64)
    expected = start[:, None] + offsets
    follows = (lone | (gap % span == 0)) & ~(data & (sources != expected)).any(axis=1)
    filled = active & ~sourced & (missing & follows)[:, None]
    return np.where(filled, expected, sources), sourced | filled, missing & ~follows


def _copy_wave_passes(
    addresses: np.ndarray, data: np.ndarray, sources: np.ndarray, sourced: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the passes and conflicts of the writes of 16-byte copies, and their rows.

    The writes are those of async_copy.copies on the lanes with data, in wavefronts as
    async_copy.wavefronts makes them. Each wavefront takes as many passes as the most rows
    that its writes fill in one bank.
    """
    rows = addresses // np.uint64(async_copy.ROW_BYTES)
    # A lane without its global address reads the row of its lane number.
    reads = np.where(sourced, sources, np.uint64(async_copy.ROW_BYTES) * _LANE_NUMBERS)
    seen = ((rows[:, :, None] == rows[:, None, :]) & data[:, None, :] & _EARLIER).any(axis=2)
    new = data & ~seen
    paired = np.repeat(_formed_pairs(reads, rows, data, seen), 2, axis=1)
    writes = new & (~paired | (_LANES % 2 == 0))
    first, second = slice(0, None, 2), slice(1, None, 2)
    source = np.where(
        paired, np.repeat(np.minimum(reads[:, first], reads[:, second]), 2, axis=1), reads
    )
    row = np.where(paired, np.repeat(np.minimum(rows[:, first], rows[:, second]), 2, axis=1), rows)
    crossed = (reads[:, first] < reads[:, second]) != (rows[:, first] < rows[:, second])
    one = np.uint64(1)
    swapped = np.where(
        paired,
        np.repeat(crossed, 2, axis=1),
        reads // np.uint64(async_copy.ROW_BYTES) % 2 != rows % 2,
    )
    half = np.where(paired, np.uint64(0), rows % np.uint64(2))
    groups = (
        row // np.uint64(async_copy.ROWS_PER_LINE) << np.uint64(3)
        | paired.astype(np.uint64) << np.uint64(2)
        | swapped.astype(np.uint64) << one
        | half
    )
    allowed = _SECTOR_MAP_BITS[
        (source % np.uint64(async_copy.LINE_BYTES) // np.uint64(async_copy.SECTOR_BYTES)).astype(
            np.intp
        ),
        (row % np.uint64(async_copy.ROWS_PER_LINE) // np.uint64(2)).astype(np.intp),
    ]
    waves = _copy_wavefronts(writes, source // np.uint64(async_copy.LINE_BYTES), groups, allowed)
    # The rows of the second lane of a pair come from the write at the first.
    writers = np.take_along_axis(waves, np.where(paired, _LANES & ~1, _LANES), axis=1)
    quads = rows % np.uint64(async_copy.ROWS_PER_LINE)
    achieved, conflicts, _ = _unit_passes(
        writers.astype(np.uint64), new, quads, async_copy.ROWS_PER_LINE
    )
    return achieved, conflicts, new.sum(axis=1)


def _formed_pairs(
    reads: np.ndarray, rows: np.ndarray, lanes: np.ndarray, seen: np.ndarray
) -> np.ndarray:
    # Two lanes of a pair write together when they copy the two halves of one global sector
    # into the two halves of one aligned shared sector, and no earlier write filled either row.
    first, second = slice(0, None, 2), slice(1, None, 2)
    sector = np.uint64(async_copy.SECTOR_BYTES)
    return (
        lanes[:, first]
        & lanes[:, second]
        & ~seen[:, first]
        & ~seen[:, second]
        & (reads[:, first] // sector == reads[:, second] // sector)
        & (reads[:, first] != reads[:, second])
        & (rows[:, first] // np.uint64(2) == rows[:, second] // np.uint64(2))
        & (rows[:, first] != rows[:, second])
    )


def _copy_wavefronts(
    writes: np.ndarray, lines: np.ndarray, groups: np.ndarray, allowed: np.ndarray
) -> np.ndarray:
    """Return the wavefront of the write at each lane, or -1 where no write starts.

    Each write joins the first wavefront of its group and global line whose sector maps
    still allow it, as async_copy.wavefronts does, one lane at a time for all rows at once.
    """
    count = len(writes)
    wave_lines = np.zeros((count, WARP_SIZE), dtype=np.uint64)
    wave_groups = np.zeros((count, WARP_SIZE), dtype=np.uint64)
    wave_maps = np.zeros((count, WARP_SIZE), dtype=np.uint8)
    opened = np.zeros(count, dtype=np.intp)
    found = np.full((count, WARP_SIZE), -1, dtype=np.intp)
    for lane in range(WARP_SIZE):
        rows = np.flatnonzero(writes[:, lane])
        if rows.size == 0:
            continue
        maps = allowed[rows, lane]
        fits = (
            (_LANES < opened[rows, None])
            & (wave_lines[rows] == lines[rows, lane, None])
            & (wave_groups[rows] == groups[rows, lane, None])
            & (wave_maps[rows] & maps[:, None] != 0)
        )
        joined = fits.any(axis=1)
        wave = np.where(joined, fits.argmax(axis=1), opened[rows])
        wave_maps[rows, wave] = np.where(joined, wave_maps[rows, wave] & maps, maps)
        wave_lines[rows, wave] = lines[rows, lane]
        wave_groups[rows, wave] = groups[rows, lane]
        opened[rows] += ~joined
        found[rows, lane] = wave
    return found


def _write_sector_counts(
    sources: np.ndarray, sourced: np.ndarray, destinations: np.ndarray, destined: np.ndarray
) -> np.ndarray:
    # As global_memory.copy_sectors: a 16-byte copy that bypasses L1 reads one sector for
    # each of its writes, against an ideal of two shared rows to a sector.
    reading = sourced & destined
    rows = destinations // np.uint64(async_copy.ROW_BYTES)
    seen = ((rows[:, :, None] == rows[:, None, :]) & reading[:, None, :] & _EARLIER).any(axis=2)
    distinct = (reading & ~seen).sum(axis=1)
    writes = distinct - _formed_pairs(sources, rows, reading, seen).sum(axis=1)
    ideal = -(-distinct * async_copy.ROW_BYTES // SECTOR_BYTES)
    return np.stack([writes, ideal, np.maximum(writes - ideal, 0), np.zeros_like(writes)])


def _nearest_lanes(candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the nearest candidate lane in the eight of each lane, and whether one exists."""
    ordered = candidates[:, _NEAREST_IN_EIGHT]
    return _NEAREST_IN_EIGHT[_LANES, ordered.argmax(axis=2)], ordered.any(axis=2)


def _unit_passes(
    keys: np.ndarray, live: np.ndarray, units: np.ndarray, unit_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the passes, the conflicts, and the groups of the live lanes of each row.

    The lanes of equal keys form a group, which takes as many passes as the most lanes it
    puts in one unit of banks, every lane counted.
    """
    count = len(keys)
    ranked = np.where(live, keys, _NO_WORD)
    order = np.argsort(ranked, axis=1, kind="stable")
    ordered = np.take_along_axis(ranked, order, axis=1)
    starts = np.ones(ordered.shape, dtype=np.intp)
    starts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    groups = np.empty_like(order)
    np.put_along_axis(groups, order, np.cumsum(starts, axis=1) - 1, axis=1)
    cells = (np.arange(count)[:, None] * WARP_SIZE + groups) * unit_count + units.astype(np.intp)
    passes = np.bincount(cells[live], minlength=count * WARP_SIZE * unit_count)
    passes = passes.reshape(count, WARP_SIZE, unit_count).max(axis=2)
    return passes.sum(axis=1), np.maximum(passes - 1, 0).sum(axis=1), (passes > 0).sum(axis=1)


def _lane_columns(
    lanes_by_row: dict[int, tuple[int | None, ...]], picked: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the lane addresses that a map gives each picked row, and which lanes have one."""
    found = np.zeros((picked.size, WARP_SIZE), dtype=np.uint64)
    present = np.zeros((picked.size, WARP_SIZE), dtype=bool)
    arrays: dict[tuple[int | None, ...], tuple[np.ndarray, np.ndarray]] = {}
    for index in np.flatnonzero(np.isin(picked, list(lanes_by_row))).tolist():
        lanes = lanes_by_row[int(picked[index])]
        if lanes not in arrays:
            arrays[lanes] = (
                np.array([0 if lane is None else lane for lane in lanes], dtype=np.uint64),
                np.array([lane is not None for lane in lanes], dtype=bool),
            )
        found[index], present[index] = arrays[lanes]
    return found, present


def _lane_tuple(addresses: np.ndarray, present: np.ndarray) -> tuple[int | None, ...]:
    return tuple(
        int(address) if on else None
        for address, on in zip(addresses.tolist(), present.tolist(), strict=True)
    )


def _row_opcodes(trace: Trace, rows: np.ndarray) -> list[str]:
    pcs, which = np.unique(trace.pc[rows], return_inverse=True)
    codes = [trace.opcode(pc) for pc in pcs.tolist()]
    return [codes[index] for index in which.reshape(-1).tolist()]


def _opcode_base(opcode: str) -> str:
    return opcode.split(".")[0]
