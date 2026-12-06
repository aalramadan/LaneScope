import dataclasses
from collections.abc import Callable

import numpy as np

from lanescope.model import async_copy, global_memory, shared_memory
from lanescope.model.global_memory import SECTOR_BYTES
from lanescope.model.shared_memory import BANKS, WAVEFRONT_BYTES, WORD_BYTES
from lanescope.trace import WARP_SIZE, WIDTHS, Kind, Space, Trace

_NO_WORD = np.uint64(np.iinfo(np.uint64).max)
# Rows counted in one NumPy pass, which bounds the memory of the word arrays of 16-byte rows.
_CHUNK_ROWS = 4096
# The lanes that one bank phase serves: the whole warp, half-warps for 8 bytes, and quarters
# for 16 bytes, as the groups of a shared store or a narrow load in shared_memory.
_GROUP_LANES = {width: len(groups[0]) for width, groups in shared_memory._GROUPS.items()}
_ATOMIC_GROUP_LANES = {
    width: WARP_SIZE if width <= WORD_BYTES else len(shared_memory._HALF_WARPS[0])
    for width in WIDTHS
}
# The lanes of each span inside which a load of 8 or 16 bytes merges its groups into one.
_SPAN_LANES = {width: len(spans[0]) for width, spans in shared_memory._MERGE_SPANS.items()}
_MATRIX_LANES = len(shared_memory._QUARTERS[0])
_BYPASS = "BYPASS"
_LANES = np.arange(WARP_SIZE)
_FIRST_HALF = np.array(shared_memory._HALVES[0])
_SECOND_HALF = np.array(shared_memory._HALVES[1])
_LANES_PER_BLOCK = len(shared_memory._FOURS[0])
_FIRST_HALF_BLOCKS = len(shared_memory._HALVES[0]) // _LANES_PER_BLOCK


@dataclasses.dataclass(frozen=True)
class RowCounts:
    """Achieved, ideal, and excess counts and bank conflicts of many rows, one array each."""

    achieved: np.ndarray
    ideal: np.ndarray
    excessive: np.ndarray
    conflicts: np.ndarray


def row_counts(trace: Trace, rows: np.ndarray | None = None) -> RowCounts:
    """Return what counters.count_row gives for each of the rows, or for every row of the trace.

    The shared row of a cp.async and the global row of a 16-byte one that bypasses L1 go
    through the scalar model once per distinct pattern. Every other row counts in NumPy.
    """
    picked = np.arange(len(trace)) if rows is None else np.asarray(rows, dtype=np.intp)
    found = np.zeros((4, picked.size), dtype=np.int64)
    if picked.size == 0:
        return RowCounts(*found)
    space, kind, width = trace.space[picked], trace.kind[picked], trace.width[picked]
    addresses, active = trace.addr[picked], trace.active()[picked]
    opcodes = _row_opcodes(trace, picked)
    matrix = _opcode_flags(
        opcodes, lambda code: _opcode_base(code) in shared_memory._MATRIX_OPCODES
    )
    atomic_code = _opcode_flags(
        opcodes, lambda code: _opcode_base(code) == shared_memory._ATOMIC_OPCODE
    )
    copy = _opcode_flags(
        opcodes, lambda code: _opcode_base(code) == shared_memory._ASYNC_COPY_OPCODE
    )
    shared = space == Space.SHARED
    atomic = shared & ~matrix & ((kind == Kind.ATOMIC) | atomic_code)
    merging = np.isin(width, list(shared_memory._MERGE_SPANS)) & (kind == Kind.LOAD)
    distinct = shared & ~matrix & ~atomic & ~(copy & (kind == Kind.STORE)) & ~merging
    loads = shared & ~matrix & ~atomic & merging
    matrices = np.select(
        [
            _opcode_flags(opcodes, lambda code: code.endswith(".4")),
            _opcode_flags(opcodes, lambda code: code.endswith(".2")),
        ],
        [4, 2],
        1,
    )
    arch = str(trace.metadata.get("arch", ""))
    # Only the global side of a 16-byte cp.async that bypasses L1 counts from its writes.
    bypass = _opcode_flags(opcodes, lambda code: _BYPASS in code)
    writes = (
        ~shared
        & bypass
        & (width == async_copy.ROW_BYTES)
        & np.isin(picked, list(trace.copy_destinations))
    )
    sectors = ~shared & ~writes
    swap = _opcode_flags(opcodes, lambda code: shared_memory._SWAP_SUFFIX in code)
    for positions, counted in (
        (np.flatnonzero(distinct), lambda at: _bank_counts(addresses[at], active[at], width[at])),
        (
            np.flatnonzero(atomic),
            lambda at: _atomic_counts(addresses[at], active[at], width[at], swap[at]),
        ),
        (np.flatnonzero(sectors), lambda at: _sector_counts(addresses[at], active[at], width[at])),
        (
            np.flatnonzero(loads),
            lambda at: _load_counts(addresses[at], active[at], width[at], arch),
        ),
        (
            np.flatnonzero(shared & matrix),
            lambda at: _matrix_counts(addresses[at], active[at], width[at], matrices[at]),
        ),
    ):
        for start in range(0, positions.size, _CHUNK_ROWS):
            at = positions[start : start + _CHUNK_ROWS]
            found[:, at] = counted(at)
    scalar = np.flatnonzero(~(distinct | atomic | sectors | loads | (shared & matrix)))
    if scalar.size:
        found[:, scalar] = _scalar_counts(trace, picked[scalar], [opcodes[i] for i in scalar])
    return RowCounts(*found)


def copy_read_excess(trace: Trace) -> np.ndarray:
    """Return the excess sectors of the global reads of each cp.async that writes a shared row.

    Every other row gets zero, as global_memory.copy_reads gives it no reads.
    """
    found = np.zeros(len(trace), dtype=np.int64)
    rows = np.array(sorted(trace.copy_sources), dtype=np.intp)
    if rows.size == 0:
        return found
    first, inverse = _distinct_copies(trace, rows, _row_opcodes(trace, rows), with_kind=False)
    excess = np.zeros(first.size, dtype=np.int64)
    for index, row in enumerate(rows[first].tolist()):
        reads = global_memory.copy_reads(trace, row)
        excess[index] = reads.excessive if reads is not None else 0
    found[rows] = excess[inverse]
    return found


def _bank_counts(
    addresses: np.ndarray, active: np.ndarray, width: np.ndarray, atomic: bool = False
) -> np.ndarray:
    # Phases serve each distinct word of a bank once, but a shared atomic serves every lane.
    found = np.zeros((4, width.size), dtype=np.int64)
    lanes = _ATOMIC_GROUP_LANES if atomic else _GROUP_LANES
    for size in np.unique(width).tolist():
        at = np.flatnonzero(width == size)
        passes = _bank_passes(addresses[at], active[at], size, lanes[size], not atomic)
        achieved = passes.sum(axis=1)
        needed = -(-active[at].sum(axis=1) * size // WAVEFRONT_BYTES)
        found[0, at] = achieved
        found[1, at] = needed if atomic else np.minimum(needed, achieved)
        found[3, at] = np.maximum(passes - 1, 0).sum(axis=1)
    found[2] = np.maximum(found[0] - found[1], 0)
    return found


def _atomic_counts(
    addresses: np.ndarray, active: np.ndarray, width: np.ndarray, swap: np.ndarray
) -> np.ndarray:
    # A compare-and-swap repeats every pass, its ideal included.
    found = _bank_counts(addresses, active, width, atomic=True)
    found[[0, 1, 3]] *= np.where(swap, 2, 1)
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
            achieved = np.where(broadcast, 1, achieved)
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
    # A 16-byte load whose active lanes read one address fits one wavefront for the whole
    # warp up to a number of slots.
    lowest = np.where(active, addresses, _NO_WORD).min(axis=1)
    highest = np.where(active, addresses, np.uint64(0)).max(axis=1)
    slots = _block_slots(addresses, active).sum(axis=1)
    return (lowest == highest) & (slots <= shared_memory._BROADCAST_SLOTS)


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


def _scalar_counts(trace: Trace, rows: np.ndarray, opcodes: list[str]) -> np.ndarray:
    # The rows of a cp.async go through the scalar model once per distinct pattern.
    arch = str(trace.metadata.get("arch", ""))
    found = np.zeros((4, rows.size), dtype=np.int64)
    shared = trace.space[rows] == Space.SHARED
    for side in (shared, ~shared):
        at = np.flatnonzero(side)
        if at.size == 0:
            continue
        picked = rows[at]
        codes = [opcodes[index] for index in at.tolist()]
        first, inverse = _distinct_copies(trace, picked, codes, with_kind=True)
        counts = np.zeros((4, first.size), dtype=np.int64)
        for index, place in enumerate(first.tolist()):
            counts[:, index] = _copy_row_counts(trace, int(picked[place]), codes[place], arch)
        found[:, at] = counts[:, inverse]
    return found


def _copy_row_counts(trace: Trace, row: int, opcode: str, arch: str) -> tuple[int, int, int, int]:
    # A move of every lane by whole 128-byte lines keeps the banks, the equal words, and the
    # offsets inside global lines, therefore a row counts as its lanes moved to the origin.
    lanes = _moved_to_origin(trace.lane_addresses(row))
    if trace.space[row] != Space.SHARED:
        copied = global_memory.copy_sectors(lanes, _moved_to_origin(trace.copy_destinations[row]))
        return copied.sectors, copied.ideal, copied.excessive, 0
    sources = trace.copy_sources.get(row)
    if sources is not None and _every_lane_has_source(lanes, sources):
        sources = _moved_to_origin(sources)
    kind = int(trace.kind[row])
    access = shared_memory.analyze(
        lanes,
        int(trace.width[row]),
        store=kind == Kind.STORE,
        atomic=kind == Kind.ATOMIC,
        arch=arch,
        opcode=opcode,
        sources=sources,
    )
    return access.wavefronts, access.ideal, access.excessive, access.conflicts


def _distinct_copies(
    trace: Trace, rows: np.ndarray, opcodes: list[str], with_kind: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return the first of each class of copy rows that count alike, and the class of each row.

    Rows of one class share the opcode, width, and kind, their lanes moved to the origin by
    whole lines, and the other side of the copy, moved alike when every active lane has it.
    """
    active = trace.active()[rows]
    lanes = _origin_lanes(trace.addr[rows], active)
    shared = trace.space[rows] == Space.SHARED
    other, known = _other_sides(trace, rows, shared)
    present = other != _NO_WORD
    # A lane without a global address does not move with the others, which keeps them in place.
    moves = shared & known & ~(active & ~present).any(axis=1) | ~shared
    other = np.where(moves[:, None], _origin_lanes(other, present), other)
    _, codes = np.unique(np.array(opcodes, dtype=object).astype(str), return_inverse=True)
    columns = [codes.reshape(-1), trace.width[rows], known, shared]
    if with_kind:
        columns.append(trace.kind[rows])
    keys = np.column_stack([np.column_stack(columns).astype(np.uint64), lanes, other])
    found = np.ascontiguousarray(keys).view(np.dtype((np.void, keys.shape[1] * 8))).reshape(-1)
    _, first, inverse = np.unique(found, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def _origin_lanes(addresses: np.ndarray, active: np.ndarray) -> np.ndarray:
    # The lanes moved down by whole 128-byte lines until the lowest active one sits in the
    # first line, with _NO_WORD for each inactive lane.
    lowest = np.where(active, addresses, _NO_WORD).min(axis=1)
    base = np.where(active.any(axis=1), lowest // np.uint64(WAVEFRONT_BYTES), 0)
    moved = addresses - base[:, None] * np.uint64(WAVEFRONT_BYTES)
    return np.where(active, moved, _NO_WORD)


def _other_sides(
    trace: Trace, rows: np.ndarray, shared: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the addresses of the other side of each copy row, and whether the trace has it."""
    found = np.full((rows.size, WARP_SIZE), _NO_WORD, dtype=np.uint64)
    known = np.zeros(rows.size, dtype=bool)
    arrays: dict[tuple[int | None, ...], np.ndarray] = {}
    sides = (trace.copy_sources, trace.copy_destinations)
    for index, (row, on_shared) in enumerate(zip(rows.tolist(), shared.tolist(), strict=True)):
        lanes = sides[0 if on_shared else 1].get(row)
        if lanes is None:
            continue
        known[index] = True
        if lanes not in arrays:
            arrays[lanes] = np.array(
                [_NO_WORD if lane is None else lane for lane in lanes], dtype=np.uint64
            )
        found[index] = arrays[lanes]
    return found, known


def _moved_to_origin(lanes: tuple[int | None, ...]) -> tuple[int | None, ...]:
    present = [address for address in lanes if address is not None]
    if not present:
        return lanes
    base = min(present) // WAVEFRONT_BYTES * WAVEFRONT_BYTES
    return tuple(None if address is None else address - base for address in lanes)


def _every_lane_has_source(rows: tuple[int | None, ...], sources: tuple[int | None, ...]) -> bool:
    # A lane without a global address reads at a fixed offset of its lane number or fills
    # zeros, neither of which moves with the other sources.
    return all(
        source is not None for row, source in zip(rows, sources, strict=True) if row is not None
    )


def _row_opcodes(trace: Trace, rows: np.ndarray) -> list[str]:
    pcs, which = np.unique(trace.pc[rows], return_inverse=True)
    codes = [trace.opcode(pc) for pc in pcs.tolist()]
    return [codes[index] for index in which.reshape(-1).tolist()]


def _opcode_flags(opcodes: list[str], test: Callable[[str], bool]) -> np.ndarray:
    flags = {code: test(code) for code in set(opcodes)}
    return np.array([flags[code] for code in opcodes], dtype=bool)


def _opcode_base(opcode: str) -> str:
    return opcode.split(".")[0]
