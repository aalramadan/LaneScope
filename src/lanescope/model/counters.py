import dataclasses

import numpy as np

from lanescope.model import async_copy, batch_counts, global_memory, shared_memory
from lanescope.model.global_memory import LINE_BYTES
from lanescope.trace import Kind, Space, Trace

InstructionKey = tuple[int, int, int, int]
_ZERO_LANE = np.iinfo(np.uint64).max
# An odd 64-bit constant of the hash of FNV-1a, which spreads the bits of each column.
_HASH_MULTIPLIER = np.uint64(0x100000001B3)


@dataclasses.dataclass(frozen=True)
class InstructionCounters:
    """Counters of one instruction, summed over its warp-level accesses."""

    pc: int
    space: Space
    kind: Kind
    width: int
    requests: int
    achieved: int
    ideal: int
    excessive: int
    conflicts: int
    worst_row: int
    # The distinct excess counts among all accesses of the instruction, in rising order.
    excess_counts: tuple[int, ...] = (0,)

    @property
    def unit(self) -> str:
        """Return the name of the counted unit."""
        return "wavefronts" if self.space == Space.SHARED else "sectors"

    @property
    def fewest(self) -> int:
        """Return the excess of the access with the fewest."""
        return self.excess_counts[0]

    @property
    def most(self) -> int:
        """Return the excess of the access with the most."""
        return self.excess_counts[-1]

    @property
    def levels(self) -> int:
        """Return the number of distinct excess counts among the accesses."""
        return len(self.excess_counts)


def instruction_key(trace: Trace, row: int) -> InstructionKey:
    """Return the PC, space, kind, and width that identify the instruction of a row."""
    return (int(trace.pc[row]), int(trace.space[row]), int(trace.kind[row]), int(trace.width[row]))


def count_instructions(trace: Trace) -> list[InstructionCounters]:
    """Return the counters of every instruction in the trace, ordered by PC and space."""
    if len(trace) == 0:
        return []
    # Recordings repeat the same access in many CTAs and loop iterations. Measuring each
    # distinct row once and weighting it by its repeats keeps large traces fast.
    first, repeats = distinct_rows(trace)
    measured = batch_counts.row_counts(trace, first)
    columns = [trace.pc, trace.space, trace.kind, trace.width]
    keys = np.column_stack([column[first] for column in columns]).astype(np.uint64)
    instructions, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    totals = np.zeros((len(instructions), 5), dtype=np.int64)
    for column, values in enumerate(
        (1, measured.achieved, measured.ideal, measured.excessive, measured.conflicts)
    ):
        np.add.at(totals[:, column], group, repeats * values)
    excess = measured.excessive
    # The earliest access with the largest excess is the one worth showing lane by lane.
    order = np.lexsort((first, -excess, group))
    worst = first[order][np.unique(group[order], return_index=True)[1]]
    # Each instruction with each of its distinct excess counts, sorted, once.
    levels = np.unique(np.column_stack([group, excess]), axis=0)
    starts = np.unique(levels[:, 0], return_index=True)[1]
    excess_counts = np.split(levels[:, 1], starts[1:])
    return [
        InstructionCounters(
            pc=pc,
            space=Space(space),
            kind=Kind(kind),
            width=width,
            requests=total[0],
            achieved=total[1],
            ideal=total[2],
            excessive=total[3],
            conflicts=total[4],
            worst_row=worst_row,
            excess_counts=tuple(counts.tolist()),
        )
        for (pc, space, kind, width), total, worst_row, counts in zip(
            instructions.tolist(), totals.tolist(), worst.tolist(), excess_counts, strict=True
        )
    ]


def lacks_opcode_rules(trace: Trace) -> bool:
    """Return whether a count of a trace could change with opcodes that the trace lacks.

    The ldmatrix, stmatrix, cp.async, and compare-and-swap rules need the opcode of each PC,
    which only the instruction listing gives. Without it, a 16-byte load could be an
    ldmatrix, a store a stmatrix or a cp.async, and an atomic a compare-and-swap. A
    narrower load counts alike under every opcode. A trace of an earlier version, which
    does not say whether the recorder read the listing, gives False.
    """
    if trace.listing is not False:
        return False
    shared = trace.space == Space.SHARED
    narrow_loads = (trace.kind == Kind.LOAD) & (trace.width < async_copy.ROW_BYTES)
    return bool((shared & ~narrow_loads).any())


def guessed_source_instructions(trace: Trace) -> set[InstructionKey]:
    """Return the instructions whose counts rest on a global address that the trace lacks."""
    arch = str(trace.metadata.get("arch", ""))
    found: set[InstructionKey] = set()
    for row, sources in trace.copy_sources.items():
        key = instruction_key(trace, row)
        if key in found:
            continue
        if shared_memory.assumes_sources(
            trace.lane_addresses(row), key[3], arch, trace.opcode(key[0]), sources
        ):
            found.add(key)
    return found


def row_keys(trace: Trace) -> np.ndarray:
    """Return a key per row. Rows with equal keys belong to one instruction and count alike."""
    active = trace.active()
    addresses = np.where(active, trace.addr, np.uint64(0))
    # Sector counts do not change when a global access moves by whole lines, so global
    # rows count from their first line and match across CTAs.
    is_global = trace.space == Space.GLOBAL
    if is_global.any():
        lanes = active[is_global]
        highest = np.uint64(np.iinfo(np.uint64).max)
        first = np.where(lanes, addresses[is_global], highest).min(axis=1)
        base = first // np.uint64(LINE_BYTES) * np.uint64(LINE_BYTES)
        addresses[is_global] = np.where(lanes, addresses[is_global] - base[:, None], np.uint64(0))
    columns = [trace.pc, trace.space, trace.kind, trace.width, trace.mask]
    keys = np.column_stack([*(c.astype(np.uint64) for c in columns), addresses])
    destinations, sources = trace.copy_destinations, trace.copy_sources
    if not destinations and not sources:
        return keys
    # The two rows of a cp.async count from both sides of the copy, so each row keys on the
    # other side as well: a global row on its shared addresses, and a shared row on its
    # global addresses from their first line, with a mark for each lane that fills zeros.
    other = np.zeros_like(addresses)
    for row, lanes in destinations.items():
        other[row] = [0 if address is None else address for address in lanes]
    for row, lanes in sources.items():
        known = [address for address in lanes if address is not None]
        base = min(known) // LINE_BYTES * LINE_BYTES if known else 0
        other[row] = [_ZERO_LANE if address is None else address - base for address in lanes]
    return np.column_stack([keys, other])


def distinct_rows(trace: Trace) -> tuple[np.ndarray, np.ndarray]:
    """Return the first row of each distinct row key in trace order and how many rows share it."""
    first, inverse = row_classes(trace)
    return first, np.bincount(inverse, minlength=first.size)


def row_classes(trace: Trace) -> tuple[np.ndarray, np.ndarray]:
    """Return the first row of each distinct row key in trace order and the class of each row.

    The class of a row is the place of its first row in the returned array.
    """
    return _key_classes(row_keys(trace))


def pattern_classes(trace: Trace) -> tuple[np.ndarray, np.ndarray]:
    """Return what row_classes does for rows that count alike at any PC.

    Rows of two instructions share a class when their opcodes, kinds, widths, and addresses
    are equal.
    """
    keys = row_keys(trace)
    pcs, inverse = np.unique(trace.pc, return_inverse=True)
    _, opcodes = np.unique([trace.opcode(pc) for pc in pcs.tolist()], return_inverse=True)
    keys[:, 0] = opcodes.reshape(-1)[inverse.reshape(-1)]
    return _key_classes(keys)


def _key_classes(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Sorting one hash per row is far faster than sorting whole rows. Comparing every row
    # with the first row of its hash keeps the result exact.
    _, first, inverse = np.unique(row_hashes(keys), return_index=True, return_inverse=True)
    if not np.array_equal(keys, keys[first[inverse]]):
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    place = np.empty_like(order)
    place[order] = np.arange(order.size)
    return first[order], place[inverse.reshape(-1)]


def row_hashes(keys: np.ndarray) -> np.ndarray:
    """Return one 64-bit hash per row of a matrix of unsigned integers."""
    # Unsigned integers wrap, which makes this a hash modulo 2**64.
    hashes = np.zeros(len(keys), dtype=np.uint64)
    for column in keys.T:
        hashes = (hashes ^ column) * _HASH_MULTIPLIER
        hashes ^= hashes >> np.uint64(29)
    return hashes


def count_row(trace: Trace, row: int) -> tuple[int, int, int, int]:
    """Return the achieved, ideal, and excess counts and the bank conflicts of one row."""
    if trace.space[row] == Space.SHARED:
        shared = shared_memory.analyze_row(trace, row)
        return shared.wavefronts, shared.ideal, shared.excessive, shared.conflicts
    sectors = global_memory.analyze_row(trace, row)
    return sectors.sectors, sectors.ideal, sectors.excessive, 0


def as_record(trace: Trace, counter: InstructionCounters) -> dict:
    """Return the counters of one instruction as JSON-ready data, with its line and its origin."""
    line = trace.source_line(counter.pc)
    origin = trace.origin(counter.pc)
    return {
        "pc": f"{counter.pc:#x}",
        "line": line[0] if line else None,
        "source": line[1] if line else None,
        "origin": dict(zip(("file", "line", "text"), origin, strict=True)) if origin else None,
        "space": counter.space.name.lower(),
        "kind": counter.kind.name.lower(),
        "width": counter.width,
        "requests": counter.requests,
        "unit": counter.unit,
        "achieved": counter.achieved,
        "ideal": counter.ideal,
        "excessive": counter.excessive,
        "bank_conflicts": counter.conflicts,
        "worst_row": counter.worst_row,
    }


def worst_first(counters: list[InstructionCounters]) -> list[InstructionCounters]:
    """Return the counters ordered by excess, largest first, then by PC."""
    return sorted(counters, key=lambda counter: (-counter.excessive, counter.pc))
