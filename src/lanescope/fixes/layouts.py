import dataclasses
import functools

import numpy as np

from lanescope.model.counters import InstructionCounters, count_instructions
from lanescope.trace import Space, Trace

# Shared memory windows are far smaller than this limit, which keeps every
# offset and size well inside the uint64 arithmetic of the traces.
MAX_OFFSET_BITS = 48
MAX_OFFSET = 1 << MAX_OFFSET_BITS
# Later buffers keep the alignment of the widest access, 16 bytes.
ALIGNMENT = 16
_MASK_BITS = 4


@dataclasses.dataclass(frozen=True)
class Buffer:
    """A byte range of the shared memory window."""

    start: int
    size: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.size <= 0:
            raise ValueError("a buffer needs a start of zero or more and a positive size")
        if self.start + self.size > MAX_OFFSET:
            raise ValueError(f"a buffer must end at or below {MAX_OFFSET:#x}")

    @property
    def end(self) -> int:
        """Return the first byte offset past the buffer."""
        return self.start + self.size

    def contains(self, addresses: np.ndarray) -> np.ndarray:
        """Return which addresses fall inside the buffer."""
        return (addresses >= self.start) & (addresses < self.end)


@dataclasses.dataclass(frozen=True)
class Padding:
    """Pad bytes appended to every row of a row-major buffer."""

    row_bytes: int
    pad_bytes: int

    def check(self, buffer: Buffer) -> None:
        """Raise ValueError when the padding does not fit the buffer."""
        if self.row_bytes <= 0 or self.pad_bytes < 0:
            raise ValueError("padding needs a positive row size and a pad of zero or more bytes")
        if self.row_bytes + self.pad_bytes > MAX_OFFSET:
            raise ValueError(f"a padded row must stay at or below {MAX_OFFSET:#x} bytes")
        if buffer.size % self.row_bytes:
            raise ValueError(
                f"a buffer of {buffer.size} bytes is no whole number of {self.row_bytes}-byte rows"
            )
        if buffer.end + self.extra_bytes(buffer) + ALIGNMENT > MAX_OFFSET:
            raise ValueError(f"the padded buffer must end below {MAX_OFFSET:#x}")

    def keeps_whole(self, width: int) -> bool:
        """Return whether every aligned access of this width stays inside one row."""
        return self.row_bytes % width == 0

    def move(self, offsets: np.ndarray) -> np.ndarray:
        """Return the new byte offsets inside the buffer."""
        row, column = np.divmod(offsets, np.uint64(self.row_bytes))
        return row * np.uint64(self.row_bytes + self.pad_bytes) + column

    def extra_bytes(self, buffer: Buffer) -> int:
        """Return the bytes the buffer gains."""
        return buffer.size // self.row_bytes * self.pad_bytes

    def describe(self) -> str:
        """Return a short description of the change."""
        return f"pad each {self.row_bytes}-byte row by {self.pad_bytes} bytes"


@dataclasses.dataclass(frozen=True)
class XorSwizzle:
    """The CuTe Swizzle<bits, base, shift> applied to byte offsets.

    A CuTe swizzle on the offsets of elements of 2**e bytes equals the byte
    swizzle with base + e in place of base.
    """

    bits: int
    base: int
    shift: int

    def check(self, buffer: Buffer) -> None:
        """Raise ValueError when the swizzle is no permutation of the buffer."""
        if self.bits <= 0 or self.base < 0:
            raise ValueError("a swizzle needs one or more bits and a base of zero or more")
        # As in CuTe, the XOR source bits must lie above the target bits.
        if self.shift < self.bits:
            raise ValueError("a swizzle needs a shift of at least its bit count")
        if self.base + self.bits + self.shift > MAX_OFFSET_BITS:
            raise ValueError(f"a swizzle must act on offsets below 2**{MAX_OFFSET_BITS}")
        block = 1 << (self.base + self.bits)
        if buffer.size % block:
            raise ValueError(f"the swizzle needs a buffer size that is a multiple of {block} bytes")

    def keeps_whole(self, width: int) -> bool:
        """Return whether every aligned access of this width moves as one piece."""
        return width <= 1 << self.base

    def move(self, offsets: np.ndarray) -> np.ndarray:
        """Return the new byte offsets inside the buffer."""
        mask = np.uint64(((1 << self.bits) - 1) << self.base)
        return offsets ^ ((offsets >> np.uint64(self.shift)) & mask)

    def extra_bytes(self, buffer: Buffer) -> int:
        """Return the bytes the buffer gains, which is none."""
        return 0

    def describe(self) -> str:
        """Return a short description of the change."""
        return f"XOR swizzle Swizzle<{self.bits},{self.base},{self.shift}> on byte offsets"


@dataclasses.dataclass(frozen=True)
class ColumnMajor:
    """A buffer of `rows` rows of `row_bytes` bytes stored column by column.

    The element (r, c) of `element_bytes` bytes moves from r * row_bytes + c * element_bytes
    to c * rows * element_bytes + r * element_bytes.
    """

    row_bytes: int
    element_bytes: int
    rows: int

    @classmethod
    def of_buffer(cls, buffer: Buffer, row_bytes: int, element_bytes: int) -> "ColumnMajor":
        """Return the column layout of a buffer cut into rows of `row_bytes` bytes."""
        return cls(row_bytes, element_bytes, buffer.size // row_bytes if row_bytes > 0 else 0)

    def check(self, buffer: Buffer) -> None:
        """Raise ValueError when the rows and elements do not fill the buffer."""
        if self.row_bytes <= 0 or self.element_bytes <= 0:
            raise ValueError("a column layout needs positive sizes of rows and elements")
        if self.row_bytes % self.element_bytes:
            raise ValueError(
                f"a row of {self.row_bytes} bytes is no whole number of "
                f"{self.element_bytes}-byte elements"
            )
        if buffer.size % self.row_bytes:
            raise ValueError(
                f"a buffer of {buffer.size} bytes is no whole number of {self.row_bytes}-byte rows"
            )
        if self.rows * self.row_bytes != buffer.size:
            raise ValueError(
                f"{self.rows} rows of {self.row_bytes} bytes do not fill a buffer of "
                f"{buffer.size} bytes"
            )

    def keeps_whole(self, width: int) -> bool:
        """Return whether every aligned access of this width lies inside one element."""
        return self.element_bytes % width == 0

    def move(self, offsets: np.ndarray) -> np.ndarray:
        """Return the new byte offsets inside the buffer."""
        row, rest = np.divmod(offsets, np.uint64(self.row_bytes))
        column, inner = np.divmod(rest, np.uint64(self.element_bytes))
        element = np.uint64(self.element_bytes)
        return (column * np.uint64(self.rows) + row) * element + inner

    def extra_bytes(self, buffer: Buffer) -> int:
        """Return the bytes the buffer gains, which is none."""
        return 0

    def describe(self) -> str:
        """Return a short description of the change."""
        return (
            f"store the {self.rows} rows of {self.row_bytes} bytes by columns of "
            f"{self.element_bytes}-byte elements"
        )


Change = Padding | XorSwizzle | ColumnMajor


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Counters of one instruction before and after a layout change."""

    before: InstructionCounters
    after: InstructionCounters


def infer_buffer(trace: Trace, pc: int | None = None) -> Buffer:
    """Return the byte range of the shared accesses of one PC grown through overlaps, or of all PCs.

    The range of one PC takes in the range of every other shared instruction that
    overlaps it, until none does. A load that reads part of a tile thus gets the whole
    tile that its stores fill. The range rounds only to the widest access in it, since a
    wider rounding would pull in the last bytes of the array before it.
    """
    ranges = _shared_ranges(trace)
    if pc is None:
        if not ranges:
            raise ValueError("no shared access to infer a buffer from")
        start = min(low for low, _, _ in ranges.values())
        end = max(high for _, high, _ in ranges.values())
        return _rounded(ranges, start, end)
    return buffer_choices(trace, pc)[-1]


def buffer_choices(trace: Trace, pc: int) -> list[Buffer]:
    """Return the range of the shared accesses of one PC, then the range grown through overlaps.

    The list holds one buffer when no other instruction reaches past the range of the PC.
    One loop that clears a tile with the arrays after it grows the range over all of them.
    """
    ranges = _shared_ranges(trace)
    if pc not in ranges:
        raise ValueError("no shared access to infer a buffer from")
    start, end, _ = ranges[pc]
    seed = _rounded(ranges, start, end)
    grown = True
    while grown:
        grown = False
        for low, high, _ in ranges.values():
            if low < end and start < high and (low < start or high > end):
                start, end, grown = min(start, low), max(end, high), True
    whole = _rounded(ranges, start, end)
    return [seed] if whole == seed else [seed, whole]


def _rounded(ranges: dict[int, tuple[int, int, int]], start: int, end: int) -> Buffer:
    widest = max(width for low, high, width in ranges.values() if low < end and start < high)
    first = start // widest * widest
    return Buffer(first, -(-end // widest) * widest - first)


def _shared_ranges(trace: Trace) -> dict[int, tuple[int, int, int]]:
    shared = (trace.space == Space.SHARED)[:, None] & trace.active()
    ends = trace.addr + trace.width[:, None].astype(np.uint64)
    ranges: dict[int, tuple[int, int, int]] = {}
    for pc in np.unique(trace.pc[shared.any(axis=1)]).tolist():
        rows = (trace.pc == pc) & shared.any(axis=1)
        lanes = shared & rows[:, None]
        ranges[int(pc)] = (
            int(trace.addr[lanes].min()),
            int(ends[lanes].max()),
            int(trace.width[rows].max()),
        )
    return ranges


def later_shift(buffer: Buffer, change: Change) -> int:
    """Return the bytes by which the shared addresses above the buffer move up."""
    extra = change.extra_bytes(buffer)
    return -(-extra // ALIGNMENT) * ALIGNMENT


def lanes_inside(trace: Trace, buffer: Buffer) -> np.ndarray:
    """Return which lanes access the buffer, raising ValueError for an access across its edge."""
    shared = (trace.space == Space.SHARED)[:, None] & trace.active()
    end = trace.addr + trace.width[:, None].astype(np.uint64)
    inside = shared & (trace.addr >= buffer.start) & (end <= buffer.end)
    crossing = shared & (trace.addr < buffer.end) & (end > buffer.start) & ~inside
    if crossing.any():
        row = _first_row(crossing)
        raise ValueError(
            f"the {int(trace.width[row])}-byte accesses of pc {int(trace.pc[row]):#x} "
            "cross the edge of the buffer"
        )
    return inside


def split_pcs(trace: Trace, buffer: Buffer) -> list[int]:
    """Return the PCs of the rows that the buffer splits.

    These rows have active shared lanes inside the buffer and outside it, or below it and
    above it, which a padding moves.
    """
    inside = lanes_inside(trace, buffer)
    shared = (trace.space == Space.SHARED)[:, None] & trace.active()
    below = (shared & (trace.addr < buffer.start)).any(axis=1)
    above = (shared & (trace.addr >= buffer.end)).any(axis=1)
    split = inside.any(axis=1) & (shared & ~inside).any(axis=1) | below & above
    return np.unique(trace.pc[split]).tolist()


def apply_layout_change(trace: Trace, buffer: Buffer, change: Change) -> Trace:
    """Return the trace with every shared access inside the buffer moved by the change."""
    return trace.with_addresses(BufferLanes(trace, buffer).moved(change))


class BufferLanes:
    """The shared lanes of a trace inside a buffer and above it, found once for many changes."""

    def __init__(self, trace: Trace, buffer: Buffer) -> None:
        self.trace = trace
        self.buffer = buffer
        self.rows, self.lanes = np.nonzero(lanes_inside(trace, buffer))
        self.offsets = trace.addr[self.rows, self.lanes] - np.uint64(buffer.start)
        # Every access width is a power of two, and a mask tests alignment faster than a remainder.
        self.width_masks = trace.width[self.rows].astype(np.uint64) - np.uint64(1)
        self.widths = np.unique(trace.width[self.rows]).tolist()
        shared = (trace.space == Space.SHARED)[:, None] & trace.active()
        self.above = np.nonzero(shared & (trace.addr >= buffer.end))

    def moved(self, change: Change) -> np.ndarray:
        """Return the lane addresses of the trace after the change.

        Shared addresses above the buffer move up by the bytes it gains. A change that
        splits or misaligns an access inside the buffer raises ValueError.
        """
        change.check(self.buffer)
        split = [size for size in self.widths if not change.keeps_whole(size)]
        if split:
            self._refuse(np.isin(self.trace.width[self.rows], split), change, "splits")
        # Lanes of many rows share an offset, which moves once.
        offsets, masks, inverse = self._distinct_offsets
        moved = np.uint64(self.buffer.start) + change.move(offsets)
        misaligned = moved & masks != 0
        if misaligned.any():
            self._refuse(misaligned[inverse], change, "misaligns")
        addresses = self.trace.addr.copy()
        addresses[self.rows, self.lanes] = moved[inverse]
        shift = later_shift(self.buffer, change)
        if shift:
            addresses[self.above] += np.uint64(shift)
        return addresses

    @functools.cached_property
    def _distinct_offsets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the distinct offsets and width masks of the lanes inside, and each lane's own."""
        # Offsets stay below 2**48 and width masks below 16, which packs both in one integer.
        packed = self.offsets << np.uint64(_MASK_BITS) | self.width_masks
        found, inverse = np.unique(packed, return_inverse=True)
        mask = np.uint64((1 << _MASK_BITS) - 1)
        return found >> np.uint64(_MASK_BITS), found & mask, inverse.reshape(-1)

    def _refuse(self, lanes: np.ndarray, change: Change, verb: str) -> None:
        row = int(self.rows[np.argmax(lanes)])
        raise ValueError(
            f"{change.describe()} {verb} the {int(self.trace.width[row])}-byte accesses "
            f"of pc {int(self.trace.pc[row]):#x}"
        )


def compare_layout_counters(trace: Trace, buffer: Buffer, change: Change) -> list[Comparison]:
    """Return the counters before and after the change of every instruction it affects."""
    changed = apply_layout_change(trace, buffer, change)
    active = trace.active()
    shared = (trace.space == Space.SHARED)[:, None] & active
    affected = ((changed.addr != trace.addr) & active).any(axis=1) | (
        shared & buffer.contains(trace.addr)
    ).any(axis=1)
    # The global side of a copy into the buffer counts its sectors from the rows it writes.
    partners = trace.copy_partners
    affected[[partners[row] for row in np.flatnonzero(affected).tolist() if row in partners]] = True
    rows = rows_of_instructions(trace, affected)
    # Counting a subset numbers its rows from zero, so worst rows map back to the trace.
    index = np.flatnonzero(rows)
    before = count_instructions(trace.select(rows))
    after = count_instructions(changed.select(rows))
    return [
        Comparison(_in_trace(old, index), _in_trace(new, index))
        for old, new in zip(before, after, strict=True)
    ]


def rows_of_instructions(trace: Trace, picked: np.ndarray) -> np.ndarray:
    """Return every row of each instruction that has a picked row."""
    keys = np.column_stack([trace.pc, trace.space, trace.kind, trace.width]).astype(np.uint64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    return np.isin(group, np.unique(group[picked]))


def _in_trace(counters: InstructionCounters, index: np.ndarray) -> InstructionCounters:
    return dataclasses.replace(counters, worst_row=int(index[counters.worst_row]))


def _first_row(flags: np.ndarray) -> int:
    return int(np.argwhere(flags)[0][0])
