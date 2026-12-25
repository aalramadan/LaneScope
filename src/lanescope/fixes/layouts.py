import dataclasses
import functools
from collections.abc import Collection, Sequence

import numpy as np

from lanescope.cuda.line_info import RULE_OPCODES
from lanescope.model.counters import InstructionCounters, count_instructions
from lanescope.trace import Kind, Space, Trace

# Shared memory windows are far smaller than this limit, which keeps every
# offset and size well inside the uint64 arithmetic of the traces.
MAX_OFFSET_BITS = 48
MAX_OFFSET = 1 << MAX_OFFSET_BITS
# Later buffers keep the alignment of the widest access, 16 bytes.
ALIGNMENT = 16
_MASK_BITS = 4
# The bytes of one bank, which is the narrowest access that a split of a wider one issues.
WORD_BYTES = 4
MIN_PIECE = WORD_BYTES
# One word of each of the 32 banks.
LINE_BYTES = 128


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


def line_xor_code(masks: Sequence[int], line: str) -> str:
    """Return the C++ expression of the XOR of the masks of the set bits of a line number.

    The bits that move by one shift share a term, such as ((k & 0x3) << 1), and the expression
    is empty without a mask.
    """
    shifted: dict[int, int] = {}
    for bit, mask in enumerate(masks):
        for target in range(mask.bit_length()):
            if mask >> target & 1:
                shifted[target - bit] = shifted.get(target - bit, 0) | 1 << bit
    terms = []
    for shift, bits in sorted(shifted.items()):
        term = f"({line} & {bits:#x})"
        terms.append(f"({term} {'<<' if shift > 0 else '>>'} {abs(shift)})" if shift else term)
    return " ^ ".join(terms)


@dataclasses.dataclass(frozen=True)
class LineXor:
    """Rows without their unused last columns, packed into 128-byte lines with an XOR per line.

    The first `columns` elements of each row go row after row, or column after column with
    `by_columns`. The place of an element in line k of the packed elements is XORed with
    masks[b] for each set bit b of k. The unused columns follow the packed elements, and the
    buffer may end before those of its last row.
    """

    row_bytes: int
    element_bytes: int
    rows: int
    columns: int
    by_columns: bool
    masks: tuple[int, ...]

    @classmethod
    def of_buffer(
        cls,
        buffer: Buffer,
        row_bytes: int,
        element_bytes: int,
        columns: int,
        by_columns: bool,
        masks: tuple[int, ...],
    ) -> "LineXor":
        """Return the packing of a buffer cut into rows, the last of which may end early."""
        rows = -(-buffer.size // row_bytes) if row_bytes > 0 else 0
        return cls(row_bytes, element_bytes, rows, columns, by_columns, masks)

    @property
    def row_elements(self) -> int:
        """Return the elements of a row, the unused ones included."""
        return self.row_bytes // self.element_bytes

    @property
    def line_elements(self) -> int:
        """Return the elements of a 128-byte line."""
        return LINE_BYTES // self.element_bytes

    def check(self, buffer: Buffer) -> None:
        """Raise ValueError when the rows and the lines do not fit the buffer."""
        size = self.element_bytes
        if size < WORD_BYTES or LINE_BYTES % size:
            raise ValueError("an XOR per line needs elements of 4, 8, 16, 32, or 64 bytes")
        if self.row_bytes <= 0 or self.row_bytes % size or self.rows <= 0:
            raise ValueError("an XOR per line needs rows of whole elements")
        if not 0 < self.columns <= self.row_elements:
            raise ValueError(f"a row of {self.row_elements} elements needs 1 or more used columns")
        if self.rows * self.row_bytes > MAX_OFFSET:
            raise ValueError(f"the rows must end at or below {MAX_OFFSET:#x}")
        missing = self.rows * self.row_bytes - buffer.size
        if buffer.size % size or not 0 <= missing <= self.row_bytes - self.columns * size:
            raise ValueError(
                f"{self.rows} rows of {self.row_bytes} bytes do not fill a buffer of "
                f"{buffer.size} bytes"
            )
        if self.rows * self.columns % self.line_elements:
            raise ValueError("an XOR per line needs used elements that fill whole 128-byte lines")
        if len(self.masks) > MAX_OFFSET_BITS:
            raise ValueError(f"a line number has at most {MAX_OFFSET_BITS} bits")
        if any(not 0 <= mask < self.line_elements for mask in self.masks):
            raise ValueError(f"the XOR of a line must stay below {self.line_elements}")

    def keeps_whole(self, width: int) -> bool:
        """Return whether every aligned access of this width lies inside one element."""
        return self.element_bytes % width == 0

    def move(self, offsets: np.ndarray) -> np.ndarray:
        """Return the new byte offsets inside the buffer."""
        element, inner = np.divmod(offsets, np.uint64(self.element_bytes))
        row, column = np.divmod(element, np.uint64(self.row_elements))
        rows, columns = np.uint64(self.rows), np.uint64(self.columns)
        packed = column * rows + row if self.by_columns else row * columns + column
        line = packed // np.uint64(self.line_elements)
        for bit, mask in enumerate(self.masks):
            packed ^= (line >> np.uint64(bit) & np.uint64(1)) * np.uint64(mask)
        unused = rows * columns + row * (np.uint64(self.row_elements) - columns) + column - columns
        return np.where(column < columns, packed, unused) * np.uint64(self.element_bytes) + inner

    def leaves_out(self, offsets: np.ndarray) -> np.ndarray:
        """Return which byte offsets lie in the columns that the packed rows leave out."""
        used_bytes = np.uint64(self.columns * self.element_bytes)
        return offsets % np.uint64(self.row_bytes) >= used_bytes

    def extra_bytes(self, buffer: Buffer) -> int:
        """Return the bytes the buffer gains, which is none."""
        return 0

    def describe(self) -> str:
        """Return a short description of the change."""
        unused = self.row_elements - self.columns
        order = f"columns of {self.element_bytes}-byte elements" if self.by_columns else "rows"
        text = f"store the {self.rows} rows of {self.row_bytes} bytes by {order}"
        if unused:
            columns = "column" if unused == 1 else f"{unused} columns"
            text += f" without the last {columns}, which no recorded access uses"
        if any(self.masks):
            text += (
                f"{',' if unused else ''} with the place in each line k of "
                f"{self.line_elements} elements XORed with {line_xor_code(self.masks, 'k')}"
            )
        return text


Change = Padding | XorSwizzle | ColumnMajor | LineXor


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Counters of one instruction before and after a layout change."""

    before: InstructionCounters
    after: InstructionCounters


def infer_buffer(trace: Trace, pc: int | None = None) -> Buffer:
    """Return the byte range of the shared accesses of one PC grown through overlaps, or of all PCs.

    The range of one PC takes in the range of every other shared instruction that
    overlaps it, until none does. A load that reads part of a tile thus gets the whole
    tile that its stores fill. The range starts on the widest access in it, since a wider
    rounding would pull in the last bytes of the array before it. It ends on the widest
    access or on a whole word, as the pad byte of a tile of int8 rows, which no access
    touches, needs, unless another instruction reaches into that word.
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
    The range also grows over a range that abuts it from an instruction of a source line
    inside it, as the unrolled stores of one line that fill the two halves of an array.
    """
    ranges = _shared_ranges(trace)
    if pc not in ranges:
        raise ValueError("no shared access to infer a buffer from")
    lines = trace.metadata.get("lines", {})
    start, end, _ = ranges[pc]
    seed = _rounded(ranges, start, end)
    grown = True
    while grown:
        grown = False
        inside = {
            lines.get(f"{other:#x}")
            for other, (low, high, _) in ranges.items()
            if start <= low and high <= end
        } - {None}
        for other, (low, high, _) in ranges.items():
            touches = low < end and start < high
            abuts = (low == end or high == start) and lines.get(f"{other:#x}") in inside
            if (touches or abuts) and (low < start or high > end):
                start, end, grown = min(start, low), max(end, high), True
    whole = _rounded(ranges, start, end)
    return [seed] if whole == seed else [seed, whole]


def untouched_tail(trace: Trace, buffer: Buffer) -> int | None:
    """Return the bytes from the end of the buffer to the next shared access above it, or None."""
    above = [low for low, _, _ in _shared_ranges(trace).values() if low >= buffer.end]
    return min(above) - buffer.end if above else None


def _rounded(ranges: dict[int, tuple[int, int, int]], start: int, end: int) -> Buffer:
    widest = max(width for low, high, width in ranges.values() if low < end and start < high)
    first = start // widest * widest
    last = -(-end // widest) * widest
    word = -(-last // WORD_BYTES) * WORD_BYTES
    if not any(last <= low < word for low, _, _ in ranges.values()):
        last = word
    return Buffer(first, last - first)


def _shared_ranges(trace: Trace) -> dict[int, tuple[int, int, int]]:
    """Return the first byte, the end, and the widest access of the shared lanes of each PC."""
    shared = (trace.space == Space.SHARED)[:, None] & trace.active()
    rows = shared.any(axis=1)
    lanes = shared[rows]
    addr = trace.addr[rows]
    width = trace.width[rows]
    lows = np.where(lanes, addr, np.iinfo(np.uint64).max).min(axis=1)
    highs = np.where(lanes, addr + width[:, None].astype(np.uint64), 0).max(axis=1)
    pcs, groups = np.unique(trace.pc[rows], return_inverse=True)
    first = np.full(len(pcs), np.iinfo(np.uint64).max, dtype=np.uint64)
    end = np.zeros(len(pcs), dtype=np.uint64)
    widest = np.zeros(len(pcs), dtype=width.dtype)
    np.minimum.at(first, groups, lows)
    np.maximum.at(end, groups, highs)
    np.maximum.at(widest, groups, width)
    return {
        int(pc): (int(low), int(high), int(wide))
        for pc, low, high, wide in zip(
            pcs.tolist(), first.tolist(), end.tolist(), widest.tolist(), strict=True
        )
    }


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


@dataclasses.dataclass(frozen=True)
class AccessSplit:
    """The shared accesses of some PCs, issued as accesses of `piece` bytes in turn."""

    piece: int
    pcs: tuple[int, ...]


def splittable(trace: Trace, pc: int) -> bool:
    """Return whether a program can issue the accesses of a PC as narrower ones in turn.

    A plain load or store splits. An ldmatrix, a stmatrix, a cp.async, an atomic, and any
    access of a trace without the instruction listing keep their width.
    """
    if (trace.kind[trace.pc == pc] == Kind.ATOMIC).any():
        return False
    # The listing keeps the opcodes of the instructions with rules of their own alone.
    opcode = trace.opcode(pc)
    return opcode.split(".")[0] not in RULE_OPCODES if opcode else bool(trace.listing)


def keeps_aligned(change: Change, width: int) -> bool:
    """Return whether every aligned access of this width stays whole and aligned."""
    pad = change.pad_bytes if isinstance(change, Padding) else 0
    return change.keeps_whole(width) and pad % width == 0


def needed_split(
    trace: Trace, buffer: Buffer, change: Change, kept_pcs: Collection[int] = ()
) -> AccessSplit | None:
    """Return the accesses inside the buffer that the change has issued as narrowest ones.

    A change that breaks the alignment of the widest access lets the compiler issue only
    narrower ones, which the counts take as accesses of the narrowest piece. None stands for
    a change that keeps every access aligned, or for one that breaks an access that keeps
    its width or the alignment of the narrowest piece. The accesses of `kept_pcs` stay in place.
    """
    inside = lanes_inside(trace, buffer).any(axis=1) & ~np.isin(trace.pc, list(kept_pcs))
    if not inside.any():
        return None
    piece = smallest_piece(trace, inside)
    if keeps_aligned(change, int(trace.width[inside].max())) or not keeps_aligned(change, piece):
        return None
    pcs = tuple(np.unique(trace.pc[inside & (trace.width > piece)]).tolist())
    return AccessSplit(piece, pcs) if all(splittable(trace, pc) for pc in pcs) else None


def smallest_piece(trace: Trace, rows: np.ndarray) -> int:
    """Return the narrowest access that a split of the rows may issue.

    The narrowest access of the rows names their element, such as the float of a tile that
    16-byte loads also read, and a split never cuts an element or a word.
    """
    return max(int(trace.width[rows].min()), MIN_PIECE)


def split_accesses(trace: Trace, split: AccessSplit | None) -> tuple[Trace, np.ndarray]:
    """Return the trace with the shared accesses of the split issued as narrower ones in turn.

    The second value gives the row of the trace that each row comes from.
    """
    if split is None:
        return trace, np.arange(len(trace))
    rows = (
        (trace.space == Space.SHARED) & np.isin(trace.pc, split.pcs) & (trace.width > split.piece)
    )
    parts = np.where(rows, trace.width.astype(np.int64) // split.piece, 1)
    origin = np.repeat(np.arange(len(trace)), parts)
    narrow = trace.select(origin)
    # Part k of a split access starts k * piece bytes into the bytes of each lane.
    part = np.arange(len(origin)) - np.repeat(np.cumsum(parts) - parts, parts)
    split_rows = rows[origin]
    offsets = np.where(split_rows, part * split.piece, 0).astype(np.uint64)
    addresses = narrow.addr + offsets[:, None] * narrow.active()
    return narrow.with_addresses(addresses, np.where(split_rows, split.piece, narrow.width)), origin


def apply_layout_change(
    trace: Trace, buffer: Buffer, change: Change, kept_pcs: Collection[int] = ()
) -> Trace:
    """Return the trace with every shared access inside the buffer moved by the change.

    The accesses of `kept_pcs`, such as a loop that clears the buffer in storage order, stay
    in place, which only a change that permutes the buffer allows.
    """
    if kept_pcs and isinstance(change, Padding):
        raise ValueError("a padding moves every access of the buffer and keeps none in place")
    if kept_pcs and isinstance(change, LineXor) and change.columns < change.row_elements:
        raise ValueError("a loop over the whole buffer cannot stay in place in packed rows")
    return trace.with_addresses(BufferLanes(trace, buffer, kept_pcs).moved(change))


class BufferLanes:
    """The shared lanes of a trace inside a buffer and above it, found once for many changes."""

    def __init__(self, trace: Trace, buffer: Buffer, kept_pcs: Collection[int] = ()) -> None:
        self.trace = trace
        self.buffer = buffer
        inside = lanes_inside(trace, buffer)
        if kept_pcs:
            inside &= ~np.isin(trace.pc, list(kept_pcs))[:, None]
        self.rows, self.lanes = np.nonzero(inside)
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
        if isinstance(change, LineXor) and change.leaves_out(offsets).any():
            raise ValueError(
                f"an access of the trace uses more than the first {change.columns} columns"
            )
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


def compare_layout_counters(
    trace: Trace,
    buffer: Buffer,
    change: Change,
    split: AccessSplit | None = None,
    kept_pcs: Collection[int] = (),
) -> list[Comparison]:
    """Return the counters before and after the change of every instruction it affects.

    After the change, the accesses of a split go as narrower ones in turn, and those of
    `kept_pcs` stay in place.
    """
    narrow, origin = split_accesses(trace, split)
    changed = apply_layout_change(narrow, buffer, change, kept_pcs)
    active = narrow.active()
    shared = (narrow.space == Space.SHARED)[:, None] & active
    moved = ((changed.addr != narrow.addr) & active).any(axis=1) | (
        shared & buffer.contains(narrow.addr)
    ).any(axis=1)
    affected = np.zeros(len(trace), dtype=bool)
    affected[origin[moved]] = True
    # The global side of a copy into the buffer counts its sectors from the rows it writes.
    partners = trace.copy_partners
    affected[[partners[row] for row in np.flatnonzero(affected).tolist() if row in partners]] = True
    rows = rows_of_instructions(trace, affected)
    narrow_rows = rows[origin]
    before = count_instructions(trace.select(rows))
    after = count_instructions(changed.select(narrow_rows))
    # Counting a subset numbers its rows from zero, so worst rows map back to the trace.
    index, narrow_index = np.flatnonzero(rows), origin[narrow_rows]
    return [
        Comparison(_in_trace(old, index), _in_trace(new, narrow_index))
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
