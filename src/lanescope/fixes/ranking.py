import dataclasses
import math

import numpy as np

from lanescope.fixes.layouts import (
    Buffer,
    BufferLanes,
    Change,
    ColumnMajor,
    Padding,
    XorSwizzle,
    apply_layout_change,
    buffer_choices,
    lanes_inside,
    rows_of_instructions,
    split_pcs,
)
from lanescope.model import batch_counts
from lanescope.model.counters import count_instructions, distinct_rows
from lanescope.model.data_dependence import data_dependent
from lanescope.trace import Kind, Trace

# A pad of p bytes and one of p + 128 bytes put every word in the same bank.
MAX_PAD = 124
MAX_SWIZZLE_BITS = 5
MAX_SWIZZLE_BASE = 7
MAX_SHIFT = 10
MIN_ROW = 16
MAX_ELEMENT = 16
# Among changes of equal counts and bytes, a column layout needs no arithmetic per access.
KIND_ORDER = {ColumnMajor: 0, XorSwizzle: 1, Padding: 2}


@dataclasses.dataclass(frozen=True)
class Suggestion:
    """One layout change with the counts it predicts for the buffer.

    The counts cover the instructions of the buffer whose lane patterns the layout fixes,
    or every instruction of the buffer when all of them follow the input values. The
    excess sectors are those of the global reads of every cp.async that fills the buffer,
    which a change can raise by splitting the pairs of lanes of a 16-byte copy.
    """

    change: Change
    wavefronts_before: int
    wavefronts_after: int
    excessive_before: int
    excessive_after: int
    excessive_sectors_before: int
    excessive_sectors_after: int
    extra_bytes: int


@dataclasses.dataclass(frozen=True)
class DependentInstruction:
    """An instruction of the buffer whose conflicts follow the input values.

    Its excess after is the one under the best change, or the one before without a change.
    """

    pc: int
    kind: Kind
    width: int
    excessive_before: int
    excessive_after: int


@dataclasses.dataclass(frozen=True)
class LayoutSearch:
    """The ranked changes of one buffer and the instructions that the ranking leaves out.

    The ranking leaves out the instructions in `dependent`, unless no other instruction
    falls inside the buffer, which `ranks_dependent` tells. `tried` counts the candidate
    changes that fit the buffer and its accesses.
    """

    buffer: Buffer
    suggestions: tuple[Suggestion, ...]
    tried: int
    dependent: tuple[DependentInstruction, ...]
    ranks_dependent: bool
    split_pcs: tuple[int, ...]

    @property
    def removed(self) -> int:
        """Return the excess wavefronts that the best change removes."""
        if not self.suggestions:
            return 0
        return self.suggestions[0].excessive_before - self.suggestions[0].excessive_after


@dataclasses.dataclass(frozen=True)
class InstructionSearch:
    """The searches of the range of one PC and of the range grown through overlaps.

    `grown` is None when no other instruction reaches past the range of the PC, and
    either search is None when its buffer cuts through an access. `best` removes the
    most excess wavefronts, and the grown range wins a tie, since it covers whole arrays.
    """

    pc: int
    own: LayoutSearch | None
    grown: LayoutSearch | None
    best: LayoutSearch


def divisors(number: int) -> list[int]:
    """Return the divisors of a positive number in ascending order."""
    small = [d for d in range(1, math.isqrt(number) + 1) if number % d == 0]
    large = [number // d for d in reversed(small) if d * d != number]
    return small + large


def layout_candidates(buffer: Buffer, widest: int) -> list[Change]:
    """Return the changes that keep accesses of `widest` bytes whole and aligned.

    The paddings add every multiple of the access width up to MAX_PAD bytes to rows that
    cut the buffer into two or more, since a pad after the only row moves nothing inside
    the buffer. The swizzles and column layouts add no bytes.
    """
    unit = max(widest, 4)
    rows = divisors(buffer.size)[:-1]
    found: list[Change] = [
        Padding(row, pad)
        for row in rows
        if row >= max(MIN_ROW, unit) and row % unit == 0
        for pad in range(unit, MAX_PAD + 1, unit)
    ]
    for base in range(max(widest.bit_length() - 1, 2), MAX_SWIZZLE_BASE + 1):
        for bits in range(1, MAX_SWIZZLE_BITS + 1):
            for shift in range(bits, MAX_SHIFT + 1):
                # A swizzle whose source bits lie above every offset of the buffer moves nothing.
                fits = buffer.size % (1 << (base + bits)) == 0
                if fits and (buffer.size - 1) >> (base + shift):
                    found.append(XorSwizzle(bits, base, shift))
    element = widest
    while element <= MAX_ELEMENT:
        found += [
            ColumnMajor.of_buffer(buffer, row, element)
            for row in rows
            if row > element and row % element == 0
        ]
        element *= 2
    return found


def search(trace: Trace, buffer: Buffer) -> LayoutSearch:
    """Return every candidate change that lowers the excess wavefronts of the buffer, best first."""
    on_buffer = lanes_inside(trace, buffer).any(axis=1)
    if not on_buffer.any():
        raise ValueError("no shared access of the trace falls inside the buffer")
    dependent = on_buffer & _dependent_rows(trace, on_buffer)
    ranks_dependent = bool((on_buffer == dependent).all())
    ranked = on_buffer if ranks_dependent else on_buffer & ~dependent
    counts = _CandidateCounts(trace.select(ranked), buffer)
    wavefronts_before, excessive_before, sectors_before = counts.totals(None)
    found = []
    for change in layout_candidates(buffer, int(trace.width[on_buffer].max())):
        try:
            wavefronts_after, excessive_after, sectors_after = counts.totals(change)
        except ValueError:
            continue
        found.append(
            Suggestion(
                change=change,
                wavefronts_before=wavefronts_before,
                wavefronts_after=wavefronts_after,
                excessive_before=excessive_before,
                excessive_after=excessive_after,
                excessive_sectors_before=sectors_before,
                excessive_sectors_after=sectors_after,
                extra_bytes=change.extra_bytes(buffer),
            )
        )
    better = sorted(
        _without_wider_pads([s for s in found if s.excessive_after < s.excessive_before]),
        key=suggestion_sort_key,
    )
    best = better[0].change if better else None
    return LayoutSearch(
        buffer=buffer,
        suggestions=tuple(better),
        tried=len(found),
        dependent=_dependent_excess(trace, buffer, dependent, best),
        ranks_dependent=ranks_dependent,
        split_pcs=tuple(split_pcs(trace, buffer)),
    )


def search_instruction(trace: Trace, pc: int) -> InstructionSearch:
    """Return the searches of the buffers that the shared accesses of one PC suggest."""
    found: list[LayoutSearch | None] = []
    error = None
    for buffer in buffer_choices(trace, pc):
        try:
            found.append(search(trace, buffer))
        except ValueError as reason:
            found.append(None)
            error = reason
    done = [item for item in found if item is not None]
    if not done:
        assert error is not None
        raise error
    grown = found[1] if len(found) > 1 else None
    best = max(done, key=lambda item: (item.removed, item is grown))
    return InstructionSearch(pc=pc, own=found[0], grown=grown, best=best)


def suggestion_sort_key(suggestion: Suggestion) -> tuple[int, ...]:
    """Return the order of a suggestion: fewest excess wavefronts, sectors, and bytes first.

    Among equals, a column layout comes before a swizzle, a swizzle with fewer bits and
    a smaller shift first, and a padding or a column layout of a larger row first, since
    a padding of the declared row changes one declaration and no index.
    """
    change = suggestion.change
    if isinstance(change, XorSwizzle):
        detail = (change.bits, change.shift, change.base)
    elif isinstance(change, ColumnMajor):
        detail = (change.element_bytes, -change.row_bytes, 0)
    else:
        detail = (-change.row_bytes, change.pad_bytes, 0)
    return (
        suggestion.excessive_after,
        suggestion.excessive_sectors_after,
        suggestion.extra_bytes,
        KIND_ORDER[type(change)],
        *detail,
    )


def _without_wider_pads(found: list[Suggestion]) -> list[Suggestion]:
    """Return the suggestions without each padding that a smaller pad of its row matches."""
    pads: dict[int, list[Suggestion]] = {}
    for item in found:
        if isinstance(item.change, Padding):
            pads.setdefault(item.change.row_bytes, []).append(item)
    return [
        item
        for item in found
        if not isinstance(item.change, Padding)
        or not any(
            other.extra_bytes < item.extra_bytes
            and other.excessive_after <= item.excessive_after
            and other.excessive_sectors_after <= item.excessive_sectors_after
            for other in pads[item.change.row_bytes]
        )
    ]


class _CandidateCounts:
    """The distinct accesses of a buffer, counted as they lie and under candidate changes."""

    def __init__(self, accesses: Trace, buffer: Buffer) -> None:
        # A change moves equal rows alike, so each distinct row is moved and counted once and
        # weighted by its repeats. Recordings repeat each access in many CTAs.
        rows, self.repeats = distinct_rows(accesses)
        self.accesses = accesses.select(rows)
        self.lanes = BufferLanes(self.accesses, buffer)
        # Each change writes its addresses into one copy, which spares the column checks of a
        # new trace per change. These cost about as much as the count itself.
        self.moved = self.accesses.with_addresses(self.accesses.addr.copy())

    def totals(self, change: Change | None) -> tuple[int, int, int]:
        """Return the wavefronts, excess wavefronts, and excess copy sectors after a change."""
        counted = self.accesses
        if change is not None:
            self.moved.addr[...] = self.lanes.moved(change)
            counted = self.moved
        # Every row is a shared access, as only those fall inside a buffer. The shared row of
        # a copy also gives the reads of its global side.
        measured = batch_counts.row_counts(counted)
        reads = batch_counts.copy_read_excess(counted)
        return (
            int(self.repeats @ measured.achieved),
            int(self.repeats @ measured.excessive),
            int(self.repeats @ reads),
        )


def _dependent_rows(trace: Trace, on_buffer: np.ndarray) -> np.ndarray:
    """Return the rows of the instructions of the buffer whose conflicts follow the input values."""
    # The judgment of an instruction reads all its rows and no other instruction.
    instructions = trace.select(rows_of_instructions(trace, on_buffer))
    found = np.zeros(len(trace), dtype=bool)
    for pc, space, kind, width in data_dependent(instructions, count_instructions(instructions)):
        place = (trace.pc == pc) & (trace.space == space)
        found |= place & (trace.kind == kind) & (trace.width == width)
    return found


def _dependent_excess(
    trace: Trace, buffer: Buffer, rows: np.ndarray, change: Change | None
) -> tuple[DependentInstruction, ...]:
    if not rows.any():
        return ()
    accesses = trace.select(rows)
    before = count_instructions(accesses)
    after = before
    if change is not None:
        after = count_instructions(apply_layout_change(accesses, buffer, change))
    return tuple(
        DependentInstruction(old.pc, old.kind, old.width, old.excessive, new.excessive)
        for old, new in zip(before, after, strict=True)
    )
