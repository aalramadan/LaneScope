import dataclasses
import math
from collections.abc import Collection, Generator, Mapping, Sequence
from typing import Any

import numpy as np

from lanescope.fixes.layouts import (
    AccessSplit,
    Buffer,
    BufferLanes,
    Change,
    ColumnMajor,
    LineXor,
    Padding,
    XorSwizzle,
    buffer_choices,
    lanes_inside,
    later_shift,
    smallest_piece,
    split_pcs,
    splittable,
)
from lanescope.fixes.line_xor_search import line_xor_candidates
from lanescope.fixes.repeated_rows import RepeatedRows
from lanescope.fixes.storage_sweeps import storage_order_stores
from lanescope.model import batch_counts, launch_limits
from lanescope.model.counters import (
    InstructionKey,
    count_instructions,
    pattern_classes,
)
from lanescope.model.data_dependence import data_dependent, may_follow_input
from lanescope.model.shared_memory import WAVEFRONT_BYTES, WORD_BYTES
from lanescope.trace import Kind, Space, Trace

# A pad of p bytes and one of p + 128 bytes put every word in the same bank.
MAX_PAD = 124
MAX_SWIZZLE_BITS = 5
MAX_SWIZZLE_BASE = 7
MAX_SHIFT = 10
MIN_ROW = 16
MAX_ELEMENT = 16
# Among changes of equal counts and bytes, a column layout needs no arithmetic per access.
KIND_ORDER = {ColumnMajor: 0, XorSwizzle: 1, Padding: 2, LineXor: 3}
# Among changes of equal counts, one that keeps the launch comes first and one that passes a
# shared memory limit last.
LAUNCH_ORDER = {
    launch_limits.Outcome.SAME_LAUNCH: 0,
    launch_limits.Outcome.FITS: 0,
    launch_limits.Outcome.FEWER_BLOCKS: 1,
    launch_limits.Outcome.OVER_LIMIT: 2,
}
KEEPS_LAUNCH = (launch_limits.Outcome.SAME_LAUNCH, launch_limits.Outcome.FITS)
# The metadata of a trace that the counts of its accesses, their splits, and buffers read.
COUNTED_METADATA = ("arch", "opcodes", "listing", "lines", "origins")
# The most rows that one count of many candidate changes stacks, which bounds its memory.
STACKED_ROWS = 1 << 15
# Past this many distinct rows, the instructions that follow the input values count each
# change on a sample of their rows, and the changes that do best there count in full.
EXACT_VALUE_ROWS = 512
SAMPLE_ROWS = 512
SHORTLIST = 8
# A search that ranks by the other instructions counts in full only the few changes that the
# sample finds best for those that follow the input values: for the note on them, no more.
FIXED_SHORTLIST = 2
# A change helps conflicts that follow the input values when it removes a tenth of their
# excess in more warps than luck lowers under one of the changes tried, at odds of one in
# CHANCE. Each warp reads values of its own, while a layout acts alike in every warp.
MEANINGFUL_SHARE = 10
CHANCE = 100
# Past EXACT_FIXED_ROWS distinct rows, as in a histogram, the other instructions count each
# change on FIXED_SAMPLE_ROWS of their rows. Up to FIXED_COUNTED changes count in full: the
# FIXED_SURE best estimates and every other estimate below the layout as it lies.
EXACT_FIXED_ROWS = 1 << 15
FIXED_SAMPLE_ROWS = 1 << 13
FIXED_COUNTED = 48
FIXED_SURE = 8
# The counts of no rows, for a search without rows of one kind.
_NOTHING = (np.zeros(1), np.zeros(1))


@dataclasses.dataclass(frozen=True)
class WarpSpread:
    """The warps whose excess a change lowers, of the warps with excess before it."""

    lowered: int
    with_excess: int

    def beats_chance(self, tried: int) -> bool:
        """Return whether luck lowers this many blocks under one of `tried` changes rarely.

        Under luck, each warp falls or not as a coin does, and the odds of this many falls
        or more, times the changes tried, stay below one in CHANCE.
        """
        if 2 * self.lowered <= self.with_excess:
            return False
        tail = sum(
            math.comb(self.with_excess, count)
            for count in range(self.lowered, self.with_excess + 1)
        )
        return tail * max(tried, 1) * CHANCE < 1 << self.with_excess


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
    # What the extra bytes do to the launch, or None for a trace without device facts.
    launch: launch_limits.LayoutVerdict | None = None
    # In a search ranked on the recorded values, the warps whose excess it lowers.
    warps: WarpSpread | None = None
    # The accesses that the change splits, or None for a change that keeps every access whole.
    split: AccessSplit | None = None
    # The stores that keep their storage order, which holds where they write one value.
    kept_pcs: tuple[int, ...] = ()

    @property
    def keeps_launch(self) -> bool:
        """Return whether the change keeps the blocks per SM and stays inside the limit."""
        return self.launch is None or self.launch.outcome in KEEPS_LAUNCH


@dataclasses.dataclass(frozen=True)
class LaunchCheck:
    """The recorded launch of a trace, which a change that adds shared memory may alter."""

    threads: int
    shared: launch_limits.BlockShared
    limits: launch_limits.DeviceLimits
    registers: int | None = None
    static_bytes: int | None = None
    dynamic_limit: int | None = None
    driver_blocks: int | None = None

    @property
    def blocks(self) -> launch_limits.ResidentBlocks:
        """Return the blocks per SM of the recorded launch."""
        return launch_limits.resident_blocks(
            self.threads, self.shared.bytes, self.limits, self.registers, self.driver_blocks
        )

    def verdict(
        self, extra_bytes: int, buffer: Buffer | None = None
    ) -> launch_limits.LayoutVerdict:
        """Return what adding `extra_bytes` of shared memory to every block does to the launch.

        The buffer tells a static array from dynamic shared memory, which have other limits.
        A kernel without static shared memory has only dynamic memory to pad.
        """
        static_buffer = False if self.static_bytes == 0 else None
        if buffer is not None and self.static_bytes is not None:
            static_end = self.limits.reserved_shared_bytes_per_block + self.static_bytes
            static_buffer = buffer.start < static_end
        return launch_limits.layout_verdict(
            self.shared,
            extra_bytes,
            self.threads,
            self.limits,
            self.registers,
            static_bytes=self.static_bytes,
            dynamic_limit=self.dynamic_limit,
            static_buffer=static_buffer,
            driver_blocks=self.driver_blocks,
        )


@dataclasses.dataclass(frozen=True)
class DependentInstruction:
    """An instruction of the buffer whose conflicts follow the input values.

    Its excess after is the one under the best change, or the one before without a change.
    The fewest is its lowest excess under a change counted in full, with that change and its
    warps: the first change that helps it, or the one that lowers it most when none helps.
    """

    pc: int
    kind: Kind
    width: int
    excessive_before: int
    excessive_after: int
    fewest_excessive: int
    fewest_change: Change | None
    fewest_warps: WarpSpread | None
    layout_helps: bool


@dataclasses.dataclass(frozen=True)
class Screen:
    """How a search of many distinct accesses estimated each change before it counted the best.

    `sample` rows of the `distinct` accesses of the buffer gave an estimate of each change,
    and the `counted` best estimates counted in full, which alone the search lists.
    """

    sample: int
    distinct: int
    counted: int


@dataclasses.dataclass(frozen=True)
class LayoutSearch:
    """The ranked changes of one buffer and the instructions that the ranking leaves out.

    The ranking leaves out the instructions in `dependent`, unless the search starts from
    one of them or no other instruction falls inside the buffer, which `ranks_dependent`
    tells. `tried` counts the candidate changes that fit the buffer and its accesses.
    `value_counts` gives the excess of each instruction in `dependent` under each change
    counted in full, every change tried unless the instructions have too many rows. In a
    search ranked on the recorded values, each change lowers the excess in more warps than
    luck does.
    """

    buffer: Buffer
    suggestions: tuple[Suggestion, ...]
    tried: int
    dependent: tuple[DependentInstruction, ...]
    ranks_dependent: bool
    value_counts: tuple[tuple[Change, tuple[int, ...]], ...] = ()
    # The instructions with lanes inside and outside the buffer, which SearchCache.search names.
    split_pcs: tuple[int, ...] = ()
    # The counts of the buffer as it lies, on the instructions that the ranking counts.
    wavefronts_before: int = 0
    excessive_before: int = 0
    excessive_sectors_before: int = 0
    # Whether the counts take in the accesses above the buffer, which some padding alters.
    counts_above: bool = False
    screen: Screen | None = None

    def fewest_dependent(self, pcs: Collection[int]) -> tuple[int, int, Change | None]:
        """Return the excess of the instructions in `dependent` at the PCs, and their least.

        The least is the lowest excess under a change counted in full, given with the change,
        or the excess as it lies with None when no change lowers it.
        """
        picked = [index for index, item in enumerate(self.dependent) if item.pc in pcs]
        before = sum(self.dependent[index].excessive_before for index in picked)
        fewest, best = before, None
        for change, excess in self.value_counts:
            total = sum(excess[index] for index in picked)
            if total < fewest:
                fewest, best = total, change
        return before, fewest, best

    @property
    def removed(self) -> int:
        """Return the excess wavefronts that the best change removes."""
        if not self.suggestions:
            return 0
        return self.suggestions[0].excessive_before - self.suggestions[0].excessive_after


class SearchCache:
    """The searches of the buffers of one trace, kept for the next call on the same trace.

    The launch resources of the first search of a buffer hold for its later calls.
    """

    def __init__(self) -> None:
        self._trace: Trace | None = None
        self._shared = Trace.from_accesses([])
        self._searches: dict[tuple[Buffer, bool], LayoutSearch | ValueError] = {}
        self._judged: dict[InstructionKey, bool] = {}
        self._instructions: tuple[list[InstructionKey], np.ndarray] | None = None
        self._distinct: RepeatedRows | None = None
        self._loads: list[int] = []
        self._launch: tuple[list[Mapping[str, Any]], LaunchCheck | None] | None = None

    def shared_rows(self, trace: Trace) -> Trace:
        """Return the shared rows of the trace with the metadata that their counts and buffers read.

        Each subset of a trace checks its metadata again, which the source lines of a large
        kernel make slow. Each row of a copy keeps the global side of the copy.
        """
        if trace is not self._trace:
            self._trace, self._searches, self._judged = trace, {}, {}
            self._instructions = self._distinct = self._launch = None
            self._loads = np.unique(trace.pc[trace.kind == Kind.LOAD]).tolist()
            shared = trace.select(trace.space == Space.SHARED)
            self._shared = shared.with_metadata_fields(COUNTED_METADATA)
        return self._shared

    def distinct_rows(self, trace: Trace) -> RepeatedRows:
        """Return the shared rows of the trace as its distinct accesses and their repeats."""
        shared = self.shared_rows(trace)
        if self._distinct is None:
            self._distinct = RepeatedRows.of_trace(shared)
        return self._distinct

    def launch_check(
        self, trace: Trace, launch_resources: Sequence[Mapping[str, Any]]
    ) -> LaunchCheck | None:
        """Return launch_check of the trace, from memory for the resources of the last call."""
        self.shared_rows(trace)
        resources = list(launch_resources)
        if self._launch is None or self._launch[0] != resources:
            self._launch = resources, launch_check(trace, resources)
        return self._launch[1]

    def dependent_accesses(self, picked: np.ndarray) -> np.ndarray:
        """Return the accesses of the instructions of the picked ones that follow the input values.

        The accesses are those of distinct_rows, of the trace it last took. Each instruction is
        judged once on all its rows and no other instruction.
        """
        assert self._distinct is not None
        accesses, classes = self._distinct.accesses, self._distinct.classes
        if self._instructions is None:
            keys = np.column_stack([accesses.pc, accesses.space, accesses.kind, accesses.width])
            found, group = np.unique(keys.astype(np.uint64), axis=0, return_inverse=True)
            self._instructions = [tuple(key) for key in found.tolist()], group.reshape(-1)
        named, group = self._instructions
        wanted = np.unique(group[picked])
        unknown = [index for index in wanted.tolist() if named[index] not in self._judged]
        if unknown:
            distinct = np.bincount(group, minlength=len(named))
            recorded = np.bincount(group[classes], minlength=len(named))
            varied = [at for at in unknown if may_follow_input(recorded[at], distinct[at])]
            follows = set()
            if varied:
                rows = self._shared.select(np.isin(group, varied)[classes])
                follows = data_dependent(rows, count_instructions(rows))
            self._judged |= {named[index]: named[index] in follows for index in unknown}
        follows = np.array([self._judged.get(key, False) for key in named], dtype=bool)
        return follows[group] & np.isin(group, wanted)

    def search(
        self,
        trace: Trace,
        buffer: Buffer,
        launch_resources: Sequence[Mapping[str, Any]],
        values: bool = False,
    ) -> LayoutSearch:
        """Return the search of a buffer of the trace, from memory after the first call.

        `values` ranks the changes on the recorded values of every instruction of the buffer.
        """
        rows = self.distinct_rows(trace)
        if (buffer, values) not in self._searches:
            try:
                launch = self.launch_check(trace, launch_resources)
                on_buffer = lanes_inside(rows.accesses, buffer).any(axis=1)
                follows = self.dependent_accesses(on_buffer)
                found = _search(rows, buffer, launch, values, on_buffer, follows)
                found = _with_split_layouts(found, rows, buffer, launch, values, on_buffer, follows)
                found = _with_line_xors(found, rows, buffer, launch, on_buffer, follows)
                found = _with_kept_stores(
                    found, rows, buffer, launch, on_buffer, follows, self._loads
                )
                self._searches[buffer, values] = dataclasses.replace(
                    found, split_pcs=tuple(split_pcs(rows.accesses, buffer))
                )
            except ValueError as error:
                self._searches[buffer, values] = error
        found = self._searches[buffer, values]
        if isinstance(found, ValueError):
            raise found
        return found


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
    unit = widest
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


def launch_check(
    trace: Trace, launch_resources: Sequence[Mapping[str, Any]] = ()
) -> LaunchCheck | None:
    """Return the recorded launch of a trace, or None without its block size and device facts.

    The launch resources that `lanescope time` measured make the shared memory of a block
    exact and give the registers that the driver allocates. Without them the shared memory
    is a lower bound, and the registers are those that the compiler gives.
    """
    limits = launch_limits.device_limits(trace.metadata)
    threads = launch_limits.block_threads(trace.metadata)
    if limits is None or threads is None:
        return None
    return LaunchCheck(
        threads,
        launch_limits.block_shared(trace, limits, launch_resources),
        limits,
        launch_limits.block_registers(trace, launch_resources),
        launch_limits.block_static_bytes(trace, launch_resources),
        launch_limits.dynamic_shared_limit(trace.metadata),
        launch_limits.driver_blocks(trace.metadata),
    )


def search(
    trace: Trace,
    buffer: Buffer,
    launch_resources: Sequence[Mapping[str, Any]] = (),
    searches: SearchCache | None = None,
) -> LayoutSearch:
    """Return every candidate change that lowers the excess wavefronts of the buffer, best first.

    With the device facts of the trace, each change also says what it does to the launch.
    `searches` keeps the search of each buffer of the trace for the next call on it.
    """
    return (searches or SearchCache()).search(trace, buffer, launch_resources)


def _search(
    rows: RepeatedRows,
    buffer: Buffer,
    launch: LaunchCheck | None,
    values: bool,
    on_buffer: np.ndarray,
    follows: np.ndarray,
    candidates: list[Change] | None = None,
) -> LayoutSearch:
    """Return the search of a buffer in the distinct shared rows of a trace.

    `values` ranks the changes on the recorded values of the instructions that follow the
    input values as well. Otherwise the ranking counts the other instructions alone.
    `on_buffer` marks the accesses with lanes inside the buffer and `follows` those of the
    instructions that follow the input values. `candidates` replaces the changes that keep
    the widest access of the buffer whole.
    """
    if not on_buffer.any():
        raise ValueError("no shared access of the trace falls inside the buffer")
    dependent = on_buffer & follows
    fixed = on_buffer & ~dependent
    ranks_dependent = values or not fixed.any()
    if candidates is None:
        candidates = layout_candidates(buffer, int(rows.accesses.width[on_buffer].max()))
    changes: list[Change | None] = [None, *candidates]
    fixed_counts = None
    nothing = [_NOTHING] * len(changes)
    counted: list[tuple[np.ndarray, ...] | None] = nothing
    screen = None
    exact_places: set[int] | None = None
    if fixed.any() and not ranks_dependent:
        fixed_rows = rows.select(fixed)
        fixed_counts = _CandidateCounts(fixed_rows, buffer)
        if len(fixed_rows.accesses) > EXACT_FIXED_ROWS and len(fixed_rows) > FIXED_SAMPLE_ROWS:
            counted, exact_places, screen = _screened_counts(
                fixed_counts, fixed_rows, buffer, launch, changes
            )
        else:
            counted = fixed_counts.counted(changes)
    found_values = None
    if dependent.any():
        counts = on_buffer if ranks_dependent else dependent
        found_values = _ValueCounts(rows.select(counts), buffer, dependent[counts])
    estimates = found_values.estimate(changes) if found_values else nothing
    fitting = [
        place
        for place in range(1, len(changes))
        if counted[place] is not None and estimates[place] is not None
    ]
    exact: dict[int, tuple[np.ndarray, ...]] = {}
    if found_values is not None:
        shortlist = SHORTLIST if ranks_dependent else FIXED_SHORTLIST
        exact = found_values.exact(
            _value_choices(
                counted if fixed_counts else None, estimates, fitting, found_values, shortlist
            )
        )
    if ranks_dependent:
        assert found_values is not None
        totals = {place: _total(found) for place, found in exact.items()}
        sectors_from = found_values.full
    else:
        totals = {
            place: _total(counted[place])
            for place in (0, *fitting)
            if exact_places is None or place in exact_places
        }
        sectors_from = fixed_counts
    assert sectors_from is not None
    shifted = _counts_above(rows, buffer, on_buffer, changes, list(totals))
    for place, (wavefronts, excessive, _) in shifted.items():
        totals[place] = (totals[place][0] + wavefronts, totals[place][1] + excessive)
    wavefronts_before, excessive_before = totals[0]
    lower = [place for place in fitting if place in totals and totals[place][1] < excessive_before]
    sectors = sectors_from.copy_sectors([changes[place] for place in (0, *lower)])
    if shifted:
        sectors = [
            found + shifted[place][2] for place, found in zip((0, *lower), sectors, strict=True)
        ]
    found = []
    for place, sectors_after in zip(lower, sectors[1:], strict=True):
        change = changes[place]
        assert change is not None
        found.append(
            Suggestion(
                change=change,
                wavefronts_before=wavefronts_before,
                wavefronts_after=totals[place][0],
                excessive_before=excessive_before,
                excessive_after=totals[place][1],
                excessive_sectors_before=sectors[0],
                excessive_sectors_after=sectors_after,
                extra_bytes=change.extra_bytes(buffer),
                launch=launch.verdict(change.extra_bytes(buffer), buffer) if launch else None,
            )
        )
    better = sorted(_without_wider_pads(found), key=suggestion_sort_key)
    if ranks_dependent:
        assert found_values is not None
        better = found_values.beating_luck(better, changes, len(fitting))
    best = changes.index(better[0].change) if better else 0
    instructions: list[DependentInstruction] = []
    if found_values is not None:
        if best not in exact:
            exact |= found_values.exact([best])
        instructions = found_values.dependent_instructions(exact, best, changes, len(fitting))
    return LayoutSearch(
        buffer=buffer,
        suggestions=tuple(better),
        tried=len(fitting),
        dependent=tuple(instructions),
        ranks_dependent=ranks_dependent,
        value_counts=tuple(
            (change, tuple(exact[place][1][found_values.dependent_groups].tolist()))
            for place, change in enumerate(changes)
            if change is not None and place in exact and found_values is not None
        ),
        wavefronts_before=wavefronts_before,
        excessive_before=excessive_before,
        excessive_sectors_before=sectors[0],
        counts_above=bool(shifted),
        screen=screen,
    )


def _leaves_nothing(search: LayoutSearch) -> bool:
    """Return whether the best change leaves no excess wavefronts and no excess sectors."""
    best = search.suggestions[0] if search.suggestions else None
    return best is not None and best.excessive_after == best.excessive_sectors_after == 0


def _with_line_xors(
    search: LayoutSearch,
    rows: RepeatedRows,
    buffer: Buffer,
    launch: LaunchCheck | None,
    on_buffer: np.ndarray,
    follows: np.ndarray,
) -> LayoutSearch:
    """Add the packings of the rows with an XOR per line that at least halve the excess left.

    The excess left is that of the best other change. The index of a packing takes more
    arithmetic, and masks fitted to addresses without a pattern gain a few percent by luck. A
    search ranked on the recorded values gets no packing for the same reason.
    """
    left = min(
        (item.excessive_after for item in search.suggestions), default=search.excessive_before
    )
    if search.ranks_dependent or not left:
        return search
    fixed = rows.select(on_buffer & ~follows)
    repeats = np.bincount(fixed.classes, minlength=len(fixed.accesses))
    element = max(int(rows.accesses.width[on_buffer].max()), WORD_BYTES)
    rival = next((item.change for item in search.suggestions if item.split is None), None)
    used = rows.accesses.addr[lanes_inside(rows.accesses, buffer)] - np.uint64(buffer.start)
    fitted = line_xor_candidates(fixed.accesses, repeats, buffer, element, rival, used)
    if not fitted:
        return search
    other = _search(rows, buffer, launch, False, on_buffer, follows, fitted)
    better = [item for item in other.suggestions if 2 * item.excessive_after <= left]
    found = _ranked_with(search, [*search.suggestions, *better], other)
    return dataclasses.replace(found, tried=search.tried + other.tried)


def _with_split_layouts(
    search: LayoutSearch,
    rows: RepeatedRows,
    buffer: Buffer,
    launch: LaunchCheck | None,
    values: bool,
    on_buffer: np.ndarray,
    follows: np.ndarray,
) -> LayoutSearch:
    """Add the changes that break the alignment of the wide plain accesses of the buffer.

    The compiler issues such accesses as narrower ones, therefore each change that keeps
    only the narrowest piece aligned is tried on the trace with every wider plain load and
    store of the buffer issued as accesses of that piece, 4 bytes for a float, in turn. It
    joins the search when it leaves less excess than the buffer has on the same
    instructions. A search ranked on the recorded values judges each change by warps
    against the trace as it lies, which a split changes, and gets no such changes. A search
    whose best change leaves no excess wavefronts and no excess sectors gets none either,
    since no split ranks above it.
    """
    if search.ranks_dependent or _leaves_nothing(search):
        return search
    trace = rows.accesses
    widest = int(trace.width[on_buffer].max())
    # Rows below the buffer move under no change.
    moving = on_buffer | (trace.active() & (trace.addr >= buffer.end)).any(axis=1)
    piece = smallest_piece(trace, on_buffer)
    pcs = tuple(np.unique(trace.pc[on_buffer & (trace.width > piece)]).tolist())
    whole = set(layout_candidates(buffer, widest))
    fresh = [change for change in layout_candidates(buffer, piece) if change not in whole]
    if not fresh or not all(splittable(trace, pc) for pc in pcs):
        return search
    split = AccessSplit(piece, pcs)
    narrow, origin = rows.select(moving).split(split)
    # Each part of a split access lies inside the buffer and follows the input as the whole
    # access does.
    other = _search(
        narrow, buffer, launch, values, on_buffer[moving][origin], follows[moving][origin], fresh
    )
    found = [
        *search.suggestions,
        *(
            dataclasses.replace(
                item,
                wavefronts_before=search.wavefronts_before,
                excessive_before=search.excessive_before,
                excessive_sectors_before=search.excessive_sectors_before,
                split=split,
            )
            for item in other.suggestions
            if item.excessive_after < search.excessive_before
        ),
    ]
    return dataclasses.replace(
        _ranked_with(search, found, other),
        tried=search.tried + other.tried,
        counts_above=search.counts_above or other.counts_above,
    )


def _ranked_with(
    search: LayoutSearch, found: list[Suggestion], other: LayoutSearch
) -> LayoutSearch:
    """Return the search with its suggestions in `found`, some of which come from `other`."""
    better = tuple(sorted(found, key=suggestion_sort_key))
    dependent = {item.pc: item for item in search.dependent}
    # The instructions that follow the input give their excess under the first change.
    if better and better[0] not in search.suggestions:
        dependent |= {
            item.pc: dataclasses.replace(dependent[item.pc], excessive_after=item.excessive_after)
            for item in other.dependent
        }
    return dataclasses.replace(search, suggestions=better, dependent=tuple(dependent.values()))


def _with_kept_stores(
    search: LayoutSearch,
    rows: RepeatedRows,
    buffer: Buffer,
    launch: LaunchCheck | None,
    on_buffer: np.ndarray,
    follows: np.ndarray,
    loads: Collection[int],
) -> LayoutSearch:
    """Add the changes under which the loops that sweep the buffer keep their storage order.

    A change that permutes the elements moves every access but those of storage_order_stores.
    It joins the search when it leaves less excess than the buffer has and than the same
    change with every access moved. A padding grows the buffer past the end of such a loop.
    """
    if search.ranks_dependent:
        return search
    kept_pcs = storage_order_stores(rows, buffer, on_buffer, loads)
    moving = ~np.isin(rows.accesses.pc, kept_pcs)
    if not kept_pcs or not (on_buffer & moving & ~follows).any():
        return search
    widest = int(rows.accesses.width[on_buffer & moving].max())
    permuting = [
        change for change in layout_candidates(buffer, widest) if not isinstance(change, Padding)
    ]
    other = _search(
        rows.select(moving), buffer, launch, False, on_buffer[moving], follows[moving], permuting
    )
    wavefronts = search.wavefronts_before - other.wavefronts_before
    excessive = search.excessive_before - other.excessive_before
    moved = {item.change: item.excessive_after for item in search.suggestions if not item.split}
    found = [
        dataclasses.replace(
            item,
            wavefronts_before=search.wavefronts_before,
            wavefronts_after=item.wavefronts_after + wavefronts,
            excessive_before=search.excessive_before,
            excessive_after=item.excessive_after + excessive,
            kept_pcs=kept_pcs,
        )
        for item in other.suggestions
        if item.excessive_after + excessive < moved.get(item.change, search.excessive_before)
    ]
    return _ranked_with(search, [*search.suggestions, *found], other)


def _counts_above(
    rows: RepeatedRows,
    buffer: Buffer,
    on_buffer: np.ndarray,
    changes: Sequence[Change | None],
    places: list[int],
) -> dict[int, tuple[int, int, int]]:
    """Return the counts of the shared rows off the buffer that a padding moves, per change.

    A change moves a row without lanes inside the buffer only by the bytes that the buffer
    gains, which shift its lanes above the buffer. The wavefronts, excess wavefronts, and
    excess copy sectors of these rows join the counts of each change when some shift alters
    them, and the answer is empty otherwise.
    """
    trace = rows.accesses
    above = ~on_buffer & (trace.active() & (trace.addr >= buffer.end)).any(axis=1)
    below = (trace.active() & (trace.addr < buffer.start)).any(axis=1)
    shifts = {
        place: 0 if (change := changes[place]) is None else later_shift(buffer, change)
        for place in places
    }
    found: dict[int, tuple[int, int, int]] = dict.fromkeys(places, (0, 0, 0))
    # A row wholly above the buffer moves as a whole, and a move by whole 128-byte lines
    # keeps its counts. A row that reaches across the buffer moves only in part.
    for moved, period in ((above & ~below, WAVEFRONT_BYTES), (above & below, None)):
        if not moved.any():
            continue
        keys = {place: shift % period if period else shift for place, shift in shifts.items()}
        first = {key: place for place, key in reversed(keys.items())}
        counts = _CandidateCounts(rows.select(moved), buffer)
        picked = [changes[place] for place in first.values()]
        counted = counts.counted(picked)
        sectors = counts.copy_sectors(picked)
        by_key = {
            key: (*_total(totals), sector)
            for key, totals, sector in zip(first, counted, sectors, strict=True)
        }
        for place, key in keys.items():
            wavefronts, excessive, sector = by_key[key]
            total = found[place]
            found[place] = (total[0] + wavefronts, total[1] + excessive, total[2] + sector)
    if len(set(found.values())) == 1:
        return {}
    return found


def _value_choices(
    counted: Sequence[tuple[np.ndarray, ...] | None] | None,
    estimates: Sequence[tuple[np.ndarray, ...] | None],
    fitting: list[int],
    found: "_ValueCounts",
    shortlist: int,
) -> list[int]:
    """Return the places of the changes worth counting in full on the rows of the values.

    These are the best `shortlist` changes of the estimates by the excess of each instruction
    that follows the input values, of all of them, and of every row they count, and the best
    change of the other rows, which `counted` gives, or None without other rows.
    """
    if not fitting:
        return [0]
    excess = np.array([estimates[place][1] for place in fitting])  # type: ignore[index]
    picked = excess[:, found.dependent_groups]
    orders = [*picked.T, picked.sum(axis=1), excess.sum(axis=1)]
    chosen = {
        fitting[at] for order in orders for at in np.argsort(order, kind="stable")[:shortlist]
    }
    if counted is not None:
        others = [counted[place][1].sum() for place in fitting]  # type: ignore[index]
        chosen.add(fitting[int(np.argmin(others))])
    return [0, *sorted(chosen)]


def _total(counts: tuple[np.ndarray, ...] | None) -> tuple[int, int]:
    """Return the wavefronts and the excess wavefronts of all groups of a count."""
    assert counts is not None
    return int(round(counts[0].sum())), int(round(counts[1].sum()))


def search_instruction(
    trace: Trace,
    pc: int,
    launch_resources: Sequence[Mapping[str, Any]] = (),
    searches: SearchCache | None = None,
) -> InstructionSearch:
    """Return the searches of the buffers that the shared accesses of one PC suggest.

    When the conflicts of the PC follow the input values, the searches rank the changes on
    the recorded values. `searches` keeps the search of each buffer for the next instruction.
    """
    searches = searches or SearchCache()
    shared = searches.distinct_rows(trace).accesses
    # A search from an instruction that follows the input values ranks on the recorded values.
    values = bool(searches.dependent_accesses(shared.pc == pc).any())
    found: list[LayoutSearch | None] = []
    error = None
    for buffer in buffer_choices(shared, pc):
        try:
            found.append(searches.search(trace, buffer, launch_resources, values))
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
    """Return the order of a suggestion: fewest excess wavefronts and sectors first.

    Among equal counts, a change that moves every access comes before one that holds only
    where some stores write one value. Then a change that keeps every access whole comes before
    one that splits accesses. Then a change that keeps the launch comes before one that lowers the
    blocks per SM, and that one before one over a shared memory limit; then fewer bytes
    first. Among equals, a column layout comes before a swizzle, a swizzle with fewer bits
    and a smaller shift first, and a padding or a column layout of a larger row first,
    since a padding of the declared row changes one declaration and no index.
    """
    return (
        suggestion.excessive_after,
        suggestion.excessive_sectors_after,
        bool(suggestion.kept_pcs),
        suggestion.split is not None,
        LAUNCH_ORDER[suggestion.launch.outcome] if suggestion.launch else 0,
        suggestion.extra_bytes,
        *_change_order(suggestion.change),
    )


def _change_order(change: Change) -> tuple[int, ...]:
    """Return the order of a change among changes of equal counts, launch, and bytes."""
    if isinstance(change, XorSwizzle):
        detail = (change.bits, change.shift, change.base)
    elif isinstance(change, ColumnMajor):
        detail = (change.element_bytes, -change.row_bytes, 0)
    elif isinstance(change, LineXor):
        bits = sum(mask.bit_count() for mask in change.masks)
        detail = (bits, not change.by_columns, -change.row_bytes, *change.masks)
    else:
        detail = (-change.row_bytes, change.pad_bytes, 0)
    return (KIND_ORDER[type(change)], *detail)


def _screened_counts(
    full: "_CandidateCounts",
    rows: RepeatedRows,
    buffer: Buffer,
    launch: LaunchCheck | None,
    changes: Sequence[Change | None],
) -> tuple[list[tuple[np.ndarray, ...] | None], set[int], Screen]:
    """Return the counts of each change on a sample of the rows, the best of them in full.

    The places of the changes counted in full follow, with the screen that names them. A
    change keeps an estimate where it fits the sample and is not counted in full, and the
    order of equal estimates follows that of the suggestions.
    """
    # A fixed seed gives the same search on every run.
    picked = np.sort(np.random.default_rng(0).choice(len(rows), FIXED_SAMPLE_ROWS, replace=False))
    sample = _CandidateCounts(rows.sample(picked), buffer, weight=len(rows) / FIXED_SAMPLE_ROWS)
    estimates = sample.counted(changes)

    def order(place: int) -> tuple[float, ...]:
        change = changes[place]
        assert change is not None and estimates[place] is not None
        extra = change.extra_bytes(buffer)
        outcome = launch.verdict(extra, buffer).outcome if launch else None
        return (
            float(estimates[place][1].sum()),
            LAUNCH_ORDER[outcome] if outcome else 0,
            extra,
            *_change_order(change),
        )

    fitting = sorted(
        (place for place in range(1, len(changes)) if estimates[place] is not None), key=order
    )
    lie = float(estimates[0][1].sum())  # type: ignore[index]
    lower = sum(1 for place in fitting if order(place)[0] < lie)
    best = fitting[: min(max(FIXED_SURE, lower), FIXED_COUNTED)]
    chosen = [0, *best]
    found = list(estimates)
    for place, counts in zip(
        chosen, full.counted([changes[place] for place in chosen]), strict=True
    ):
        found[place] = counts
    return found, set(chosen), Screen(FIXED_SAMPLE_ROWS, len(rows.accesses), len(best))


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
    """The distinct accesses of some rows of a buffer, counted as they lie and under changes.

    Each access counts toward one of several groups, such as one per instruction, with a
    weight, which for a sample of rows is the number of rows that each one stands for.
    Without groups, the equal accesses of several instructions count once together.
    """

    def __init__(
        self,
        rows: RepeatedRows,
        buffer: Buffer,
        groups: np.ndarray | None = None,
        weight: float = 1.0,
    ) -> None:
        self.accesses, self.classes = rows.accesses, rows.classes
        if groups is None:
            first, merged = pattern_classes(rows.accesses)
            self.accesses, self.classes = rows.accesses.select(first), merged[rows.classes]
            groups = np.zeros(len(first), dtype=np.intp)
        self.shapes = batch_counts.RowShapes(self.accesses)
        self.lanes = BufferLanes(self.accesses, buffer)
        # Most accesses count from the bank of each lane alone, which a change finds faster.
        self.by_banks = self.shapes.counts_by_banks
        # Whole repeats keep the product in integers, which NumPy sums without BLAS threads.
        self.repeats = np.zeros((len(groups), int(groups.max(initial=0)) + 1), dtype=np.int64)
        self.repeats[np.arange(len(groups)), groups] = np.bincount(
            self.classes, minlength=len(groups)
        )
        self.weight = weight

    def counted(
        self, changes: Sequence[Change | None], labels: np.ndarray | None = None
    ) -> list[tuple[np.ndarray, ...] | None]:
        """Return the wavefronts and the excess wavefronts of each group after each change.

        A change that splits or misaligns an access does not fit and gets None, and None
        stands for the layout as it lies. With a label per row, the excess per label follows.
        """
        found: list[tuple[np.ndarray, ...] | None] = [None] * len(changes)
        for places, moved in self._stacks(changes):
            if self.by_banks:
                measured = self.shapes.bank_counts(moved)
            else:
                measured = self.shapes.counts(moved)
            achieved = self._per_change(measured.achieved, len(places))
            excessive = self._per_change(measured.excessive, len(places))
            rows = measured.excessive.reshape(len(places), -1)
            for index, place in enumerate(places):
                counts = (achieved[index], excessive[index])
                if labels is not None:
                    counts += (np.bincount(labels, weights=rows[index][self.classes]),)
                found[place] = counts
        return found

    def copy_sectors(self, changes: Sequence[Change | None]) -> list[int]:
        """Return the excess sectors of the global reads of the copies after each change.

        Each change must fit. The shared row of a copy gives the reads of its global side.
        """
        found = [0] * len(changes)
        if not self.accesses.copy_sources:
            return found
        if not self.shapes.reads_follow_writes:
            reads = self._per_change(self.shapes.copy_read_excess(), 1)
            return [int(round(reads.sum()))] * len(changes)
        for places, moved in self._stacks(changes):
            reads = self._per_change(self.shapes.copy_read_excess(moved), len(places))
            for index, place in enumerate(places):
                found[place] = int(round(reads[index].sum()))
        return found

    def _per_change(self, values: np.ndarray, changes: int) -> np.ndarray:
        return (values.reshape(changes, len(self.accesses)) @ self.repeats) * self.weight

    def _stacks(
        self, changes: Sequence[Change | None]
    ) -> Generator[tuple[list[int], np.ndarray], None, None]:
        """Yield the changes that fit, by their place, with the addresses of their moves stacked.

        One count of many changes spares the setup of a count per change, which costs more
        than the count of the few rows of a buffer.
        """
        per_stack = max(1, STACKED_ROWS // len(self.accesses))
        places: list[int] = []
        moves: list[np.ndarray] = []
        for place, change in enumerate(changes):
            try:
                moves.append(self.accesses.addr if change is None else self.lanes.moved(change))
            except ValueError:
                continue
            places.append(place)
            if len(moves) == per_stack:
                yield places, np.concatenate(moves)
                places, moves = [], []
        if moves:
            yield places, np.concatenate(moves)


class _ValueCounts:
    """The counts of the rows of a buffer that include those that follow the input values.

    Each instruction is a group. Up to EXACT_VALUE_ROWS distinct rows, each estimate counts
    in full. Past it, an estimate counts a fixed sample of SAMPLE_ROWS rows, and `exact`
    counts the chosen changes in full. Counts in full also give the excess of each group in
    each warp.
    """

    def __init__(self, rows: RepeatedRows, buffer: Buffer, follows_input: np.ndarray) -> None:
        accesses = rows.accesses
        keys = np.column_stack([accesses.pc, accesses.space, accesses.kind, accesses.width]).astype(
            np.uint64
        )
        found, groups = np.unique(keys, axis=0, return_inverse=True)
        groups = groups.reshape(-1)
        self.instructions: list[InstructionKey] = [tuple(key) for key in found.tolist()]
        self.dependent_groups = np.unique(groups[follows_input])
        _, warp_index = np.unique(rows.warps, return_inverse=True)
        self.warp_count = int(warp_index.max()) + 1
        self.labels = groups[rows.classes] * self.warp_count + warp_index.reshape(-1)
        self.full = _CandidateCounts(rows, buffer, groups)
        self.screen = self.full
        if len(accesses) > EXACT_VALUE_ROWS and len(rows) > SAMPLE_ROWS:
            # A fixed seed gives the same search on every run.
            picked = np.sort(np.random.default_rng(0).choice(len(rows), SAMPLE_ROWS, replace=False))
            sampled = np.unique(rows.classes[picked])
            weight = len(rows) / SAMPLE_ROWS
            self.screen = _CandidateCounts(rows.sample(picked), buffer, groups[sampled], weight)
        self._warps: dict[int, np.ndarray] = {}
        self._changes: Sequence[Change | None] = ()
        self._estimates: list[tuple[np.ndarray, ...] | None] = []

    def estimate(self, changes: Sequence[Change | None]) -> list[tuple[np.ndarray, ...] | None]:
        """Return the wavefronts and the excess of each group after each change."""
        self._changes = changes
        self._estimates = self.screen.counted(changes)
        return self._estimates

    def exact(self, places: list[int]) -> dict[int, tuple[np.ndarray, ...]]:
        """Return the counts of each group in full after the changes of the estimate.

        Without a sample, these are the estimates of every change. With one, only the changes
        at the places given count in full.
        """
        if self.screen is self.full:
            places = list(range(len(self._changes)))
            counted = self._estimates
        else:
            counted = self.full.counted([self._changes[at] for at in places], self.labels)
        found = {}
        for place, counts in zip(places, counted, strict=True):
            if counts is not None:
                found[place] = tuple(np.rint(part).astype(np.int64) for part in counts[:2])
                if len(counts) > 2:
                    self._warps[place] = self._per_warp(counts[2])
        return found

    def spread(self, place: int, groups: Sequence[int] | np.ndarray) -> WarpSpread:
        """Return the warps whose excess of the groups the change at the place lowers."""
        for at in (0, place):
            if at not in self._warps:
                [counts] = self.full.counted([self._changes[at]], self.labels)
                assert counts is not None
                self._warps[at] = self._per_warp(counts[2])
        before = self._warps[0][groups].sum(axis=0)
        after = self._warps[place][groups].sum(axis=0)
        return WarpSpread(int((after < before).sum()), int((before > 0).sum()))

    def beating_luck(
        self, ranked: list[Suggestion], changes: Sequence[Change | None], tried: int
    ) -> list[Suggestion]:
        """Return the first SHORTLIST suggestions of the ranking that beat luck by warps.

        The ranking past twice SHORTLIST suggestions stays unchecked, which bounds the cost.
        """
        every = np.arange(len(self.instructions))
        kept = []
        for item in ranked[: 2 * SHORTLIST]:
            spread = self.spread(changes.index(item.change), every)
            if spread.beats_chance(tried):
                kept.append(dataclasses.replace(item, warps=spread))
            if len(kept) == SHORTLIST:
                break
        return kept

    def dependent_instructions(
        self,
        exact: dict[int, tuple[np.ndarray, ...]],
        best: int,
        changes: Sequence[Change | None],
        tried: int,
    ) -> list[DependentInstruction]:
        """Return each instruction that follows the input values with its least excess.

        Among the changes counted in full, the first that removes a tenth of its excess and
        beats luck by warps helps it; up to SHORTLIST of them are checked by warps.
        """
        found = []
        for group in self.dependent_groups.tolist():
            pc, _, kind, width = self.instructions[group]
            before = int(exact[0][1][group])
            order = sorted(
                (int(counts[1][group]), place) for place, counts in exact.items() if place
            )
            meaningful = [
                (excess, place)
                for excess, place in order
                if (before - excess) * MEANINGFUL_SHARE >= before > 0
            ]
            helping = None
            for excess, place in meaningful[:SHORTLIST]:
                spread = self.spread(place, [group])
                if spread.beats_chance(tried):
                    helping = (excess, place, spread)
                    break
            if helping is None and order and order[0][0] < before:
                excess, place = order[0]
                helping = (excess, place, self.spread(place, [group]))
            fewest, place, spread = helping or (before, 0, None)
            found.append(
                DependentInstruction(
                    pc=pc,
                    kind=Kind(kind),
                    width=width,
                    excessive_before=before,
                    excessive_after=int(exact[best][1][group]),
                    fewest_excessive=fewest,
                    fewest_change=changes[place],
                    fewest_warps=spread,
                    layout_helps=spread is not None
                    and spread.beats_chance(tried)
                    and (before - fewest) * MEANINGFUL_SHARE >= before,
                )
            )
        return found

    def _per_warp(self, by_label: np.ndarray) -> np.ndarray:
        counts = np.zeros(len(self.instructions) * self.warp_count)
        counts[: by_label.size] = by_label
        return counts.reshape(len(self.instructions), self.warp_count)
