import dataclasses
from collections.abc import Sequence

ROW_BYTES = 16
SECTOR_BYTES = 32
LINE_BYTES = 128
SECTORS = LINE_BYTES // SECTOR_BYTES
ROWS_PER_LINE = LINE_BYTES // ROW_BYTES
# Each group of eight lanes copies one 128-byte line when its lanes read consecutive rows.
GROUP_LANES = 8
GROUPS = 4
# One wavefront of a 16-byte cp.async moves its writes from a global line into a shared
# line by one rotation or one reflection of the four 32-byte sectors, as measured on an
# RTX 4060 with Nsight Compute.
SECTOR_MAPS = tuple(
    tuple((shift + sign * sector) % SECTORS for sector in range(SECTORS))
    for sign in (1, -1)
    for shift in range(SECTORS)
)


@dataclasses.dataclass(frozen=True)
class Copy:
    """One write of a 16-byte cp.async: a sector from a lane pair or a row from one lane."""

    lanes: tuple[int, ...]
    source: int
    row: int
    swapped: bool

    @property
    def rows(self) -> tuple[int, ...]:
        """Return the 16-byte shared rows that the write fills."""
        return (self.row, self.row + 1) if len(self.lanes) == 2 else (self.row,)

    @property
    def group(self) -> tuple[int, bool, int, int, int]:
        """Return what writes must share to move in one wavefront.

        That is the size, whether the 16-byte halves change places, the shared half of a
        lone row, the global line, and the shared line.
        """
        half = self.row % 2 if len(self.lanes) == 1 else 0
        line = self.row // ROWS_PER_LINE
        return (len(self.lanes), self.swapped, half, self.source // LINE_BYTES, line)

    @property
    def sectors(self) -> tuple[int, int]:
        """Return the sector that the write comes from and the sector it goes to, in their lines."""
        return self.source % LINE_BYTES // SECTOR_BYTES, self.row % ROWS_PER_LINE // 2


def copies(sources: Sequence[int | None], destinations: Sequence[int | None]) -> tuple[Copy, ...]:
    """Return the writes of one 16-byte cp.async in lane order.

    Two lanes of a pair that copy the two halves of one global sector into the two halves
    of one aligned shared sector make one write. Every other lane writes its row alone,
    unless an earlier write already fills that row.
    """
    written: set[int] = set()
    found: list[Copy] = []
    for first in range(0, len(destinations), 2):
        lanes = [lane for lane in (first, first + 1) if destinations[lane] is not None]
        pair = _pair(lanes, sources, destinations) if len(lanes) == 2 else None
        if pair is not None and not written.intersection(pair.rows):
            found.append(pair)
            written.update(pair.rows)
            continue
        for lane in lanes:
            row = _row(destinations, lane)
            if row not in written:
                written.add(row)
                source = _source(sources, lane)
                found.append(Copy((lane,), source, row, source // ROW_BYTES % 2 != row % 2))
    return tuple(found)


def layout_sources(
    sources: Sequence[int | None], destinations: Sequence[int | None]
) -> tuple[int | None, ...]:
    """Return the global address of each active lane, with one for each lane that fills zeros.

    The RTX 5070 writes a lane that fills zeros like a lane that reads the address it was
    given, which the recorder never sees. Such a lane takes the address that the data lanes
    give it: their one stride, else the same lane of another group of eight moved by the
    offset between the groups, else the nearest data lane of its eight moved by whole rows.
    """
    active = [lane for lane, row in enumerate(destinations) if row is not None]
    data = [lane for lane in active if sources[lane] is not None]
    found = list(sources)
    if not data:
        return tuple(found)
    stride = _stride(sources, data)
    offsets = _group_offsets(sources, data) if stride is None else {}
    for lane in active:
        if found[lane] is not None:
            continue
        if stride is not None:
            found[lane] = _known(sources, data[0]) + stride * (lane - data[0])
        else:
            moved = _from_other_group(sources, data, offsets, lane)
            found[lane] = moved if moved is not None else _continued(sources, data, lane)
    return tuple(found)


def wavefronts(writes: Sequence[Copy]) -> list[list[Copy]]:
    """Return the writes of each wavefront.

    Each write joins the first wavefront of its group whose sector maps still allow it.
    """
    open_waves: list[tuple[tuple, list[tuple[int, ...]], list[Copy]]] = []
    for write in writes:
        source, target = write.sectors
        for group, maps, members in open_waves:
            fitting = [mapping for mapping in maps if mapping[source] == target]
            if group == write.group and fitting:
                maps[:] = fitting
                members.append(write)
                break
        else:
            fitting = [mapping for mapping in SECTOR_MAPS if mapping[source] == target]
            open_waves.append((write.group, fitting, [write]))
    return [members for _, _, members in open_waves]


def _pair(
    lanes: list[int], sources: Sequence[int | None], destinations: Sequence[int | None]
) -> Copy | None:
    a, b = lanes
    source_a, source_b = _source(sources, a), _source(sources, b)
    row_a, row_b = _row(destinations, a), _row(destinations, b)
    if source_a // SECTOR_BYTES != source_b // SECTOR_BYTES or source_a == source_b:
        return None
    if row_a // 2 != row_b // 2 or row_a == row_b:
        return None
    swapped = (source_a < source_b) != (row_a < row_b)
    return Copy((a, b), min(source_a, source_b), min(row_a, row_b), swapped)


def _row(destinations: Sequence[int | None], lane: int) -> int:
    address = destinations[lane]
    assert address is not None
    return address // ROW_BYTES


def _source(sources: Sequence[int | None], lane: int) -> int:
    # Without its global address, a lane reads the 16 bytes after those of the lane before
    # it, as when each group of eight lanes copies one 128-byte line.
    address = sources[lane]
    return ROW_BYTES * lane if address is None else address


def _known(sources: Sequence[int | None], lane: int) -> int:
    address = sources[lane]
    assert address is not None
    return address


def _stride(sources: Sequence[int | None], data: list[int]) -> int | None:
    # A lone data lane gives no stride. The other lanes then read the rows after it.
    if len(data) == 1:
        return ROW_BYTES
    first = _known(sources, data[0])
    step, rest = divmod(_known(sources, data[1]) - first, data[1] - data[0])
    if rest or any(_known(sources, lane) != first + step * (lane - data[0]) for lane in data):
        return None
    return step


def _group_offsets(sources: Sequence[int | None], data: list[int]) -> dict[int, int]:
    # Two groups with data at one place give the offset between them. A group without such
    # a place takes the spacing of the others when that spacing is even.
    places: dict[int, dict[int, int]] = {}
    for lane in data:
        places.setdefault(lane // GROUP_LANES, {})[lane % GROUP_LANES] = _known(sources, lane)
    offsets = {min(places): 0}
    added = True
    while added:
        added = False
        for group, found in places.items():
            if group in offsets:
                continue
            for other in list(offsets):
                shared = sorted(set(found) & set(places[other]))
                if shared:
                    place = shared[0]
                    offsets[group] = offsets[other] + found[place] - places[other][place]
                    added = True
                    break
    known = sorted(offsets)
    if len(known) > 1:
        step, rest = divmod(offsets[known[1]] - offsets[known[0]], known[1] - known[0])
        if not rest and all(offsets[group] == step * (group - known[0]) for group in known):
            for group in range(GROUPS):
                offsets.setdefault(group, step * (group - known[0]))
    return offsets


def _from_other_group(
    sources: Sequence[int | None], data: list[int], offsets: dict[int, int], lane: int
) -> int | None:
    group, place = divmod(lane, GROUP_LANES)
    if group not in offsets:
        return None
    others = sorted(
        (other * GROUP_LANES + place for other in range(GROUPS)), key=lambda o: abs(o - lane)
    )
    for other in others:
        if other in data and other // GROUP_LANES in offsets:
            return _known(sources, other) + offsets[group] - offsets[other // GROUP_LANES]
    return None


def _continued(sources: Sequence[int | None], data: list[int], lane: int) -> int:
    start = lane // GROUP_LANES * GROUP_LANES
    near = [other for other in data if start <= other < start + GROUP_LANES] or data
    reader = min(near, key=lambda other: (abs(other - lane), other < lane))
    return _known(sources, reader) + ROW_BYTES * (lane - reader)
