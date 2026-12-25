import math

import numpy as np

from lanescope.fixes.layouts import LINE_BYTES, WORD_BYTES, Buffer, Change, LineXor
from lanescope.model.batch_counts import phase_lanes
from lanescope.trace import WARP_SIZE, Trace

# The packings with the fewest pairs of lanes in one bank, which alone count in full.
COUNTED_PACKINGS = 8
# The partial choices of XOR masks that the choice of the next mask extends.
KEPT_CHOICES = 32
# A recording that leaves more than this share of the elements untouched shows no rows.
MAX_UNTOUCHED_SHARE = 0.5


def line_xor_candidates(
    accesses: Trace,
    repeats: np.ndarray,
    buffer: Buffer,
    element: int,
    rival: Change | None,
    used: np.ndarray,
) -> list[LineXor]:
    """Return the packings of the rows of a buffer with the XOR per line that its accesses need.

    Two lanes of one phase that touch elements of the lines j and k share a bank when the XOR
    of their places in the line equals the XOR of the masks of the lines, which is the XOR of
    the masks of the set bits of j ^ k. The pairs of lanes thus tell which masks collide, and
    the masks are chosen bit by bit for the fewest collisions, each pair weighted by the
    `repeats` of its access. A packing stays out unless fewer pairs collide in it than under
    `rival`, or in the buffer as it lies for None. The offsets `used` are those of every
    access of the buffer, whose columns no packing leaves out.
    """
    if element < WORD_BYTES or buffer.size % element:
        return []
    active = accesses.active() & buffer.contains(accesses.addr)
    places = ((accesses.addr - np.uint64(buffer.start)) // np.uint64(element)).astype(np.intp)
    places = np.where(active, places, 0)
    touched = np.zeros(buffer.size // element, dtype=bool)
    touched[(used // np.uint64(element)).astype(np.intp)] = True
    packings = _packings(touched, element)
    if not packings:
        return []
    first, second, weights = _lane_pairs(accesses, places, active, repeats, touched.size)
    offsets = np.arange(touched.size, dtype=np.uint64) * np.uint64(element)
    lying = offsets if rival is None else rival.move(offsets)
    banks = (np.uint64(buffer.start) + lying) % np.uint64(LINE_BYTES)
    fewest = weights[banks[first] == banks[second]].sum()
    found = []
    for order, packing in enumerate(packings):
        moved = (packing.move(offsets) // np.uint64(element)).astype(np.intp)
        lines, inside = np.divmod(moved, packing.line_elements)
        count = packing.rows * packing.columns // packing.line_elements
        span = 1 << (count - 1).bit_length()
        cells = (lines[first] ^ lines[second]) * packing.line_elements
        cells += inside[first] ^ inside[second]
        pairs = np.bincount(cells, weights=weights, minlength=span * packing.line_elements)
        masks, shared = _fewest_shared(pairs.reshape(span, packing.line_elements))
        if shared < fewest:
            found.append((shared, order, _with_masks(packing, masks)))
    found.sort(key=lambda item: item[:2])
    return [change for _, _, change in found[:COUNTED_PACKINGS]]


def _with_masks(packing: LineXor, masks: tuple[int, ...]) -> LineXor:
    last = max((bit + 1 for bit, mask in enumerate(masks) if mask), default=0)
    return LineXor(
        packing.row_bytes,
        packing.element_bytes,
        packing.rows,
        packing.columns,
        packing.by_columns,
        masks[:last],
    )


def _packings(touched: np.ndarray, element: int) -> list[LineXor]:
    """Return the ways to pack the rows of a buffer into whole lines, without an XOR yet.

    The rows are those that end in columns no access touches, and those that fill the buffer.
    """
    count = touched.size
    line = LINE_BYTES // element
    shapes = [(count // line, line, line)] if count % line == 0 and count > line else []
    shapes += [
        (count // size, size, size)
        for size in range(2, math.isqrt(count) + 1)
        if count % size == 0 and size != line
    ]
    shapes += [
        (size, count // size, count // size)
        for size in range(2, math.isqrt(count) + 1)
        if count % size == 0 and count // size not in (size, line)
    ]
    untouched = np.flatnonzero(~touched)
    if 0 < untouched.size <= MAX_UNTOUCHED_SHARE * count:
        for size in (untouched + 1).tolist():
            if size < 2 or size > count // 2 or touched[size - 1 :: size].any():
                continue
            rows = -(-count // size)
            columns = int((np.flatnonzero(touched) % size).max()) + 1
            if rows * size - count <= size - columns:
                shapes.insert(0, (rows, size, columns))
    return [
        LineXor(size * element, element, rows, columns, by_columns, ())
        for rows, size, columns in shapes
        if rows * columns % line == 0
        # Rows that fill the buffer lie packed already, whatever their size.
        for by_columns in ((True, False) if columns < size or size == line else (True,))
    ]


def _lane_pairs(
    accesses: Trace, places: np.ndarray, active: np.ndarray, repeats: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the pairs of elements that two lanes of one phase touch, with their weights."""
    one, two = np.triu_indices(WARP_SIZE, 1)
    lanes = phase_lanes(accesses.width)[:, None]
    together = active[:, one] & active[:, two] & (one // lanes == two // lanes)
    together &= places[:, one] != places[:, two]
    rows, pairs = np.nonzero(together)
    keys = places[rows, one[pairs]] * count + places[rows, two[pairs]]
    named, inverse = np.unique(keys, return_inverse=True)
    weights = np.bincount(inverse.reshape(-1), weights=repeats[rows])
    first, second = np.divmod(named, count)
    return first, second, weights


def _fewest_shared(pairs: np.ndarray) -> tuple[tuple[int, ...], float]:
    """Return the masks of the bits of a line number that leave the fewest pairs in one bank.

    pairs[j, p] weighs the pairs whose lines differ by an XOR of j and whose places differ by
    an XOR of p. Among equal choices, the one with the fewest mask bits comes first.
    """
    places = np.arange(pairs.shape[1])
    ones = np.array([place.bit_count() for place in places.tolist()])
    # The XOR of every line number below the next bit, its shared pairs, and its mask bits.
    xors = np.zeros((1, 1), dtype=np.intp)
    shared, used = np.zeros(1), np.zeros(1, dtype=np.intp)
    while xors.shape[1] < pairs.shape[0]:
        size = xors.shape[1]
        lines = np.arange(size, 2 * size)[None, :, None]
        costs = shared[:, None] + pairs[lines, xors[:, :, None] ^ places].sum(axis=1)
        bits = used[:, None] + ones
        order = np.lexsort((bits.reshape(-1), costs.reshape(-1)))[:KEPT_CHOICES]
        choice, mask = np.divmod(order, places.size)
        shared, used = costs.reshape(-1)[order], bits.reshape(-1)[order]
        xors = np.concatenate([xors[choice], xors[choice] ^ mask[:, None]], axis=1)
    masks = tuple(int(xors[0, 1 << bit]) for bit in range((pairs.shape[0] - 1).bit_length()))
    return masks, float(shared[0])
