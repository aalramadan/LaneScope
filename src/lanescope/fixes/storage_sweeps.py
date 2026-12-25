from collections.abc import Collection

import numpy as np

from lanescope.cuda.line_info import RULE_OPCODES
from lanescope.fixes.layouts import Buffer
from lanescope.fixes.repeated_rows import RepeatedRows
from lanescope.trace import Kind, Trace

_NO_LANE = np.iinfo(np.uint64).max


def storage_order_stores(
    rows: RepeatedRows, buffer: Buffer, on_buffer: np.ndarray, loads: Collection[int]
) -> tuple[int, ...]:
    """Return the PCs of the store loops that write the whole buffer in storage order.

    Such a loop clears the same bytes under any order of the elements when it writes one
    value, therefore it can keep its index. The trace holds no values. Each block that runs the
    stores of one source line must cover the buffer once or several times, with ascending
    elements over the lanes of a warp and over the steps of the loop. A line that alone writes
    the buffer stays out, since a buffer of one value needs no layout, as does a line with one
    of the PCs in `loads`, which copies what it reads.
    """
    trace = rows.accesses
    copying = {_source_place(trace, pc) for pc in loads}
    places: dict[object, list[int]] = {}
    for pc in np.unique(trace.pc[on_buffer]).tolist():
        places.setdefault(_source_place(trace, pc), []).append(pc)
    found: list[int] = []
    for place, pcs in places.items():
        if place in copying:
            continue
        stores = on_buffer & np.isin(trace.pc, pcs)
        others = on_buffer & ~stores & (trace.kind != Kind.LOAD)
        if others.any() and _plain_stores(trace, stores) and _sweeps(rows, buffer, stores):
            found += pcs
    return tuple(sorted(found))


def _source_place(trace: Trace, pc: int) -> object:
    """Return the source line of a PC with the line it is inlined from, or the PC without one.

    A compiler unrolls a loop into several stores of one line.
    """
    key = f"{pc:#x}"
    line = trace.metadata.get("lines", {}).get(key)
    return pc if line is None else (line, *trace.metadata.get("origins", {}).get(key, ()))


def _plain_stores(trace: Trace, stores: np.ndarray) -> bool:
    opcodes = [trace.opcode(pc) for pc in np.unique(trace.pc[stores]).tolist()]
    return bool((trace.kind[stores] == Kind.STORE).all()) and not any(
        opcode.split(".")[0] in RULE_OPCODES for opcode in opcodes
    )


def _sweeps(rows: RepeatedRows, buffer: Buffer, stores: np.ndarray) -> bool:
    """Return whether every block covers the buffer in storage order with the stores."""
    trace = rows.accesses
    addresses, width = trace.addr[stores], trace.width[stores].astype(np.uint64)
    inside = trace.active()[stores] & buffer.contains(addresses)
    first = np.where(inside, addresses, _NO_LANE).min(axis=1)
    place = (np.cumsum(inside, axis=1) - 1).astype(np.uint64)
    if (inside & (addresses != first[:, None] + place * width[:, None])).any():
        return False
    starts = first - np.uint64(buffer.start)
    ends = starts + inside.sum(axis=1).astype(np.uint64) * width
    if starts.min() != 0 or ends.max() != buffer.size:
        return False
    numbers = np.cumsum(stores) - 1
    recorded = stores[rows.classes]
    at, warps = numbers[rows.classes[recorded]], rows.warps[recorded]
    # The distinct spans of each block, in storage order, must join without a gap.
    spans, repeats = np.unique(
        np.column_stack([warps >> np.uint64(32), starts[at], ends[at]]), axis=0, return_counts=True
    )
    opens = np.append(True, spans[1:, 0] != spans[:-1, 0])
    closes = np.append(opens[1:], True)
    joined = (
        (spans[opens, 1] == 0).all()
        and (spans[closes, 2] == buffer.size).all()
        and (spans[1:, 1] == spans[:-1, 2])[~opens[1:]].all()
        and (repeats[1:] == repeats[:-1])[~opens[1:]].all()
    )
    if not joined:
        return False
    # A warp steps back to a lower element only where the next sweep starts.
    order = np.argsort(warps, kind="stable")
    steps, owners = starts[at][order], warps[order]
    back = (owners[1:] == owners[:-1]) & (steps[1:] <= steps[:-1])
    named, owner = np.unique(owners, return_inverse=True)
    returns = np.bincount(owner.reshape(-1)[1:][back], minlength=named.size)
    sweeps = repeats[opens][np.searchsorted(spans[opens, 0], named >> np.uint64(32))]
    return bool((returns < sweeps).all())
