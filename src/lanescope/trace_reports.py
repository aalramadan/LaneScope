import numpy as np

from lanescope import kernel_names, text_view
from lanescope.fixes import codegen, ranking
from lanescope.fixes.layouts import (
    Buffer,
    Change,
    ColumnMajor,
    Padding,
    XorSwizzle,
    compare_layout_counters,
    lanes_inside,
    later_shift,
    split_pcs,
)
from lanescope.model import global_memory, shared_memory
from lanescope.model.counters import (
    InstructionCounters,
    InstructionKey,
    as_record,
    count_instructions,
    count_row,
    distinct_rows,
    worst_first,
)
from lanescope.model.data_dependence import data_dependent
from lanescope.trace import Space, Trace


def explain(trace: Trace) -> dict:
    """Return the counters of every instruction of a trace, worst first.

    Each instruction also tells whether its bank conflicts follow the input values and
    gives the excess of its least and its most conflicted access.
    """
    counters = count_instructions(trace)
    dependent = data_dependent(trace, counters)
    kernel = trace.metadata.get("kernel")
    full = kernel_names.readable([kernel])[kernel] if isinstance(kernel, str) and kernel else None
    return {
        "kernel": kernel,
        "name": kernel_names.short_name(full) if full else None,
        "full_name": full,
        "arch": trace.metadata.get("arch"),
        "instructions": [
            as_record(trace, counter) | _spread(counter, dependent)
            for counter in worst_first(counters)
        ],
    }


def overview(trace: Trace) -> dict:
    """Return the counters of every instruction with the source lines and the totals per unit."""
    data = explain(trace)
    totals: dict[str, dict[str, int]] = {}
    for record in data["instructions"]:
        total = totals.setdefault(
            record["unit"], {"requests": 0, "achieved": 0, "ideal": 0, "excessive": 0}
        )
        for name in total:
            total[name] += record[name]
    return data | {
        "rows": len(trace),
        "source": list(trace.metadata.get("source", [])),
        "totals": totals,
    }


def lanes(trace: Trace, pc: int, row: int | None = None) -> str:
    """Return the lane view of the worst access of an instruction, or of one of its rows."""
    matches = [counter for counter in count_instructions(trace) if counter.pc == pc]
    if not matches:
        raise ValueError(f"the trace has no access at pc {pc:#x}")
    # A generic instruction may access two spaces. The worse one is the one to show.
    worst = max(matches, key=lambda counter: counter.excessive)
    chosen = worst.worst_row if row is None else row
    if chosen < 0 or chosen >= len(trace) or int(trace.pc[chosen]) != pc:
        raise ValueError(f"row {chosen} is no access of pc {pc:#x}")
    return text_view.describe_row(trace, chosen)


def patterns(trace: Trace, pc: int, space: Space, limit: int = 50) -> dict:
    """Return the distinct access patterns of one instruction, worst first, with their repeats.

    Rows with the same lane offsets have the same counts, so each pattern stands
    for every warp that accessed memory in that way.
    """
    rows = np.flatnonzero((trace.pc == pc) & (trace.space == space))
    if rows.size == 0:
        raise ValueError(f"the trace has no {space.name.lower()} access at pc {pc:#x}")
    first, repeats = distinct_rows(trace.select(rows))
    found = []
    for start, weight in zip(first.tolist(), repeats.tolist(), strict=True):
        row = int(rows[start])
        achieved, ideal, excessive, conflicts = count_row(trace, row)
        found.append(
            {
                "row": row,
                "repeats": weight,
                "cta": int(trace.cta[row]),
                "warp": int(trace.warp[row]),
                "achieved": achieved,
                "ideal": ideal,
                "excessive": excessive,
                "conflicts": conflicts,
            }
        )
    found.sort(key=lambda item: (-item["excessive"], -item["repeats"], item["row"]))
    return {
        "pc": f"{pc:#x}",
        "space": space.name.lower(),
        "rows": int(rows.size),
        "count": len(found),
        "patterns": found[:limit],
    }


def access(trace: Trace, row: int) -> dict:
    """Return one warp-level access lane by lane, with its counts and its text view."""
    if not 0 <= row < len(trace):
        raise ValueError(f"the trace has no row {row}")
    item = trace.access(row)
    data = {
        "row": row,
        "pc": f"{item.pc:#x}",
        "space": item.space.name.lower(),
        "kind": item.kind.name.lower(),
        "width": item.width,
        "cta": item.cta,
        "warp": item.warp,
        "active": sum(address is not None for address in item.addresses),
        "text": text_view.describe_row(trace, row),
    }
    if item.space == Space.SHARED:
        return data | _shared_lanes(trace, row)
    return data | _global_lanes(trace, row)


def whatif(trace: Trace, buffer: Buffer, change: Change) -> dict:
    """Return the counters before and after a layout change of every instruction it affects.

    `split_pcs` names the instructions with lanes inside and outside the buffer, of which
    the change moves only the lanes inside.
    """
    comparisons = compare_layout_counters(trace, buffer, change)
    if not comparisons:
        raise ValueError("no shared access of the trace falls inside the buffer")
    return {
        "change": change.describe(),
        "params": change_params(change),
        "extra_bytes": change.extra_bytes(buffer),
        "later_shift": later_shift(buffer, change),
        "split_pcs": [f"{pc:#x}" for pc in split_pcs(trace, buffer)],
        "instructions": [
            {"before": as_record(trace, item.before), "after": as_record(trace, item.after)}
            for item in comparisons
        ],
    }


def suggest(
    trace: Trace,
    buffer: Buffer | None = None,
    pc: int | None = None,
    limit: int = 5,
    element_bytes: int | None = None,
) -> dict:
    """Return the best layout changes for a buffer, inferred from an instruction by default.

    An inferred buffer is the range of the instruction or that range grown through the
    instructions that overlap it, whichever change removes more excess; `passed_over` gives
    the other. The ranking counts the instructions with fixed lane patterns, and
    `dependent_instructions` gives those whose conflicts follow the input values. Each
    change gives its C++ forms for elements of `element_bytes` bytes, by default the width
    that most accesses of the buffer use.
    """
    # A negative limit would slice changes off the end of the ranking.
    if limit < 0:
        raise ValueError("limit must be zero or more")
    inferred = None
    passed_over = []
    if buffer is None:
        pc = worst_shared_pc(trace) if pc is None else pc
        found = ranking.search_instruction(trace, pc)
        chosen = found.best
        line = trace.source_line(pc)
        inferred = {
            "pc": f"{pc:#x}",
            "grown": chosen is found.grown,
            "line": line[0] if line else None,
            "source": line[1] if line else None,
        }
        passed_over = [
            {
                "start": item.buffer.start,
                "size": item.buffer.size,
                "grown": item is found.grown,
                "removed": item.removed,
            }
            for item in (found.own, found.grown)
            if item is not None and item is not chosen
        ]
    else:
        chosen = ranking.search(trace, buffer)
    element = element_bytes or _most_used_width(trace, chosen.buffer)
    best = chosen.suggestions[0] if chosen.suggestions else None
    return {
        "buffer": {"start": chosen.buffer.start, "size": chosen.buffer.size},
        "inferred": inferred,
        "passed_over": passed_over,
        "data_dependent": bool(chosen.dependent),
        "ranks_dependent": chosen.ranks_dependent,
        "dependent_instructions": [
            {
                "pc": f"{item.pc:#x}",
                "kind": item.kind.name.lower(),
                "width": item.width,
                "excessive_before": item.excessive_before,
                "excessive_after": item.excessive_after,
                "after_change": best.change.describe() if best else None,
            }
            for item in chosen.dependent
        ],
        "split_pcs": [f"{split:#x}" for split in chosen.split_pcs],
        "found": len(chosen.suggestions),
        "tried": chosen.tried,
        "removed": chosen.removed,
        "note": None if chosen.suggestions else _nothing_lowers(chosen.tried),
        "element_bytes": element,
        "changes": [
            {
                "change": item.change.describe(),
                "params": change_params(item.change),
                "excessive_before": item.excessive_before,
                "excessive_after": item.excessive_after,
                "wavefronts_before": item.wavefronts_before,
                "wavefronts_after": item.wavefronts_after,
                "excessive_sectors_before": item.excessive_sectors_before,
                "excessive_sectors_after": item.excessive_sectors_after,
                "extra_bytes": item.extra_bytes,
                "forms": codegen.layout_change_code(chosen.buffer, item.change, element),
            }
            for item in chosen.suggestions[:limit]
        ],
    }


def _nothing_lowers(tried: int) -> str:
    """Return the sentence for a search in which no candidate change lowers the excess."""
    return (
        f"none of the {tried} paddings, swizzles, and column layouts tried lowers the excess "
        "wavefronts of this buffer"
    )


def worst_shared_pc(trace: Trace) -> int:
    """Return the shared-memory instruction with the most excess wavefronts."""
    shared = [
        counter
        for counter in worst_first(count_instructions(trace))
        if counter.unit == "wavefronts"
    ]
    if not shared:
        raise ValueError("the trace has no shared access")
    return shared[0].pc


def _spread(counter: InstructionCounters, dependent: set[InstructionKey]) -> dict:
    """Return whether the conflicts of an instruction follow the input values, with its range."""
    key = (counter.pc, int(counter.space), int(counter.kind), counter.width)
    return {"data_dependent": key in dependent, "excess_range": [counter.fewest, counter.most]}


CHANGE_FIELDS = {
    "padding": ("row_bytes", "pad_bytes"),
    "swizzle": ("bits", "base", "shift"),
    "columns": ("row_bytes", "element_bytes", "rows"),
}


def change_params(change: Change) -> dict:
    """Return the parameters of a layout change as JSON-ready data."""
    if isinstance(change, Padding):
        kind = "padding"
    elif isinstance(change, ColumnMajor):
        kind = "columns"
    else:
        kind = "swizzle"
    return {"kind": kind} | {name: getattr(change, name) for name in CHANGE_FIELDS[kind]}


def change_from_params(params: object) -> Change:
    """Return the layout change that `change_params` describes, raising ValueError otherwise."""
    if not isinstance(params, dict):
        raise ValueError("a change needs its parameters as an object")
    kind = params.get("kind")
    if not isinstance(kind, str) or kind not in CHANGE_FIELDS:
        raise ValueError("a change needs the kind padding, swizzle, or columns")
    values: list[int] = []
    for name in CHANGE_FIELDS[kind]:
        value = params.get(name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"a {kind} change needs the integers {', '.join(CHANGE_FIELDS[kind])}")
        values.append(value)
    if kind == "padding":
        return Padding(*values)
    if kind == "columns":
        return ColumnMajor(*values)
    return XorSwizzle(*values)


def _most_used_width(trace: Trace, buffer: Buffer) -> int:
    """Return the access width of the most rows inside the buffer, the narrower on a tie."""
    widths, rows = np.unique(
        trace.width[lanes_inside(trace, buffer).any(axis=1)], return_counts=True
    )
    return int(widths[np.argmax(rows)])


def _shared_lanes(trace: Trace, row: int) -> dict:
    addresses = trace.lane_addresses(row)
    width = int(trace.width[row])
    result = shared_memory.analyze_row(trace, row)
    phases = []
    for phase in result.phases:
        cells = []
        for lane in phase.lanes:
            address = addresses[lane]
            assert address is not None
            for word in shared_memory.words(address, width):
                bank = word % shared_memory.BANKS
                cells.append([lane, bank, word, phase.bank_words[bank].index(word)])
        phases.append(
            {
                "lanes": list(phase.lanes),
                "wavefronts": phase.wavefronts,
                "worst_bank": phase.worst_bank,
                "degrees": [len(words) for words in phase.bank_words],
                "cells": cells,
            }
        )
    return {
        "unit": "wavefronts",
        "achieved": result.wavefronts,
        "ideal": result.ideal,
        "excessive": result.excessive,
        "conflicts": result.conflicts,
        "paired": result.paired,
        "lanes": [None if address is None else {"offset": address} for address in addresses],
        "phases": phases,
    }


def _global_lanes(trace: Trace, row: int) -> dict:
    addresses = trace.lane_addresses(row)
    result = global_memory.analyze_row(trace, row)
    # Global addresses can pass 2**53, the largest integer that JSON readers keep
    # exact, so addresses travel as text and offsets from the first line as numbers.
    return {
        "unit": "sectors",
        "achieved": result.sectors,
        "ideal": result.ideal,
        "excessive": result.excessive,
        "lines": result.lines,
        "base": f"{result.base:#x}",
        "lanes": [
            None
            if address is None
            else {"address": f"{address:#x}", "offset": address - result.base}
            for address in addresses
        ],
        "sectors": [
            {
                "sector": sector,
                "offset": sector * global_memory.SECTOR_BYTES,
                "lanes": list(lanes),
            }
            for sector, lanes in result.sector_lanes
        ],
    }
