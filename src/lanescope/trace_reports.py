import dataclasses
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np

from lanescope import kernel_names, text_view
from lanescope.fixes import codegen, ranking
from lanescope.fixes.layouts import (
    AccessSplit,
    Buffer,
    Change,
    ColumnMajor,
    LineXor,
    Padding,
    XorSwizzle,
    apply_layout_change,
    compare_layout_counters,
    lanes_inside,
    later_shift,
    needed_split,
    split_accesses,
    split_pcs,
    splittable,
    untouched_tail,
)
from lanescope.model import global_memory, launch_limits, shared_memory
from lanescope.model.counters import (
    InstructionCounters,
    InstructionKey,
    as_record,
    count_instructions,
    count_row,
    distinct_rows,
    guessed_source_instructions,
    lacks_opcode_rules,
    worst_first,
)
from lanescope.model.data_dependence import data_dependent
from lanescope.trace import Kind, Space, Trace

# The limits that set the blocks per SM, by their field of ResidentBlocks, with their names.
BLOCK_LIMITS = (
    ("by_shared", "shared", "shared memory"),
    ("by_threads", "threads", "the thread limit"),
    ("by_device", "device", "the block limit of the GPU"),
    ("by_registers", "registers", "registers"),
    (
        "by_driver",
        "driver",
        "the occupancy that the driver gives, which also counts block barriers",
    ),
)
# An untouched tail this short is more often the pad of the last row of the array than a gap.
SHORT_TAIL_BYTES = 128
NO_LAUNCH_FACTS = (
    "--same-launch needs the block size and the device facts that a recording made with this "
    "version of LaneScope holds, and this trace has none. lanescope record records the "
    "program again."
)


def explain(trace: Trace, launch_resources: Sequence[Mapping[str, Any]] = ()) -> dict:
    """Return the counters of every instruction of a trace, worst first.

    Each instruction also tells whether its bank conflicts follow the input values and
    gives the excess of its least and its most conflicted access. `guessed_zero_fill`
    marks counts that rest on an inferred address of a cp.async lane that fills zeros, and
    `without_opcode_rules` the shared counts of a kernel whose instruction listing could not
    be read. `launch` gives the recorded launch, or None without device facts, exact with
    the `launch_resources` that lanescope time measured for the kernel.
    """
    counters = count_instructions(trace)
    dependent = data_dependent(trace, counters)
    guessed = guessed_source_instructions(trace)
    plain = lacks_opcode_rules(trace)
    return {
        **_kernel(trace),
        "arch": trace.metadata.get("arch"),
        "launch": recorded_launch(trace, launch_resources),
        "instructions": [
            as_record(trace, counter)
            | _spread(counter, dependent)
            | estimate_flags(counter, guessed, plain)
            for counter in worst_first(counters)
        ],
    }


def _kernel(trace: Trace) -> dict:
    """Return the kernel of a trace as recorded, with its readable name in full and in short."""
    kernel = trace.metadata.get("kernel")
    full = kernel_names.readable([kernel])[kernel] if isinstance(kernel, str) and kernel else None
    return {
        "kernel": kernel,
        "name": kernel_names.short_name(full) if full else None,
        "full_name": full,
    }


def overview(trace: Trace, launch_resources: Sequence[Mapping[str, Any]] = ()) -> dict:
    """Return the counters of every instruction with the source lines and the totals per unit."""
    data = explain(trace, launch_resources)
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


def access_after(
    trace: Trace, buffer: Buffer, change: Change, row: int, kept_pcs: Collection[int] = ()
) -> dict:
    """Return one row as access gives it after a layout change.

    A row that the change needs issued as narrower accesses shows the first of them, and a
    row of `kept_pcs` stays in place.
    """
    if not 0 <= row < len(trace):
        raise ValueError(f"the trace has no row {row}")
    narrow, origin = split_accesses(trace, needed_split(trace, buffer, change, kept_pcs))
    first = int(np.searchsorted(origin, row))
    return access(apply_layout_change(narrow, buffer, change, kept_pcs), first) | {"row": row}


def whatif(
    trace: Trace,
    buffer: Buffer,
    change: Change,
    launch_resources: Sequence[Mapping[str, Any]] = (),
    kept_pcs: Collection[int] = (),
) -> dict:
    """Return the counters before and after a layout change of every instruction it affects.

    `split_pcs` names the instructions with lanes inside and outside the buffer, or below
    and above it, of which the change moves only some. `split_accesses` names the plain
    accesses that the change needs issued as narrower ones, which the counts after assume.
    `storage_order` names the lines of `kept_pcs`, stores that keep their storage order.
    `launch` says what the extra bytes do to the launch, or is None without device facts.
    """
    split = needed_split(trace, buffer, change, kept_pcs)
    comparisons = compare_layout_counters(trace, buffer, change, split, kept_pcs)
    if not comparisons:
        raise ValueError("no shared access of the trace falls inside the buffer")
    check = ranking.launch_check(trace, launch_resources)
    extra = change.extra_bytes(buffer)
    return {
        "change": change.describe(),
        "params": change_params(change),
        "extra_bytes": extra,
        "launch": launch_record(check.verdict(extra, buffer)) if check else None,
        "later_shift": later_shift(buffer, change),
        "split_pcs": [f"{pc:#x}" for pc in split_pcs(trace, buffer)],
        "split_accesses": _split_record(split),
        "storage_order": _storage_order_record(trace, sorted(kept_pcs)),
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
    same_launch: bool = False,
    launch_resources: Sequence[Mapping[str, Any]] = (),
    searches: ranking.SearchCache | None = None,
) -> dict:
    """Return the best layout changes for a buffer, inferred from an instruction by default.

    An inferred buffer is the range of the instruction or that range grown through the
    instructions that overlap it, whichever change removes more excess; `passed_over` gives
    the other. The ranking counts the instructions with fixed lane patterns, and
    `dependent_instructions` gives those whose conflicts follow the input values, with the
    least excess that a change leaves them and whether that change helps: whether it removes
    a tenth of their excess in more warps than luck does. A search from such an instruction
    ranks every instruction on its recorded values, which `ranks_dependent` tells, and lists
    only the changes that lower the excess in more warps than luck does, each with those
    warps. `dependent_fewest` gives the same for the instructions of the
    search that follow the input values, or for every such instruction of a given buffer.
    Each change gives its C++ forms for elements of `element_bytes` bytes, by default the width
    that most accesses of the buffer use, or of the narrower pieces that the change splits
    accesses into, with that size, and its `launch`. `storage_order` names the lines whose
    stores sweep the buffer and keep their storage order under a change, which holds only where
    they write one value. `wide_accesses` names the plain accesses
    wider than the elements of the code, which a compiler can split. `untouched_tail` gives
    the bytes under SHORT_TAIL_BYTES between an inferred buffer and the next shared access,
    or None.
    `same_launch` lists only the changes that keep the blocks per SM and stay inside the
    shared memory limit, and
    `launch_left_out` counts the others. `searches` keeps the search of each buffer of the
    trace for the next call, such as for the next instruction of a report.
    """
    # A negative limit would slice changes off the end of the ranking.
    if limit < 0:
        raise ValueError("limit must be zero or more")
    searches = searches or ranking.SearchCache()
    launch = _launch_facts(searches.launch_check(trace, launch_resources))
    if same_launch and launch is None:
        raise ValueError(NO_LAUNCH_FACTS)
    inferred = None
    passed_over = []
    if buffer is None:
        passed = None
        if pc is None:
            pc, passed = _worst_fixable_pc(searches.shared_rows(trace))
        found = ranking.search_instruction(trace, pc, launch_resources, searches)
        chosen = found.best
        line = trace.source_line(pc)
        inferred = {
            "pc": f"{pc:#x}",
            "instruction": _instruction_name(trace, pc),
            "grown": chosen is found.grown,
            "line": line[0] if line else None,
            "source": line[1] if line else None,
            "passed_dependent": None,
        }
        if passed is not None:
            passed_line = trace.source_line(passed.pc)
            inferred["passed_dependent"] = {
                "pc": f"{passed.pc:#x}",
                "line": passed_line[0] if passed_line else None,
                "excessive": passed.excessive,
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
        chosen = ranking.search(trace, buffer, launch_resources, searches)
    rows = searches.distinct_rows(trace)
    element = element_bytes or _most_used_width(rows, chosen.buffer)
    best = chosen.suggestions[0] if chosen.suggestions else None
    searched = [item for item in chosen.dependent if inferred is None or item.pc == pc]
    pcs = {item.pc for item in searched}
    listed = [item for item in chosen.suggestions if item.keeps_launch or not same_launch]
    return {
        **_kernel(trace),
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
                "fewest_excessive": item.fewest_excessive,
                "fewest_change": item.fewest_change.describe() if item.fewest_change else None,
                **_warp_counts(item.fewest_warps, "fewest_"),
                "layout_helps": item.layout_helps,
            }
            for item in chosen.dependent
        ],
        "dependent_fewest": _fewest_record(chosen, pcs, searched) if searched else None,
        "split_pcs": [f"{split:#x}" for split in chosen.split_pcs],
        "wide_accesses": _wide_accesses(rows.accesses, chosen.buffer, listed[:limit], element),
        "untouched_tail": _short_tail(rows.accesses, chosen.buffer) if inferred else None,
        "found": len(chosen.suggestions),
        "tried": chosen.tried,
        "screened": dataclasses.asdict(chosen.screen) if chosen.screen else None,
        "removed": chosen.removed,
        "counts_above": chosen.counts_above,
        "note": None if chosen.suggestions else _nothing_lowers(chosen),
        "launch": launch,
        "launch_left_out": len(chosen.suggestions) - len(listed),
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
                **_warp_counts(item.warps),
                "launch": launch_record(item.launch) if item.launch else None,
                "split_accesses": _split_record(item.split),
                "storage_order": _storage_order_record(trace, item.kept_pcs),
                "element_bytes": size,
                "forms": codegen.layout_change_code(
                    chosen.buffer,
                    item.change,
                    size,
                    dynamic=item.launch is not None and item.launch.static_buffer is False,
                ),
            }
            for item in listed[:limit]
            for size in [min(element, item.split.piece) if item.split else element]
        ],
    }


def _short_tail(trace: Trace, buffer: Buffer) -> int | None:
    """Return the bytes between a buffer and the next shared access when fewer than a row."""
    tail = untouched_tail(trace, buffer)
    return tail if tail and tail < SHORT_TAIL_BYTES else None


def _wide_accesses(
    trace: Trace, buffer: Buffer, listed: Sequence[ranking.Suggestion], element: int
) -> dict | None:
    """Return the widest plain accesses of the buffer that the listed code can split, or None.

    A compiler joins neighboring elements into one wide access where it sees that they stay
    neighbors, which the index of a swizzle or of a column layout hides from it.
    """
    if all(isinstance(item.change, Padding) or item.split for item in listed):
        return None
    rows = lanes_inside(trace, buffer).any(axis=1) & (trace.width > element)
    pcs = [pc for pc in np.unique(trace.pc[rows]).tolist() if splittable(trace, pc)]
    if not pcs:
        return None
    width = int(trace.width[rows & np.isin(trace.pc, pcs)].max())
    return {"pcs": [f"{pc:#x}" for pc in pcs], "bytes": width}


def _split_record(split: AccessSplit | None) -> dict | None:
    """Return the accesses that a change needs issued as narrower ones, or None."""
    if split is None:
        return None
    return {"pcs": [f"{pc:#x}" for pc in split.pcs], "into_bytes": split.piece}


def _storage_order_record(trace: Trace, pcs: Sequence[int]) -> dict | None:
    """Return the lines whose stores keep their storage order, with a sentence, or None."""
    if not pcs:
        return None
    lines: dict[tuple, dict] = {}
    for pc in pcs:
        place = trace.origin(pc)
        if place is None:
            place = None, *(trace.source_line(pc) or (None, None))
        file, line, source = place
        name = file.replace("\\", "/").rsplit("/", 1)[-1] if file else None
        record = {"file": name, "line": line, "source": source, "pcs": []}
        key = (file, line) if line is not None else (pc,)
        lines.setdefault(key, record)["pcs"].append(f"{pc:#x}")
    found = list(lines.values())
    note = text_view.printable(text_view.kept_order_note(found))
    return {
        "pcs": [f"{pc:#x}" for pc in pcs],
        "lines": found,
        "sentence": f"{note[0].upper()}{note[1:]}.",
    }


def _fewest_record(
    search: ranking.LayoutSearch, pcs: set[int], picked: list[ranking.DependentInstruction]
) -> dict:
    """Return the least excess that one change leaves the instructions at the PCs, and the change.

    `layout_helps` tells whether a change helps any of them.
    """
    before, fewest, change = search.fewest_dependent(pcs)
    return {
        "pcs": [f"{pc:#x}" for pc in sorted(pcs)],
        "excessive_before": before,
        "fewest_excessive": fewest,
        "fewest_change": change.describe() if change else None,
        "layout_helps": any(item.layout_helps for item in picked),
    }


def _warp_counts(spread: ranking.WarpSpread | None, prefix: str = "") -> dict:
    """Return the warps whose excess a change lowers and those with excess, or None for each."""
    return {
        f"{prefix}warps_lowered": spread.lowered if spread else None,
        f"{prefix}warps_with_excess": spread.with_excess if spread else None,
    }


def recorded_launch(
    trace: Trace, launch_resources: Sequence[Mapping[str, Any]] = ()
) -> dict | None:
    """Return the threads, the shared memory, and the blocks per SM of the recorded launch.

    `limited_by` names the limits that set the blocks per SM: shared, threads, device,
    registers, or driver. `registers` gives the registers per thread of the recorded kernel,
    or None. Without a register count, the blocks per SM are an upper bound. Without the
    block size and the device facts of the trace, the answer is None.
    """
    return _launch_facts(ranking.launch_check(trace, launch_resources))


def _launch_facts(check: ranking.LaunchCheck | None) -> dict | None:
    if check is None:
        return None
    blocks = check.blocks
    setting = [limit for limit in BLOCK_LIMITS if getattr(blocks, limit[0]) == blocks.blocks]
    least = "at least " if check.shared.lower_bound else ""
    most = "at most " if check.shared.lower_bound or blocks.by_registers is None else ""
    count = f"{blocks.blocks} block{'' if blocks.blocks == 1 else 's'}"
    return {
        "threads": check.threads,
        "registers": check.registers,
        "shared_bytes": check.shared.bytes,
        "lower_bound": check.shared.lower_bound,
        "blocks": _blocks_record(blocks),
        "limited_by": [key for _, key, _ in setting],
        "sentence": (
            f"{check.threads:,} threads and {least}{check.shared.bytes:,} bytes of shared memory "
            f"per block; the SM holds {most}{count}, set by "
            f"{' and '.join(name for _, _, name in setting)}."
        ),
    }


def launch_record(verdict: launch_limits.LayoutVerdict) -> dict:
    """Return what a layout change does to the launch as JSON-ready data."""
    return {
        "outcome": verdict.outcome.value,
        "bytes_before": verdict.bytes_before,
        "bytes_after": verdict.bytes_after,
        "lower_bound": verdict.lower_bound,
        "blocks_before": _blocks_record(verdict.blocks_before),
        "blocks_after": _blocks_record(verdict.blocks_after),
        "limit_before": verdict.limit_before.value,
        "limit_after": verdict.limit_after.value,
        "sentence": verdict.sentence,
        "static_buffer": verdict.static_buffer,
    }


def _blocks_record(blocks: launch_limits.ResidentBlocks) -> dict:
    return {
        "blocks": blocks.blocks,
        "by_shared": blocks.by_shared,
        "by_threads": blocks.by_threads,
        "by_device": blocks.by_device,
        "by_registers": blocks.by_registers,
        "by_driver": blocks.by_driver,
    }


def _instruction_name(trace: Trace, pc: int) -> str:
    """Return the SASS opcode of a PC, or its shared access kind, such as shared load."""
    kinds = {int(kind) for kind in trace.kind[(trace.pc == pc) & (trace.space == Space.SHARED)]}
    kind = Kind(kinds.pop()).name.lower() if len(kinds) == 1 else "access"
    return trace.opcode(pc) or f"shared {kind}"


def _nothing_lowers(search: ranking.LayoutSearch) -> str:
    """Return the sentence for a search in which no candidate change lowers the excess."""
    if not search.tried:
        size = f"{search.buffer.size:,} bytes"
        return f"no padding, swizzle, column layout, or packing of rows fits a buffer of {size}"
    found = (
        f"none of the {search.tried} paddings, swizzles, column layouts, and packings of rows "
        "tried lowers the excess wavefronts of this buffer"
    )
    if search.ranks_dependent:
        found += " on the recorded input in more warps than luck does"
    return found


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


def _worst_fixable_pc(trace: Trace) -> tuple[int, InstructionCounters | None]:
    """Return the worst shared instruction whose conflicts a layout can fix, by default.

    An instruction whose conflicts follow the input values comes second, as in the search of
    a recording folder, and the answer also gives the worse such instruction it passes over.
    """
    counters = count_instructions(trace)
    shared = [counter for counter in worst_first(counters) if counter.unit == "wavefronts"]
    if not shared:
        raise ValueError("the trace has no shared access")
    dependent = data_dependent(trace, counters)
    fixable = next(
        (
            counter
            for counter in shared
            if counter.excessive and _instruction_key(counter) not in dependent
        ),
        shared[0],
    )
    return fixable.pc, None if fixable is shared[0] else shared[0]


def _spread(counter: InstructionCounters, dependent: set[InstructionKey]) -> dict:
    """Return whether the conflicts of an instruction follow the input values, with its range."""
    return {
        "data_dependent": _instruction_key(counter) in dependent,
        "excess_range": [counter.fewest, counter.most],
    }


def _instruction_key(counter: InstructionCounters) -> InstructionKey:
    return (counter.pc, int(counter.space), int(counter.kind), counter.width)


def estimate_flags(
    counter: InstructionCounters, guessed: set[InstructionKey], plain: bool
) -> dict[str, bool]:
    """Return whether the counts of an instruction rest on a guess, by the kind of guess.

    `guessed` gives counters.guessed_source_instructions and `plain` lacks_opcode_rules.
    """
    key = (counter.pc, int(counter.space), int(counter.kind), counter.width)
    return {
        "guessed_zero_fill": key in guessed,
        "without_opcode_rules": plain and counter.space == Space.SHARED,
    }


CHANGE_FIELDS = {
    "padding": ("row_bytes", "pad_bytes"),
    "swizzle": ("bits", "base", "shift"),
    "columns": ("row_bytes", "element_bytes", "rows"),
    "lines": ("row_bytes", "element_bytes", "rows", "columns", "by_columns", "masks"),
}
CHANGE_KINDS = {
    "padding": Padding,
    "swizzle": XorSwizzle,
    "columns": ColumnMajor,
    "lines": LineXor,
}


def change_params(change: Change) -> dict:
    """Return the parameters of a layout change as JSON-ready data."""
    kind = next(name for name, found in CHANGE_KINDS.items() if isinstance(change, found))
    params = {name: getattr(change, name) for name in CHANGE_FIELDS[kind]}
    return {"kind": kind} | params | ({"masks": list(change.masks)} if kind == "lines" else {})


def change_from_params(params: object) -> Change:
    """Return the layout change that `change_params` describes, raising ValueError otherwise."""
    if not isinstance(params, dict):
        raise ValueError("a change needs its parameters as an object")
    kind = params.get("kind")
    if not isinstance(kind, str) or kind not in CHANGE_FIELDS:
        raise ValueError("a change needs the kind padding, swizzle, columns, or lines")
    values = {name: params.get(name) for name in CHANGE_FIELDS[kind]}
    if kind == "lines":
        masks = values.pop("masks")
        if not isinstance(values.pop("by_columns"), bool):
            raise ValueError("a lines change needs by_columns as true or false")
        if not isinstance(masks, list) or not all(_is_integer(mask) for mask in masks):
            raise ValueError("a lines change needs masks as a list of integers")
    if not all(_is_integer(value) for value in values.values()):
        raise ValueError(f"a {kind} change needs the integers {', '.join(values)}")
    if kind == "lines":
        values |= {"by_columns": params["by_columns"], "masks": tuple(params["masks"])}
    return CHANGE_KINDS[kind](**values)


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _most_used_width(rows: ranking.RepeatedRows, buffer: Buffer) -> int:
    """Return the access width of the most rows inside the buffer, the narrower on a tie."""
    inside = lanes_inside(rows.accesses, buffer).any(axis=1)
    widths = rows.accesses.width[rows.classes[inside[rows.classes]]]
    return int(np.argmax(np.bincount(widths)))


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
