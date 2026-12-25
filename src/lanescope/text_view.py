import math
import pathlib
import string

from lanescope.model import global_memory, shared_memory
from lanescope.trace import Space, Trace

WORD_SYMBOLS = string.ascii_uppercase + string.ascii_lowercase + string.digits
EMPTY = "."
# What the tools say about conflicts that follow the values a kernel reads.
DATA_DEPENDENT = (
    "The conflicts of this instruction follow the values that the kernel reads, such as the "
    "bins of a histogram. No layout of the buffer removes them. They fall only when each "
    "lane, or each group of lanes, updates a copy of the buffer of its own in other banks, "
    "at the cost of more shared memory and a merge of the copies."
)
# The marks and the footnotes of counts that rest on a guess.
GUESSED_MARK = "+"
GUESSED_ZERO_FILL = (
    "Estimated: some lanes of a cp.async copy here fill zeros in place of reading memory, and "
    "the recording does not show the address that such a lane skips, therefore LaneScope "
    "infers it."
)
PLAIN_RULES_MARK = "~"
WITHOUT_OPCODE_RULES = (
    "Estimated: LaneScope could not read the machine code of the kernel, which tells "
    "ldmatrix, cp.async, and shared atomic instructions apart from plain loads and stores, "
    "therefore it counted each of them as a plain load or store."
)
DATA_DEPENDENT_FIX = (
    "These conflicts follow the values that the kernel reads, therefore a fix ranked on "
    "this recording may help less on other inputs."
)


def plural(count: int, noun: str) -> str:
    """Return a count with its noun, such as 1 launch, 2 launches, or 3 accesses."""
    ending = "es" if noun.endswith(("s", "sh", "ch", "x")) else "s"
    return f"{count:,} {noun}{'' if count == 1 else ending}"


def listed(items: list[str]) -> str:
    """Return items joined as a list in words, such as a, b, and c."""
    if len(items) < 3:
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def recorded_elsewhere_note(elsewhere: int, lost: int) -> str:
    """Return the sentence on the launches with lost accesses that another launch makes up for."""
    if not elsewhere:
        return ""
    if elsewhere < lost:
        return (
            f" For {elsewhere:,} of them, another launch of the same kernel recorded every "
            "access, and none did for the rest."
        )
    whole = "nother launch of the same kernel recorded every access."
    return f" A{whole}" if lost == 1 else f" For each of them, a{whole}"


def pc_names(pcs: list[str]) -> str:
    """Return PCs in words, such as pc 0x10, or pcs 0x10 and 0x20."""
    return f"pc {pcs[0]}" if len(pcs) == 1 else f"pcs {listed(pcs)}"


def split_accesses_note(pcs: list[str], piece: int) -> str:
    """Return the sentence on the wide accesses whose alignment a layout change breaks."""
    return (
        f"the change breaks the alignment of the wide accesses of {pc_names(pcs)}, which the "
        f"compiler then issues as narrower ones, therefore its counts assume {piece}-byte accesses"
    )


def kept_order_note(lines: list[dict]) -> str:
    """Return the sentences on the stores that keep their storage order under a layout change."""
    names = []
    for line in lines:
        name = f"line {line['line']}" if line["line"] is not None else "the store"
        if line["file"] is not None:
            name += f" of {line['file']}"
        names.append(f"{name} ({pc_names(line['pcs'])})")
    one = len(names) == 1
    return (
        f"{listed(names)} {'keeps its' if one else 'keep their'} index and "
        f"{'clears' if one else 'clear'} the buffer in storage order, which holds only where "
        f"{'it writes' if one else 'each writes'} the same value everywhere. The trace holds no "
        "stored values, therefore check this in the source"
    )


def wide_accesses_note(pcs: list[str], size: int) -> str:
    """Return the sentences on the wide accesses that code for narrower elements can split."""
    return (
        f"The compiler can split the {size}-byte accesses of {pc_names(pcs)} under the code of a "
        "swizzle or a column layout for narrower elements, which then removes less than "
        f"predicted. --element {size} prints code that keeps them whole."
    )


def split_buffer_note(pcs: list[str]) -> str:
    """Return the line that names the instructions whose lanes a change moves in part."""
    verb = "has" if len(pcs) == 1 else "have"
    return (
        f"{pc_names(pcs)} {verb} lanes inside and outside the buffer, or below and above it. "
        "A change moves the lanes inside and a padding those above, and leaves the others, a "
        "layout that no index expression gives."
    )


def buffer_notes(data: dict) -> list[str]:
    """Return the notes on the accesses that a search for a layout takes in or leaves out."""
    notes = []
    if tail := data["untouched_tail"]:
        start, size = data["buffer"]["start"], data["buffer"]["size"] + tail
        notes.append(
            f"No access touches the {tail} bytes between this buffer and the next shared access; "
            f"if the array takes them, suggest --buffer {start:#x}+{size} searches it whole."
        )
    if data["split_pcs"]:
        notes.append(split_buffer_note(data["split_pcs"]))
    if data["counts_above"]:
        notes.append(
            "These counts take in the accesses of the shared arrays above the buffer, since a "
            "padding moves them."
        )
    if wide := data["wide_accesses"]:
        notes.append(wide_accesses_note(wide["pcs"], wide["bytes"]))
    return notes


def sample_note(screened: dict, tried: int) -> str:
    """Return the sentence on a search that estimated its changes on a sample of the accesses."""
    return (
        f"With {screened['distinct']:,} distinct accesses in the buffer, the search estimated "
        f"each of the {tried} changes on a sample of {screened['sample']:,} accesses and counted "
        f"the best {screened['counted']} in full."
    )


def printable(value: object) -> str:
    """Return text with each control character replaced by a question mark."""
    # Trace files are untrusted, and control characters would reach the terminal.
    return "".join(char if char.isprintable() else "?" for char in str(value))


def describe_origin(trace: Trace, pc: int) -> str:
    """Return where an inlined PC comes from, such as "inlined from a.cuh:9: x = 1;", or ""."""
    origin = trace.origin(pc)
    if origin is None:
        return ""
    file, line, text = origin
    return f"inlined from {pathlib.PurePath(file).name}:{line}{f': {text}' if text else ''}"


def describe_row(trace: Trace, row: int) -> str:
    """Return the lane-by-lane view of one row of the trace."""
    access = trace.access(row)
    opcode = trace.opcode(access.pc)
    header = (
        f"pc {access.pc:#06x}, {access.space.name.lower()} {access.kind.name.lower()} "
        f"of {plural(access.width, 'byte')}{f' ({opcode})' if opcode else ''}, "
        f"CTA {access.cta}, warp {access.warp}"
    )
    if origin := describe_origin(trace, access.pc):
        header += "\n" + printable(origin)
    if access.space == Space.SHARED:
        return header + "\n" + bank_grid(shared_memory.analyze_row(trace, row), access.addresses)
    return header + "\n" + sector_table(global_memory.analyze_row(trace, row))


def bank_grid(result: shared_memory.SharedAccess, addresses: tuple[int | None, ...]) -> str:
    """Return the bank grid of every phase of a shared access."""
    lines = [
        f"{plural(result.wavefronts, 'wavefront')} against an ideal of {result.ideal}, "
        f"{plural(result.conflicts, 'bank conflict')}"
    ]
    if note := phases_note(result):
        lines.append(note)
    if result.paired:
        lines.append(
            "lane pairs read identical addresses, therefore the access runs in fewer groups"
        )
    for number, phase in enumerate(result.phases, start=1):
        lines.append("")
        lines.append(
            f"phase {number}, lanes {lane_ranges(phase.lanes)}, "
            f"{plural(phase.wavefronts, 'wavefront')}, "
            f"worst bank {phase.worst_bank}"
        )
        lines.append("bank    " + "".join(str(bank // 10) for bank in range(shared_memory.BANKS)))
        lines.append("        " + "".join(str(bank % 10) for bank in range(shared_memory.BANKS)))
        for lane in phase.lanes:
            cells = [EMPTY] * shared_memory.BANKS
            address = addresses[lane]
            assert address is not None
            for word in shared_memory.words(address, result.width):
                bank = word % shared_memory.BANKS
                cells[bank] = WORD_SYMBOLS[phase.bank_words[bank].index(word)]
            lines.append(f"lane {lane:2d} {''.join(cells)}  offset {address:#x}")
        lines.append("words   " + "".join(_count_symbol(len(words)) for words in phase.bank_words))
    return "\n".join(lines)


def phases_note(result: shared_memory.SharedAccess) -> str:
    """Return the note on an access with more phases than its bytes need, or "".

    Each phase takes a wavefront even when its lanes fill only part of one, such as the two
    half-warps of an 8-byte store by every second lane.
    """
    extra = len(result.phases) - result.ideal
    if extra <= 0:
        return ""
    cause = "not a bank conflict" if extra == 1 else "not bank conflicts"
    moved = result.active * result.width
    fit = math.ceil(moved / shared_memory.WAVEFRONT_BYTES)
    return (
        f"the banks serve the access in {plural(len(result.phases), 'phase')}, while its "
        f"{result.active} active lanes move {moved:,} bytes, which fit "
        f"{plural(fit, 'wavefront')}. The phases take {plural(extra, 'extra wavefront')}, {cause}"
    )


def sector_table(result: global_memory.GlobalAccess) -> str:
    """Return the sectors of a global access with the lanes that touch each one."""
    lines = [
        f"{plural(result.sectors, 'sector')} against an ideal of {result.ideal}, in "
        f"{plural(result.lines, 'line')}",
        "sector  address             lanes",
    ]
    for sector, lanes in result.sector_lanes:
        lines.append(f"{sector:6d}  {result.sector_address(sector):#018x}  {lane_ranges(lanes)}")
    return "\n".join(lines)


def lane_ranges(lanes: tuple[int, ...]) -> str:
    """Return lanes as comma-separated ranges, such as 0-7,16."""
    parts = []
    start = previous = lanes[0]
    for lane in lanes[1:]:
        if lane != previous + 1:
            parts.append(_range_text(start, previous))
            start = lane
        previous = lane
    parts.append(_range_text(start, previous))
    return ",".join(parts)


def _range_text(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}-{end}"


def _count_symbol(count: int) -> str:
    # One character per bank keeps the count row aligned with the grid.
    return string.digits[count] if count < 10 else string.ascii_uppercase[count - 10]
