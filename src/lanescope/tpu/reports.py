import os

from lanescope.summary_text import percent
from lanescope.text_view import listed, plural, printable
from lanescope.tpu import chips
from lanescope.tpu.compiler_dumps import KernelDump, VmemBuffer
from lanescope.tpu.targets import Target, Value
from lanescope.tpu.variant_runs import CompiledTarget, CompiledVariant, TimedVariant

ESTIMATE_NOTE = (
    "The cycles are estimates of the compiler's model, not timed runs. spills counts the stores"
    " and loads of the vector registers that the compiler moves to memory, and a setting with"
    " many of them may run slower than its estimate. vs current divides the cycles of the"
    " current setting by those of the row. VMEM MiB is the VMEM of the kernel that needs the"
    " most, and of limit its share of the VMEM limit."
)
ROLE_ORDER = ("input", "output", "scratch", "internal")
SHOWN_DECISIONS = 3
SHOWN_ERROR = 200
WHOLE_ERRORS = "--json keeps the whole errors."


def check_report(compiled: CompiledTarget, lines: int) -> str:
    """Describe the cycles, registers, units, VMEM, and busiest source lines of each kernel."""
    variant = compiled.current
    text = [f"{printable(compiled.target)} for TPU {compiled.chip.name}"]
    if not variant.error:
        text[0] += f", compiled without a TPU in {variant.seconds:.1f} s"
    if variant.error:
        return "\n".join([*text, failure(variant, compiled.chip, cut=False)]) + "\n"
    text += core_note(compiled.chip)
    text += [f"The result may be wrong, since {gap}." for gap in variant.grid_gaps]
    if not variant.kernels:
        return "\n".join([*text, "The compiled function holds no Pallas kernel."]) + "\n"
    text += loaded_note([variant])
    for kernel in variant.kernels:
        text += ["", *_kernel_lines(kernel, variant.vmem_limit, lines)]
    return "\n".join(text) + "\n"


def suggest_report(compiled: CompiledTarget, names: list[str], top: int) -> str:
    """Rank the settings that compiled by their estimated cycles against the current setting."""
    current = compiled.current
    settings = [current, *compiled.others]
    ranked = sorted((v for v in settings if v.cycles is not None), key=estimate_order)
    failed = [v for v in settings if v.cycles is None]
    text = [
        f"{plural(len(settings), 'setting')} of {printable(compiled.target)} for TPU"
        f" {compiled.chip.name}, compiled without a TPU in {compiled.seconds:.0f} s,"
        f" {compiled.jobs} at a time",
        *core_note(compiled.chip),
        "",
    ]
    if not ranked:
        text += ["No setting compiles.", *_failures(failed, names, compiled.chip)]
        return "\n".join(text) + "\n"
    shown = ranked[:top] + [v for v in ranked[top:] if v is current]
    rows = [["rank", *names, "cycles", "vs current", "spills", "VMEM MiB", "of limit"]]
    for variant in shown:
        rows.append(
            [
                str(ranked.index(variant) + 1),
                *(str(variant.params.get(name, "")) for name in names),
                f"{variant.cycles:,}",
                "current" if variant is current else _speedup(current.cycles, variant.cycles),
                f"{variant.spills:,}",
                f"{variant.peak_vmem_bytes / chips.MIB:.2f}",
                percent(variant.peak_vmem_bytes, variant.vmem_limit),
            ]
        )
    text += _table(rows)
    if len(ranked) > len(shown):
        text.append(f"  and {plural(len(ranked) - len(shown), 'more setting')}")
    above = [v for v in ranked if v.above_vmem_limit]
    text += _vmem_groups(above, names, "compiles above", "compile above", compiled.chip)
    text += _gap_lines(ranked, names)
    text += loaded_note(ranked)
    text += _failures(failed, names, compiled.chip)
    text += ["", *_best_lines(ranked, current, names)]
    text += ["", ESTIMATE_NOTE, "Time the best settings on a TPU with lanescope tpu time."]
    return "\n".join(text) + "\n"


def time_report(
    target: Target, device: str, timed: list[TimedVariant], names: list[str], samples: str
) -> str:
    """Rank the settings that ran by their median time against the current setting."""
    ran = sorted((t for t in timed if t.median_seconds is not None), key=_time_order)
    current = next(iter(timed), None)
    text = [f"{plural(len(timed), 'setting')} of {printable(target)} on {device}, {samples}", ""]
    rows = [["rank", *names, "median us", "min us", "vs current", "first call s", "output"]]
    for index, variant in enumerate(ran, 1):
        reference = current.median_seconds if current else None
        rows.append(
            [
                str(index),
                *(str(variant.params.get(name, "")) for name in names),
                f"{_seconds(variant.median_seconds) * 1e6:,.1f}",
                f"{_seconds(variant.min_seconds) * 1e6:,.1f}",
                "current" if variant is current else _speedup(reference, variant.median_seconds),
                f"{_seconds(variant.first_seconds):.2f}",
                output_state(variant, current),
            ]
        )
    text += _table(rows)
    for variant in timed:
        if variant.error:
            text.append(f"  {_setting(variant.params, names)} fails: {cut_error(variant.error)}")
        elif variant.output_differs:
            text.append(
                f"  {_setting(variant.params, names)} differs from the current setting by up to"
                f" {output_share(variant.output_error)} of its largest value"
            )
    text += _whole_errors([variant.error for variant in timed])
    text += _gap_lines(ran, names)
    return "\n".join(text) + "\n"


def output_state(variant: TimedVariant, current: TimedVariant | None) -> str:
    """Say whether the output of a setting is the reference, the same, or differs from it."""
    if variant is current:
        return "reference"
    if variant.output_error is None:
        return "-"
    return "differs" if variant.output_differs else "same"


def output_share(value: float | None) -> str:
    """Write the largest difference of an output as a share of its largest value."""
    return "an unbounded share" if value is None or value == float("inf") else f"{value:.1%}"


def _gap_lines(variants: list[CompiledVariant] | list[TimedVariant], names: list[str]) -> list[str]:
    gapped = [v for v in variants if v.grid_gaps]
    if not gapped:
        return []
    text = [
        f"{plural(len(gapped), 'setting')} {'leaves' if len(gapped) == 1 else 'leave'} part of an"
        f" array outside {'its grid' if len(gapped) == 1 else 'their grids'}, and"
        f" {'its result' if len(gapped) == 1 else 'their results'} may be wrong:"
    ]
    for variant in gapped[:4]:
        more = f"; and {len(variant.grid_gaps) - 2} more" if len(variant.grid_gaps) > 2 else ""
        text.append(
            f"  {_setting(variant.params, names)}: {'; '.join(variant.grid_gaps[:2])}{more}"
        )
    if len(gapped) > 4:
        text.append(f"  and {plural(len(gapped) - 4, 'more setting')}")
    return text


def loaded_note(variants: list[CompiledVariant]) -> list[str]:
    """Say which branches and loops the estimate follows with loaded values taken as zero."""
    places = {
        f"the {found['kind']} at {display_path(found['path'])}:{found['line']}": None
        for variant in variants
        for found in variant.loaded_decisions
    }
    if not places:
        return []
    shown = list(places)[:SHOWN_DECISIONS]
    if len(places) > SHOWN_DECISIONS:
        shown.append(f"{len(places) - SHOWN_DECISIONS} more")
    decide = "Such a value decides" if len(places) == 1 else "Such values decide"
    return [
        "The estimate takes each value that a kernel loads from memory as zero."
        f" {decide} {listed(shown)}, and a run on real data may take more or fewer cycles."
    ]


def failure(variant: CompiledVariant, chip: chips.Chip, cut: bool = True) -> str:
    """Say why a setting does not compile, in one line."""
    if not variant.overflows_vmem:
        return f"does not compile: {cut_error(variant.error) if cut else printable(variant.error)}"
    need = f": it asks for {_mib(variant.vmem_needed)}" if variant.vmem_needed else ""
    if variant.vmem_limit >= chip.physical_vmem:
        return f"does not fit in the {_mib(chip.physical_vmem)} of VMEM of a TPU {chip.name}{need}"
    return (
        f"does not fit in the VMEM limit of {_mib(variant.vmem_limit)}"
        f"{need + ' at this limit' if need else ''}, and a vmem_limit_bytes up to the"
        f" {_mib(chip.physical_vmem)} of a TPU {chip.name} may fit it"
    )


def cut_error(error: str) -> str:
    """Return an error on one line, cut after its first words."""
    text = printable(error)
    return text if len(text) <= SHOWN_ERROR else text[:SHOWN_ERROR] + "…"


def _whole_errors(errors: list[str]) -> list[str]:
    return [WHOLE_ERRORS] if any(len(printable(e)) > SHOWN_ERROR for e in errors) else []


def core_note(chip: chips.Chip) -> list[str]:
    """Say how many of the TensorCores of a chip the estimates cover, if it has several."""
    if chip.tensor_cores == 1:
        return []
    if chip.megacore:
        return [
            f"The {chip.tensor_cores} TensorCores of a TPU {chip.name} split the grid axes marked"
            " parallel."
        ]
    return [f"The estimates cover one of the {chip.tensor_cores} TensorCores of a TPU {chip.name}."]


def _mib(size: int | None) -> str:
    return f"{(size or 0) / chips.MIB:.2f} MiB"


def _kernel_lines(kernel: KernelDump, vmem_limit: int, count: int) -> list[str]:
    text = [kernel.name]
    if kernel.cycles is not None:
        text.append(
            f"  cycles     {kernel.cycles:,} in {plural(kernel.bundles, 'bundle')},"
            " as the compiler estimates"
        )
    peak = ""
    if kernel.vector_registers is not None:
        peak = f"{plural(kernel.vector_registers, 'vector register')} at the peak, "
    text.append(
        f"  registers  {peak}{plural(kernel.spill_stores, 'spill store')},"
        f" {plural(kernel.fills, 'fill')}"
    )
    busy = sorted(
        ((used / slots, name) for name, (used, slots) in kernel.units.items() if used and slots),
        reverse=True,
    )
    if busy:
        units = ", ".join(f"{name} {share:.1%}" for share, name in busy[:5])
        text.append(f"  units      {units} of their slots")
    text.append(
        f"  VMEM       {kernel.vmem_bytes / chips.MIB:.2f} of {vmem_limit / chips.MIB:.2f} MiB"
        f" ({percent(kernel.vmem_bytes, vmem_limit)})"
    )
    if kernel.vmem_bytes > vmem_limit:
        text.append("  The buffers exceed the VMEM limit, yet the compiler accepted them.")
    for buffer in sorted(kernel.vmem, key=role_rank):
        copies = f", {buffer.copies} blocks" if buffer.copies and buffer.copies > 1 else ""
        text.append(
            f"    {buffer.role:<18} {buffer.shape:<16} {buffer.size / chips.MIB:.2f} MiB{copies}"
        )
    if kernel.lines:
        text.append("  lines      share of the bundles, instructions, and source line")
        for line in kernel.lines[:count]:
            share = line.bundles / max(kernel.bundles, 1)
            common = sorted(line.opcodes.items(), key=lambda item: (-item[1], item[0]))
            opcodes = ", ".join(f"{name} {n}" for name, n in common[:3])
            place = f"{display_path(line.path)}:{line.line}"
            source = _short_source(line.text)
            text.append(f"    {share:6.1%} {line.instructions:>6,}  {place}  {source}  {opcodes}")
        if kernel.unplaced_instructions:
            unplaced = plural(kernel.unplaced_instructions, "instruction")
            text.append(f"    {unplaced} come from no source line")
        text.append(
            "  A line counts once in the compiled code, also in a branch that runs on some grid"
            " steps only."
        )
    return text


def role_rank(buffer: VmemBuffer) -> tuple[int, str]:
    """Return the sort key of a VMEM buffer, the inputs and the outputs first."""
    kind = buffer.role.partition(" ")[0]
    return (ROLE_ORDER.index(kind) if kind in ROLE_ORDER else len(ROLE_ORDER)), buffer.role


def _best_lines(
    ranked: list[CompiledVariant], current: CompiledVariant, names: list[str]
) -> list[str]:
    running = [v for v in ranked if v.cycles]
    if not running:
        return ["No setting runs its kernel."]
    best = running[0]
    text = [
        f"Fewest cycles: {_setting(best.params, names)}, {_speedup(current.cycles, best.cycles)}"
        " the current setting by the estimate"
    ]
    if best.grid_gaps:
        whole = next((v for v in running if not v.grid_gaps), None)
        if whole:
            text.append(
                f"Fewest cycles over the whole arrays: {_setting(whole.params, names)},"
                f" {_speedup(current.cycles, whole.cycles)} the current setting"
            )
    if best.spills:
        clean = next((v for v in running if not v.spills), None)
        if clean:
            text.append(
                f"Fewest cycles without spills: {_setting(clean.params, names)},"
                f" {_speedup(current.cycles, clean.cycles)} the current setting"
            )
    return text


def _failures(failed: list[CompiledVariant], names: list[str], chip: chips.Chip) -> list[str]:
    overflow = [v for v in failed if v.overflows_vmem]
    text = _vmem_groups(overflow, names, "exceeds", "exceed", chip)
    if any(v.vmem_limit < chip.physical_vmem for v in overflow):
        text.append(
            f"A vmem_limit_bytes up to the {_mib(chip.physical_vmem)} of a TPU {chip.name} may fit"
            " the settings that exceed a smaller limit."
        )
    for variant in [v for v in failed if not v.overflows_vmem]:
        text.append(f"{_setting(variant.params, names)} {failure(variant, chip)}")
    return text + _whole_errors([v.error for v in failed if not v.overflows_vmem])


def _vmem_groups(
    variants: list[CompiledVariant], names: list[str], one: str, many: str, chip: chips.Chip
) -> list[str]:
    text = []
    for limit in sorted({v.vmem_limit for v in variants}):
        group = [v for v in variants if v.vmem_limit == limit]
        listed = "; ".join(f"{_setting(v.params, names)}{_need(v)}" for v in group[:4])
        more = f"; and {len(group) - 4} more" if len(group) > 4 else ""
        if limit >= chip.physical_vmem:
            place = f"the {_mib(limit)} of VMEM of a TPU {chip.name}"
        else:
            place = f"the VMEM limit of {_mib(limit)}"
        verb = one if len(group) == 1 else many
        text.append(f"{plural(len(group), 'setting')} {verb} {place}: {listed}{more}")
    return text


def _need(variant: CompiledVariant) -> str:
    need = variant.vmem_needed if variant.error else variant.peak_vmem_bytes
    return f" ({_mib(need)})" if need else ""


def estimate_order(variant: CompiledVariant) -> tuple[bool, int, int]:
    """Return the sort key of a setting that compiled, with a kernel that never runs last."""
    return not variant.cycles, variant.cycles or 0, variant.spills


def _time_order(variant: TimedVariant) -> float:
    return variant.median_seconds or 0.0


def _speedup(reference: float | None, value: float | None) -> str:
    if not reference or not value:
        return "-"
    return f"{reference / value:.2f}x"


def _seconds(value: float | None) -> float:
    return value or 0.0


def _setting(params: dict[str, Value], names: list[str]) -> str:
    return " ".join(f"{name}={params.get(name)}" for name in names) or "the current setting"


def _table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return [
        "  ".join(cell.rjust(width) for cell, width in zip(row, widths, strict=True))
        for row in rows
    ]


def display_path(path: str) -> str:
    """Return a path from the installed packages or from this folder, or else the whole path."""
    marker = "site-packages/"
    if marker in path:
        return path.split(marker, 1)[1]
    relative = os.path.relpath(path)
    return path if relative.startswith("..") else relative


def _short_source(source: str) -> str:
    text = printable(source)
    return text if len(text) <= 48 else text[:47] + "…"
