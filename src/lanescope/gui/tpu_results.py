"""Find the JSON results of lanescope tpu under the paths of the page and describe them for it."""

import os
import pathlib
import stat
from collections.abc import Sequence

from lanescope import kernel_times
from lanescope.recorder import capture
from lanescope.summary import SKIPPED_FOLDERS, launch_order
from lanescope.tpu import chips, reports, saved_results
from lanescope.tpu.compiler_dumps import KernelDump
from lanescope.tpu.saved_results import TimedTarget
from lanescope.tpu.targets import Value
from lanescope.tpu.variant_runs import CompiledTarget, CompiledVariant, TimedVariant

# The page reads at most this many JSON files under each path, which bounds a mistyped folder.
MAX_FILES = 500
# A search over a hundred settings writes about 1 MB.
MAX_BYTES = 16 * 2**20
MAX_LINES = 8
MAX_SETTINGS = 200
MAX_OPCODES = 3
RECORDING_FILES = frozenset(
    {capture.MANIFEST, capture.PROCESS_MANIFEST, kernel_times.RUN_FILE, kernel_times.TIMES_FILE}
)


def listing(roots: Sequence[pathlib.Path], labels: Sequence[str]) -> dict:
    """Return the TPU results under the roots, and the name and the reason of each skipped file.

    labels names the folder of each root. The JSON files that lanescope record and time write
    into a recording are left out without a word.
    """
    found: list[tuple[pathlib.Path, CompiledTarget | TimedTarget, dict]] = []
    skipped = []
    cut = False
    for index, (root, label) in enumerate(zip(roots, labels, strict=True)):
        base = root if root.is_dir() else root.parent
        paths = _json_files(root)
        cut = cut or len(paths) > MAX_FILES
        for path in paths[:MAX_FILES]:
            name = path.relative_to(base).as_posix()
            try:
                result = saved_results.read_result(_content(path))
                facts = describe(result)
            except OSError as error:
                skipped.append({"name": name, "reason": f"it cannot be read ({error.strerror})"})
            except (ValueError, ArithmeticError) as error:
                skipped.append({"name": name, "reason": str(error)})
            else:
                place = {"id": f"{index}/{name}", "name": name, "folder": label}
                found.append((path, result, place | facts))
    for path, result, facts in found:
        if isinstance(result, TimedTarget):
            facts["estimate"] = _estimate_beside(path, result, found)
    results = [facts for _, _, facts in found]
    return {"results": results, "skipped": skipped, "cut": MAX_FILES if cut else None}


def describe(result: CompiledTarget | TimedTarget) -> dict:
    """Return the facts of a result that the page shows, with a kind of check, suggest, or time."""
    if isinstance(result, TimedTarget):
        return _time_facts(result)
    common = {
        "target": str(result.target),
        "chip": result.chip.name,
        "notes": reports.core_note(result.chip),
    }
    # The file does not name its command, and only a search holds other settings.
    return common | (_suggest_facts(result) if result.others else _check_facts(result))


def _check_facts(result: CompiledTarget) -> dict:
    variant = result.current
    notes = [f"The result may be wrong, since {gap}." for gap in variant.grid_gaps]
    return {
        "kind": "check",
        "notes": reports.core_note(result.chip) + notes,
        "loaded": reports.loaded_note([variant]),
        "setting": _setting(variant.params),
        "failure": reports.failure(variant, result.chip, cut=False) if variant.error else None,
        "kernels": [_kernel_facts(kernel, variant.vmem_limit) for kernel in variant.kernels],
    }


def _kernel_facts(kernel: KernelDump, vmem_limit: int) -> dict:
    return {
        "name": kernel.name,
        "cycles": kernel.cycles,
        "bundles": kernel.bundles,
        "vector_registers": kernel.vector_registers,
        "spill_stores": kernel.spill_stores,
        "fills": kernel.fills,
        "vmem_bytes": kernel.vmem_bytes,
        "vmem_limit": vmem_limit,
        "buffers": [
            {"role": buffer.role, "shape": buffer.shape, "bytes": buffer.size}
            | {"blocks": buffer.copies}
            for buffer in sorted(kernel.vmem, key=reports.role_rank)
        ],
        "lines": [
            {
                "place": f"{reports.display_path(line.path)}:{line.line}",
                "text": line.text,
                "bundles": line.bundles,
                "instructions": line.instructions,
                "opcodes": sorted(line.opcodes.items(), key=lambda item: (-item[1], item[0]))[
                    :MAX_OPCODES
                ],
            }
            for line in kernel.lines[:MAX_LINES]
        ],
        "more_lines": max(len(kernel.lines) - MAX_LINES, 0),
        "unplaced_instructions": kernel.unplaced_instructions,
    }


def _suggest_facts(result: CompiledTarget) -> dict:
    settings = [result.current, *result.others]
    names = _varied_names([variant.params for variant in settings])
    ranked = sorted(
        (variant for variant in settings if variant.cycles is not None),
        key=lambda variant: (variant.cycles or 0, variant.spills),
    )
    marks = _best_marks(ranked)
    return {
        "kind": "suggest",
        "names": names,
        "fixed": _setting(result.current.params, leave_out=names),
        "loaded": reports.loaded_note(ranked),
        "settings": [
            {
                "values": _values(variant.params, names),
                "current": variant is result.current,
                "cycles": variant.cycles,
                "spills": variant.spills,
                "vmem_bytes": variant.peak_vmem_bytes,
                "vmem_limit": variant.vmem_limit,
                "marks": marks.get(id(variant), []),
                "notes": _setting_notes(variant),
            }
            for variant in ranked[:MAX_SETTINGS]
        ],
        "more_settings": max(len(ranked) - MAX_SETTINGS, 0),
        "current_cycles": result.current.cycles,
        "failed": [
            {
                "values": _values(variant.params, names),
                "current": variant is result.current,
            }
            | _failure(variant, result.chip)
            for variant in settings
            if variant.cycles is None
        ][:MAX_SETTINGS],
    }


def _failure(variant: CompiledVariant, chip: chips.Chip) -> dict:
    if not variant.error:
        return {"reason": "holds no Pallas kernel", "whole": None}
    whole = None if variant.overflows_vmem else _whole_error(variant.error)
    return {"reason": reports.failure(variant, chip), "whole": whole}


def _whole_error(error: str) -> str | None:
    return error if reports.cut_error(error) != error else None


def _best_marks(ranked: list[CompiledVariant]) -> dict[int, list[str]]:
    """Mark the setting of the fewest cycles, and the best whole and spill-free ones beside it."""
    marks: dict[int, list[str]] = {}
    # A grid without a step has an estimate of zero cycles, since its kernel never runs.
    working = [variant for variant in ranked if variant.cycles]
    if not working:
        return marks
    best = working[0]
    marks[id(best)] = ["fewest cycles"]
    for spoiled, mark, clean in (
        (best.grid_gaps, "fewest over the whole arrays", lambda v: not v.grid_gaps),
        (best.spills, "fewest without spills", lambda v: not v.spills),
    ):
        found = next(filter(clean, working), None) if spoiled else None
        if found:
            marks.setdefault(id(found), []).append(mark)
    return marks


def _setting_notes(variant: CompiledVariant) -> list[str]:
    notes = [f"The result may be wrong, since {gap}." for gap in variant.grid_gaps]
    if not variant.cycles:
        notes.append(
            "The estimate holds no cycles, as for a block larger than its array, which leaves the"
            " kernel without a grid step."
        )
    if variant.above_vmem_limit:
        notes.append("The buffers exceed the VMEM limit, yet the compiler accepted them.")
    return notes


def _time_facts(result: TimedTarget) -> dict:
    names = _varied_names([variant.params for variant in result.settings])
    current = result.settings[0] if result.settings else None
    ran = _ranked_times(result)
    return {
        "kind": "time",
        "target": result.target,
        "device": result.device,
        "notes": [],
        "names": names,
        "fixed": _setting(current.params, leave_out=names) if current else "",
        "settings": [
            {
                "values": _values(variant.params, names),
                "current": variant is current,
                "median_seconds": variant.median_seconds,
                "min_seconds": variant.min_seconds,
                "output": "differs"
                if variant.output_differs
                else reports.output_state(variant, current),
                "output_share": reports.output_share(variant.output_error)
                if variant.output_differs and variant.output_error is not None
                else None,
                "notes": [f"The result may be wrong, since {gap}." for gap in variant.grid_gaps],
            }
            for variant in ran[:MAX_SETTINGS]
        ],
        "more_settings": max(len(ran) - MAX_SETTINGS, 0),
        "current_seconds": current.median_seconds if current else None,
        "failed": [
            {
                "values": _values(variant.params, names),
                "current": variant is current,
                "reason": f"fails: {reports.cut_error(variant.error or 'it has no time')}",
                "whole": _whole_error(variant.error),
            }
            for variant in result.settings
            if variant.error or variant.median_seconds is None
        ][:MAX_SETTINGS],
    }


def _estimate_beside(
    path: pathlib.Path,
    timed: TimedTarget,
    found: list[tuple[pathlib.Path, CompiledTarget | TimedTarget, dict]],
) -> dict | None:
    """Return the estimates of the timed settings from a check or suggest file in the same folder.

    A result of lanescope tpu time holds no estimate, since the TPU compiler gives its
    cycles only without a TPU. The file that covers the most settings counts, and cycles holds
    one estimate for each setting that the page lists.
    """
    ran = _ranked_times(timed)[:MAX_SETTINGS]
    best, most = None, 0
    for other, result, facts in found:
        if other.parent != path.parent or not isinstance(result, CompiledTarget):
            continue
        if str(result.target) != timed.target:
            continue
        settings = [result.current, *result.others]
        cycles = [
            next((v.cycles for v in settings if v.cycles and v.params == variant.params), None)
            for variant in ran
        ]
        covered = len(ran) - cycles.count(None)
        if covered > most:
            best = {"file": facts["name"], "chip": result.chip.name, "cycles": cycles}
            most = covered
    return best


def _ranked_times(result: TimedTarget) -> list[TimedVariant]:
    return sorted(
        (v for v in result.settings if v.median_seconds is not None and not v.error),
        key=lambda variant: variant.median_seconds or 0.0,
    )


def _varied_names(settings: list[dict[str, Value]]) -> list[str]:
    """Return the keywords whose values differ between the settings, or all of them."""
    names = list(dict.fromkeys(name for params in settings for name in params))
    varied = [n for n in names if any(p.get(n) != settings[0].get(n) for p in settings)]
    return varied or names


def _values(params: dict[str, Value], names: list[str]) -> list[str]:
    return [str(params.get(name, "")) for name in names]


def _setting(params: dict[str, Value], leave_out: Sequence[str] = ()) -> str:
    return " ".join(f"{name}={value}" for name, value in params.items() if name not in leave_out)


def _json_files(root: pathlib.Path) -> list[pathlib.Path]:
    """Return the JSON files of a root that may hold a TPU result, one past the limit."""
    if not root.is_dir():
        return [root] if root.suffix == ".json" else []
    found: list[pathlib.Path] = []
    for folder, names, files in os.walk(root):
        names[:] = sorted(
            (name for name in names if not name.startswith(".") and name not in SKIPPED_FOLDERS),
            key=launch_order,
        )
        for name in sorted(files, key=launch_order):
            if name.endswith(".json") and name not in RECORDING_FILES:
                found.append(pathlib.Path(folder) / name)
                if len(found) > MAX_FILES:
                    return found
    return found


def _content(path: pathlib.Path) -> bytes:
    facts = path.stat()
    # Opening a pipe or a device of this name would wait or never end.
    if not stat.S_ISREG(facts.st_mode):
        raise ValueError("it is no regular file")
    if facts.st_size > MAX_BYTES:
        raise ValueError(f"it is larger than {MAX_BYTES // 2**20} MiB")
    return path.read_bytes()
