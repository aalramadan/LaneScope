import dataclasses
import json
import pathlib
import re
from collections.abc import Collection, Generator, Iterable

import numpy as np

from lanescope.cuda.line_info import SPIN_OPCODE
from lanescope.model.counters import count_instructions
from lanescope.trace import Kind, Space, Trace

try:
    import ncu_report
except ImportError:  # The report reader is an optional dependency of the GPU checks.
    ncu_report = None

QUANTITIES = (
    "shared_wavefronts",
    "shared_wavefronts_ideal",
    "global_sectors",
    "global_sectors_ideal",
)
KNOWN_NAMES = {
    "shared_wavefronts": (
        "memory_l1_wavefronts_shared",
        "smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared",
    ),
    "shared_wavefronts_ideal": (
        "memory_l1_wavefronts_shared_ideal",
        "smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_ideal",
    ),
    "global_sectors": ("memory_l2_theoretical_sectors_global", "smsp__sass_sectors_mem_global"),
    "global_sectors_ideal": (
        "memory_l2_theoretical_sectors_global_ideal",
        "smsp__sass_sectors_mem_global_ideal",
    ),
}
# Words a metric name must hold and words it must not hold, for names not listed above.
PATTERNS = {
    "shared_wavefronts": (("wavefronts", "shared"), ("ideal", "excessive", "pct", "ratio", "per_")),
    "shared_wavefronts_ideal": (("wavefronts", "shared", "ideal"), ("excessive", "pct", "ratio")),
    "global_sectors": (
        ("sectors", "global"),
        ("ideal", "excessive", "pct", "ratio", "per_", "local"),
    ),
    "global_sectors_ideal": (
        ("sectors", "global", "ideal"),
        ("excessive", "pct", "ratio", "local"),
    ),
}


@dataclasses.dataclass(frozen=True)
class KernelCounters:
    """Source counters of one kernel launch, keyed by instruction offset."""

    kernel: str
    metrics: dict[str, dict[int, float]]
    sass: dict[int, str]
    # The recorder names a kernel by its mangled name, which a C++ kernel has apart from
    # the name that Nsight Compute shows.
    mangled: str = ""
    # The offset of each function that the launch may run, one of which is the kernel.
    function_starts: tuple[int, ...] = (0,)
    # The address in the report of offset 0.
    start: int = 0

    def quantity(self, name: str) -> tuple[str | None, dict[int, float]]:
        """Return the metric used for a quantity and its value per instruction offset."""
        for metric in KNOWN_NAMES[name]:
            if metric in self.metrics:
                return metric, self.metrics[metric]
        required, forbidden = PATTERNS[name]
        matches = sorted(
            (metric for metric in self.metrics if _matches(metric, required, forbidden)), key=len
        )
        if not matches:
            return None, {}
        base = matches[0]
        # Names such as <name>_op_ld and <name>_op_st split one count by direction.
        # Without the aggregate name, their sum gives the count of every instruction.
        split = [metric for metric in matches if re.search(r"_op_(ld|st)$", metric)]
        if split and not all(metric.startswith(base) for metric in matches):
            total: dict[int, float] = {}
            for metric in split:
                for offset, value in self.metrics[metric].items():
                    total[offset] = total.get(offset, 0.0) + value
            return " + ".join(split), total
        return base, self.metrics[base]


@dataclasses.dataclass(frozen=True)
class CounterComparison:
    """One quantity of one instruction, from LaneScope and from Nsight Compute."""

    launch: int
    kernel: str
    offset: int
    sass: str
    quantity: str
    lanescope: int
    nsight: float | None
    # False for an instruction that Nsight Compute counts and the trace never holds.
    seen: bool = True
    # True for a load or compare-and-swap of a spin loop whose passes the timing of warps decides.
    timing_dependent: bool = False

    @property
    def matches(self) -> bool:
        """Return whether Nsight Compute reports exactly the LaneScope count."""
        return self.nsight is not None and round(self.nsight) == self.lanescope

    @property
    def opcode(self) -> str:
        """Return the SASS opcode of the instruction, such as LDS.128."""
        return opcode(self.sass) or "?"


def opcode(sass: str) -> str:
    """Return the opcode of a SASS line without its predicate, or an empty string."""
    words = [word for word in sass.split() if not word.startswith("@")]
    return words[0] if words else ""


def read_report(path: pathlib.Path) -> list[KernelCounters]:
    """Return the source counters of every kernel launch in an Nsight Compute report."""
    return [kernel_counters(action) for action in report_launches(path)]


def report_launches(path: pathlib.Path) -> Generator:
    """Yield every kernel launch of an Nsight Compute report, as an IAction of its reader."""
    if ncu_report is None:
        raise ImportError("reading Nsight Compute reports needs pip install ncu-report")
    # The package defines load_report twice, and the type checker reads the wrong one.
    report = ncu_report.load_report(str(path))  # pyright: ignore[reportCallIssue]
    for range_index in range(report.num_ranges()):
        launches = report.range_by_idx(range_index)
        for action_index in range(launches.num_actions()):
            yield launches.action_by_idx(action_index)


def lanescope_counts(trace: Trace) -> dict[int, dict[str, int]]:
    """Return the LaneScope quantities of each instruction offset of a trace."""
    found: dict[int, dict[str, int]] = {}
    for counter in count_instructions(trace):
        prefix = "shared_wavefronts" if counter.space == Space.SHARED else "global_sectors"
        entry = found.setdefault(counter.pc, {})
        entry[prefix] = entry.get(prefix, 0) + counter.achieved
        entry[f"{prefix}_ideal"] = entry.get(f"{prefix}_ideal", 0) + counter.ideal
    return found


def compare_launch_counters(
    launch: int, trace: Trace, counters: KernelCounters
) -> list[CounterComparison]:
    """Return one row per quantity of each instruction that the trace or Nsight Compute counts.

    An instruction that Nsight Compute counts and the trace never holds, such as one that
    Compute Sanitizer does not report, gets a LaneScope count of zero.
    """
    ours = lanescope_counts(trace)
    timing = timing_dependent_offsets(trace)
    counters = _from_kernel_start(counters, ours)
    aligned = align_instruction_offsets(sorted(ours), counters)
    name = counters.mangled or counters.kernel
    rows = []
    for offset, quantities in sorted(ours.items()):
        theirs_offset = aligned[offset]
        for quantity, value in quantities.items():
            rows.append(
                CounterComparison(
                    launch,
                    name,
                    offset,
                    counters.sass.get(theirs_offset, ""),
                    quantity,
                    value,
                    counters.quantity(quantity)[1].get(theirs_offset),
                    timing_dependent=offset in timing,
                )
            )
    # Offsets on another base pair by rank, which leaves no instruction of theirs unpaired.
    theirs = _offsets(counters)
    if all(offset in theirs for offset in ours):
        for quantity in QUANTITIES:
            for offset, value in sorted(counters.quantity(quantity)[1].items()):
                if offset not in ours and value > 0:
                    sass = counters.sass.get(offset, "")
                    rows.append(
                        CounterComparison(
                            launch, name, offset, sass, quantity, 0, value, seen=False
                        )
                    )
    return rows


def timing_dependent_offsets(trace: Trace) -> set[int]:
    """Return the offsets of the loads and compare-and-swaps of contested shared spin loops.

    The import puts each compare-and-swap right after the row of its load. Where warps of one
    CTA loop on a common word, a swap fails whenever another warp wrote the word since the
    load, therefore the timing of the warps decides the passes of both instructions.
    """
    spins = [pc for pc in np.unique(trace.pc).tolist() if trace.opcode(pc).startswith(SPIN_OPCODE)]
    swaps = np.flatnonzero(np.isin(trace.pc, spins) & (trace.space == Space.SHARED))
    swaps = swaps[swaps > 0]
    swaps = swaps[trace.kind[swaps - 1] == Kind.LOAD]
    if not swaps.size:
        return set()
    at, lanes = np.nonzero(trace.active()[swaps])
    rows, words = swaps[at], trace.addr[swaps[at], lanes] >> np.uint64(2)
    # A double covers two words, and a float atomic on its upper half contends with it.
    wide = trace.width[rows] == 8
    rows = np.concatenate([rows, rows[wide]])
    words = np.concatenate([words, words[wide] + np.uint64(1)])
    places, where = np.unique(np.stack([trace.cta[rows], words]), axis=1, return_inverse=True)
    warps = np.unique(np.stack([where, trace.warp[rows]]), axis=1)[0]
    contested = rows[(np.bincount(warps, minlength=places.shape[1]) > 1)[where]]
    return set(trace.pc[contested].tolist()) | set(trace.pc[contested - 1].tolist())


def align_instruction_offsets(offsets: list[int], counters: KernelCounters) -> dict[int, int]:
    """Map LaneScope instruction offsets to Nsight Compute offsets.

    Equal offsets match directly. When the recorder reports PCs on another base,
    the memory instructions of the two sides still come in the same order, so equal
    counts pair them by rank.
    """
    theirs = _offsets(counters)
    if all(offset in theirs for offset in offsets) or len(offsets) != len(theirs):
        return {offset: offset for offset in offsets}
    return dict(zip(offsets, theirs, strict=True))


def _from_kernel_start(counters: KernelCounters, offsets: Iterable[int]) -> KernelCounters:
    # A device function that nvcc keeps out of line, as in a build with -G, may lie below the
    # kernel. The report names no function, but the offsets of the trace fit the kernel alone.
    theirs = set(_offsets(counters))
    start = max(
        counters.function_starts, key=lambda start: sum(o + start in theirs for o in offsets)
    )
    if not start:
        return counters
    return dataclasses.replace(
        counters,
        metrics={
            name: {offset - start: value for offset, value in values.items()}
            for name, values in counters.metrics.items()
        },
        sass={offset - start: text for offset, text in counters.sass.items()},
        function_starts=tuple(found - start for found in counters.function_starts),
    )


def _offsets(counters: KernelCounters) -> list[int]:
    return sorted({o for quantity in QUANTITIES for o in counters.quantity(quantity)[1]})


def summarize(rows: Iterable[CounterComparison]) -> dict[str, dict[str, int]]:
    """Return the matched and total rows per opcode and quantity."""
    summary: dict[str, dict[str, int]] = {}
    for row in rows:
        entry = summary.setdefault(f"{row.opcode} {row.quantity}", {"matched": 0, "total": 0})
        entry["total"] += 1
        entry["matched"] += row.matches
    return dict(sorted(summary.items()))


def dump_source_counters(kernels: list[KernelCounters], path: pathlib.Path) -> None:
    """Write every source counter of every launch as JSON."""
    payload = [
        {
            "kernel": kernel.kernel,
            "mangled": kernel.mangled,
            "sass": {f"{offset:#x}": text for offset, text in kernel.sass.items()},
            "metrics": {
                name: {f"{offset:#x}": value for offset, value in values.items()}
                for name, values in kernel.metrics.items()
            },
        }
        for kernel in kernels
    ]
    path.write_text(json.dumps(payload, indent=1))


def kernel_counters(action, wanted: Collection[str] | None = None) -> KernelCounters:
    """Return the source counters of one kernel launch of a report, all or the `wanted`."""
    starts = _function_starts(action)
    start = starts[0] if starts else None
    metrics: dict[str, dict[int, float]] = {}
    for name in action.metric_names():
        if wanted is not None and name not in wanted:
            continue
        metric = action.metric_by_name(name)
        if not metric.has_correlation_ids():
            continue
        ids = metric.correlation_ids()
        values = {ids.as_uint64(i): metric.as_double(i) for i in range(metric.num_instances())}
        # Occupancy tables and other facts of the launch number their instances from 0,
        # and some reports map these small IDs to the SASS of another kernel.
        if start is not None:
            values = {pc: value for pc, value in values.items() if pc >= start}
        # Some instanced metrics carry timestamps as IDs, and those map to no SASS.
        if values and action.sass_by_pc(next(iter(values))) not in ("", "N/A"):
            metrics[name] = values
    pcs = sorted({pc for values in metrics.values() for pc in values})
    if start is None:
        start = pcs[0] if pcs else 0
    mangled = getattr(getattr(ncu_report, "IAction", None), "NameBase_MANGLED", None)
    return KernelCounters(
        kernel=action.name(),
        metrics={
            name: {pc - start: v for pc, v in values.items()} for name, values in metrics.items()
        },
        sass={pc - start: action.sass_by_pc(pc) for pc in pcs},
        mangled=action.name(mangled) if mangled is not None else "",
        function_starts=tuple(found - start for found in starts) or (0,),
        start=start,
    )


def _function_starts(action) -> list[int]:
    # The addresses of the kernel and of the device functions that the compiler kept apart.
    metric = action.metric_by_name("launch__function_pcs")
    if metric is None:
        return []
    return sorted(metric.as_uint64(i) for i in range(metric.num_instances()))


def _matches(metric: str, required: tuple[str, ...], forbidden: tuple[str, ...]) -> bool:
    words = set(re.split(r"[_.]+", metric.lower()))
    return all(word in words for word in required) and not any(
        word in metric.lower() for word in forbidden
    )
