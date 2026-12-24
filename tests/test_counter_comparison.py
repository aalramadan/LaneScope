import json
import pathlib
import types

import pytest

from lanescope import demos
from lanescope.nsight import counter_comparison
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace

KERNEL_START = 0x7FD4_A325_D200
TIMESTAMP = 0x18E0_86DA_7F2B_1060


class StandInMetric:
    """An instanced metric of an Nsight Compute report, with its value per correlation ID."""

    def __init__(self, instances):
        self.ids, self.values = list(instances), list(instances.values())

    def has_correlation_ids(self):
        return True

    def correlation_ids(self):
        return types.SimpleNamespace(as_uint64=lambda index: self.ids[index])

    def num_instances(self):
        return len(self.ids)

    def as_double(self, index):
        return float(self.values[index])

    def as_uint64(self, index):
        return int(self.values[index])


class StandInAction:
    """One kernel launch of a report, with its metrics and the SASS of its module."""

    def __init__(self, metrics, sass):
        self.metrics, self.sass = metrics, sass

    def name(self) -> str:
        return "transposeCoalesced"

    def metric_names(self):
        return list(self.metrics)

    def metric_by_name(self, name):
        return self.metrics.get(name)

    def sass_by_pc(self, pc):
        return self.sass.get(pc, "")


def read_stand_in(monkeypatch, action):
    report = types.SimpleNamespace(
        num_ranges=lambda: 1,
        range_by_idx=lambda index: types.SimpleNamespace(
            num_actions=lambda: 1, action_by_idx=lambda index: action
        ),
    )
    monkeypatch.setattr(
        counter_comparison, "ncu_report", types.SimpleNamespace(load_report=lambda p: report)
    )
    (kernel,) = counter_comparison.read_report(pathlib.Path("transposeCoalesced.ncu-rep"))
    return kernel


def sample_metrics():
    """Return the metrics of a launch whose module holds another kernel at address 0."""
    return {
        "inst_executed": StandInMetric(
            {KERNEL_START + offset: 32 for offset in (0x0, 0x10, 0x1B0, 0x1C0)}
        ),
        "memory_l1_wavefronts_shared": StandInMetric(
            {KERNEL_START + 0x1B0: 32, KERNEL_START + 0x1C0: 1}
        ),
        # Occupancy tables and NUMA facts number their instances from 0.
        "launch__occupancy_per_register_count": StandInMetric({i: 2 for i in range(257)}),
        "numa__id_cpu": StandInMetric({0: 0}),
        "profiler__timestamp_workload_start_0": StandInMetric({TIMESTAMP: 1}),
    }


SAMPLE_SASS = {
    0x0: "MOV R1, c[0x0][0x28]",
    0x10: "S2R R6, SR_CTAID.X",
    KERNEL_START: "MOV R1, c[0x0][0x28]",
    KERNEL_START + 0x10: "S2R R10, SR_CTAID.X",
    KERNEL_START + 0x1B0: "STS [R5], R2",
    KERNEL_START + 0x1C0: "LDS R7, [R6]",
    TIMESTAMP: "N/A",
}


def test_report_offsets_count_from_the_kernel_start_that_the_launch_names(monkeypatch):
    metrics = sample_metrics() | {"launch__function_pcs": StandInMetric({0: KERNEL_START})}
    kernel = read_stand_in(monkeypatch, StandInAction(metrics, SAMPLE_SASS))
    assert kernel.quantity("shared_wavefronts") == (
        "memory_l1_wavefronts_shared",
        {0x1B0: 32.0, 0x1C0: 1.0},
    )
    assert set(kernel.metrics) == {"inst_executed", "memory_l1_wavefronts_shared"}
    assert kernel.sass == {
        0x0: "MOV R1, c[0x0][0x28]",
        0x10: "S2R R10, SR_CTAID.X",
        0x1B0: "STS [R5], R2",
        0x1C0: "LDS R7, [R6]",
    }


def test_report_keeps_the_start_of_each_function_of_the_launch(monkeypatch):
    # A device function that nvcc -G keeps out of line may lie below its kernel.
    metrics = sample_metrics() | {
        "launch__function_pcs": StandInMetric({0: KERNEL_START + 0x1B0, 1: KERNEL_START})
    }
    kernel = read_stand_in(monkeypatch, StandInAction(metrics, SAMPLE_SASS))
    assert kernel.function_starts == (0, 0x1B0)


def test_report_without_a_kernel_start_counts_from_its_first_instruction(monkeypatch):
    metrics = {
        name: metric
        for name, metric in sample_metrics().items()
        if name in ("inst_executed", "memory_l1_wavefronts_shared")
    }
    kernel = read_stand_in(monkeypatch, StandInAction(metrics, SAMPLE_SASS))
    assert kernel.quantity("shared_wavefronts")[1] == {0x1B0: 32.0, 0x1C0: 1.0}


TILE_SASS = {
    demos.PC_LOAD_INPUT: "LDG.E R2, [R2.64]",
    demos.PC_STORE_TILE: "STS [R5], R2",
    demos.PC_LOAD_TILE: "@P0 LDS R7, [R6]",
    demos.PC_STORE_OUTPUT: "STG.E [R8.64], R7",
}


def counters_for_transpose(load_tile_wavefronts=4096):
    return counter_comparison.KernelCounters(
        kernel="transpose",
        metrics={
            "memory_l1_wavefronts_shared": {
                demos.PC_STORE_TILE: 128.0,
                demos.PC_LOAD_TILE: float(load_tile_wavefronts),
            },
            "memory_l1_wavefronts_shared_ideal": {
                demos.PC_STORE_TILE: 128.0,
                demos.PC_LOAD_TILE: 128.0,
            },
            "smsp__sass_sectors_mem_global_op_ld_or_st": {
                demos.PC_LOAD_INPUT: 512.0,
                demos.PC_STORE_OUTPUT: 512.0,
            },
        },
        sass=TILE_SASS,
    )


def test_matching_counts_give_matching_rows():
    rows = counter_comparison.compare_launch_counters(
        0, demos.transpose_trace(), counters_for_transpose()
    )
    shared = [row for row in rows if row.quantity == "shared_wavefronts"]
    assert {row.offset: row.matches for row in shared} == {
        demos.PC_STORE_TILE: True,
        demos.PC_LOAD_TILE: True,
    }


def test_a_different_count_is_a_mismatch():
    rows = counter_comparison.compare_launch_counters(
        0, demos.transpose_trace(), counters_for_transpose(2048)
    )
    (row,) = [
        r for r in rows if r.offset == demos.PC_LOAD_TILE and r.quantity == "shared_wavefronts"
    ]
    assert (row.lanescope, row.nsight, row.matches) == (4096, 2048.0, False)


def with_unseen_instruction(counters, offset=0x200):
    """Return the counters with a shared instruction that the trace never holds."""
    metrics = {name: dict(values) for name, values in counters.metrics.items()}
    metrics["memory_l1_wavefronts_shared"][offset] = 4.0
    metrics["memory_l1_wavefronts_shared_ideal"][offset] = 4.0
    sass = counters.sass | {offset: "ATOMS.CAST.SPIN.64 P0, [R9], R4, R6"}
    return counter_comparison.KernelCounters(kernel=counters.kernel, metrics=metrics, sass=sass)


def test_an_instruction_that_only_nsight_compute_counts_is_a_miss():
    rows = counter_comparison.compare_launch_counters(
        0, demos.transpose_trace(), with_unseen_instruction(counters_for_transpose())
    )
    unseen = [row for row in rows if not row.seen]
    assert {(row.offset, row.quantity, row.lanescope, row.nsight) for row in unseen} == {
        (0x200, "shared_wavefronts", 0, 4.0),
        (0x200, "shared_wavefronts_ideal", 0, 4.0),
    }
    assert not any(row.matches for row in unseen)
    assert all(row.seen for row in rows if row.offset != 0x200)


def test_offsets_paired_by_rank_report_no_unseen_instruction():
    shifted = counters_for_transpose()
    moved = counter_comparison.KernelCounters(
        kernel=shifted.kernel,
        metrics={
            name: {offset + 0x1000: value for offset, value in values.items()}
            for name, values in shifted.metrics.items()
        },
        sass={offset + 0x1000: text for offset, text in shifted.sass.items()},
    )
    rows = counter_comparison.compare_launch_counters(
        0, demos.transpose_trace(), with_unseen_instruction(moved, 0x1300)
    )
    assert all(row.seen for row in rows)


def test_offsets_count_from_the_function_that_holds_the_instructions_of_the_trace():
    counters = counters_for_transpose()
    moved = counter_comparison.KernelCounters(
        kernel=counters.kernel,
        metrics={
            name: {offset + 0x2A00: value for offset, value in values.items()} | {0x40: 8.0}
            for name, values in counters.metrics.items()
        },
        sass={offset + 0x2A00: text for offset, text in counters.sass.items()},
        function_starts=(0, 0x2A00),
    )
    rows = counter_comparison.compare_launch_counters(0, demos.transpose_trace(), moved)
    seen = [row for row in rows if row.seen and row.quantity != "global_sectors_ideal"]
    assert seen and all(row.matches for row in seen)
    assert {row.sass for row in rows if row.offset == demos.PC_LOAD_TILE} == {"@P0 LDS R7, [R6]"}
    assert {row.offset for row in rows if not row.seen} == {0x40 - 0x2A00}


def test_unknown_metric_names_resolve_by_their_words():
    name, values = counters_for_transpose().quantity("global_sectors")
    assert name == "smsp__sass_sectors_mem_global_op_ld_or_st"
    assert values[demos.PC_LOAD_INPUT] == 512.0


def test_missing_quantity_gives_no_metric():
    assert counters_for_transpose().quantity("global_sectors_ideal") == (None, {})


def test_opcode_drops_the_predicate():
    assert counter_comparison.opcode("@P0 LDS.U.128 R4, [R2]") == "LDS.U.128"
    assert counter_comparison.opcode("") == ""


def test_summary_counts_matches_per_opcode_and_quantity():
    rows = counter_comparison.compare_launch_counters(
        0, demos.transpose_trace(), counters_for_transpose(2048)
    )
    summary = counter_comparison.summarize(rows)
    assert summary["LDS shared_wavefronts"] == {"matched": 0, "total": 1}
    assert summary["STS shared_wavefronts"] == {"matched": 1, "total": 1}


def test_dump_writes_every_metric_with_hex_offsets(tmp_path):
    path = tmp_path / "metrics.json"
    counter_comparison.dump_source_counters([counters_for_transpose()], path)
    (kernel,) = json.loads(path.read_text())
    assert kernel["sass"]["0x120"] == "@P0 LDS R7, [R6]"
    assert kernel["metrics"]["memory_l1_wavefronts_shared"]["0x120"] == 4096.0


def test_offsets_on_another_base_pair_by_rank():
    shifted = counters_for_transpose()
    moved = counter_comparison.KernelCounters(
        kernel=shifted.kernel,
        metrics={
            name: {offset + 0x1000: value for offset, value in values.items()}
            for name, values in shifted.metrics.items()
        },
        sass={offset + 0x1000: text for offset, text in shifted.sass.items()},
    )
    rows = counter_comparison.compare_launch_counters(0, demos.transpose_trace(), moved)
    assert all(row.matches for row in rows if row.quantity != "global_sectors_ideal")
    assert {row.sass for row in rows if row.offset == demos.PC_LOAD_TILE} == {"@P0 LDS R7, [R6]"}


def test_counts_split_by_direction_are_added_up():
    counters = counter_comparison.KernelCounters(
        kernel="k",
        metrics={
            "smsp__sass_wavefronts_mem_shared_op_ld": {0x10: 32.0},
            "smsp__sass_wavefronts_mem_shared_op_st": {0x20: 1.0},
        },
        sass={0x10: "LDS R1, [R2]", 0x20: "STS [R3], R4"},
    )
    name, values = counters.quantity("shared_wavefronts")
    assert name == "smsp__sass_wavefronts_mem_shared_op_ld + smsp__sass_wavefronts_mem_shared_op_st"
    assert values == {0x10: 32.0, 0x20: 1.0}


def test_read_report_keeps_the_mangled_name_that_the_recorder_gives_a_kernel(monkeypatch):
    class MangledAction(StandInAction):
        def name(self, base=None) -> str:
            return "_Z18transposeCoalescedPfPKf" if base == "mangled" else "transposeCoalesced"

    report = types.SimpleNamespace(
        num_ranges=lambda: 1,
        range_by_idx=lambda index: types.SimpleNamespace(
            num_actions=lambda: 1,
            action_by_idx=lambda index: MangledAction(sample_metrics(), {}),
        ),
    )
    module = types.SimpleNamespace(
        load_report=lambda p: report, IAction=types.SimpleNamespace(NameBase_MANGLED="mangled")
    )
    monkeypatch.setattr(counter_comparison, "ncu_report", module)
    (kernel,) = counter_comparison.read_report(pathlib.Path("transposeCoalesced.ncu-rep"))
    assert (kernel.kernel, kernel.mangled) == ("transposeCoalesced", "_Z18transposeCoalescedPfPKf")


def test_rows_name_the_kernel_by_the_name_that_the_recorder_gives_it():
    counters = counter_comparison.KernelCounters(
        kernel="transpose(float *)",
        metrics={"memory_l1_wavefronts_shared": {0x120: 4096.0}},
        sass={0x120: "LDS R0, [R1]"},
        mangled="_Z9transposePf",
    )
    rows = counter_comparison.compare_launch_counters(0, demos.transpose_trace(), counters)
    assert {row.kernel for row in rows} == {"_Z9transposePf"}


SPIN_LOAD, SPIN_SWAP, PLAIN_STORE = 0x130, 0x150, 0x1A0


def spin_loop_trace(warp_words: dict[tuple[int, int], int]) -> Trace:
    """Return a trace in which each (CTA, warp) runs a float atomicAdd loop on one word,
    with each compare-and-swap right after its load, as the import adds them."""
    accesses = []
    for (cta, warp), word in warp_words.items():
        addresses = tuple(4 * word for _ in range(WARP_SIZE))
        for pc, kind in ((SPIN_LOAD, Kind.LOAD), (SPIN_SWAP, Kind.ATOMIC)):
            accesses.append(Access(pc, Space.SHARED, kind, 4, addresses, cta, warp))
        accesses.append(
            Access(PLAIN_STORE, Space.SHARED, Kind.STORE, 4, tuple(4 * lane for lane in range(32)),
                   cta, warp)
        )  # fmt: skip
    opcodes = {f"{SPIN_LOAD:#x}": "LDS", f"{SPIN_SWAP:#x}": "ATOMS.CAST.SPIN"}
    opcodes[f"{PLAIN_STORE:#x}"] = "STS"
    return Trace.from_accesses(accesses, {"kernel": "k", "opcodes": opcodes})


@pytest.mark.parametrize(
    ("warp_words", "expected"),
    [
        ({(0, 0): 7}, set()),
        ({(0, 0): 7, (1, 0): 7}, set()),
        ({(0, 0): 7, (0, 1): 9}, set()),
        ({(0, 0): 7, (0, 1): 7}, {SPIN_LOAD, SPIN_SWAP}),
    ],
    ids=["one-warp", "warps-of-two-ctas", "warps-on-other-words", "warps-on-one-word"],
)
def test_spin_loops_depend_on_timing_only_where_warps_of_one_cta_share_a_word(warp_words, expected):
    assert counter_comparison.timing_dependent_offsets(spin_loop_trace(warp_words)) == expected


def test_rows_of_a_contested_spin_loop_are_marked_timing_dependent():
    trace = spin_loop_trace({(0, 0): 7, (0, 1): 7})
    counters = counter_comparison.KernelCounters(
        kernel="k",
        metrics={"memory_l1_wavefronts_shared": {SPIN_LOAD: 9.0, SPIN_SWAP: 9.0, PLAIN_STORE: 2.0}},
        sass={SPIN_LOAD: "LDS R2, [R4]", SPIN_SWAP: "ATOMS.CAST.SPIN P0, [R4], R2, R3",
              PLAIN_STORE: "STS [R0], R1"},
    )  # fmt: skip
    rows = counter_comparison.compare_launch_counters(0, trace, counters)
    assert {row.offset for row in rows if row.timing_dependent} == {SPIN_LOAD, SPIN_SWAP}
    assert all(not row.timing_dependent for row in rows if row.offset == PLAIN_STORE)
