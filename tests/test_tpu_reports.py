import pathlib

from lanescope.tpu import chips, reports
from lanescope.tpu.compiler_dumps import KernelDump, SourceLine, VmemBuffer
from lanescope.tpu.targets import Target
from lanescope.tpu.variant_runs import CompiledTarget, CompiledVariant, TimedVariant

TARGET = Target(pathlib.Path("kernel.py"))
OVERFLOW = "JaxRuntimeError: Ran out of memory in memory space vmem. Scoped allocation ..."
SCOPED_OVERFLOW = (
    "JaxRuntimeError: RESOURCE_EXHAUSTED: E1001: CompileTimeScopedVmemOom: Ran out of memory in"
    " memory space vmem while allocating on stack for %kernel.1 = bf16[2048,2048]. Scoped"
    " allocation with size {size:.2f}M and limit {limit:.2f}M exceeded scoped vmem limit by 4.00M."
)
PHYSICAL_OVERFLOW = (
    "JaxRuntimeError: RESOURCE_EXHAUSTED: Allocation (size=209715200) would exceed memory"
    " (size=134217728) :: #allocation3 [shape = 'f32[409600,128]{1,0:T(8,128)}', space=vmem,"
    " size = 0xc800000, scoped, tag = 'scratch operand'] :: kernel.1"
)


def _variant(
    bm, cycles=None, spills=0, error="", limit=16 * chips.MIB, vmem=(), gaps=(), decisions=()
):
    kernels = []
    if cycles is not None:
        kernels = [KernelDump("kernel.1", cycles, bundles=10, spill_stores=spills)]
    for index, size in enumerate(vmem):
        buffers = [VmemBuffer("scratch", "f32[8,128]", round(size * chips.MIB))]
        kernels.append(KernelDump(f"kernel.{index + 2}", 0, vmem=buffers))
    loaded = [{"kind": kind, "path": "kernel.py", "line": line} for kind, line in decisions]
    return CompiledVariant({"bm": bm}, 1.0, error, limit, kernels, list(gaps), loaded)


def _scoped(size, limit):
    return SCOPED_OVERFLOW.format(size=size, limit=limit)


def _rows(text):
    return [
        line.split()
        for line in text.splitlines()
        if line.startswith(" ") and line.split()[0].isdigit()
    ]


def _compiled(current, *others):
    return CompiledTarget(TARGET, chips.CHIPS["v5e"], {"bm": 256}, current, list(others), 3.0, 2)


def test_suggest_ranks_by_cycles_and_marks_the_current_setting():
    compiled = _compiled(_variant(256, 400), _variant(512, 100, spills=5), _variant(128, 200))

    text = reports.suggest_report(compiled, ["bm"], top=10)

    rows = _rows(text)
    assert [(row[0], row[1], row[3]) for row in rows] == [
        ("1", "512", "4.00x"),
        ("2", "128", "2.00x"),
        ("3", "256", "current"),
    ]
    assert "Fewest cycles: bm=512, 4.00x the current setting" in text
    assert "Fewest cycles without spills: bm=128, 2.00x the current setting" in text


def test_suggest_keeps_the_current_setting_beyond_the_top_rows():
    compiled = _compiled(_variant(256, 900), _variant(512, 100), _variant(128, 200))

    text = reports.suggest_report(compiled, ["bm"], top=1)

    assert [(row[0], row[1], row[3]) for row in _rows(text)] == [
        ("1", "512", "9.00x"),
        ("3", "256", "current"),
    ]
    assert "and 1 more setting" in text


def test_suggest_lists_the_settings_that_exceed_vmem():
    compiled = _compiled(_variant(256, 400), _variant(2048, error=OVERFLOW))

    text = reports.suggest_report(compiled, ["bm"], top=10)

    assert "1 setting exceeds the VMEM limit of 16.00 MiB: bm=2048" in text


def test_check_names_the_vmem_overflow_of_the_current_setting():
    compiled = _compiled(_variant(2048, error=OVERFLOW))

    text = reports.check_report(compiled, lines=5)

    assert text.splitlines() == [
        "kernel.py:kernel for TPU v5e",
        "does not fit in the VMEM limit of 16.00 MiB, and a vmem_limit_bytes up to the 128.00 MiB"
        " of a TPU v5e may fit it",
    ]


def test_check_lists_the_vmem_buffers_inputs_first_and_the_busiest_lines():
    kernel = KernelDump(
        "kernel.1",
        320_297,
        bundles=800,
        units={"MATMUL": (1600, 3200), "VALU": (0, 3200)},
        vector_registers=70,
        vmem=[
            VmemBuffer("internal scratch", "", 0x9000),
            VmemBuffer("input 0", "bf16[256,512]", 0x80000),
        ],
        lines=[SourceLine("missing.py", 14, 900, 400, {"vld": 400, "vor": 128}, "x += 1")],
    )
    variant = CompiledVariant({"bm": 256}, 1.25, "", 16 * chips.MIB, [kernel])

    text = reports.check_report(_compiled(variant), lines=5)

    assert "kernel.py:kernel for TPU v5e, compiled without a TPU in 1.2 s" in text
    assert "cycles     320,297 in 800 bundles" in text
    assert "registers  70 vector registers at the peak, 0 spill stores, 0 fills" in text
    assert "units      MATMUL 50.0% of their slots" in text
    buffers = [line.split()[0] for line in text.splitlines() if line.startswith("    ")][:2]
    assert buffers == ["input", "internal"]
    assert "  50.0%    900  missing.py:14  x += 1  vld 400, vor 128" in text


def test_time_ranks_by_the_median_against_the_first_setting():
    timed = [
        TimedVariant({"bm": 256}, "", 1.0, 2e-4, 1.9e-4),
        TimedVariant({"bm": 512}, "", 1.0, 1e-4, 0.9e-4),
        TimedVariant({"bm": 4096}, "out of memory"),
    ]

    text = reports.time_report(TARGET, "TPU v5 lite", timed, ["bm"], "the median of 3 samples")

    rows = _rows(text)
    assert [(row[1], row[2], row[4]) for row in rows] == [
        ("512", "100.0", "2.00x"),
        ("256", "200.0", "current"),
    ]
    assert "bm=4096 fails: out of memory" in text


def test_a_scoped_overflow_names_its_need_and_the_physical_vmem_as_the_ceiling():
    compiled = _compiled(_variant(1024, error=_scoped(20, 16)))

    text = reports.check_report(compiled, lines=5)

    assert (
        "does not fit in the VMEM limit of 16.00 MiB: it asks for 20.00 MiB at this limit, and a"
        " vmem_limit_bytes up to the 128.00 MiB of a TPU v5e may fit it"
    ) in text


def test_suggest_counts_an_overflow_of_the_physical_vmem_as_an_overflow():
    variant = _variant(4096, error=PHYSICAL_OVERFLOW, limit=128 * chips.MIB)
    compiled = _compiled(_variant(256, 400), variant)

    text = reports.suggest_report(compiled, ["bm"], top=10)

    assert "1 setting exceeds the 128.00 MiB of VMEM of a TPU v5e: bm=4096 (200.00 MiB)" in text
    assert "does not compile" not in text


def test_suggest_groups_the_vmem_overflows_by_their_limit():
    compiled = _compiled(
        _variant(256, 400),
        _variant(1024, error=_scoped(20, 16)),
        _variant(2048, error=_scoped(40, 16)),
        _variant(4096, error=_scoped(80, 64), limit=64 * chips.MIB),
    )

    text = reports.suggest_report(compiled, ["bm"], top=10)

    assert (
        "2 settings exceed the VMEM limit of 16.00 MiB: bm=1024 (20.00 MiB); bm=2048 (40.00 MiB)"
    ) in text
    assert "1 setting exceeds the VMEM limit of 64.00 MiB: bm=4096 (80.00 MiB)" in text


def test_check_flags_a_kernel_above_the_vmem_limit_that_still_compiles():
    compiled = _compiled(_variant(384, 400, vmem=[17.04]))

    text = reports.check_report(compiled, lines=5)

    assert "VMEM       17.04 of 16.00 MiB (106.5%)" in text
    assert "The buffers exceed the VMEM limit, yet the compiler accepted them." in text


def test_suggest_flags_the_settings_above_the_vmem_limit_that_still_compile():
    compiled = _compiled(_variant(256, 400, vmem=[1.0]), _variant(384, 300, vmem=[17.04]))

    text = reports.suggest_report(compiled, ["bm"], top=10)

    assert "1 setting compiles above the VMEM limit of 16.00 MiB: bm=384 (17.04 MiB)" in text


def test_suggest_shows_the_vmem_of_the_fullest_kernel_and_not_the_sum():
    compiled = _compiled(_variant(256, 400, vmem=[10.0, 10.0]))

    text = reports.suggest_report(compiled, ["bm"], top=10)

    row = _rows(text)[0]
    assert row[-2:] == ["10.00", "62.5%"]
    assert "above the VMEM limit" not in text


def test_check_says_that_a_tpu7x_estimate_covers_one_tensor_core():
    variant = _variant(256, 400)
    compiled = CompiledTarget(TARGET, chips.CHIPS["tpu7x"], {}, variant, [], 1.0, 1)

    text = reports.check_report(compiled, lines=5)

    assert "The estimates cover one of the 2 TensorCores of a TPU tpu7x." in text


def test_check_says_that_the_two_cores_of_a_v5p_split_the_parallel_grid_axes():
    variant = _variant(256, 400)
    compiled = CompiledTarget(TARGET, chips.CHIPS["v5p"], {}, variant, [], 1.0, 1)

    text = reports.check_report(compiled, lines=5)

    assert "The 2 TensorCores of a TPU v5p split the grid axes marked parallel." in text


GAP = "the grid reaches 1,920 of 2,048 along dimension 0 of args[0]"


def test_suggest_ranks_a_setting_whose_kernel_never_runs_last():
    idle = _variant(4096, 0, gaps=["dimension 2 of its grid has no steps"])
    compiled = _compiled(_variant(256, 400), idle, _variant(512, 200))

    text = reports.suggest_report(compiled, ["bm"], top=10)

    assert [row[1] for row in _rows(text)] == ["512", "256", "4096"]
    assert "Fewest cycles: bm=512, 2.00x the current setting" in text
    assert "whole arrays" not in text


def test_suggest_names_no_best_setting_where_no_kernel_runs():
    text = reports.suggest_report(_compiled(_variant(4096, 0)), ["bm"], top=10)

    assert "Fewest cycles" not in text
    assert "No setting runs its kernel." in text


def test_suggest_warns_of_a_grid_that_misses_part_of_an_array():
    compiled = _compiled(_variant(256, 400), _variant(384, 100, gaps=[GAP]), _variant(512, 200))

    text = reports.suggest_report(compiled, ["bm"], top=10)

    assert (
        "1 setting leaves part of an array outside its grid, and its result may be wrong:" in text
    )
    assert f"  bm=384: {GAP}" in text
    assert "Fewest cycles over the whole arrays: bm=512, 2.00x the current setting" in text


def test_check_warns_of_a_grid_that_misses_part_of_an_array():
    compiled = _compiled(_variant(384, 100, gaps=[GAP]))

    text = reports.check_report(compiled, lines=5)

    assert f"The result may be wrong, since {GAP}." in text


def test_check_names_the_branch_that_the_estimate_follows_with_a_zero():
    text = reports.check_report(_compiled(_variant(256, 400, decisions=[("branch", 12)])), 8)

    assert (
        "The estimate takes each value that a kernel loads from memory as zero. Such a value"
        " decides the branch at kernel.py:12, and a run on real data may take more or fewer"
        " cycles.\n"
    ) in text


def test_suggest_names_the_decisions_of_every_setting_once_and_counts_the_rest():
    first = _variant(256, 400, decisions=[("branch", 12), ("loop", 20)])
    second = _variant(512, 200, decisions=[("branch", 12), ("branch", 31), ("loop", 44)])

    text = reports.suggest_report(_compiled(first, second), ["bm"], top=10)

    assert (
        "Such values decide the branch at kernel.py:12, the branch at kernel.py:31, the loop at"
        " kernel.py:44, and 1 more, and a run on real data"
    ) in text
    assert text.count("Such values decide") == 1


def test_a_kernel_without_a_decision_on_loaded_values_gets_no_note():
    compiled = _compiled(_variant(256, 400), _variant(512, 200))

    assert "loads from memory" not in reports.check_report(compiled, 8)
    assert "loads from memory" not in reports.suggest_report(compiled, ["bm"], top=10)


def test_time_marks_the_outputs_that_differ_from_the_current_setting():
    timed = [
        TimedVariant({"bm": 256}, "", 1.0, 2e-4, 1.9e-4),
        TimedVariant({"bm": 384}, "", 1.0, 1e-4, 0.9e-4, 0.9, True, [GAP]),
        TimedVariant({"bm": 512}, "", 1.0, 1.5e-4, 1.4e-4, 0.004, False),
    ]

    text = reports.time_report(TARGET, "TPU v5 lite", timed, ["bm"], "the median of 3 samples")

    assert [(row[1], row[-1]) for row in _rows(text)] == [
        ("384", "differs"),
        ("512", "same"),
        ("256", "reference"),
    ]
    assert "bm=384 differs from the current setting by up to 90.0% of its largest value" in text
    assert f"bm=384: {GAP}" in text


def test_suggest_without_a_compiled_setting_says_so_in_place_of_the_table():
    compiled = _compiled(_variant(256, error="ValueError: boom"), _variant(512, error="ValueError"))

    text = reports.suggest_report(compiled, ["bm"], top=10)

    assert "No setting compiles." in text
    assert "rank" not in text and "Time the best settings" not in text
    assert "bm=512 does not compile: ValueError" in text


LONG_ERROR = "ValueError: " + "the block shape does not divide the array; " * 10 + "the end"


def test_check_shows_the_whole_error():
    compiled = _compiled(_variant(384, error=LONG_ERROR))

    text = reports.check_report(compiled, lines=5)

    assert f"does not compile: {LONG_ERROR}" in text


def test_suggest_marks_a_cut_error_and_names_where_the_whole_one_is():
    compiled = _compiled(_variant(256, 400), _variant(384, error=LONG_ERROR))

    text = reports.suggest_report(compiled, ["bm"], top=10)

    assert f"bm=384 does not compile: {LONG_ERROR[:200]}…" in text
    assert "--json keeps the whole errors." in text


def test_time_marks_a_cut_error_and_names_where_the_whole_one_is():
    timed = [
        TimedVariant({"bm": 256}, "", 1.0, 2e-4, 1.9e-4),
        TimedVariant({"bm": 384}, LONG_ERROR),
    ]

    text = reports.time_report(TARGET, "TPU v5 lite", timed, ["bm"], "the median of 3 samples")

    assert f"bm=384 fails: {LONG_ERROR[:200]}…" in text
    assert "--json keeps the whole errors." in text
