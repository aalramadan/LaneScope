import pathlib

from lanescope.tpu import chips, reports
from lanescope.tpu.compiler_dumps import KernelDump, SourceLine, VmemBuffer
from lanescope.tpu.targets import Target
from lanescope.tpu.variant_runs import CompiledTarget, CompiledVariant, TimedVariant

TARGET = Target(pathlib.Path("kernel.py"))
OVERFLOW = "JaxRuntimeError: Ran out of memory in memory space vmem. Scoped allocation ..."


def _variant(bm, cycles=None, spills=0, error=""):
    kernels = []
    if cycles is not None:
        kernels = [KernelDump("kernel.1", cycles, bundles=10, spill_stores=spills)]
    return CompiledVariant({"bm": bm}, 1.0, error, 16 * chips.MIB, kernels)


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
        "does not fit in the VMEM limit of 16.00 MiB",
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
        lines=[SourceLine("missing.py", 14, 900, 400, {"vld": 400, "vor": 128})],
    )
    variant = CompiledVariant({"bm": 256}, 1.25, "", 16 * chips.MIB, [kernel])

    text = reports.check_report(_compiled(variant), lines=5)

    assert "kernel.py:kernel for TPU v5e, compiled without a TPU in 1.2 s" in text
    assert "cycles     320,297 in 800 bundles" in text
    assert "registers  70 vector registers at the peak, 0 spill stores, 0 fills" in text
    assert "units      MATMUL 50.0% of their slots" in text
    buffers = [line.split()[0] for line in text.splitlines() if line.startswith("    ")][:2]
    assert buffers == ["input", "internal"]
    assert "  50.0%    900  missing.py:14    vld 400, vor 128" in text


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
