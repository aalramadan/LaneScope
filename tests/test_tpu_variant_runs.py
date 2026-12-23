import pathlib
import subprocess

import pytest

from lanescope.tpu import chips, variant_runs
from lanescope.tpu.targets import Target

TARGET = Target(pathlib.Path("kernel.py"))
SCOPED_OVERFLOW = (
    "JaxRuntimeError: RESOURCE_EXHAUSTED: E1001: CompileTimeScopedVmemOom: Ran out of memory in"
    " memory space vmem while allocating on stack for %kernel.1. Scoped allocation with size"
    " 20.00M and limit 16.00M exceeded scoped vmem limit by 4.00M."
)
PHYSICAL_OVERFLOW = (
    "JaxRuntimeError: RESOURCE_EXHAUSTED: Allocation (size=209715200) would exceed memory"
    " (size=134217728) :: #allocation3 [shape = 'f32[409600,128]{1,0:T(8,128)}', space=vmem,"
    " size = 0xc800000, scoped, tag = 'scratch operand'] :: kernel.1"
)
LIBTPU_ABORT = """Tip: For better libtpu host performance, consider installing google-perftools.
[libtpu] init: build=libtpu_lts_20261215_a_RC01 accelerator_type=WARNING: could not determine
F1223 21:31:37.028669  753993 llo_dumper.cc:1206] Check failed: it != hlo_deduplication_map.end()
*** Check failure stack trace: ***
    @     0x731edcddaad0  absl::log_internal::LogMessage::LogMessageData::SendToLog()
*** SIGABRT received by PID 753766 (TID 753993) on cpu 0, si_code=-6, from PID 753766; ***
E1223 21:31:37.274675  753993 process_state.cc:952] RAW: Raising signal 6 with default behavior
"""
BANNER = "[libtpu] init: build=libtpu_lts_20261215_a_RC01 accelerator_type=WARNING: could not\n"
HBM_OVERFLOW = (
    "JaxRuntimeError: RESOURCE_EXHAUSTED: Allocation (size=99999999999) would exceed memory"
    " (size=17179869184) :: #allocation0 [shape = 'f32[8,128]', space=hbm]"
)


def _compile_with_error(monkeypatch, error, limits=(None,)):
    result = {
        "defaults": {},
        "keywords": [[], False],
        "vmem_limits": list(limits),
        "error": error,
        "seconds": 1.0,
    }
    monkeypatch.setattr(variant_runs, "_run_child", lambda *args, **options: result)
    variant, _ = variant_runs._compile(TARGET, chips.CHIPS["v5e"], {}, timeout=None)
    return variant


def test_a_scoped_overflow_takes_the_limit_and_the_need_that_it_states(monkeypatch):
    variant = _compile_with_error(monkeypatch, SCOPED_OVERFLOW)

    assert variant.overflows_vmem
    assert (variant.vmem_limit, variant.vmem_needed) == (16 * chips.MIB, 20 * chips.MIB)


def test_an_overflow_of_the_physical_vmem_is_an_overflow_with_the_physical_size(monkeypatch):
    variant = _compile_with_error(monkeypatch, PHYSICAL_OVERFLOW)

    assert variant.overflows_vmem
    assert (variant.vmem_limit, variant.vmem_needed) == (128 * chips.MIB, 200 * chips.MIB)


def test_an_overflow_of_another_memory_is_no_vmem_overflow(monkeypatch):
    variant = _compile_with_error(monkeypatch, HBM_OVERFLOW)

    assert not variant.overflows_vmem
    assert variant.vmem_limit == 16 * chips.MIB


@pytest.mark.parametrize(
    ("limits", "expected"), [([None], 16), ([32 * chips.MIB], 32), ([None, 32 * chips.MIB], 16)]
)
def test_a_compile_takes_the_limit_of_its_pallas_calls_when_they_agree(
    monkeypatch, limits, expected
):
    variant = _compile_with_error(monkeypatch, "", limits)

    assert variant.vmem_limit == expected * chips.MIB


def _stopped_child(monkeypatch, returncode, stderr):
    def run(command, **options):
        return subprocess.CompletedProcess(command, returncode, "", stderr)

    monkeypatch.setattr(variant_runs.subprocess, "run", run)


def test_a_compile_that_libtpu_aborts_shows_the_fatal_line_and_not_the_banner(
    monkeypatch, tmp_path
):
    _stopped_child(monkeypatch, -6, LIBTPU_ABORT)

    with pytest.raises(variant_runs.CompileStopped) as stopped:
        variant_runs._run_child("module", TARGET, tmp_path, {}, {}, timeout=None)

    assert stopped.value.reason == (
        "libtpu stopped with Check failed: it != hlo_deduplication_map.end()"
    )
    assert "[libtpu] init" not in str(stopped.value)


def test_a_killed_compile_says_that_it_was_killed_and_not_the_banner(monkeypatch, tmp_path):
    _stopped_child(monkeypatch, -9, BANNER)

    with pytest.raises(variant_runs.CompileStopped) as stopped:
        variant_runs._run_child("module", TARGET, tmp_path, {}, {}, timeout=None)

    assert stopped.value.reason == (
        "the process was killed (SIGKILL), as the system does when memory runs out"
    )


def test_a_python_error_of_the_child_is_its_last_line(monkeypatch, tmp_path):
    _stopped_child(
        monkeypatch, 1, "Traceback (most recent call last):\nKeyError: 'chip'\n" + BANNER
    )

    with pytest.raises(variant_runs.CompileStopped) as stopped:
        variant_runs._run_child("module", TARGET, tmp_path, {}, {}, timeout=None)

    assert stopped.value.reason == "KeyError: 'chip'"


def test_a_compile_past_its_timeout_stops_with_the_timeout(monkeypatch, tmp_path):
    def run(command, **options):
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(variant_runs.subprocess, "run", run)

    with pytest.raises(variant_runs.CompileStopped) as stopped:
        variant_runs._run_child("module", TARGET, tmp_path, {}, {}, timeout=5)

    assert stopped.value.reason == "the process ran past the timeout of 5 s"


def test_a_setting_whose_compile_stops_is_a_failed_row_and_the_others_go_on(monkeypatch):
    def run_child(module, target, folder, request, environment, timeout):
        if request["params"].get("die"):
            raise variant_runs.CompileStopped(target, "the process was killed (SIGKILL)")
        return {
            "defaults": {"die": False},
            "keywords": [["x", "die", "rows"], False],
            "vmem_limits": [None],
            "error": "",
            "seconds": 1.0,
        }

    monkeypatch.setattr(variant_runs, "require_tpu_compiler", lambda: None)
    monkeypatch.setattr(variant_runs, "_run_child", run_child)
    choices = [("die", [False, True]), ("rows", [8, 16])]

    compiled = variant_runs.compile_target(
        TARGET, chips.CHIPS["v5e"], {}, choices, jobs=2, timeout=60
    )

    errors = {(v.params["die"], v.params["rows"]): v.error for v in compiled.others}
    assert errors == {
        (False, 8): "",
        (False, 16): "",
        (True, 8): "the process was killed (SIGKILL)",
        (True, 16): "the process was killed (SIGKILL)",
    }


@pytest.mark.parametrize(
    ("available", "cpus", "jobs"), [(13, 8, 2), (5, 8, 1), (64, 2, 2), (64, 16, 4), (None, 8, 4)]
)
def test_the_default_jobs_leave_each_compile_its_memory(monkeypatch, available, cpus, jobs):
    memory = None if available is None else available * 2**30
    monkeypatch.setattr(variant_runs, "available_memory", lambda: memory)
    monkeypatch.setattr(variant_runs.os, "cpu_count", lambda: cpus)

    assert variant_runs.default_jobs() == jobs


def test_the_available_memory_of_linux_comes_from_meminfo(monkeypatch, tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16000000 kB\nMemAvailable:   11534336 kB\n")
    monkeypatch.setattr(variant_runs, "MEMINFO", meminfo)

    assert variant_runs.available_memory() == 11 * 2**30


def test_the_logs_of_libtpu_go_into_the_folder_of_the_compile(monkeypatch):
    seen = {}

    def run_child(module, target, folder, request, environment, timeout):
        seen["folder"], seen["logs"] = folder, environment["TPU_LOG_DIR"]
        return {
            "defaults": {},
            "keywords": [[], False],
            "vmem_limits": [],
            "error": "x",
            "seconds": 1,
        }

    monkeypatch.setattr(variant_runs, "_run_child", run_child)

    variant_runs._compile(TARGET, chips.CHIPS["v5e"], {}, timeout=None)

    assert pathlib.Path(seen["logs"]).parent == seen["folder"]
    assert not seen["folder"].exists()


def test_a_compile_that_libtpu_aborts_runs_again_with_the_static_profile_apart(monkeypatch):
    options = []

    def run_child(module, target, folder, request, environment, timeout):
        options.append(environment["LIBTPU_INIT_ARGS"])
        if len(options) == 1:
            raise variant_runs.CompileStopped(target, "libtpu stopped with Check failed: it")
        return {
            "defaults": {},
            "keywords": [[], False],
            "vmem_limits": [],
            "error": "",
            "seconds": 1,
        }

    monkeypatch.setattr(variant_runs, "_run_child", run_child)

    variant, _ = variant_runs._compile(TARGET, chips.CHIPS["v5e"], {}, timeout=None)

    assert variant.error == ""
    assert ["static_llo_profile" in o for o in options] == [True, True, False]
    assert ["dump_llo_text" in o for o in options] == [True, False, True]


def test_a_compile_that_stops_for_another_reason_runs_once(monkeypatch):
    calls = []

    def run_child(module, target, folder, request, environment, timeout):
        calls.append(environment)
        raise variant_runs.CompileStopped(target, "the process ran past the timeout of 5 s")

    monkeypatch.setattr(variant_runs, "_run_child", run_child)

    with pytest.raises(variant_runs.CompileStopped):
        variant_runs._compile(TARGET, chips.CHIPS["v5e"], {}, timeout=5)
    assert len(calls) == 1
