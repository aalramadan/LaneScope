import ctypes
import dataclasses
import json
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import warnings

import numpy as np
import pytest
from conftest import lane_exchange

import lanescope
from lanescope import demos, mcp_server, summary, trace_reports
from lanescope.cli import main
from lanescope.commands import calibration_bench, nsight_check, record_program
from lanescope.cuda import toolchain
from lanescope.fixes import ranking
from lanescope.gui import server as gui
from lanescope.nsight import calibration
from lanescope.recorder import capture
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace

SOURCE = pathlib.Path(__file__).parent.parent / "src"
LANES = range(WARP_SIZE)


@pytest.fixture
def trace_path(tmp_path):
    path = tmp_path / "transpose.npz"
    demos.transpose_trace().save(path)
    return path


def test_demo_writes_the_trace_and_prints_both_changes(tmp_path, capsys):
    out = tmp_path / "demo.npz"
    assert main(["demo", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert out.exists()
    assert "31 bank conflicts" in text
    assert "pad each 128-byte row by 4 bytes" in text
    assert "Swizzle<5,2,5>" in text


def test_explain_lists_the_worst_instruction_first(trace_path, capsys):
    assert main(["explain", str(trace_path)]) == 0
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("0x")]
    assert rows[0].startswith("0x0120")


def test_explain_json_gives_counters_for_tools(trace_path, capsys):
    assert main(["explain", str(trace_path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    first = report["instructions"][0]
    assert (first["pc"], first["line"], first["excessive"]) == ("0x120", 10, 3968)


def test_lanes_shows_the_bank_grid_of_the_worst_access(trace_path, capsys):
    assert main(["lanes", str(trace_path), "--pc", "0x120"]) == 0
    assert "32 wavefronts against an ideal of 1" in capsys.readouterr().out


def test_lanes_rejects_a_row_of_another_pc(trace_path, capsys):
    assert main(["lanes", str(trace_path), "--pc", "0x120", "--row", "0"]) == 2
    assert "row 0 is no access of pc 0x120" in capsys.readouterr().err


def test_whatif_json_gives_counters_before_and_after(trace_path, capsys):
    assert (
        main(["whatif", str(trace_path), "--buffer", "0:4096", "--swizzle", "5,2,5", "--json"]) == 0
    )
    report = json.loads(capsys.readouterr().out)
    worst = [item for item in report["instructions"] if item["before"]["pc"] == "0x120"][0]
    assert (worst["before"]["excessive"], worst["after"]["excessive"]) == (3968, 0)
    assert report["extra_bytes"] == 0


def test_whatif_rejects_a_buffer_without_accesses(trace_path, capsys):
    assert main(["whatif", str(trace_path), "--buffer", "8192:4096", "--pad", "128:4"]) == 2
    assert "inside the buffer" in capsys.readouterr().err


def test_whatif_reports_a_change_that_does_not_fit(trace_path, capsys):
    assert main(["whatif", str(trace_path), "--buffer", "0:4096", "--pad", "100:4"]) == 2
    assert "whole number" in capsys.readouterr().err


def test_whatif_keeps_the_kind_of_an_atomic_apart_from_its_unit(tmp_path, capsys):
    lanes = tuple(128 * lane for lane in range(WARP_SIZE))
    path = tmp_path / "atomics.npz"
    Trace.from_accesses([Access(0x10, Space.SHARED, Kind.ATOMIC, 4, lanes)]).save(path)
    assert main(["whatif", str(path), "--buffer", "0:4096", "--pad", "128:4"]) == 0
    assert "shared atomic wavefronts" in " ".join(capsys.readouterr().out.split())


def test_suggest_names_the_sample_of_a_search_of_many_distinct_accesses(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "transpose.npz"
    demos.transpose_trace().save(path)
    monkeypatch.setattr(ranking, "EXACT_FIXED_ROWS", 32)
    monkeypatch.setattr(ranking, "FIXED_SAMPLE_ROWS", 64)
    monkeypatch.setattr(ranking, "FIXED_COUNTED", 4)
    assert main(["suggest", str(path)]) == 0
    assert (
        "With 64 distinct accesses in the buffer, the search estimated each of the 407 changes "
        "on a sample of 64 accesses and counted the best 4 in full."
    ) in capsys.readouterr().out


def test_suggest_and_whatif_name_the_accesses_that_a_change_needs_split(
    tmp_path, capsys, vector_filled_transpose
):
    path = tmp_path / "filled.npz"
    vector_filled_transpose.save(path)
    note = (
        "the change breaks the alignment of the wide accesses of pc 0x10, which the compiler "
        "then issues as narrower ones, therefore its counts assume 4-byte accesses"
    )
    assert main(["suggest", str(path), "--limit", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[lines.index("1. XOR swizzle Swizzle<5,2,5> on byte offsets") + 2] == f"   {note}"
    assert main(["whatif", str(path), "--buffer", "0:4096", "--swizzle", "5,2,5"]) == 0
    assert capsys.readouterr().out.splitlines()[1] == note


def test_suggest_names_the_global_sectors_only_of_a_change_that_alters_them(tmp_path, capsys):
    path = tmp_path / "matmul_tile.npz"
    demos.matmul_tile_trace().save(path)
    assert main(["suggest", str(path), "--limit", "50"]) == 0
    lines = capsys.readouterr().out.splitlines()
    (padding,) = [line for line in lines if line.endswith(". pad each 128-byte row by 16 bytes")]
    assert lines[lines.index(padding) + 1].endswith(
        "excessive global sectors 0 -> 256, 1024 extra bytes"
    )
    assert lines[lines.index("1. XOR swizzle Swizzle<3,4,3> on byte offsets") + 1] == (
        "   excessive wavefronts 896 -> 0, 0 extra bytes"
    )


def test_report_command_writes_the_html_file(trace_path, tmp_path):
    out = tmp_path / "report.html"
    assert main(["report", str(trace_path), "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_report_rejects_a_negative_limit(trace_path, tmp_path):
    with pytest.raises(SystemExit) as stop:
        main(["report", str(trace_path), "-o", str(tmp_path / "r.html"), "--limit", "-1"])
    assert stop.value.code == 2


def test_whatif_json_worst_rows_point_into_the_trace(trace_path, capsys):
    assert main(["whatif", str(trace_path), "--buffer", "0:4096", "--pad", "128:4", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    trace = Trace.load(trace_path)
    for item in report["instructions"]:
        for side in ("before", "after"):
            row = item[side]["worst_row"]
            assert f"{int(trace.pc[row]):#x}" == item[side]["pc"]


def test_lanes_shows_the_worse_space_of_a_generic_pc(tmp_path, capsys):
    accesses = [
        Access(0x40, Space.SHARED, Kind.LOAD, 4, tuple(4 * lane for lane in range(WARP_SIZE))),
        Access(0x40, Space.GLOBAL, Kind.LOAD, 4, tuple(4096 * lane for lane in range(WARP_SIZE))),
    ]
    path = tmp_path / "generic.npz"
    Trace.from_accesses(accesses).save(path)
    assert main(["lanes", str(path), "--pc", "0x40"]) == 0
    assert "32 sectors against an ideal of 4" in capsys.readouterr().out


def test_explain_replaces_control_characters_of_the_kernel_name(tmp_path, capsys):
    path = tmp_path / "evil.npz"
    access = Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(4 * lane for lane in range(WARP_SIZE)))
    Trace.from_accesses([access], {"kernel": "k\x1b[2Jx"}).save(path)
    assert main(["explain", str(path)]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "kernel k?[2Jx" in out


def test_malformed_trace_file_gives_a_message(tmp_path, capsys):
    path = tmp_path / "broken.npz"
    path.write_bytes(b"PK\x03\x04 not a zip")
    assert main(["explain", str(path)]) == 2
    assert "no readable trace file" in capsys.readouterr().err


def test_suggest_prints_the_best_changes(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "Swizzle<5,2,5>" in out
    assert "pad each 128-byte row by 4 bytes" in out


def test_suggest_json_gives_the_inferred_buffer(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["buffer"] == {"start": 0, "size": 4096}


def test_bench_list_prints_every_case(capsys):
    assert main(["bench", "list"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == len(calibration.launch_order_cases())


@pytest.mark.skipif(toolchain.find_toolchain().nvrtc is None, reason="NVRTC is needed")
def test_bench_build_writes_the_cubin_and_its_source_without_the_driver(
    tmp_path, monkeypatch, capsys
):
    def no_driver():
        raise AssertionError("the CUDA driver was loaded")

    monkeypatch.setattr(record_program, "Driver", no_driver)
    monkeypatch.setattr(nsight_check, "Driver", no_driver)
    monkeypatch.setattr(calibration, "Driver", no_driver)
    cubin = tmp_path / "bench-sm_89.cubin"
    source = tmp_path / "bench-sm_89.cu"
    assert main(["bench", "build", "--arch", "sm_89", "--out", str(cubin)]) == 0
    assert cubin.read_bytes()[:4] == b"\x7fELF"
    assert source.read_text() == calibration.kernel_source()
    assert capsys.readouterr().out.splitlines() == [f"wrote {cubin}", f"wrote {source}"]


def test_bench_build_keeps_the_cubin_apart_from_its_source(tmp_path, capsys):
    assert main(["bench", "build", "--arch", "sm_89", "--out", str(tmp_path / "bench.cu")]) == 2
    assert "such as bench.cubin" in capsys.readouterr().err
    assert not (tmp_path / "bench.cu").exists()


def test_bench_run_help_names_the_step_that_builds_its_cubin(capsys):
    with pytest.raises(SystemExit):
        main(["bench", "run", "--help"])
    assert "bench build" in " ".join(capsys.readouterr().out.split())


def test_import_of_a_folder_without_launches_fails_with_a_message(tmp_path, capsys):
    assert main(["import", str(tmp_path)]) == 2
    assert "no launch files" in capsys.readouterr().err


def write_launch_files(folder, launches):
    """Write the launch files of a recording without process folders."""
    records = np.zeros(1, dtype=capture.RECORD_DTYPE)
    records[0]["pc"], records[0]["mask"], records[0]["width"] = 0x1010, 1, 4
    info = {"format": 1, "kernel": "k", "function_pc": 0x1000, "record_bytes": 280}
    for launch in range(launches):
        (folder / f"launch-{launch}.bin").write_bytes(records.tobytes())
        (folder / f"launch-{launch}.json").write_text(json.dumps(info))


def test_import_reports_its_traces_without_reading_them_back(tmp_path, monkeypatch, capsys):
    write_launch_files(tmp_path, 12)

    def refuse(*_, **__):
        raise AssertionError("the import read a trace")

    monkeypatch.setattr(np, "load", refuse)
    assert main(["import", str(tmp_path)]) == 0
    assert f"wrote 12 traces to {tmp_path}" in capsys.readouterr().out


@pytest.mark.parametrize("options", [[], ["--prune"]])
def test_import_removes_the_launch_files_only_with_prune(tmp_path, capsys, options):
    write_launch_files(tmp_path, 2)
    assert main(["import", str(tmp_path), *options]) == 0
    left = {path.name for path in tmp_path.iterdir()}
    assert {"trace-0.npz", "trace-1.npz"} <= left
    assert ("launch-0.bin" in left) == ("launch-1.json" in left) == (not options)
    assert ("removed 4 launch files that became traces" in capsys.readouterr().out) == bool(options)


def test_record_needs_a_program(tmp_path, capsys):
    assert main(["record", "--out", str(tmp_path), "--arch", "sm_89"]) == 2
    assert "after --" in capsys.readouterr().err


def fake_recorder(monkeypatch, status, launches):
    """Replace the recorder with a run that leaves launch files and exits with `status`.

    Return the settings that the run receives.
    """
    settings = {}

    def run(command, built, out_dir, **given):
        settings.update(given)
        out_dir.mkdir(parents=True, exist_ok=True)
        records = np.zeros(1, dtype=capture.RECORD_DTYPE)
        records[0]["pc"], records[0]["mask"], records[0]["width"] = 0x1010, 1, 4
        info = {"format": 1, "kernel": "k", "function_pc": 0x1000, "record_bytes": 280}
        for launch in range(launches):
            (out_dir / f"launch-{launch}.bin").write_bytes(records.tobytes())
            (out_dir / f"launch-{launch}.json").write_text(json.dumps(info | {"launch": launch}))
        return status

    monkeypatch.setattr(record_program, "build_recorder", lambda out, arch, cache: None)
    monkeypatch.setattr(capture, "record_command", run)
    tools = toolchain.Toolchain(*[None] * 9, disassemblers=())
    monkeypatch.setattr(record_program, "find_toolchain", lambda: tools)
    return settings


def run_record(out, *options):
    return main(["record", "--out", str(out), "--arch", "sm_89", *options, "--", "./app"])


@pytest.mark.parametrize("status", [0, 1])
def test_record_fails_when_the_recorder_saw_no_kernel_launch(tmp_path, monkeypatch, capsys, status):
    fake_recorder(monkeypatch, status=status, launches=0)
    assert run_record(tmp_path) == 2
    out, err = capsys.readouterr()
    assert "launched no kernel that the recorder saw" in err
    assert ("exited with status 1" in err) == bool(status)
    assert "wrote" not in out


@pytest.mark.parametrize(
    ("status", "ending"),
    [(3, "the program exited with status 3."), (-11, "the program was killed by signal 11.")],
)
def test_record_of_a_failing_program_says_how_it_ended_and_writes_no_trace(
    tmp_path, monkeypatch, capsys, status, ending
):
    fake_recorder(monkeypatch, status=status, launches=1)
    assert run_record(tmp_path) == 2
    out, err = capsys.readouterr()
    assert ending in err
    assert f"lanescope import {tmp_path}" in err
    assert "wrote" not in out
    assert not (tmp_path / "trace-0.npz").exists()


def test_record_imports_each_launch_of_a_program_that_succeeds(tmp_path, monkeypatch, capsys):
    fake_recorder(monkeypatch, status=0, launches=2)
    assert run_record(tmp_path) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"wrote {tmp_path / 'trace-0.npz'}",
        f"wrote {tmp_path / 'trace-1.npz'}",
        f"Next, lanescope summary {tmp_path} ranks the conflicts of all 2 launches, "
        f"lanescope time {tmp_path} times its kernels without the recorder, "
        f"and lanescope gui {tmp_path} opens them in the browser.",
    ]


def test_record_quotes_a_folder_with_a_space_in_the_next_commands(tmp_path, monkeypatch, capsys):
    out = tmp_path / "my run"
    fake_recorder(monkeypatch, status=0, launches=2)
    assert run_record(out) == 0
    last = capsys.readouterr().out.splitlines()[-1]
    for command in ("summary", "time", "gui"):
        assert f"lanescope {command} '{out}' " in last
    fake_recorder(monkeypatch, status=0, launches=1)
    assert run_record(tmp_path / "one run") == 0
    last = capsys.readouterr().out.splitlines()[-1]
    assert f"lanescope explain '{tmp_path / 'one run' / 'trace-0.npz'}' " in last
    fake_recorder(monkeypatch, status=1, launches=1)
    assert run_record(out) == 2
    assert f"lanescope import '{out}' turns" in capsys.readouterr().err


def test_import_of_a_missing_folder_says_so(tmp_path, capsys):
    assert main(["import", str(tmp_path / "missing")]) == 2
    assert f"no such folder: {tmp_path / 'missing'}" in capsys.readouterr().err


def test_demo_makes_the_folder_of_its_trace(tmp_path, capsys):
    path = tmp_path / "new" / "t.npz"
    assert main(["demo", "--out", str(path)]) == 0
    assert path.is_file()


def test_report_names_a_folder_given_as_its_file(trace_path, tmp_path, capsys):
    assert main(["report", str(trace_path), "-o", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert f"{tmp_path} is a folder. -o takes the HTML file to write" in err


def test_record_stores_its_command_and_settings_for_the_timing_and_drops_earlier_times(
    tmp_path, monkeypatch
):
    fake_recorder(monkeypatch, status=0, launches=1)
    (tmp_path / "kernel-times.json").write_text("{}")
    assert run_record(tmp_path, "--kernel", "gemm", "--ctas", "4:8", "--launches", "3") == 0
    assert json.loads((tmp_path / "run.json").read_text()) == {
        "format": 1,
        "command": ["./app"],
        "cwd": os.getcwd(),
        "kernel": "gemm",
        "ctas": [4, 8],
        "capacity": 1 << 18,
        "launches": 3,
    }
    assert not (tmp_path / "kernel-times.json").exists()


def write_process_manifest(out_dir, **counts):
    """Write the manifest of one recorded process with the given counts of its launches."""
    folder = out_dir / "process-100"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"pid": 100, "started": 1, "ended": True, "ctas": [0, 64], "kernels": []} | counts
    (folder / "process.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("found", ["/usr/bin/c++filt", None])
def test_record_names_the_demangler_that_a_long_kernel_name_needs_only_when_it_is_missing(
    tmp_path, monkeypatch, capsys, found
):
    monkeypatch.setattr(record_program.shutil, "which", lambda name: found)
    long_name = "_Z20long_template_kernelIfJ" + "Li7919E" * 200 + "EEvPT_"
    fake_recorder(monkeypatch, status=0, launches=0)
    write_process_manifest(tmp_path, seen=3, filtered=3, kernels=[long_name])
    assert run_record(tmp_path, "--kernel", "long_template_kernel<float") == 2
    err = capsys.readouterr().err
    assert "No kernel name holds 'long_template_kernel<float'" in err
    assert ("longer than 1,024 characters needs c++filt" in err) == (found is None)


def test_the_help_of_record_names_the_demanglers_that_a_long_kernel_name_needs(capsys):
    with pytest.raises(SystemExit):
        main(["record", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "longer than 1,024 characters needs c++filt, cu++filt, or llvm-cxxfilt" in help_text


def test_record_counts_the_processes_that_ended_without_the_exit_handler(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=1)
    write_process_manifest(tmp_path, seen=1, saved=1, ended=False)
    assert run_record(tmp_path) == 0
    assert "1 process of the program ended through _exit or a signal" in capsys.readouterr().err


def test_record_names_the_kernels_when_its_kernel_filter_matches_none(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=0)
    write_process_manifest(tmp_path, seen=3, filtered=3, kernels=["_Z4gemmPf", "softmax"])
    assert run_record(tmp_path, "--kernel", "attention") == 2
    err = capsys.readouterr().err
    assert "No kernel name holds 'attention'. The program made 3 launches of kernels such as" in err
    assert "gemm" in err and "softmax" in err
    assert "launched no kernel that the recorder saw" not in err


def test_record_says_when_every_launch_lies_before_the_first_cta(tmp_path, monkeypatch, capsys):
    fake_recorder(monkeypatch, status=0, launches=0)
    write_process_manifest(tmp_path, seen=2, outside_ctas=2, ctas=[100, 8])
    assert run_record(tmp_path, "--ctas", "100:8") == 2
    assert "fewer CTAs than the first one of --ctas, 100" in capsys.readouterr().err


def test_record_without_buffers_points_to_the_messages_of_the_recorder(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=0)
    write_process_manifest(tmp_path, seen=3, allocation_failed=3)
    assert run_record(tmp_path) == 2
    assert (
        "gave no launch a buffer, for the reasons in its messages above" in capsys.readouterr().err
    )


def test_record_says_how_many_launches_its_launch_limit_left_out(tmp_path, monkeypatch, capsys):
    settings = fake_recorder(monkeypatch, status=0, launches=2)
    write_process_manifest(tmp_path, seen=10, saved=2, beyond_limit=8)
    assert run_record(tmp_path, "--launches", "2") == 0
    assert settings["launches"] == 2
    out = capsys.readouterr().out
    assert "left out 8 later launches, since --launches 2 records the first 2 of each kernel" in out


def test_record_says_in_the_singular_that_its_launch_limit_left_out_one_launch(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=1)
    write_process_manifest(tmp_path, seen=2, saved=1, beyond_limit=1)
    assert run_record(tmp_path, "--launches", "1") == 0
    out = capsys.readouterr().out
    assert (
        "left out 1 later launch, since --launches 1 records the first launch of each kernel" in out
    )


def test_record_says_at_the_start_what_it_records_and_that_the_program_runs_slower(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=1)
    assert run_record(tmp_path / "out") == 0
    assert capsys.readouterr().err.splitlines()[0] == (
        "lanescope: recording the memory accesses of the kernels that ./app launches. The "
        "program runs slower under the recorder than on its own."
    )


def test_record_into_a_folder_with_a_recording_replaces_it_and_says_so(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=1)
    for index in range(3):
        demos.transpose_trace().save(tmp_path / f"trace-{index}.npz")
    assert run_record(tmp_path) == 0
    err = capsys.readouterr().err
    assert f"lanescope: this recording replaces the 3 traces of the earlier one in {tmp_path}." in (
        err
    )


def test_record_prints_the_launches_saved_so_far_on_request_while_the_program_runs(
    tmp_path, monkeypatch, capsys
):
    def slow(command, built, out_dir, **given):
        folder = out_dir / "process-7"
        folder.mkdir(parents=True)
        (folder / "launch-0.json").write_text("{}")
        time.sleep(0.25)
        return 0

    fake_recorder(monkeypatch, status=0, launches=0)
    monkeypatch.setattr(capture, "record_command", slow)
    monkeypatch.setattr(record_program, "PROGRESS_SECONDS", 0.1)
    run_record(tmp_path, "--progress")
    assert re.search(r"lanescope: 1 launch saved after \d+ s\n", capsys.readouterr().err)
    run_record(tmp_path / "quiet")
    assert "saved after" not in capsys.readouterr().err


def test_record_of_a_program_that_cannot_start_names_it_and_removes_the_folder_it_made(
    tmp_path, monkeypatch, capsys
):
    def missing(command, built, out_dir, **given):
        raise FileNotFoundError(2, "No such file or directory")

    fake_recorder(monkeypatch, status=0, launches=0)
    monkeypatch.setattr(capture, "record_command", missing)
    assert run_record(tmp_path / "out") == 2
    assert "lanescope: could not start ./app: No such file or directory.\n" in (
        capsys.readouterr().err
    )
    assert not (tmp_path / "out").exists()


def test_record_stopped_by_ctrl_c_names_the_import_of_the_launches_it_left(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=2)
    leave_launches = capture.record_command

    def stopped(command, built, out_dir, **given):
        leave_launches(command, built, out_dir, **given)
        raise KeyboardInterrupt

    monkeypatch.setattr(capture, "record_command", stopped)
    out = tmp_path / "my run"
    assert run_record(out) == 130
    assert capsys.readouterr().err.splitlines()[-2:] == [
        f"lanescope: lanescope import '{out}' turns the 2 launch files that the program left "
        "into traces.",
        "lanescope: stopped by Ctrl+C",
    ]


def test_record_stopped_by_ctrl_c_before_a_launch_removes_the_folder_it_made(
    tmp_path, monkeypatch, capsys
):
    def stopped(command, built, out_dir, **given):
        raise KeyboardInterrupt

    fake_recorder(monkeypatch, status=0, launches=0)
    monkeypatch.setattr(capture, "record_command", stopped)
    assert run_record(tmp_path / "out") == 130
    assert "lanescope import" not in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_command_stopped_by_ctrl_c_ends_with_one_line_and_status_130(
    trace_path, monkeypatch, capsys
):
    def stopped(*args, **given):
        raise KeyboardInterrupt

    monkeypatch.setattr(trace_reports, "suggest", stopped)
    assert main(["suggest", str(trace_path)]) == 130
    assert capsys.readouterr().err == "lanescope: stopped by Ctrl+C\n"


def test_record_without_launches_keeps_a_folder_that_held_files_before_and_says_so(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=0)
    (tmp_path / "notes.txt").write_text("mine")
    write_process_manifest(tmp_path, seen=2, filtered=2, kernels=["gemm"])
    assert run_record(tmp_path, "--kernel", "attention") == 2
    err = capsys.readouterr().err
    assert "--kernel matches any part of the C++ name of a kernel with the same capitals" in err
    assert err.rstrip().endswith(
        f"The folder {tmp_path} stays, since it held files before this recording."
    )
    assert (tmp_path / "notes.txt").exists()


def test_record_without_launches_removes_the_folder_it_made_for_them(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"

    def nothing(command, built, out_dir, **given):
        write_process_manifest(out_dir, seen=0)
        return 0

    fake_recorder(monkeypatch, status=0, launches=0)
    monkeypatch.setattr(capture, "record_command", nothing)
    assert run_record(out) == 2
    assert "The program launched no kernel that the recorder saw." in capsys.readouterr().err
    assert not out.exists()


def test_record_says_once_through_its_messages_which_modules_nvdisasm_cannot_read(
    tmp_path, monkeypatch, capsys, recwarn
):
    fake_recorder(monkeypatch, status=0, launches=2)
    tools = toolchain.Toolchain(*[None] * 9, disassemblers=(pathlib.Path("nvdisasm"),))
    monkeypatch.setattr(record_program, "find_toolchain", lambda: tools)
    imported = capture.import_traces

    def unreadable(folder, disassemblers=()):
        for name in ("a", "b", "c"):
            warnings.warn(
                f"nvdisasm cannot read {name}.cubin: bad. Its traces carry no source lines.",
                stacklevel=2,
            )
        return imported(folder)

    monkeypatch.setattr(capture, "import_traces", unreadable)
    assert run_record(tmp_path) == 0
    err = capsys.readouterr().err
    assert (
        "lanescope: nvdisasm cannot read a.cubin: bad. Its traces carry no source lines. "
        "nvdisasm cannot read 2 more modules either.\n"
    ) in err
    assert "no source lines in 2 of 2 launches, since nvdisasm could not read their modules" in err
    assert "-lineinfo, such as nvcc -lineinfo" not in err
    assert len(recwarn) == 0


@pytest.mark.parametrize("capacity", ["0", str((1 << 26) + 1), "many"])
def test_record_rejects_a_capacity_that_the_recorder_would_ignore(
    tmp_path, monkeypatch, capsys, capacity
):
    fake_recorder(monkeypatch, status=0, launches=1)
    with pytest.raises(SystemExit) as stop:
        run_record(tmp_path, "--capacity", capacity)
    assert stop.value.code == 2
    assert "from 1 to 67108864" in capsys.readouterr().err


def test_record_passes_the_largest_capacity_that_the_recorder_keeps(tmp_path, monkeypatch):
    settings = fake_recorder(monkeypatch, status=0, launches=1)
    assert run_record(tmp_path, "--capacity", str(1 << 26)) == 0
    assert settings["capacity"] == 1 << 26


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        (["lanes", "t.npz", "--pc", "zz"], "expected a number such as 0x120, got 'zz'"),
        (["suggest", "t.npz", "--buffer", "0:zz"], "expected a number such as 0x120, got 'zz'"),
        (["whatif", "t.npz", "--buffer", "0:4096", "--swizzle", "1,zz,3"], "got 'zz'"),
        (["whatif", "t.npz", "--buffer", "0:4096", "--pad", "128:zz"], "got 'zz'"),
        (["whatif", "t.npz", "--buffer", "0:4096", "--pad", "128:0"], "with positive sizes"),
        (["demo", "--out", "x.txt"], "expected a file name that ends in .npz"),
        (["whatif", "t.npz", "--buffer", "0:0", "--pad", "128:4"], "and a positive size"),
        (["whatif", "t.npz", "--buffer=-4:4096", "--pad", "128:4"], "a start of zero or more"),
        (["whatif", "t.npz", "--buffer", f"0:{(1 << 48) + 1}", "--pad", "128:4"], "end at or"),
        (["suggest", "t.npz", "--limit", "x"], "expected a count of zero or more"),
        (["suggest", "t.npz", "--element", "3"], "expected an element size of 1, 2, 4, 8, or 16"),
        (["whatif", "t.npz", "--buffer", "0:4096", "--columns", "0:4"], "with positive sizes"),
        (["report", "t.npz", "-o", "r.html", "--limit", "-1"], "expected a count of zero or more"),
        (["gui", "--port", "x"], "expected a port from 0 to 65535"),
    ],
)
def test_argument_errors_give_their_reason(capsys, arguments, reason):
    with pytest.raises(SystemExit) as stop:
        main(arguments)
    assert stop.value.code == 2
    error = capsys.readouterr().err
    assert reason in error
    assert "invalid" not in error


def test_gpu_info_without_a_driver_gives_a_message(capsys):
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        pass
    else:
        pytest.skip("a CUDA driver is present")
    assert main(["gpu-info"]) == 2
    assert "cannot load the CUDA driver" in capsys.readouterr().err


def test_suggest_with_limit_zero_lists_no_change_without_a_false_note(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--limit", "0"]) == 0
    assert "no padding or swizzle" not in capsys.readouterr().out


def test_gui_demo_serves_the_demo_traces_and_the_llama_cpp_recordings(monkeypatch):
    served = {}

    def fake_serve(paths, host, port, allowed_hosts, open_browser, processes):
        served["files"] = sorted(path.name for path in paths[0].iterdir())
        served["address"] = (host, port, allowed_hosts, open_browser)
        served["processes"] = processes

    monkeypatch.setattr(gui, "serve", fake_serve)
    assert main(["gui", "--demo", "--host", "0.0.0.0", "--allow-host", "box"]) == 0
    assert served["files"] == [
        "1_transpose.npz",
        "2_row_sums.npz",
        "3_column_sums.npz",
        "4_matmul_tile.npz",
        "5_histogram.npz",
        "6_llama_cpp_indexer.npz",
        "7_llama_cpp_indexer_fixed.npz",
        "8_nvforest_infer.npz",
        "9_nvforest_infer_fixed.npz",
    ]
    assert served["address"] == ("0.0.0.0", gui.DEFAULT_PORT, ["box"], False)
    assert served["processes"] is True


def test_gui_serves_this_folder_by_default(monkeypatch, tmp_path):
    served = []
    monkeypatch.setattr(gui, "serve", lambda paths, *rest, **options: served.extend(paths))
    monkeypatch.chdir(tmp_path)
    assert main(["gui"]) == 0
    assert served == [tmp_path]


def test_gui_rejects_a_port_outside_the_range(capsys):
    with pytest.raises(SystemExit):
        main(["gui", "--port", "70000"])
    assert "65535" in capsys.readouterr().err


def start_demo(hangup=signal.SIG_DFL):
    """Start `lanescope gui --demo` with the given SIGHUP handler and return it with its folder."""
    environment = dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-m", "lanescope", "gui", "--demo", "--port", "0"]
    process = subprocess.Popen(
        command,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, hangup),
    )
    assert process.stdout is not None
    url = re.search(r"http://\S+/", process.stdout.readline())
    assert url is not None
    with urllib.request.urlopen(url.group(0) + "api/info", timeout=10) as answer:
        demo = pathlib.Path(json.loads(answer.read())["roots"][0])
    return process, demo


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGHUP])
def test_gui_demo_stopped_by_a_signal_removes_its_demo_folder(stop):
    process, demo = start_demo()
    with process:
        try:
            names = sorted(path.name for path in demo.iterdir())
            assert names == [
                "1_transpose.npz",
                "2_row_sums.npz",
                "3_column_sums.npz",
                "4_matmul_tile.npz",
                "5_histogram.npz",
                "6_llama_cpp_indexer.npz",
                "7_llama_cpp_indexer_fixed.npz",
                "8_nvforest_infer.npz",
                "9_nvforest_infer_fixed.npz",
            ]
            process.send_signal(stop)
            assert process.wait(timeout=10) == 0
            assert not demo.exists()
        finally:
            if process.poll() is None:
                process.kill()


def test_gui_demo_finishes_its_cleanup_when_the_terminal_sends_a_second_hangup():
    process, demo = start_demo()
    with process:
        try:
            process.send_signal(signal.SIGHUP)
            process.send_signal(signal.SIGHUP)
            assert process.wait(timeout=10) == 0
            assert process.stderr is not None and process.stderr.read() == ""
            assert not demo.exists()
        finally:
            if process.poll() is None:
                process.kill()


def test_gui_demo_started_with_hangups_ignored_keeps_serving_after_one():
    process, demo = start_demo(hangup=signal.SIG_IGN)
    with process:
        try:
            process.send_signal(signal.SIGHUP)
            time.sleep(0.5)
            assert process.poll() is None
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=10) == 0
            assert not demo.exists()
        finally:
            if process.poll() is None:
                process.kill()


def test_import_reads_lines_with_the_next_nvdisasm_when_one_fails(tmp_path, monkeypatch):
    failing = tmp_path / "old-nvdisasm"
    failing.write_text("#!/bin/sh\nexit 1\n")
    failing.chmod(0o755)
    working = tmp_path / "nvdisasm"
    listing = '.text.k:\\n//## File "/src/k.cu", line 3\\n /*0010*/ LDS R0, [R0] ;\\n'
    working.write_text(f"#!/bin/sh\nprintf '{listing}'\n")
    working.chmod(0o755)
    records = np.zeros(1, dtype=capture.RECORD_DTYPE)
    records[0]["pc"], records[0]["mask"], records[0]["width"] = 0x1010, 1, 4
    (tmp_path / "launch-0.bin").write_bytes(records.tobytes())
    info = {"format": 1, "kernel": "k", "module": 0, "function_pc": 0x1000, "record_bytes": 280}
    (tmp_path / "launch-0.json").write_text(json.dumps(info))
    (tmp_path / "module-0.cubin").write_bytes(b"")
    tools = toolchain.Toolchain(*[None] * 9, disassemblers=(failing, working))
    monkeypatch.setattr(record_program, "find_toolchain", lambda: tools)
    assert main(["import", str(tmp_path)]) == 0
    assert Trace.load(tmp_path / "trace-0.npz").metadata["lines"] == {"0x10": 3}


def test_import_without_nvdisasm_says_that_instruction_rules_fall_back(
    tmp_path, monkeypatch, capsys
):
    records = np.zeros(1, dtype=capture.RECORD_DTYPE)
    records[0]["pc"], records[0]["mask"], records[0]["width"] = 0x1010, 1, 4
    (tmp_path / "launch-0.bin").write_bytes(records.tobytes())
    info = {"format": 1, "kernel": "k", "module": 0, "function_pc": 0x1000, "record_bytes": 280}
    (tmp_path / "launch-0.json").write_text(json.dumps(info))
    tools = toolchain.Toolchain(*[None] * 9, disassemblers=())
    monkeypatch.setattr(record_program, "find_toolchain", lambda: tools)
    assert main(["import", str(tmp_path)]) == 0
    assert "nvdisasm was not found" in capsys.readouterr().err


def test_validate_takes_random_patterns_only_for_the_bench(tmp_path, capsys):
    command = ["validate", "--out", str(tmp_path), "--random", "5", "--", "./app"]
    assert main(command) == 2
    assert "only to the bench" in capsys.readouterr().err


def test_validate_takes_the_record_options_only_for_a_program(tmp_path, capsys):
    assert main(["validate", "--out", str(tmp_path), "--ctas", "0:8"]) == 2
    assert "--ctas applies only to a program, given after --" in capsys.readouterr().err


def test_validate_passes_the_record_options_of_a_program(tmp_path, monkeypatch, capsys):
    given = {}

    def check(out, command, kernel, arch, progress, **settings):
        given.update(settings)
        (out / "validation.json").write_text(json.dumps({"rows": []}))
        (out / "validation.md").write_text("report")
        return out / "validation.md"

    monkeypatch.setattr(nsight_check, "validate_program", check)
    tmp_path.mkdir(exist_ok=True)
    options = ["--capacity", "4096", "--ctas", "0:8", "--launches", "1"]
    assert main(["validate", "--out", str(tmp_path), *options, "--", "./app"]) == 0
    assert given == {"capacity": 4096, "ctas": (0, 8), "launches": 1}


def test_validate_checks_the_examples_of_the_folder_given(tmp_path, monkeypatch, capsys):
    given = []

    def check(folder, out, arch, progress):
        given.append(folder)
        summary = out / "examples.md"
        summary.write_text("- conflict_kinds: 2 of 2 counts match")
        return summary

    monkeypatch.setattr(nsight_check, "validate_examples", check)
    assert main(["validate", "--out", str(tmp_path), "--examples", "examples"]) == 0
    assert given == [pathlib.Path("examples")]
    assert capsys.readouterr().out.splitlines() == [
        "- conflict_kinds: 2 of 2 counts match",
        f"wrote {tmp_path / 'examples.md'}",
    ]


def test_validate_names_the_example_scripts_that_a_folder_lacks(tmp_path, capsys):
    command = ["validate", "--out", str(tmp_path / "out"), "--examples", str(tmp_path)]
    assert main(command) == 2
    assert (
        f"{tmp_path} lacks conflict_kinds.py, triton_matmul.py, triton_softmax.py, "
        "triton_attention.py, and pytorch_ops.py. --examples takes the examples folder of a "
        "LaneScope checkout."
    ) in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_validate_takes_the_examples_without_a_program(tmp_path, capsys):
    command = ["validate", "--out", str(tmp_path), "--examples", "examples", "--", "./app"]
    assert main(command) == 2
    assert "--examples runs the example programs, without a program after --" in (
        capsys.readouterr().err
    )


def test_bench_time_rejects_a_matmul_size_that_is_not_a_multiple_of_64(tmp_path, capsys):
    command = ["bench", "time", "--cubin", str(tmp_path / "bench.cubin"), "--matmul-size", "96"]
    with pytest.raises(SystemExit) as stop:
        main(command)
    assert stop.value.code == 2
    assert "multiple of 64" in capsys.readouterr().err


def test_bench_time_rejects_a_matrix_size_that_is_not_a_multiple_of_32(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["bench", "time", "--cubin", str(tmp_path / "bench.cubin"), "--size", "100"])
    assert stop.value.code == 2
    assert "multiple of 32" in capsys.readouterr().err


def test_mcp_serves_the_tools_of_the_mcp_server(monkeypatch):
    served = []
    monkeypatch.setattr(mcp_server, "serve", served.append)
    assert main(["mcp"]) == 0
    assert main(["mcp", "--allow-run"]) == 0
    assert served == [False, True]


def test_mcp_names_the_package_extra_that_brings_the_sdk(monkeypatch, capsys):
    monkeypatch.setattr(mcp_server, "MCPServer", None)
    monkeypatch.chdir(pathlib.Path(__file__).resolve().parent.parent)
    assert main(["mcp"]) == 2
    assert 'pip install ".[mcp]"' in capsys.readouterr().err


def test_the_command_line_starts_without_the_mcp_sdk():
    modules = "{'mcp', 'lanescope.mcp_server'}"
    code = f"import sys, lanescope.cli; print(sorted({modules} & set(sys.modules)))"
    environment = dict(os.environ, PYTHONPATH=str(SOURCE))
    result = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


@pytest.fixture
def recording(tmp_path):
    """Return a recording folder with two launches of the transpose and one of the histogram."""
    folder = tmp_path / "run1"
    folder.mkdir()
    demos.transpose_trace().save(folder / "trace-0.npz")
    demos.transpose_trace(tiles_per_side=1).save(folder / "trace-1.npz")
    demos.histogram_trace().save(folder / "trace-2.npz")
    return folder


def test_summary_ranks_the_kernels_and_lines_of_a_recording(recording, capsys):
    assert main(["summary", str(recording)]) == 0
    out = capsys.readouterr().out
    assert f"{recording}: 3 launches of 2 kernels" in out
    kernels = out.split("Kernels by extra passes")[1].split("Lines by extra passes")[0]
    assert kernels.index("transpose") < kernels.index("histogram")
    assert "line 10 load" in out
    assert "line 6 atomic *" in out
    assert f"lanescope suggest {recording / 'trace-0.npz'} --pc 0x120 ranks its fixes" in out


def test_summary_of_a_named_kernel_adds_up_only_its_launches(recording, capsys):
    assert main(["summary", str(recording), "--kernel", "hist"]) == 0
    out = capsys.readouterr().out
    assert f"{recording}: 1 launch of 1 kernel with hist in the name" in out
    assert "transpose" not in out


def test_summary_of_a_kernel_name_that_no_launch_holds_lists_the_kernels(recording, capsys):
    assert main(["summary", str(recording), "--kernel", "gemm"]) == 2
    err = capsys.readouterr().err
    assert (
        "no kernel name holds 'gemm'. The launches run kernels such as transpose, histogram" in err
    )


def test_summary_of_a_named_kernel_keeps_the_time_of_its_kernel(recording, capsys):
    write_times(recording, 1, transpose=[1_000], histogram=[5_000])
    assert main(["summary", str(recording), "--kernel", "transpose", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [kernel["time_ns"] for kernel in data["kernels"]] == [1000]
    assert data["partial_times"] == []


def test_summary_json_gives_the_whole_summary_for_tools(recording, capsys):
    assert main(["summary", str(recording), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["traces"] == 3
    assert {kernel["name"]: kernel["launches"] for kernel in data["kernels"]} == {
        "transpose": 2,
        "histogram": 1,
    }


def test_summary_lists_the_instances_of_a_template_as_kernels_on_request(tmp_path, capsys):
    for index, (tiles, kernel) in enumerate(
        [(1, "void ns::tile<4>(float*)"), (2, "void ns::tile<8>(float*)")]
    ):
        trace = demos.transpose_trace(tiles_per_side=tiles)
        trace.metadata["kernel"] = kernel
        trace.save(tmp_path / f"trace-{index}.npz")
    assert main(["summary", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert f"{tmp_path}: 2 launches of 2 kernels in 1 template" in out
    assert "tile (2 instances)" in out
    assert main(["summary", str(tmp_path), "--instances"]) == 0
    kernels = capsys.readouterr().out.split("Kernels by extra passes")[1].split("Lines by")[0]
    assert kernels.index("tile<8>") < kernels.index("tile<4>")
    assert "instances)" not in kernels


def write_times(folder, rounds, **kernels):
    """Write the kernel-times.json of lanescope time, with the nanoseconds of each round."""
    result = {
        "format": 1,
        "rounds": rounds,
        "kernels": {
            name: {
                "launches": [1] * rounds,
                "nanoseconds": values,
                "shortest": min(values),
                "longest": max(values),
            }
            for name, values in kernels.items()
        },
    }
    (folder / "kernel-times.json").write_text(json.dumps(result))


def test_summary_gives_the_kernel_times_that_lanescope_time_stored_beside_the_traces(
    recording, capsys
):
    write_times(recording, 3, transpose=[3_000, 3_200, 3_100], histogram=[900, 1_000, 1_100])
    assert main(["summary", str(recording)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1] == "Kernel time: 4.20 us, the median of 3 rounds without the recorder."
    rows = out[out.index("Kernels by extra passes") + 2 :][:2]
    assert rows[0].split()[-4:] == ["3.10", "us", "73.8%", "transpose"]
    assert main(["summary", str(recording), "--sort", "time", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {kernel["name"]: kernel["time_ns"] for kernel in data["kernels"]} == {
        "transpose": 3_100,
        "histogram": 1_000,
    }


def test_summary_sorts_the_kernels_by_time_on_request(recording, capsys):
    write_times(recording, 1, transpose=[1_000], histogram=[5_000])
    assert main(["summary", str(recording), "--sort", "time"]) == 0
    out = capsys.readouterr().out.splitlines()
    rows = out[out.index("Kernels by time") + 2 :][:2]
    assert [row.split()[-1] for row in rows] == ["histogram", "transpose"]


def test_summary_keeps_the_counts_of_a_run_whose_file_of_kernel_times_is_broken(recording, capsys):
    (recording / "kernel-times.json").write_text("{}")
    assert main(["summary", str(recording)]) == 0
    captured = capsys.readouterr()
    assert f"{recording}: 3 launches of 2 kernels" in captured.out
    assert "Kernel time" not in captured.out
    assert (
        f"lanescope: {recording / 'kernel-times.json'} holds no kernel times of format 1"
        in captured.err
    )
    assert f"The counts of {recording} stay, without its kernel times." in captured.err


def test_summary_of_global_memory_ranks_extra_sectors(tmp_path, capsys):
    demos.column_sums_trace().save(tmp_path / "trace-0.npz")
    assert main(["summary", str(tmp_path), "--global"]) == 0
    out = capsys.readouterr().out
    assert "Global memory:" in out
    assert "Lines by extra sectors" in out


def test_summary_limits_the_rows_it_lists(recording, capsys):
    assert main(["summary", str(recording), "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "and 1 more kernel" in out


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (lambda path: path / "missing", "no such file or folder"),
        (lambda path: path, "found no trace files"),
    ],
)
def test_summary_names_a_path_without_traces(tmp_path, capsys, make, reason):
    assert main(["summary", str(make(tmp_path))]) == 2
    assert reason in capsys.readouterr().err


def test_summary_skips_files_without_a_trace_and_says_so(recording, capsys):
    (recording / "notes.npz").write_bytes(b"not a trace")
    assert main(["summary", str(recording)]) == 0
    assert "skipped 1 file without a trace" in capsys.readouterr().err


def test_summary_reads_a_large_recording_in_several_processes(recording, monkeypatch, capsys):
    assert main(["summary", str(recording), "--json"]) == 0
    serial = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(summary, "BYTES_PER_WORKER", 1)
    assert main(["summary", str(recording), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == serial


def test_explain_gives_each_excess_as_a_part_of_the_kernel_and_marks_input_values(tmp_path, capsys):
    path = tmp_path / "histogram.npz"
    demos.histogram_trace().save(path)
    assert main(["explain", str(path)]) == 0
    out = capsys.readouterr().out
    assert "of kernel" in out.splitlines()[2]
    atomic = next(line for line in out.splitlines() if line.startswith("0x0170"))
    assert atomic.endswith("% *")
    assert "No layout of the buffer removes them." not in out
    assert (
        "* The conflicts of this instruction follow the values that the kernel reads, such as "
        "the bins of a histogram. A layout change may remove a part of them, and lanescope "
        "suggest ranks each change on the recorded values with the warps whose conflicts it "
        "lowers." in out
    )


def test_lanes_of_an_instruction_that_follows_its_values_points_to_suggest(tmp_path, capsys):
    path = tmp_path / "histogram.npz"
    demos.histogram_trace().save(path)
    assert main(["lanes", str(path), "--pc", hex(demos.PC_ADD_BIN)]) == 0
    out = capsys.readouterr().out
    assert "lanescope suggest ranks each change on the recorded values" in out
    transpose = tmp_path / "transpose.npz"
    demos.transpose_trace().save(transpose)
    assert main(["lanes", str(transpose), "--pc", "0x120"]) == 0
    assert "lanescope suggest" not in capsys.readouterr().out


def test_suggest_finds_no_change_that_lowers_a_histogram_in_more_warps_than_luck(tmp_path, capsys):
    path = tmp_path / "histogram.npz"
    demos.histogram_trace().save(path)
    assert main(["suggest", str(path)]) == 0
    out = capsys.readouterr().out
    assert (
        "paddings, swizzles, column layouts, and packings of rows tried lowers the "
        "excess wavefronts of this buffer on the recorded input in more warps than luck does" in out
    )
    assert "They fall only when each lane, or each group of lanes" in out


def test_suggest_warns_that_a_fix_ranked_on_input_values_may_help_less_on_other_inputs(
    tmp_path, capsys, tree_reads
):
    path = tmp_path / "trees.npz"
    tree_reads.save(path)
    assert main(["suggest", str(path)]) == 0
    assert "may help less on other inputs" in capsys.readouterr().out


def test_record_of_many_launches_counts_its_traces_and_points_to_the_summary(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=12)
    assert run_record(tmp_path) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"wrote 12 traces to {tmp_path}"
    assert out[1].startswith(f"Next, lanescope summary {tmp_path} ranks the conflicts of all 12")


def test_record_of_one_launch_points_to_its_instructions(tmp_path, monkeypatch, capsys):
    fake_recorder(monkeypatch, status=0, launches=1)
    assert run_record(tmp_path) == 0
    out = capsys.readouterr().out
    assert (
        f"Next, lanescope explain {tmp_path / 'trace-0.npz'} lists its memory instructions" in out
    )


def test_record_with_lost_records_advises_a_larger_capacity(tmp_path, monkeypatch, capsys):
    fake_recorder(monkeypatch, status=0, launches=2)
    original = capture.to_trace
    monkeypatch.setattr(
        capture,
        "to_trace",
        lambda info, records: original(info | {"records": 1000, "dropped": 7}, records),
    )
    assert run_record(tmp_path, "--capacity", "1000") == 0
    err = capsys.readouterr().err
    assert "the record buffer filled up in 2 of 2 launches and left out 14 accesses" in err
    assert "Record again with --capacity 1007, or with fewer CTAs" in err


def test_record_leaves_the_advice_on_a_full_graph_buffer_to_the_recorder(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=1)
    original = capture.to_trace
    lossy = {"records": 10, "dropped": 7, "capacity": 1000}
    monkeypatch.setattr(capture, "to_trace", lambda info, records: original(info | lossy, records))
    assert run_record(tmp_path, "--capacity", "1000") == 0
    err = capsys.readouterr().err
    assert "the record buffer filled up in 1 of 1 launch and left out 7 accesses" in err
    assert "Record again" not in err


@pytest.mark.parametrize(
    ("losses", "sentence", "advice"),
    [
        (
            [("a", 1000, 7), ("b", 1000, 9), ("a", 1007, 0)],
            "For 1 of them, another launch of the same kernel recorded every access, and none did "
            "for the rest. Record again with --capacity 1009",
            True,
        ),
        (
            [("a", 1000, 7), ("a", 1000, 9), ("a", 1009, 0)],
            "For each of them, another launch of the same kernel recorded every access.",
            False,
        ),
    ],
)
def test_record_advises_a_larger_capacity_only_where_no_other_launch_kept_every_access(
    tmp_path, monkeypatch, capsys, losses, sentence, advice
):
    fake_recorder(monkeypatch, status=0, launches=len(losses))
    original = capture.to_trace

    def lossy(info, records):
        kernel, kept, lost = losses[info["launch"]]
        return original(info | {"kernel": kernel, "records": kept, "dropped": lost}, records)

    monkeypatch.setattr(capture, "to_trace", lossy)
    assert run_record(tmp_path, "--capacity", "1000") == 0
    err = capsys.readouterr().err
    assert (
        "the record buffer filled up in 2 of 3 launches and left out 16 accesses, therefore "
        f"their counts are low. {sentence}" in err
    )
    assert ("Record again" in err) == advice


def test_record_at_the_largest_capacity_advises_fewer_ctas_alone(tmp_path, monkeypatch, capsys):
    fake_recorder(monkeypatch, status=0, launches=1)
    monkeypatch.setattr(capture, "largest_capacity", lambda: 5000)
    original = capture.to_trace
    monkeypatch.setattr(
        capture,
        "to_trace",
        lambda info, records: original(info | {"records": 5000, "dropped": 9000}, records),
    )
    assert run_record(tmp_path, "--capacity", "5000") == 0
    err = capsys.readouterr().err
    assert "Record again with fewer CTAs, such as --ctas 0:22, or with --kernel." in err
    assert "--capacity 5000" not in err


def test_record_beyond_the_largest_capacity_names_the_need_and_fewer_ctas_than_recorded(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=1)
    monkeypatch.setattr(capture, "largest_capacity", lambda: 29_406_851)
    original = capture.to_trace
    monkeypatch.setattr(
        capture,
        "to_trace",
        lambda info, records: original(
            info | {"records": 16384, "dropped": 50_515_264, "grid": [64, 1, 1]}, records
        ),
    )
    assert run_record(tmp_path, "--capacity", "16384", "--ctas", "0:2") == 0
    err = capsys.readouterr().err
    assert "The largest launch needs --capacity 50531648" in err
    # The one CTA needs half of the records of the two, far more than the capacity of this run.
    assert (
        "Record again with --capacity 25265824 and fewer CTAs, such as --ctas 0:1, or with "
        "--kernel." in err
    )
    assert "--capacity 29406851" not in err and "0:8" not in err


def test_record_with_lost_records_scales_the_ctas_of_its_advice_to_the_capacity(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=1)
    original = capture.to_trace
    monkeypatch.setattr(
        capture,
        "to_trace",
        lambda info, records: original(info | {"records": 1000, "dropped": 3000}, records),
    )
    assert run_record(tmp_path, "--capacity", "1000", "--ctas", "4:16") == 0
    assert "--capacity 4000, or with fewer CTAs, such as --ctas 4:4." in capsys.readouterr().err


def test_record_with_a_disassembler_but_no_line_tables_advises_lineinfo(
    tmp_path, monkeypatch, capsys
):
    fake_recorder(monkeypatch, status=0, launches=1)
    tools = toolchain.Toolchain(*[None] * 9, disassemblers=(pathlib.Path("nvdisasm"),))
    monkeypatch.setattr(record_program, "find_toolchain", lambda: tools)
    assert run_record(tmp_path) == 0
    err = capsys.readouterr().err
    assert "no source lines in 1 of 1 launch, since their kernels were built without" in err
    assert "nvcc -lineinfo" in err


def test_explain_prints_the_origin_of_an_inlined_instruction_under_its_row(
    inlined_transpose, tmp_path, capsys
):
    path = tmp_path / "inlined.npz"
    inlined_transpose.save(path)
    assert main(["explain", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    row = next(index for index, line in enumerate(lines) if line.startswith("0x0120"))
    assert lines[row + 1] == f"{'':15}inlined from tile_copy.cuh:3: return tile[c][r];"
    assert sum("inlined from" in line for line in lines) == 1


def test_explain_json_gives_the_origin_for_tools(inlined_transpose, tmp_path, capsys):
    path = tmp_path / "inlined.npz"
    inlined_transpose.save(path)
    assert main(["explain", str(path), "--json"]) == 0
    first = json.loads(capsys.readouterr().out)["instructions"][0]
    assert first["origin"] == {
        "file": "/src/include/tile_copy.cuh",
        "line": 3,
        "text": "return tile[c][r];",
    }


def test_whatif_stores_the_rows_of_a_buffer_by_columns(trace_path, capsys):
    arguments = ["whatif", str(trace_path), "--buffer", "0:4096", "--columns", "128:4", "--json"]
    assert main(arguments) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["params"] == {"kind": "columns", "row_bytes": 128, "element_bytes": 4, "rows": 32}
    after = {item["after"]["pc"]: item["after"]["excessive"] for item in data["instructions"]}
    assert after == {"0xb0": 3968, "0x120": 0}


def test_whatif_names_the_instructions_that_a_buffer_splits(trace_path, capsys):
    assert main(["whatif", str(trace_path), "--buffer", "4:4096", "--pad", "128:4"]) == 0
    assert (
        "pcs 0xb0 and 0x120 have lanes inside and outside the buffer, or below and above it."
        in capsys.readouterr().out
    )


def test_suggest_prints_the_index_expression_under_each_change(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--limit", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    swizzle = lines.index("1. XOR swizzle Swizzle<5,2,5> on byte offsets")
    assert lines[swizzle + 1 : swizzle + 5] == [
        "   excessive wavefronts 3968 -> 0, 0 extra bytes",
        "   index i of 4-byte elements: i ^ ((i >> 5) & 0x1f)",
        "   __shared__ T tile[32][32];  // 32 rows cover this 4096-byte buffer; "
        "a larger array keeps its rows",
        "   tile[r][c ^ (r & 0x1f)]",
    ]
    assert any(line.startswith("   __shared__ T tile[32][32 + 1];") for line in lines)


def test_suggest_prints_the_code_for_the_element_size_it_is_given(tmp_path, capsys):
    path = tmp_path / "matmul_tile.npz"
    demos.matmul_tile_trace().save(path)
    assert main(["suggest", str(path), "--limit", "1", "--element", "2"]) == 0
    out = capsys.readouterr().out
    assert "code for 2-byte elements, T such as __half" in out
    assert "   index i of 2-byte elements: i ^ ((i >> 3) & 0x38)" in out


def test_suggest_of_a_recording_picks_the_worst_line_that_a_layout_can_fix(recording, capsys):
    assert main(["suggest", str(recording), "--limit", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"picked pc 0x120 of {recording / 'trace-0.npz'} in transpose, ")
    assert lines[0].endswith("the line with the most excess wavefronts that a layout can remove")
    assert lines[1] == "fixes for the shared load at pc 0x120 of transpose, line 10"
    assert lines[3] == "buffer 0x0+4096, the accesses of pc 0x120"


def test_suggest_json_of_a_recording_names_the_picked_trace(recording, capsys):
    assert main(["suggest", str(recording), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["picked"]["trace"] == str(recording / "trace-0.npz")
    assert data["picked"]["pc"] == "0x120"


def test_whatif_takes_the_buffer_of_a_pc_when_no_buffer_is_given(trace_path, capsys):
    assert main(["whatif", str(trace_path), "--pc", "0x120", "--pad", "128:4"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "pad each 128-byte row by 4 bytes, buffer 0x0+4096 grows by 128 bytes"


def test_whatif_of_a_recording_takes_the_worst_line_that_a_layout_can_fix(recording, capsys):
    assert main(["whatif", str(recording), "--swizzle", "5,2,5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"picked pc 0x120 of {recording / 'trace-0.npz'} in transpose, ")
    assert lines[1].endswith("buffer 0x0+4096 grows by 0 bytes")


def test_whatif_of_a_recording_takes_no_pc_or_buffer(recording, capsys):
    assert main(["whatif", str(recording), "--pc", "0x120", "--pad", "128:4"]) == 2
    assert "a recording folder takes no --pc or --buffer" in capsys.readouterr().err


def test_suggest_names_the_element_type_of_a_fix_that_splits_the_most_used_wide_accesses(
    tmp_path, capsys, vector_filled_transpose
):
    # Each 16-byte store runs five times, which makes 16 bytes the width of the most rows.
    trace = vector_filled_transpose
    stores = np.flatnonzero(trace.width == 16).tolist()
    rows = [trace.access(row) for row in [*stores * 4, *range(len(trace))]]
    path = tmp_path / "vector_transpose.npz"
    Trace.from_accesses(rows, trace.metadata).save(path)
    assert main(["suggest", str(path), "--limit", "1", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["element_bytes"] == 16
    assert data["changes"][0]["element_bytes"] == 4
    assert main(["suggest", str(path), "--limit", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "code for 16-byte elements, T such as float4; --element picks another size" in lines
    code = lines.index("   // T is a 4-byte type, such as float.")
    assert lines[code + 1].startswith("   __shared__ T tile[32][32];")


def test_suggest_names_the_buffer_up_to_the_next_access_when_a_short_tail_is_untouched(
    tmp_path, capsys
):
    # half[2][16][136] at 0x500: no access touches the 16 pad bytes that end its last row,
    # and the next array starts right after them.
    pads = [
        Access(
            0x10, Space.SHARED, Kind.STORE, 4, tuple(0x500 + 272 * row + 4 * lane for lane in LANES)
        )
        for row in range(32)
    ]
    reads = [
        Access(
            0x20, Space.SHARED, Kind.LOAD, 4, tuple(0x500 + 272 * lane + 4 * c for lane in LANES)
        )
        for c in range(64)
    ]
    neighbor = Access(0x30, Space.SHARED, Kind.LOAD, 4, tuple(0x2700 + 4 * lane for lane in LANES))
    path = tmp_path / "padded_rows.npz"
    Trace.from_accesses([*pads, *reads, neighbor]).save(path)
    assert main(["suggest", str(path), "--pc", "0x20"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "buffer 0x500+8688, the accesses of pc 0x20" in lines
    assert (
        "No access touches the 16 bytes between this buffer and the next shared access; if the "
        "array takes them, suggest --buffer 0x500+8704 searches it whole."
    ) in lines


def test_suggest_of_a_trace_names_the_worse_line_whose_conflicts_follow_the_input(capsys):
    folder = SOURCE / "lanescope" / "recordings"
    assert main(["suggest", str(folder / "nvforest_infer.npz"), "--limit", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("fixes for the shared load at pc 0x17b0 of infer_kernel<")
    assert (
        "pc 0xbe0 at line 145 has more excess wavefronts, 11,196, which follow the input values; "
        "suggest --pc 0xbe0 ranks the changes on its recorded values."
    ) in lines


def test_suggest_of_a_trace_without_bank_conflicts_says_so_and_lists_no_fix(tmp_path, capsys):
    path = tmp_path / "copy.npz"
    rows = tuple(4 * lane for lane in range(WARP_SIZE))
    accesses = [
        Access(pc, Space.SHARED, kind, 4, rows)
        for pc, kind in ((0x10, Kind.STORE), (0x20, Kind.LOAD))
    ]
    Trace.from_accesses(accesses, {"kernel": "copy_rows"}).save(path)
    assert main(["suggest", str(path)]) == 0
    out = capsys.readouterr().out
    assert "fixes for" not in out
    assert out.splitlines() == [
        "copy_rows has no bank conflicts: its 2 shared-memory passes are the fewest its accesses "
        "need, and no layout change lowers them"
    ]


def test_suggest_says_that_the_compiler_can_split_the_wide_accesses_of_narrow_elements(
    vector_row_sums, tmp_path, capsys
):
    path = tmp_path / "rows.npz"
    vector_row_sums.save(path)
    note = (
        "The compiler can split the 16-byte accesses of pc 0x20 under the code of a swizzle or "
        "a column layout for narrower elements, which then removes less than predicted. "
        "--element 16 prints code that keeps them whole."
    )
    assert main(["suggest", str(path)]) == 0
    assert note in capsys.readouterr().out.splitlines()
    assert main(["suggest", str(path), "--element", "16"]) == 0
    assert "The compiler can split" not in capsys.readouterr().out


def test_suggest_says_that_its_counts_take_in_the_arrays_above_the_buffer(
    tile_with_a_copy_above, trace_path, tmp_path, capsys
):
    path = tmp_path / "copy.npz"
    tile_with_a_copy_above().save(path)
    note = (
        "These counts take in the accesses of the shared arrays above the buffer, since a "
        "padding moves them."
    )
    assert main(["suggest", str(path), "--buffer", "1024:4608"]) == 0
    assert note in capsys.readouterr().out.splitlines()
    assert main(["suggest", str(trace_path)]) == 0
    assert note not in capsys.readouterr().out


def test_suggest_of_a_buffer_that_no_change_fits_says_so(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--buffer", "0x400:4097"]) == 0
    out = capsys.readouterr().out
    assert (
        "no padding, swizzle, column layout, or packing of rows fits a buffer of 4,097 bytes" in out
    )


def test_a_buffer_of_one_number_names_both_forms_that_it_takes(trace_path, capsys):
    with pytest.raises(SystemExit):
        main(["suggest", str(trace_path), "--buffer", "12"])
    assert "expected START:SIZE or START+SIZE, such as 0x0+4096" in capsys.readouterr().err


def test_suggest_of_a_folder_without_traces_says_so(tmp_path, capsys):
    assert main(["suggest", str(tmp_path)]) == 2
    assert f"found no trace files in {tmp_path}" in capsys.readouterr().err


def test_suggest_of_a_recording_whose_conflicts_follow_the_input_says_no_layout_fixes_them(
    tmp_path, capsys
):
    demos.histogram_trace().save(tmp_path / "trace-0.npz")
    assert main(["suggest", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "has bank conflicts that a layout can remove" in err
    assert (
        "Its conflicts follow the values that the kernels read. lanescope suggest "
        f"{tmp_path / 'trace-0.npz'} --pc 0x170 ranks the changes on the recorded values."
    ) in err


def test_suggest_of_a_recording_without_conflicts_says_so_and_ends_well(tmp_path, capsys):
    row = [Access(0x20, Space.SHARED, Kind.LOAD, 4, tuple(range(0, 128, 4)))]
    Trace.from_accesses(row, {"kernel": "read_row"}).save(tmp_path / "trace-0.npz")
    assert main(["suggest", str(tmp_path)]) == 0
    assert f"no kernel of {tmp_path} has bank conflicts" in capsys.readouterr().out
    assert main(["suggest", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "picked": None,
        "changes": [],
        "note": f"no kernel of {tmp_path} has bank conflicts",
    }
    whatif = ["whatif", str(tmp_path), "--pad", "128:4"]
    assert main(whatif) == 2
    assert "has bank conflicts" in capsys.readouterr().err


def test_suggest_of_a_recording_takes_no_pc(recording, capsys):
    assert main(["suggest", str(recording), "--pc", "0x120"]) == 2
    assert "a recording folder takes no --pc or --buffer" in capsys.readouterr().err


def test_summary_counts_a_trace_once_when_two_paths_name_it(recording, capsys):
    paths = [str(recording), f"{recording}/", str(recording / "trace-0.npz")]
    assert main(["summary", *paths]) == 0
    captured = capsys.readouterr()
    assert f"{recording}: 3 launches of 2 kernels" in captured.out
    assert "lanescope: 4 trace files were given twice and count once." in captured.err


def test_summary_of_files_without_any_trace_fails_and_names_each_reason(tmp_path, capsys):
    broken = tmp_path / "trace-0.npz"
    broken.write_bytes(b"not a trace")
    assert main(["summary", str(broken)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"lanescope: found no readable trace: {broken} is no ")


def test_summary_skips_files_without_a_trace_and_names_them(recording, capsys):
    (recording / "notes.npz").write_bytes(b"not a trace")
    assert main(["summary", str(recording)]) == 0
    err = capsys.readouterr().err
    assert f"skipped 1 file without a trace: {recording / 'notes.npz'} is no " in err


def test_summary_sorted_by_time_without_times_keeps_the_extra_order_and_says_why(recording, capsys):
    assert main(["summary", str(recording), "--sort", "time"]) == 0
    captured = capsys.readouterr()
    assert "Kernels by extra passes" in captured.out
    assert captured.out.rstrip().endswith(
        f"Kernel times: lanescope time {recording} -- ./my_app times each kernel of the program "
        "without the recorder, and lanescope summary then gives the time of each."
    )
    assert (
        "lanescope: no kernel times to sort by, therefore the kernels keep the order of extra "
        "passes." in captured.err
    )


def test_summary_and_compare_refuse_markdown_together_with_json(recording, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["summary", str(recording), "--json", "--markdown"])
    assert stopped.value.code == 2
    with pytest.raises(SystemExit):
        main(["compare", str(recording), str(recording), "--json", "--markdown"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_output_into_a_closed_pipe_ends_quietly(recording):
    env = dict(os.environ, PYTHONPATH=str(SOURCE))
    process = subprocess.Popen(
        [sys.executable, "-m", "lanescope", "summary", str(recording), "--json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert process.stdout is not None and process.stderr is not None
    process.stdout.close()
    err = process.stderr.read()
    assert process.wait(timeout=60) == 141
    assert err == b""


@pytest.mark.parametrize("command", ["explain", "lanes", "report"])
def test_a_trace_command_given_a_recording_folder_takes_its_worst_trace(
    recording, tmp_path, capsys, command
):
    out = ["-o", str(tmp_path / "pages" / "report.html")] if command == "report" else []
    assert main([command, str(recording), *out]) == 0
    captured = capsys.readouterr()
    at_pc = ", at pc 0x120" if command == "lanes" else ""
    assert (
        f"lanescope: {command} shows {recording / 'trace-0.npz'}, the trace of the worst line "
        f"in {recording}{at_pc}." in captured.err
    )
    if command == "explain":
        assert captured.out.startswith("kernel transpose")
    if command == "lanes":
        assert captured.out.startswith("pc 0x0120")
    if command == "report":
        assert (tmp_path / "pages" / "report.html").is_file()


def test_lanes_without_a_pc_shows_the_worst_instruction_of_a_trace(trace_path, capsys):
    assert main(["lanes", str(trace_path)]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("pc 0x0120")
    assert "lanescope: lanes shows pc 0x120, the worst instruction of the trace." in captured.err


def test_a_trace_command_names_the_next_step_for_a_missing_path_or_an_empty_folder(
    tmp_path, capsys
):
    empty = tmp_path / "empty"
    empty.mkdir()
    for command, *more in (
        ("explain",),
        ("lanes",),
        ("report", "-o", "r.html"),
        ("summary",),
        ("suggest",),
        ("whatif", "--pad", "128:4"),
        ("compare", str(empty)),
    ):
        assert main([command, str(tmp_path / "missing"), *more]) == 2
        assert (
            f"lanescope: no such file or folder: {tmp_path / 'missing'}. lanescope record --out "
            "FOLDER -- ./my_app records a program, and lanescope demo writes a trace to try."
        ) in capsys.readouterr().err, command
        assert main([command, str(empty), *more]) == 2
        assert (
            f"lanescope: found no trace files in {empty}. lanescope record --out {empty} "
            "-- ./my_app records a program into it."
        ) in capsys.readouterr().err, command


def test_suggest_of_a_folder_without_any_readable_trace_gives_the_reason(tmp_path, capsys):
    broken = tmp_path / "trace-0.npz"
    broken.write_bytes(b"no zip file")
    for command in (["suggest"], ["whatif", "--pad", "128:4"]):
        assert main([*command, str(tmp_path)]) == 2
        err = capsys.readouterr().err
        assert f"found no readable trace: {broken} is no .npz trace file" in err


@pytest.mark.parametrize(
    ("command", "texts"),
    [
        ("demo", ["trace file to write, transpose.npz by default"]),
        ("import", ["folder of a recording"]),
        ("record", ["FIRST:COUNT of the CTAs to record, 0:64 by default"]),
        ("summary", ["most kernels and lines to list, 10 by default"]),
    ],
)
def test_help_says_what_each_argument_takes_and_its_default(command, texts, capsys):
    with pytest.raises(SystemExit):
        main([command, "--help"])
    shown = " ".join(capsys.readouterr().out.split())
    assert all(text in shown for text in texts)


def test_version_flag_prints_the_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"lanescope {lanescope.__version__}\n"


def test_lanescope_without_a_command_prints_the_help(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: lanescope")
    assert "explain" in out and "summary" in out


def test_lanes_explains_the_letters_and_lines_of_its_grid_under_it(trace_path, capsys):
    assert main(["lanes", str(trace_path), "--pc", "0x120"]) == 0
    out = capsys.readouterr().out
    grid, legend = out.split("\nkey:\n")
    assert "words   " in grid
    for term in ("A, B, ...", "words", "phase", "worst bank"):
        assert f"\n  {term}" in f"\n{legend}"


def two_patterns_trace(path):
    clean = Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(4 * lane for lane in range(WARP_SIZE)))
    column = Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(32)))
    Trace.from_accesses([clean, clean, column], {"kernel": "two"}).save(path)
    return path


def test_lanes_rows_lists_the_rows_of_an_instruction_worst_first(tmp_path, capsys):
    path = two_patterns_trace(tmp_path / "two.npz")
    assert main(["lanes", str(path), "--pc", "0x10", "--rows"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "pc 0x10, shared load: 3 rows in 2 patterns, worst first"
    rows = [line.split() for line in lines[2:4]]
    assert [(row[0], row[-2], row[-1]) for row in rows] == [("2", "31", "1"), ("0", "0", "2")]
    assert lines[-1] == f"lanescope lanes {path} --pc 0x10 --row ROW shows one of them."


def test_lanes_names_the_instructions_of_the_trace_for_an_unknown_pc(trace_path, capsys):
    assert main(["lanes", str(trace_path), "--pc", "0x999"]) == 2
    err = capsys.readouterr().err
    assert "the trace has no memory access at pc 0x999." in err
    assert "Its memory instructions are at 0x120, " in err


def test_lanes_names_the_rows_of_the_pc_for_a_row_of_another_pc(tmp_path, capsys):
    path = two_patterns_trace(tmp_path / "two.npz")
    other = Access(0x20, Space.SHARED, Kind.LOAD, 4, tuple(4 * lane for lane in range(32)))
    trace = Trace.load(path)
    accesses = [other, *(trace.access(row) for row in range(len(trace)))]
    Trace.from_accesses(accesses).save(path)
    assert main(["lanes", str(path), "--pc", "0x10", "--row", "0"]) == 2
    err = capsys.readouterr().err
    assert "row 0 is no access of pc 0x10. Its 3 rows include 1, 2, and 3." in err
    assert "--pc 0x10 --rows lists them by their excess." in err


def test_suggest_names_the_shared_instructions_for_an_unknown_pc(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--pc", "0x999"]) == 2
    err = capsys.readouterr().err
    assert "the trace has no shared access at pc 0x999. Its shared instructions are at" in err
    assert "0x120" in err


@pytest.mark.parametrize("command", [["whatif", "--pad", "128:4"], ["suggest"]])
def test_buffer_option_takes_the_form_that_suggest_prints(trace_path, capsys, command):
    name, *rest = command
    assert main([name, str(trace_path), "--buffer", "0x0+4096", *rest, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["instructions" if name == "whatif" else "buffer"]


def test_explain_warns_about_the_accesses_that_a_full_record_buffer_left_out(tmp_path, capsys):
    path = tmp_path / "full.npz"
    trace = demos.transpose_trace()
    Trace.from_accesses(
        [trace.access(row) for row in range(len(trace))], trace.metadata | {"dropped": 250880}
    ).save(path)
    assert main(["explain", str(path)]) == 0
    err = capsys.readouterr().err
    assert "left out 250,880 accesses" in err
    assert "--capacity" in err


def test_explain_advises_no_larger_capacity_for_a_kernel_of_a_full_graph_buffer(tmp_path, capsys):
    path = tmp_path / "crowded.npz"
    trace = demos.transpose_trace()
    lossy = {"records": len(trace), "dropped": 40, "capacity": 262_144}
    dataclasses.replace(trace, metadata=trace.metadata | lossy).save(path)
    assert main(["explain", str(path)]) == 0
    err = capsys.readouterr().err
    assert "left out 40 accesses" in err and "Record again with --kernel or" in err
    assert "--capacity" not in err


def test_explain_counts_one_access_that_a_full_record_buffer_left_out_in_the_singular(
    tmp_path, capsys
):
    path = tmp_path / "full.npz"
    trace = demos.transpose_trace()
    Trace.from_accesses(
        [trace.access(row) for row in range(len(trace))], trace.metadata | {"dropped": 1}
    ).save(path)
    assert main(["explain", str(path)]) == 0
    assert "left out 1 access, therefore" in capsys.readouterr().err


def test_summary_full_names_shows_the_template_arguments_of_each_kernel(tmp_path, capsys):
    names = [
        "void cutlass::Kernel<cutlass_tensorop_f16_s16816fprop_optimized_f16_64x64_32x10_nhwc>"
        "(Params)",
        "void cutlass::Kernel2<cutlass_tensorop_f16_s16816fprop_analytic_f16_128x64_64x3_nhwc>"
        "(Params)",
    ]
    for index, name in enumerate(names):
        trace = demos.transpose_trace()
        trace = Trace.from_accesses(
            [trace.access(row) for row in range(len(trace))], {"kernel": name}
        )
        trace.save(tmp_path / f"trace-{index}.npz")
    assert main(["summary", str(tmp_path)]) == 0
    assert "fprop_optimized" not in capsys.readouterr().out
    assert main(["summary", str(tmp_path), "--full-names"]) == 0
    out = capsys.readouterr().out
    assert "cutlass_tensorop_f16_s16816fprop_optimized_f16_64x64_32x10_nhwc" in out
    assert "cutlass_tensorop_f16_s16816fprop_analytic_f16_128x64_64x3_nhwc" in out


def test_summary_names_the_limit_that_lists_the_lines_it_leaves_out(recording, capsys):
    assert main(["summary", str(recording), "--limit", "1"]) == 0
    out = capsys.readouterr().out
    found = re.search(r"and (\d+) more lines? \(--limit (\d+) lists them\)", out)
    assert found is not None
    assert int(found.group(2)) == 1 + int(found.group(1))


def test_validate_says_each_stage_and_ends_with_its_verdict_and_report(
    tmp_path, monkeypatch, capsys
):
    def fake_check(out, arch, random_count, seed, progress):
        for stage in ("recording", "nsight", "comparing"):
            progress(stage)
        rows = [{"matches": True}, {"matches": True}, {"matches": False}]
        (out / "validation.json").write_text(json.dumps({"rows": rows}))
        report = out / "validation.md"
        report.write_text("# LaneScope validation\n\n| table |\n")
        return report

    monkeypatch.setattr(nsight_check, "validate_against_nsight", fake_check)
    assert main(["validate", "--out", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [
        f"lanescope: {stage}" for stage in nsight_check.STAGES.values()
    ]
    lines = captured.out.splitlines()
    assert lines[-2:] == [
        "LaneScope matches Nsight Compute in 2 of 3 instruction counts.",
        f"wrote {tmp_path / 'validation.md'}",
    ]
    assert "| table |" in lines


def test_bench_build_takes_the_local_gpu_and_writes_the_cubin_that_run_and_time_find(
    tmp_path, monkeypatch, capsys
):
    class LocalGpu:
        def arch(self):
            return "sm_120"

        def close(self):
            pass

    built = []
    monkeypatch.setattr(calibration_bench, "Driver", LocalGpu)
    monkeypatch.setattr(
        calibration_bench.calibration,
        "compile_kernels",
        lambda arch, source_path: built.append(arch) or b"\x7fELF",
    )
    monkeypatch.chdir(tmp_path)
    assert main(["bench", "build"]) == 0
    assert built == ["sm_120"]
    assert (tmp_path / "bench.cubin").read_bytes() == b"\x7fELF"
    ran = []
    monkeypatch.setattr(
        calibration_bench.calibration, "run_calibration", lambda cubin, *rest: ran.append(cubin)
    )
    assert main(["bench", "run"]) == 0
    assert ran == [calibration_bench.DEFAULT_CUBIN]


def test_bench_run_without_a_cubin_names_the_step_that_builds_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["bench", "time"]) == 2
    assert "lanescope bench build writes it" in capsys.readouterr().err


def test_gui_on_a_port_in_use_names_the_port_option(tmp_path, capsys):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert main(["gui", str(tmp_path), "--port", str(port)]) == 2
    err = capsys.readouterr().err
    assert f"port {port} is in use" in err
    assert "--port" in err.split("in use")[1]


def test_gui_says_how_to_open_its_page_and_warns_about_a_folder_without_traces(
    tmp_path, monkeypatch, capsys
):
    def stop(self, poll_interval=0.5):
        raise KeyboardInterrupt

    monkeypatch.setattr(gui.GuiServer, "serve_forever", stop)
    assert main(["gui", str(tmp_path), "--port", "0"]) == 0
    captured = capsys.readouterr()
    assert "Open this address in a browser, or start lanescope gui with --open" in captured.out
    assert f"found no trace files in {tmp_path}" in captured.err


def test_suggest_prints_a_launch_line_under_the_code_of_each_fix(
    tmp_path, capsys, crowded_transpose
):
    path = tmp_path / "crowded.npz"
    crowded_transpose.save(path)
    assert main(["suggest", str(path), "--limit", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    padding = lines.index("2. pad each 128-byte row by 4 bytes")
    assert lines[padding + 4] == (
        "   launch: Shared memory per block grows from at least 16,000 to at least 16,128 "
        "bytes; the SM holds at most 5 blocks in place of 6."
    )
    assert lines[padding - 1] == ""
    assert not any("A recording made with this version" in line for line in lines)


def test_suggest_says_that_its_launch_lines_assume_the_recorded_registers(
    tmp_path, capsys, crowded_transpose
):
    path = tmp_path / "crowded.npz"
    crowded_transpose.save(path)
    assert main(["suggest", str(path), "--limit", "2"]) == 0
    assert (
        "The launch lines assume the 32 registers per thread of the recorded kernel; a fix can "
        "change that count, which a recording of the fixed kernel shows."
    ) in capsys.readouterr().out.splitlines()


def test_suggest_in_a_timed_recording_gives_the_launch_lines_without_bounds(
    tmp_path, capsys, crowded_transpose, timed
):
    crowded_transpose.save(tmp_path / "trace-0.npz")
    timed(tmp_path, "transpose")
    assert main(["suggest", str(tmp_path / "trace-0.npz"), "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert (
        "   launch: Shared memory per block grows from 16,000 to 16,128 bytes; the SM holds "
        "5 blocks in place of 6."
    ) in out.splitlines()
    assert "at least" not in out and "lanescope time" not in out


def test_suggest_without_kernel_times_says_once_that_lanescope_time_makes_the_launch_exact(
    tmp_path, capsys, rtx_5070_launch
):
    trace = rtx_5070_launch(demos.transpose_trace(), 16_000)
    trace.metadata["max_dynamic_shared_bytes"] = 1024
    trace.save(tmp_path / "trace-0.npz")
    (tmp_path / "run.json").write_text(json.dumps({"format": 1, "command": ["./app"], "cwd": "."}))
    assert main(["suggest", str(tmp_path / "trace-0.npz"), "--limit", "3"]) == 0
    out = capsys.readouterr().out
    assert out.count("lanescope time") == 1
    assert out.splitlines()[-1] == (
        "The shared memory per block in the launch lines is a lower bound, since a kernel can "
        f"have dynamic shared memory that its trace does not show. lanescope time {tmp_path} "
        "measures it and makes these lines exact."
    )


def test_whatif_and_explain_in_a_timed_recording_give_the_exact_launch(
    tmp_path, capsys, crowded_transpose, timed
):
    path = tmp_path / "trace-0.npz"
    crowded_transpose.save(path)
    timed(tmp_path, "transpose")
    assert main(["whatif", str(path), "--buffer", "0:4096", "--pad", "128:4"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        "launch: Shared memory per block grows from 16,000 to 16,128 bytes; the SM holds "
        "5 blocks in place of 6."
    )
    assert main(["explain", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[1] == (
        "launch: 256 threads and 16,000 bytes of shared memory per block; the SM holds 6 blocks, "
        "set by shared memory and the thread limit."
    )


def test_suggest_without_device_facts_closes_with_a_line_on_the_launch(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--limit", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == (
        "A recording made with this version of LaneScope also shows what each fix costs at "
        "launch, such as fewer blocks per SM."
    )
    assert not any("launch:" in line for line in lines)


def test_suggest_same_launch_says_how_many_fixes_it_left_out(tmp_path, capsys, crowded_transpose):
    path = tmp_path / "crowded.npz"
    crowded_transpose.save(path)
    assert main(["suggest", str(path), "--same-launch", "--limit", "50"]) == 0
    out = capsys.readouterr().out
    assert "pad each" not in out
    assert "--same-launch left out 8 fixes that lower the blocks per SM or pass the" in out


def test_suggest_same_launch_of_a_trace_without_device_facts_says_what_it_needs(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--same-launch"]) == 2
    assert "--same-launch needs the block size and the device facts" in capsys.readouterr().err


def test_whatif_prints_what_the_change_does_to_the_launch(tmp_path, capsys, crowded_transpose):
    path = tmp_path / "crowded.npz"
    crowded_transpose.save(path)
    assert main(["whatif", str(path), "--buffer", "0:4096", "--pad", "128:4"]) == 0
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("launch: Shared memory per block grows from at least 16,000")


def test_explain_prints_the_launch_of_the_trace(tmp_path, capsys, crowded_transpose):
    path = tmp_path / "crowded.npz"
    crowded_transpose.save(path)
    assert main(["explain", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[1] == (
        "launch: 256 threads and at least 16,000 bytes of shared memory per block; the SM "
        "holds at most 6 blocks, set by shared memory and the thread limit."
    )


def test_suggest_opens_with_a_header_and_numbers_its_fixes(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--limit", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:5] == [
        "fixes for the shared load at pc 0x120 of transpose, line 10",
        "    out[(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];",
        "buffer 0x0+4096, the accesses of pc 0x120",
        "code for 4-byte elements, T such as float; --element picks another size",
        "",
    ]
    assert lines[5] == "1. XOR swizzle Swizzle<5,2,5> on byte offsets"
    assert lines[lines.index("2. pad each 128-byte row by 4 bytes") - 1] == ""


def test_suggest_puts_the_notes_after_the_fixes(tmp_path, capsys):
    path = tmp_path / "matmul_tile.npz"
    demos.matmul_tile_trace().save(path)
    assert main(["suggest", str(path), "--limit", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    passed = next(i for i, line in enumerate(lines) if line.startswith("buffer 0x0+6144 of pc"))
    assert passed > lines.index("1. XOR swizzle Swizzle<3,4,3> on byte offsets")


def test_suggest_says_first_that_no_layout_removes_conflicts_that_follow_the_input(
    tmp_path, capsys
):
    keys = np.random.default_rng(7).integers(0, 1024, (16, 8, WARP_SIZE))
    scatter = [
        Access(
            0x150,
            Space.SHARED,
            Kind.STORE,
            4,
            tuple(4 * int(k) for k in keys[cta, warp]),
            cta,
            warp,
        )
        for cta in range(16)
        for warp in range(8)
    ]
    transpose = demos.transpose_trace()
    accesses = [*(transpose.access(row) for row in range(len(transpose))), *scatter]
    path = tmp_path / "scatter.npz"
    Trace.from_accesses(accesses, {"arch": "sm_89"}).save(path)
    assert main(["suggest", str(path), "--buffer", "0+4096", "--limit", "1"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith(
        "No layout change removes these conflicts, since they follow the values that the "
        "kernel reads: the change that lowers them most, of the 407 tried, removes "
    )


def test_suggest_says_no_layout_helps_only_when_no_change_removes_a_tenth(
    tmp_path, capsys, value_driven
):
    path = tmp_path / "gather.npz"
    value_driven().save(path)
    assert main(["suggest", str(path), "--buffer", "0x400+8064"]) == 0
    out = capsys.readouterr().out
    assert "No layout change removes" not in out
    assert not re.search(r"-\d+(\.\d+)?%", out)
    assert (
        "the ranking leaves out pc 0x110, whose conflicts follow the input values: "
        "163 excess wavefronts, which the first fix raises to 244" in out
    )
    assert "suggest --pc 0x110 ranks the changes by them" in out


def test_suggest_ranks_the_changes_of_a_tree_walk_on_its_recorded_values(
    tmp_path, capsys, tree_reads
):
    path = tmp_path / "trees.npz"
    tree_reads.save(path)
    assert main(["suggest", str(path), "--pc", "0x100"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    first = next(index for index, line in enumerate(lines) if line.startswith("1. "))
    assert "on the recorded input, lower in 16 of 16 warps, " in lines[first + 1]
    assert "No layout" not in out
    assert "may help less on other inputs" in out


def test_suggest_json_keeps_every_key_and_adds_the_launch(trace_path, capsys):
    assert main(["suggest", str(trace_path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    kept = {
        "buffer", "inferred", "passed_over", "data_dependent", "ranks_dependent",
        "dependent_instructions", "split_pcs", "found", "tried", "removed", "note",
        "element_bytes", "changes",
    }  # fmt: skip
    assert kept | {"launch", "launch_left_out", "kernel", "name", "full_name"} <= set(data)
    assert {"change", "params", "excessive_before", "excessive_after", "wavefronts_before",
            "wavefronts_after", "excessive_sectors_before", "excessive_sectors_after",
            "extra_bytes", "forms", "launch"} <= set(data["changes"][0])  # fmt: skip


def test_explain_marks_estimated_counts_with_one_footnote_per_kind(
    tmp_path, capsys, zero_fill_copy
):
    path = tmp_path / "copy.npz"
    zero_fill_copy.save(path)
    assert main(["explain", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert next(
        line for line in lines if line.startswith("0x0040  ") and "shared" in line
    ).endswith(" +")
    assert lines[-1].startswith("+ Estimated: some lanes of a cp.async copy here fill zeros")
    assert not any(line.startswith("~ ") for line in lines)


def test_summary_marks_lines_counted_without_the_listing(tmp_path, capsys, unlisted_transpose):
    unlisted_transpose.save(tmp_path / "trace-0.npz")
    assert main(["summary", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "line 10 load ~" in out
    assert "~ Estimated: LaneScope could not read the machine code of the kernel" in out


def test_summary_markdown_escapes_the_marks_of_estimated_lines(
    tmp_path, capsys, unlisted_transpose
):
    unlisted_transpose.save(tmp_path / "trace-0.npz")
    assert main(["summary", str(tmp_path), "--markdown"]) == 0
    assert "\n\n\\~ Estimated: LaneScope could not read" in capsys.readouterr().out


def test_whatif_without_device_facts_prints_no_launch_line(trace_path, capsys):
    assert main(["whatif", str(trace_path), "--buffer", "0:4096", "--pad", "128:4"]) == 0
    assert "launch" not in capsys.readouterr().out


@pytest.mark.parametrize(("arch", "noted"), [("sm_89", False), ("sm_90", True), ("sm_120", True)])
def test_summary_says_that_distributed_shared_memory_and_tma_go_unrecorded_where_the_gpu_has_them(
    tmp_path, capsys, arch, noted
):
    trace = demos.transpose_trace()
    trace = dataclasses.replace(trace, metadata=trace.metadata | {"arch": arch})
    trace.save(tmp_path / "trace-0.npz")
    assert main(["summary", str(tmp_path)]) == 0
    notes = [
        line
        for line in capsys.readouterr().err.splitlines()
        if "distributed shared memory" in line and "TMA" in line
    ]
    assert len(notes) == int(noted)


def test_validate_verdict_leaves_out_the_timing_dependent_counts(tmp_path):
    rows = [{"matches": True}, {"matches": False}, {"matches": False, "timing_dependent": True}]
    (tmp_path / "validation.json").write_text(json.dumps({"rows": rows}))
    assert nsight_check._verdict(tmp_path / "validation.json") == (
        "LaneScope matches Nsight Compute in 1 of 2 instruction counts."
    )


def test_suggest_and_whatif_name_the_line_that_keeps_its_storage_order(
    tmp_path, capsys, coarse_bin_mask
):
    path = tmp_path / "mask.npz"
    coarse_bin_mask.save(path)
    note = "Line 29 of bitmask.cuh (pcs 0x930 and 0x1110) keeps its index and clears the buffer"
    assert main(["suggest", str(path), "--pc", "0x5920"]) == 0
    fix = capsys.readouterr().out.split("store the 256 rows of 64 bytes by columns")[1]
    assert "excessive wavefronts 3840 -> 0" in fix.split("\n\n")[0]
    assert note in fix.split("\n\n")[0]
    command = ["whatif", str(path), "--pc", "0x5920", "--columns", "64:4", "--json"]
    assert main([*command, "--keep-order", "0x930", "0x1110"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert sum(item["after"]["excessive"] for item in data["instructions"]) == 0
    assert main([*command[:-1], "--keep-order", "0x930", "0x1110"]) == 0
    assert note in capsys.readouterr().out
    assert main(command) == 0
    data = json.loads(capsys.readouterr().out)
    assert sum(item["after"]["excessive"] for item in data["instructions"]) == 19200


def test_whatif_packs_the_rows_of_a_buffer_with_an_xor_per_line(tmp_path, capsys):
    path = tmp_path / "exchange.npz"
    lane_exchange(3, 0b10110).save(path)
    assert main(["suggest", str(path), "--pc", "0x20", "--json"]) == 0
    params = json.loads(capsys.readouterr().out)["changes"][0]["params"]
    masks = ",".join(map(str, params["masks"]))
    command = ["whatif", str(path), "--pc", "0x20", "--line-xor", f"36:4:8:columns:{masks}"]
    assert main([*command, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["params"] == params
    assert all(item["after"]["excessive"] == 0 for item in data["instructions"])


@pytest.mark.parametrize("text", ["36:4:8", "36:4:8:both:1", "36:4:8:rows:x", "a:4:8:rows:1"])
def test_whatif_names_the_form_of_an_xor_per_line(trace_path, text, capsys):
    with pytest.raises(SystemExit):
        main(["whatif", str(trace_path), "--buffer", "0:4096", "--line-xor", text])
    assert "expected ROW_BYTES:ELEMENT_BYTES:COLUMNS:ORDER:MASKS" in capsys.readouterr().err
