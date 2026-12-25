import ctypes
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from conftest import has_gpu

from lanescope.cuda import nvrtc, toolchain
from lanescope.cuda.driver import Driver
from lanescope.model import counters
from lanescope.recorder import capture
from lanescope.recorder.build import RECORDER_DIR, RecorderBuild, build_recorder
from lanescope.trace import WARP_SIZE, Kind, Space, Trace

BASE_PC = 0x7F00_0000_1000
# A library that writes its name to loaded.txt in LANESCOPE_OUT when the loader maps it.
PROBE_LIBRARY = r"""
#include <cstdio>
#include <cstdlib>
#include <string>

__attribute__((constructor)) static void mark_loaded() {
    if (const char* out = std::getenv("LANESCOPE_OUT")) {
        if (FILE* file = std::fopen((std::string(out) + "/loaded.txt").c_str(), "a")) {
            std::fputs(NAME "\n", file);
            std::fclose(file);
        }
    }
}
"""
needs_compiler = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ is needed")


def write_launch(folder, index, rows, **info):
    records = np.zeros(len(rows), dtype=capture.RECORD_DTYPE)
    for record, row in zip(records, rows, strict=True):
        for key, value in row.items():
            record[key] = value
    (folder / f"launch-{index}.bin").write_bytes(records.tobytes())
    description = {
        "format": 1,
        "kernel": "k",
        "launch": index,
        "function_pc": BASE_PC,
        "arch": "sm_89",
        "grid": [1, 1, 1],
        "block": [32, 1, 1],
        "records": len(rows),
        "dropped": 0,
        "record_bytes": 280,
    }
    description.update(info)
    (folder / f"launch-{index}.json").write_text(json.dumps(description))
    return folder / f"launch-{index}.json"


def row(pc_offset, addresses, width=4, space=Space.SHARED, kind: int = Kind.LOAD, mask=0xFFFFFFFF):
    return {
        "pc": BASE_PC + pc_offset,
        "addr": addresses,
        "width": width,
        "space": int(space),
        "kind": int(kind),
        "mask": mask,
    }


def test_record_layout_is_280_bytes():
    assert capture.RECORD_DTYPE.itemsize == 280


def test_import_turns_records_into_a_trace_with_kernel_relative_pcs(tmp_path):
    write_launch(tmp_path, 0, [row(0x120, [128 * lane for lane in range(WARP_SIZE)])])
    (path,) = capture.import_recording(tmp_path)
    trace = capture.Trace.load(path)
    assert int(trace.pc[0]) == 0x120
    assert trace.metadata["arch"] == "sm_89"
    (counter,) = counters.count_instructions(trace)
    assert (counter.achieved, counter.conflicts) == (32, 31)


def test_atomics_reach_the_trace_as_atomic_accesses(tmp_path):
    info = write_launch(
        tmp_path,
        0,
        [row(0x10, [4 * lane for lane in range(WARP_SIZE)]), row(0x20, [0] * WARP_SIZE, kind=2)],
    )
    trace = capture.to_trace(*capture.load_launch(info))
    assert [Kind(int(kind)) for kind in trace.kind] == [Kind.LOAD, Kind.ATOMIC]
    assert trace.metadata["skipped"] == 0


def test_a_load_whose_last_bytes_nobody_uses_keeps_its_whole_width(tmp_path):
    lanes = [16 * lane for lane in range(WARP_SIZE)]
    info = write_launch(
        tmp_path, 0, [row(0x10, lanes, width=12), row(0x20, lanes, width=12, space=Space.GLOBAL)]
    )
    trace = capture.to_trace(*capture.load_launch(info))
    assert trace.width.tolist() == [16, 16]
    assert trace.metadata["skipped"] == 0 and "skipped_widths" not in trace.metadata


def test_inactive_lanes_are_cleared(tmp_path):
    addresses = [4 * lane for lane in range(WARP_SIZE)]
    info = write_launch(tmp_path, 0, [row(0x10, addresses, mask=0x0000FFFF)])
    trace = capture.to_trace(*capture.load_launch(info))
    assert trace.lane_addresses(0)[16] is None
    assert int(trace.addr[0, 16]) == 0


def test_launch_files_are_sorted_by_launch_number(tmp_path):
    for index in (10, 2, 1):
        write_launch(tmp_path, index, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])])
    assert [path.stem for path in capture.launch_files(tmp_path)] == [
        "launch-1",
        "launch-2",
        "launch-10",
    ]


def test_import_skips_launch_files_whose_name_holds_no_launch_number(tmp_path):
    write_launch(tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])])
    for name in ("launch-x.json", "launch-1.orig.json"):
        (tmp_path / name).write_text("{}")
    assert [path.name for path in capture.launch_files(tmp_path)] == ["launch-0.json"]
    assert [path.name for path in capture.import_recording(tmp_path)] == ["trace-0.npz"]


def test_import_keeps_the_launch_order_of_many_launches(tmp_path):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    for index in range(12):
        write_launch(tmp_path, index, [row(0x10 * (index + 1), lanes)] * (index + 1))
    paths = capture.import_recording(tmp_path)
    assert [path.name for path in paths] == [f"trace-{index}.npz" for index in range(12)]
    for index, path in enumerate(paths):
        trace = Trace.load(path)
        assert len(trace) == index + 1
        assert set(trace.pc.tolist()) == {0x10 * (index + 1)}


def test_import_lists_only_the_kernels_that_ran_in_each_module(tmp_path, monkeypatch):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    for index, (module, kernel) in enumerate([(0, "a"), (0, "b"), (1, "c"), (0, "a")]):
        write_launch(tmp_path, index, [row(0x10, lanes)], module=module, kernel=kernel)
    for module in (0, 1):
        (tmp_path / f"module-{module}.cubin").write_bytes(b"cubin")
    listed = {}

    def listing(disassemblers, cubin, kernels=()):
        listed[cubin.name] = set(kernels)
        line = '\t//## File "/src/k.cu", line 3\n        /*0010*/ LDS R0, [R1] ;\n'
        return "".join(f".text.{name}:\n{line}" for name in kernels)

    monkeypatch.setattr(capture.line_info, "module_listing", listing)
    paths = capture.import_recording(tmp_path, [tmp_path / "nvdisasm"])
    assert listed == {"module-0.cubin": {"a", "b"}, "module-1.cubin": {"c"}}
    assert [Trace.load(path).metadata["lines"] for path in paths] == [{"0x10": 3}] * 4


def test_import_keeps_the_origin_of_an_inlined_access_with_its_header_line(tmp_path, monkeypatch):
    header = tmp_path / "block.cuh"
    header.write_text("// store\n  tile[i] = v;\n")
    write_launch(tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])], module=0)
    (tmp_path / "module-0.cubin").write_bytes(b"cubin")
    chain = f'\t//## File "{header}", line 2 inlined at "/src/k.cu", line 3\n'
    listing = f'.text.k:\n{chain}\t//## File "/src/k.cu", line 3\n        /*0010*/ STS [R1], R0 ;\n'
    monkeypatch.setattr(capture.line_info, "module_listing", lambda *_: listing)
    (path,) = capture.import_recording(tmp_path, [tmp_path / "nvdisasm"])
    trace = Trace.load(path)
    assert trace.metadata["lines"] == {"0x10": 3}
    assert trace.origin(0x10) == (str(header), 2, "tile[i] = v;")


def test_import_holds_few_records_at_once_and_a_large_launch_alone(tmp_path, monkeypatch):
    sizes = [1, 1, 9, 1, 1, 1, 1]
    for index, size in enumerate(sizes):
        write_launch(tmp_path, index, [row(0x10, [0] * WARP_SIZE)] * size)
    lock = threading.Lock()
    held: list[int] = []
    seen = []

    def slow_save(out_dir, launch, modules):
        size = sizes[launch[1]]
        with lock:
            held.append(size)
            seen.append(sorted(held))
        time.sleep(0.05)
        with lock:
            held.remove(size)
        return None, None, ""

    monkeypatch.setattr(capture.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(capture, "save_trace", slow_save)
    monkeypatch.setattr(capture, "IMPORT_BYTES", 3 * capture.RECORD_DTYPE.itemsize)
    capture.import_traces(tmp_path)
    assert len(seen) == len(sizes)
    assert [9] in seen and not any(9 in group for group in seen if len(group) > 1)
    assert max(len(group) for group in seen) == 3


def test_record_replaces_the_files_of_an_earlier_recording(tmp_path):
    for index in (0, 5):
        write_launch(tmp_path, index, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])])
    (tmp_path / "module-5.cubin").write_bytes(b"old module")
    capture.import_recording(tmp_path)
    (tmp_path / "notes.txt").write_text("keep")
    (tmp_path / "launch-1.orig.json").write_text("{}")
    # The run stands in for a recorder that writes the description of one launch.
    one_launch = (
        "import os, pathlib; "
        "pathlib.Path(os.environ['LANESCOPE_OUT'], 'launch-0.json').write_text('new')"
    )
    build = RecorderBuild(
        tmp_path / "build" / "lib.so", tmp_path / "build" / "patches.cubin", tmp_path / "libsan.so"
    )
    assert capture.record_command([sys.executable, "-c", one_launch], build, tmp_path) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "launch-0.json",
        "launch-1.orig.json",
        "notes.txt",
    ]
    assert (tmp_path / "launch-0.json").read_text() == "new"


def build_probe(source, library, name):
    library.parent.mkdir(parents=True, exist_ok=True)
    command = ["g++", "-shared", "-fPIC", f'-DNAME="{name}"', "-o", str(library), str(source)]
    subprocess.run(command, check=True)


@needs_compiler
def test_recorder_loads_from_folders_whose_paths_hold_spaces(tmp_path):
    source = tmp_path / "probe.cpp"
    source.write_text(PROBE_LIBRARY)
    library = tmp_path / "my project" / "build" / "liblanescope_recorder.so"
    sanitizer = tmp_path / "cache folder" / "libsanitizer-public.so"
    build_probe(source, library, "recorder")
    build_probe(source, sanitizer, "sanitizer")
    out = tmp_path / "my project" / "record"
    build = RecorderBuild(library, library.parent / "patches.cubin", sanitizer)
    assert capture.record_command([sys.executable, "-c", ""], build, out) == 0
    assert sorted((out / "loaded.txt").read_text().split()) == ["recorder", "sanitizer"]


@needs_compiler
def test_recorder_loads_into_a_child_whose_parent_replaces_the_library_path(tmp_path):
    source = tmp_path / "probe.cpp"
    source.write_text(PROBE_LIBRARY)
    library = tmp_path / "build" / "liblanescope_recorder.so"
    sanitizer = tmp_path / "sanitizer" / "libsanitizer-public.so"
    build_probe(source, library, "recorder")
    build_probe(source, sanitizer, "sanitizer")
    out = tmp_path / "record"
    build = RecorderBuild(library, library.parent / "patches.cubin", sanitizer)
    child = (
        "import os, subprocess, sys; subprocess.run([sys.executable, '-c', ''], "
        "env=dict(os.environ, LD_LIBRARY_PATH='/opt/none'), check=True)"
    )
    assert capture.record_command([sys.executable, "-c", child], build, out) == 0
    loaded = sorted((out / "loaded.txt").read_text().split())
    assert loaded == ["recorder", "recorder", "sanitizer", "sanitizer"]


@pytest.mark.parametrize("folder", ["a:b", "a;b"])
def test_environment_refuses_a_library_folder_that_the_search_path_would_split(tmp_path, folder):
    build = RecorderBuild(
        tmp_path / folder / "lib.so", tmp_path / "patches.cubin", tmp_path / "libsan.so"
    )
    with pytest.raises(ValueError, match="colons and semicolons"):
        capture.environment(build, tmp_path / "out")


def test_pcs_stay_absolute_without_a_kernel_start(tmp_path):
    info = write_launch(
        tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])], function_pc=0
    )
    trace = capture.to_trace(*capture.load_launch(info))
    assert int(trace.pc[0]) == BASE_PC + 0x10
    assert trace.metadata["pc_base"] == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [({"format": 2}, "launch format"), ({"record_bytes": 64}, "280")],
)
def test_bad_launch_descriptions_are_rejected(tmp_path, change, message):
    info = write_launch(tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])], **change)
    with pytest.raises(ValueError, match=message):
        capture.load_launch(info)


def test_truncated_records_are_rejected(tmp_path):
    info = write_launch(tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])])
    data = info.with_suffix(".bin")
    data.write_bytes(data.read_bytes()[:100])
    with pytest.raises(ValueError, match="inside a record"):
        capture.load_launch(info)


def test_environment_preloads_the_recorder_before_other_libraries(tmp_path):
    build = RecorderBuild(
        tmp_path / "lib.so", tmp_path / "patches.cubin", tmp_path / "san" / "libsan.so"
    )
    base = {"LD_PRELOAD": "other.so", "LD_LIBRARY_PATH": "/opt/lib"}
    env = capture.environment(build, tmp_path / "out", ctas=(4, 8), kernel="gemm", base=base)
    library, sanitizer = tmp_path.resolve() / "lib.so", (tmp_path / "san").resolve() / "libsan.so"
    assert env["LD_PRELOAD"] == f"{library}:{sanitizer}:other.so"
    assert env["LD_LIBRARY_PATH"] == f"{tmp_path.resolve()}:{(tmp_path / 'san').resolve()}:/opt/lib"
    assert (env["LANESCOPE_CTAS"], env["LANESCOPE_KERNEL"]) == ("4:8", "gemm")


def test_launch_description_that_is_no_object_is_rejected(tmp_path):
    info = write_launch(tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])])
    info.write_text("[1, 2]")
    with pytest.raises(ValueError, match="no launch description"):
        capture.load_launch(info)


def test_pcs_outside_the_kernel_stay_absolute(tmp_path):
    info = write_launch(
        tmp_path, 0, [row(0x400, [4 * lane for lane in range(WARP_SIZE)])], function_size=0x100
    )
    trace = capture.to_trace(*capture.load_launch(info))
    assert int(trace.pc[0]) == BASE_PC + 0x400


def write_process(out_dir, pid, started, launches, **counts):
    """Write the folder of one recorded process with one-record launches of the given kernels."""
    folder = out_dir / f"process-{pid}"
    folder.mkdir(parents=True)
    for index, kernel in enumerate(launches):
        write_launch(folder, index, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])],
                     kernel=kernel, module=0, pid=pid)  # fmt: skip
    (folder / "module-0.cubin").write_bytes(f"cubin of {pid}".encode())
    manifest = {"pid": pid, "started": started, "ended": True, "kernel": "", "ctas": [0, 64]}
    (folder / "process.json").write_text(json.dumps(manifest | counts))
    return folder


def write_many_small_launches(folder):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    count = capture.PROCESS_LAUNCHES * 2 + 1
    for index in range(count):
        write_launch(folder, index, [row(0x10 * (index % 7 + 1), lanes)] * (index % 5 + 1))
    return count


def test_import_saves_every_trace_in_this_process_once_an_import_worker_dies(tmp_path, monkeypatch):
    count = write_many_small_launches(tmp_path)
    monkeypatch.setattr(capture, "IMPORT_WORKER", (sys.executable, "-c", "import os; os._exit(9)"))
    with pytest.warns(UserWarning, match="status 9") as caught:
        paths = capture.import_recording(tmp_path)
    assert len(caught) == 1
    assert [path.name for path in paths] == [f"trace-{index}.npz" for index in range(count)]


def test_one_large_launch_leaves_the_small_ones_to_the_import_workers(tmp_path, monkeypatch):
    count = write_many_small_launches(tmp_path)
    write_launch(tmp_path, count, [row(0x10, [0] * WARP_SIZE)] * 6)
    monkeypatch.setattr(capture, "PROCESS_BYTES", 5 * capture.RECORD_DTYPE.itemsize)
    monkeypatch.setattr(capture, "IMPORT_WORKER", (sys.executable, "-c", "import os; os._exit(9)"))
    with pytest.warns(UserWarning, match="status 9"):
        paths = capture.import_recording(tmp_path)
    assert len(paths) == count + 1


# A script that imports a recording at module level, without a __main__ guard.
UNGUARDED_IMPORT = """
import pathlib
import sys

from lanescope.recorder import capture

print("body", flush=True)
print(len(capture.import_recording(pathlib.Path(sys.argv[1]))), flush=True)
"""


def test_import_in_processes_runs_the_body_of_an_unguarded_calling_script_once(tmp_path):
    folder = tmp_path / "recording"
    folder.mkdir()
    count = write_many_small_launches(folder)
    script = tmp_path / "unguarded.py"
    script.write_text(UNGUARDED_IMPORT)
    done = subprocess.run(
        [sys.executable, str(script), str(folder)],
        capture_output=True,
        text=True,
        timeout=120,
        env=os.environ | {"PYTHONPATH": str(pathlib.Path(capture.__file__).parents[2])},
        check=False,
    )
    assert (done.returncode, done.stdout.split()) == (0, ["body", str(count)])


@pytest.mark.parametrize(
    ("key", "value"), [("records", "many"), ("grid", None), ("module", "x"), ("block", [32, 1])]
)
def test_import_warns_about_a_launch_field_of_the_wrong_type_and_keeps_the_others(
    tmp_path, key, value
):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    for index in range(3):
        write_launch(tmp_path, index, [row(0x10, lanes)], **({key: value} if index == 1 else {}))
    with pytest.warns(UserWarning, match=f"launch-1.json holds {key}"):
        paths = capture.import_recording(tmp_path)
    assert [path.name for path in paths] == ["trace-0.npz", "trace-2.npz"]


def test_a_process_folder_without_a_manifest_follows_the_others_with_a_warning(tmp_path):
    write_process(tmp_path, 900, started=20, launches=["late"])
    lost = write_process(tmp_path, 100, started=10, launches=["lost"])
    (lost / "process.json").unlink()
    with pytest.warns(UserWarning, match="process-100 of .* holds no process.json"):
        paths = capture.import_recording(tmp_path)
    assert [Trace.load(path).metadata["kernel"] for path in paths] == ["late", "lost"]
    manifest = json.loads((tmp_path / "recording.json").read_text())
    assert manifest["processes"] == [{"pid": 900, "ended": True}]


def test_import_of_many_small_launches_in_processes_keeps_their_order_rows_and_warnings(tmp_path):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    count = capture.PROCESS_LAUNCHES * 2 + 1
    for index in range(count):
        write_launch(tmp_path, index, [row(0x10 * (index % 7 + 1), lanes)] * (index % 5 + 1))
    (tmp_path / "launch-3.bin").write_bytes(b"short")
    with pytest.warns(UserWarning, match="launch-3"):
        paths = capture.import_recording(tmp_path)
    assert [path.name for path in paths] == [
        f"trace-{index}.npz" for index in range(count) if index != 3
    ]
    for path in paths:
        index = int(path.stem.split("-")[1])
        trace = Trace.load(path)
        assert len(trace) == index % 5 + 1
        assert set(trace.pc.tolist()) == {0x10 * (index % 7 + 1)}


def test_import_numbers_the_launches_of_all_processes_in_the_order_they_started(tmp_path):
    write_process(tmp_path, 900, started=20, launches=["child_a", "child_b"])
    write_process(tmp_path, 1200, started=10, launches=["parent"])
    paths = capture.import_recording(tmp_path)
    assert [path.name for path in paths] == ["trace-0.npz", "trace-1.npz", "trace-2.npz"]
    traces = [Trace.load(path) for path in paths]
    assert [trace.metadata["kernel"] for trace in traces] == ["parent", "child_a", "child_b"]
    assert [trace.metadata["pid"] for trace in traces] == [1200, 900, 900]


def test_import_pairs_each_launch_with_the_module_of_its_own_process(tmp_path, monkeypatch):
    write_process(tmp_path, 1, started=1, launches=["a"])
    write_process(tmp_path, 2, started=2, launches=["b"])
    listed = {}

    def listing(disassemblers, cubin, kernels=()):
        listed[cubin.read_text()] = set(kernels)
        return "".join(f".text.{name}:\n        /*0010*/ LDS R0, [R1] ;\n" for name in kernels)

    monkeypatch.setattr(capture.line_info, "module_listing", listing)
    paths = capture.import_recording(tmp_path, [tmp_path / "nvdisasm"])
    assert listed == {"cubin of 1": {"a"}, "cubin of 2": {"b"}}
    assert all(Trace.load(path).metadata["listing"] for path in paths)


def test_import_gives_the_facts_of_each_trace_that_its_report_needs(tmp_path):
    write_launch(tmp_path, 0, [row(0x10, [0] * WARP_SIZE)], records=1, dropped=5, grid=[4, 2, 1])
    (imported,) = capture.import_traces(tmp_path)
    assert imported.trace == tmp_path / "trace-0.npz"
    assert imported.launch == tmp_path / "launch-0.json"
    assert imported.facts == capture.TraceFacts(
        listing=False,
        lines=False,
        records=1,
        dropped=5,
        grid=(4, 2, 1),
        shape=(None, None, "k", (4, 2, 1), (32, 1, 1)),
    )


def test_a_launch_counts_as_recorded_elsewhere_when_its_shape_has_a_whole_launch():
    found = capture.recorded_elsewhere([("a", 7), ("b", 7), ("a", 0), ("a", 7), ("c", 0)])
    assert found == [True, False, False, True, False]


def test_import_warns_about_accesses_of_widths_without_a_rule_and_names_them(tmp_path):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    rows = [row(0x10, lanes), row(0x20, lanes, width=32), row(0x30, lanes, width=32)]
    write_launch(tmp_path, 0, rows)
    write_launch(tmp_path, 1, [row(0x10, lanes, width=64)])
    with pytest.warns(UserWarning) as caught:
        paths = capture.import_recording(tmp_path)
    assert [len(Trace.load(path)) for path in paths] == [1, 0]
    (message,) = [str(item.message) for item in caught]
    assert message.startswith(
        "3 accesses of 32 and 64 bytes in 2 launches have no counting rule in LaneScope"
    )


def test_import_marks_and_warns_about_a_source_edited_after_its_recording(tmp_path, monkeypatch):
    source = tmp_path / "k.cu"
    source.write_text("int a;\nint b;\nint c;\n")
    write_launch(tmp_path, 0, [row(0x10, [0] * WARP_SIZE)], module=0)
    cubin = tmp_path / "module-0.cubin"
    cubin.write_bytes(b"cubin")
    os.utime(cubin, (1_000_000, 1_000_000))
    listing = f'.text.k:\n\t//## File "{source}", line 3\n        /*0010*/ LDS R0, [R1] ;\n'
    monkeypatch.setattr(capture.line_info, "module_listing", lambda *_: listing)
    with pytest.warns(UserWarning, match=f"{source} changed after the recording"):
        (path,) = capture.import_recording(tmp_path, [tmp_path / "nvdisasm"])
    assert Trace.load(path).metadata["changed_sources"] == [str(source)]


def test_import_leaves_unmarked_a_source_older_than_its_recording(tmp_path, monkeypatch):
    source = tmp_path / "k.cu"
    source.write_text("int a;\n")
    os.utime(source, (1_000_000, 1_000_000))
    write_launch(tmp_path, 0, [row(0x10, [0] * WARP_SIZE)], module=0)
    (tmp_path / "module-0.cubin").write_bytes(b"cubin")
    listing = f'.text.k:\n\t//## File "{source}", line 1\n        /*0010*/ LDS R0, [R1] ;\n'
    monkeypatch.setattr(capture.line_info, "module_listing", lambda *_: listing)
    (path,) = capture.import_recording(tmp_path, [tmp_path / "nvdisasm"])
    assert "changed_sources" not in Trace.load(path).metadata


def test_prune_removes_the_launch_files_that_became_traces_alone(tmp_path):
    write_process(tmp_path, 7, started=1, launches=["a", "b"])
    process = tmp_path / "process-7"
    (process / "launch-1.bin").write_bytes(b"cut")
    with pytest.warns(UserWarning, match="ends inside a record"):
        imported = capture.import_traces(tmp_path)
    removed = capture.prune_launch_files(imported)
    assert removed == 2
    assert sorted(path.name for path in process.iterdir()) == [
        "launch-1.bin",
        "launch-1.json",
        "module-0.cubin",
        "process.json",
    ]
    assert (tmp_path / "trace-0.npz").is_file()


def test_a_trace_says_when_the_listing_of_its_kernel_was_not_read(tmp_path):
    write_process(tmp_path, 1, started=1, launches=["a"])
    (path,) = capture.import_recording(tmp_path)
    assert Trace.load(path).metadata["listing"] is False


def test_import_merges_the_manifests_of_the_processes_into_one(tmp_path):
    unfinished = {"kernel": "scan", "exited": 5, "threads": 9, "cause": "exit"}
    write_process(tmp_path, 1, started=1, launches=["a"], seen=4, saved=1, filtered=3,
                  kernels=["a", "b"])  # fmt: skip
    write_process(tmp_path, 2, started=2, launches=[], seen=2, memory_limit=1,
                  unfinished=[unfinished], kernels=["c"])  # fmt: skip
    capture.import_recording(tmp_path)
    manifest = json.loads((tmp_path / "recording.json").read_text())
    assert (manifest["seen"], manifest["saved"], manifest["filtered"]) == (6, 1, 3)
    assert manifest["memory_limit"] == 1
    assert manifest["unfinished"] == [unfinished]
    assert manifest["kernels"] == ["a", "b", "c"]
    assert manifest["processes"] == [{"pid": 1, "ended": True}, {"pid": 2, "ended": True}]
    assert manifest["ctas"] == [0, 64]


def test_a_recording_without_process_folders_has_no_manifest(tmp_path):
    write_launch(tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])])
    assert capture.recording_manifest(tmp_path) is None
    capture.import_recording(tmp_path)
    assert not (tmp_path / "recording.json").exists()


@pytest.mark.parametrize("damage", ["cut description", "missing records", "cut records"])
def test_one_damaged_launch_file_leaves_the_others_to_the_import(tmp_path, damage):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    write_launch(tmp_path, 0, [row(0x10, lanes)])
    bad = write_launch(tmp_path, 1, [row(0x10, lanes)])
    if damage == "cut description":
        bad.write_text(bad.read_text()[:20])
    elif damage == "missing records":
        bad.with_suffix(".bin").unlink()
    else:
        bad.with_suffix(".bin").write_bytes(b"x" * 100)
    with pytest.warns(UserWarning, match="launch-1.*leaves this launch out"):
        paths = capture.import_recording(tmp_path)
    assert [path.name for path in paths] == ["trace-0.npz"]


def test_import_warns_about_records_files_shorter_than_their_description(tmp_path):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    write_launch(tmp_path, 0, [row(0x10, lanes)] * 2, records=4)
    with pytest.warns(UserWarning, match="holds 2 of the 4 records"):
        (path,) = capture.import_recording(tmp_path)
    assert len(Trace.load(path)) == 2


def test_import_adds_a_compare_and_swap_after_each_load_of_its_spin_loop(tmp_path, monkeypatch):
    # The recorder never sees ATOMS.CAST.SPIN, which runs once after each run of its load.
    same_word, first_half = [0] * WARP_SIZE, [8 * lane for lane in range(WARP_SIZE)]
    rows = [
        row(0x130, same_word),
        row(0x130, same_word, mask=0xFFFFFFFE),
        row(0x170, first_half, width=8, mask=0x0000FFFF),
        row(0x200, same_word, kind=Kind.STORE),
    ]
    write_launch(tmp_path, 0, rows, module=0)
    (tmp_path / "module-0.cubin").write_bytes(b"cubin")
    listing = (
        ".text.k:\n"
        "        /*0130*/ LDS R2, [R4] ;\n"
        "        /*0140*/ FADD R3, R2, 1 ;\n"
        "        /*0150*/ ATOMS.CAST.SPIN P0, [R4], R2, R3 ;\n"
        "        /*0170*/ LDS.64 R4, [R3] ;\n"
        "        /*0190*/ ATOMS.CAST.SPIN.64 P0, [R3], R4, R6 ;\n"
    )
    monkeypatch.setattr(capture.line_info, "module_listing", lambda *_: listing)
    (path,) = capture.import_recording(tmp_path, [tmp_path / "nvdisasm"])
    trace = Trace.load(path)
    assert trace.pc.tolist() == [0x130, 0x150, 0x130, 0x150, 0x170, 0x190, 0x200]
    assert trace.kind.tolist() == [Kind.LOAD, Kind.ATOMIC] * 3 + [Kind.STORE]
    assert trace.mask[1::2][:3].tolist() == [0xFFFFFFFF, 0xFFFFFFFE, 0x0000FFFF]
    assert trace.width.tolist() == [4, 4, 4, 4, 8, 8, 4]
    np.testing.assert_array_equal(trace.addr[5], trace.addr[4])
    assert trace.opcode(0x190) == "ATOMS.CAST.SPIN.64"


def test_import_gives_each_load_the_bytes_and_the_address_of_its_opcode(tmp_path, monkeypatch):
    lanes = [16 * lane for lane in range(WARP_SIZE)]
    upper_halves = [16 * lane + 2 for lane in range(WARP_SIZE)]
    half = 0x0000FFFF
    rows = [
        row(0x10, lanes, width=8),
        row(0x20, upper_halves, width=2, mask=half),
        row(0x30, lanes, width=8, space=Space.GLOBAL),
        row(0x40, lanes, width=8, kind=Kind.STORE),
        row(0x500, lanes, width=8),
    ]
    write_launch(tmp_path, 0, rows, module=0, function_size=0x100)
    (tmp_path / "module-0.cubin").write_bytes(b"cubin")
    listing = (
        ".text.k:\n"
        "        /*0010*/ LDS.128 R4, [R1] ;\n"
        "        /*0020*/ LDS R8, [R1] ;\n"
        "        /*0030*/ LDG.E.128 R4, desc[UR4][R2.64] ;\n"
        "        /*0040*/ STS.64 [R1], R4 ;\n"
    )
    monkeypatch.setattr(capture.line_info, "module_listing", lambda *_: listing)
    (path,) = capture.import_recording(tmp_path, [tmp_path / "nvdisasm"])
    trace = Trace.load(path)
    assert trace.width.tolist() == [16, 4, 16, 8, 8]
    assert trace.addr[0].tolist() == lanes
    assert trace.addr[1].tolist() == lanes[:16] + [0] * 16


def test_records_inside_the_kernel_keep_their_lines_when_another_lies_outside(
    tmp_path, monkeypatch
):
    lanes = [4 * lane for lane in range(WARP_SIZE)]
    rows = [row(0x40, lanes), row(0x400, lanes)]
    write_launch(tmp_path, 0, rows, module=0, function_size=0x100)
    (tmp_path / "module-0.cubin").write_bytes(b"cubin")
    listing = (
        '.text.k:\n\t//## File "/src/k.cu", line 7\n        /*0040*/ LDSM.16.M88.4 R0, [R1] ;\n'
    )
    monkeypatch.setattr(capture.line_info, "module_listing", lambda *_: listing)
    (path,) = capture.import_recording(tmp_path, [tmp_path / "nvdisasm"])
    trace = Trace.load(path)
    assert trace.pc.tolist() == [0x40, BASE_PC + 0x400]
    assert trace.metadata["pc_base"] == BASE_PC
    assert trace.metadata["lines"] == {"0x40": 7}
    assert trace.metadata["opcodes"] == {"0x40": "LDSM.16.M88.4"}


def test_the_trace_keeps_the_facts_of_its_launch_under_their_names(tmp_path):
    facts = {
        "pid": 7,
        "cluster": [2, 1, 1],
        "static_shared_bytes": 16384,
        "max_dynamic_shared_bytes": 32768,
        "compiled_registers": 18,
        "max_active_blocks": 6,
        "exited": 256,
        "threads": 256,
        "device": {"shared_bytes_per_sm": 102400, "sm_count": 36},
    }
    info = write_launch(tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])], **facts)
    trace = capture.to_trace(*capture.load_launch(info))
    assert {key: trace.metadata[key] for key in facts} == facts
    path = tmp_path / "t.npz"
    trace.save(path)
    assert Trace.load(path).metadata["device"] == facts["device"]


def test_a_trace_of_an_older_launch_file_has_no_launch_facts(tmp_path):
    info = write_launch(tmp_path, 0, [row(0x10, [4 * lane for lane in range(WARP_SIZE)])])
    trace = capture.to_trace(*capture.load_launch(info))
    assert not set(capture.LAUNCH_FACTS) & set(trace.metadata)


def test_record_refuses_a_capacity_whose_buffer_the_host_cannot_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "largest_capacity", lambda: 1000)
    build = RecorderBuild(tmp_path / "lib.so", tmp_path / "patches.cubin", tmp_path / "libsan.so")
    with pytest.raises(ValueError, match="--capacity 1001 needs .* GB of pinned memory"):
        capture.record_command([sys.executable, "-c", ""], build, tmp_path / "out", capacity=1001)
    assert not (tmp_path / "out").exists()


def test_the_largest_capacity_takes_at_most_half_the_memory_of_the_host():
    host = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    largest = capture.largest_capacity()
    assert capture.BUFFER_BYTES + largest * capture.RECORD_DTYPE.itemsize <= host // 2
    assert capture.BUFFER_BYTES + (largest + 1) * capture.RECORD_DTYPE.itemsize > host // 2


def test_record_removes_the_process_folders_of_an_earlier_recording(tmp_path):
    write_process(tmp_path, 5, started=1, launches=["old"])
    (tmp_path / "recording.json").write_text("{}")
    build = RecorderBuild(tmp_path / "lib.so", tmp_path / "patches.cubin", tmp_path / "libsan.so")
    assert capture.record_command([sys.executable, "-c", ""], build, tmp_path) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == []


def test_environment_passes_the_largest_capacity_that_the_host_can_pin(tmp_path):
    build = RecorderBuild(tmp_path / "lib.so", tmp_path / "patches.cubin", tmp_path / "libsan.so")
    env = capture.environment(build, tmp_path, base={})
    assert env["LANESCOPE_LARGEST_CAPACITY"] == str(capture.largest_capacity())


@pytest.mark.parametrize(("free", "expected"), [(50 << 30, 5 << 30), (900 << 30, 16 << 30)])
def test_the_larger_buffers_write_at_most_a_tenth_of_the_free_disk_space(
    tmp_path, monkeypatch, free, expected
):
    build = RecorderBuild(tmp_path / "lib.so", tmp_path / "patches.cubin", tmp_path / "libsan.so")
    usage = shutil.disk_usage(tmp_path)._replace(free=free)
    monkeypatch.setattr(capture.shutil, "disk_usage", {tmp_path: usage}.get)
    env = capture.environment(build, tmp_path, base={})
    assert env["LANESCOPE_LARGER_BYTES"] == str(expected)


def test_environment_passes_the_launch_limit_only_when_set(tmp_path):
    build = RecorderBuild(tmp_path / "lib.so", tmp_path / "patches.cubin", tmp_path / "libsan.so")
    assert "LANESCOPE_LAUNCHES" not in capture.environment(build, tmp_path, base={})
    env = capture.environment(build, tmp_path, launches=3, base={})
    assert env["LANESCOPE_LAUNCHES"] == "3"


TOOLS = toolchain.find_toolchain()
needs_gpu = pytest.mark.skipif(
    TOOLS.nvrtc is None or shutil.which("g++") is None or not has_gpu(),
    reason="NVRTC, g++, and a GPU are needed",
)


def local_arch():
    driver = Driver()
    try:
        return driver.arch()
    finally:
        driver.close()


def record_script(tmp_path, text, arch=None, **settings):
    """Run a launch script under a new recorder and return its traces and their folder."""
    build = build_recorder(tmp_path / "build", arch or local_arch(), TOOLS)
    script = tmp_path / "launch.py"
    script.write_text(text)
    out_dir = tmp_path / "record"
    settings.setdefault("ctas", (0, 1 << 30))
    assert capture.record_command([sys.executable, str(script)], build, out_dir, **settings) == 0
    paths = capture.import_recording(out_dir, TOOLS.disassemblers)
    return [Trace.load(path) for path in paths], out_dir


LDMATRIX_LAUNCH = r'''
import ctypes
import sys

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
extern "C" __global__ void ldmatrix_x4(unsigned sink) {
    __shared__ __align__(128) unsigned char smem[4096];
    const unsigned address =
        static_cast<unsigned>(__cvta_generic_to_shared(smem + 16 * threadIdx.x));
    unsigned a, b, c, d;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(address) : "memory");
    if ((a ^ b ^ c ^ d) == sink) asm volatile("trap;");
}
"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(SOURCE, "ldmatrix.cu", options, find_toolchain().nvrtc)
module = driver.load(program.cubin)
kernel = driver.function(module, "ldmatrix_x4")
driver.launch(kernel, (1, 1, 1), (32, 1, 1), [ctypes.c_uint32(0xFFFFFFFF)])
driver.close()
'''


@needs_gpu
def test_recorder_records_the_row_address_of_each_lane_of_an_ldmatrix(tmp_path):
    (trace,), _ = record_script(tmp_path, LDMATRIX_LAUNCH)
    rows = [row for row in range(len(trace)) if trace.space[row] == Space.SHARED]
    assert len(rows) == 1
    assert int(trace.width[rows[0]]) == 16
    # The array starts at offset 0 on the RTX 4060 and at 1024 on the RTX 5070.
    first = trace.lane_addresses(rows[0])[0]
    assert first is not None and first % 128 == 0
    assert trace.lane_addresses(rows[0]) == tuple(first + 16 * lane for lane in range(WARP_SIZE))
    assert trace.metadata["opcodes"] == {f"{int(trace.pc[rows[0]]):#x}": "LDSM.16.M88.4"}


PARTLY_USED_LAUNCH = r'''
import ctypes

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
extern "C" __global__ void length(const float4* points, float* out, unsigned shift) {
    __shared__ float4 tile[32];
    tile[threadIdx.x] = points[threadIdx.x];
    __syncthreads();
    const float4 point = tile[(threadIdx.x + shift) % 32];
    out[threadIdx.x] = point.x * point.x + point.y * point.y + point.z * point.z;
}
"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(SOURCE, "length.cu", options, find_toolchain().nvrtc)
kernel = driver.function(driver.load(program.cubin), "length")
points, out = driver.alloc(512), driver.alloc(128)
arguments = [ctypes.c_uint64(points), ctypes.c_uint64(out), ctypes.c_uint32(1)]
driver.launch(kernel, (1, 1, 1), (32, 1, 1), arguments)
driver.close()
'''


@needs_gpu
def test_recorder_records_the_whole_load_of_a_vector_whose_last_element_nobody_uses(tmp_path):
    (trace,), _ = record_script(tmp_path, PARTLY_USED_LAUNCH)
    loads = (trace.space == Space.SHARED) & (trace.kind == Kind.LOAD)
    assert trace.width[loads].tolist() == [16]
    assert "skipped_widths" not in trace.metadata


TWO_CONTEXTS_LAUNCH = r'''
import ctypes

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
// From sm_120 on, the compiler drops a plain read of shared memory that nothing wrote.
extern "C" __global__ void read_tile(unsigned sink) {
    __shared__ unsigned tile[32];
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + threadIdx.x));
    unsigned value;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(value) : "r"(address));
    if (value == sink) asm volatile("trap;");
}
"""
for _ in range(2):
    # Each pass releases the primary context, so the second pass runs in a new context.
    driver = Driver()
    options = [f"--gpu-architecture={driver.arch()}"]
    program = nvrtc.compile_cuda(SOURCE, "read_tile.cu", options, find_toolchain().nvrtc)
    kernel = driver.function(driver.load(program.cubin), "read_tile")
    driver.launch(kernel, (1, 1, 1), (32, 1, 1), [ctypes.c_uint32(0xFFFFFFFF)])
    driver.close()
'''


@needs_gpu
def test_recorder_records_a_kernel_of_a_context_that_replaces_a_destroyed_one(tmp_path):
    traces, _ = record_script(tmp_path, TWO_CONTEXTS_LAUNCH)
    assert [len(trace) for trace in traces] == [1, 1]


TWO_MODULES_LAUNCH = r'''
import ctypes

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import find_toolchain

driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
for name in ("skipped_tile", "recorded_tile"):
    source = f"""
extern "C" __global__ void {name}(unsigned sink) {{
    __shared__ unsigned tile[32];
    if (tile[threadIdx.x] == sink) asm volatile("trap;");
}}
"""
    program = nvrtc.compile_cuda(source, f"{name}.cu", options, find_toolchain().nvrtc)
    kernel = driver.function(driver.load(program.cubin), name)
    driver.launch(kernel, (1, 1, 1), (32, 1, 1), [ctypes.c_uint32(0xFFFFFFFF)])
driver.close()
'''


@needs_gpu
def test_recorder_leaves_a_module_without_the_named_kernel_unpatched(tmp_path):
    traces, out_dir = record_script(tmp_path, TWO_MODULES_LAUNCH, kernel="recorded")
    assert [trace.metadata["kernel"] for trace in traces] == ["recorded_tile"]
    (launch,) = capture.launch_files(out_dir)
    module = json.loads(launch.read_text())["module"]
    assert [path.name for path in launch.parent.glob("module-*.cubin")] == [
        f"module-{module}.cubin"
    ]


ZERO_FILL_LAUNCH = r'''
import ctypes

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
extern "C" __global__ void copy_odd_lanes(const unsigned char* buffer) {
    __shared__ __align__(128) unsigned char smem[512];
    const unsigned address =
        static_cast<unsigned>(__cvta_generic_to_shared(smem + 16 * threadIdx.x));
    const unsigned zeros = (threadIdx.x + 1) & 1u;
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0;"
                 " cp.async.cg.shared.global [%0], [%1], 16, p; }"
                 :: "r"(address), "l"(buffer + 16 * threadIdx.x), "r"(zeros) : "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
}
"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(SOURCE, "copy.cu", options, find_toolchain().nvrtc)
kernel = driver.function(driver.load(program.cubin), "copy_odd_lanes")
buffer = driver.alloc(512)
driver.launch(kernel, (1, 1, 1), (32, 1, 1), [ctypes.c_uint64(buffer)])
driver.free(buffer)
driver.close()
'''


@needs_gpu
def test_recorder_records_the_shared_side_of_a_partly_zero_filling_copy_as_one_access(tmp_path):
    (trace,), _ = record_script(tmp_path, ZERO_FILL_LAUNCH)
    rows = sorted(zip(trace.space.tolist(), trace.mask.tolist(), strict=True))
    assert rows == [(Space.SHARED, 0xFFFFFFFF), (Space.GLOBAL, 0xAAAAAAAA)]


EIGHT_CTAS_LAUNCH = r'''
import ctypes

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
// From sm_120 on, the compiler drops a plain read of shared memory that nothing wrote.
extern "C" __global__ void read_tile(unsigned sink) {
    __shared__ unsigned tile[32];
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + threadIdx.x));
    unsigned value;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(value) : "r"(address));
    if (value == sink) asm volatile("trap;");
}
"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(SOURCE, "read_tile.cu", options, find_toolchain().nvrtc)
kernel = driver.function(driver.load(program.cubin), "read_tile")
driver.launch(kernel, (8, 1, 1), (32, 1, 1), [ctypes.c_uint32(0xFFFFFFFF)])
driver.close()
'''


@needs_gpu
@pytest.mark.parametrize(
    ("ctas", "recorded"), [((2, 3), [2, 3, 4]), ((0, 1 << 32), list(range(8)))]
)
def test_recorder_records_only_the_ctas_of_its_window(tmp_path, ctas, recorded):
    (trace,), _ = record_script(tmp_path, EIGHT_CTAS_LAUNCH, ctas=ctas)
    assert sorted(trace.cta.tolist()) == recorded


QUEUED_LAUNCHES = r'''
import ctypes
import time

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, _pointers
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
extern "C" __global__ void reverse(unsigned* out) {
    __shared__ unsigned tile[32];
    tile[threadIdx.x] = threadIdx.x;
    __syncwarp();
    out[threadIdx.x] = tile[31 - threadIdx.x];
}
"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(SOURCE, "reverse.cu", options, find_toolchain().nvrtc)
kernel = driver.function(driver.load(program.cubin), "reverse")
out = driver.alloc(4 * 32)
arguments = _pointers([ctypes.c_uint64(out)])
# The two launches queue on the stream without a synchronization between them. The first
# has finished by the time the second starts.
driver._call_driver_function("cuLaunchKernel", kernel, 1, 1, 1, 32, 1, 1, 0, None, arguments, None)
time.sleep(0.5)
driver._call_driver_function("cuLaunchKernel", kernel, 1, 1, 1, 32, 1, 1, 0, None, arguments, None)
driver._call_driver_function("cuCtxSynchronize")
driver.free(out)
driver.close()
'''


@needs_gpu
def test_recorder_saves_a_finished_launch_that_waits_for_no_synchronization(tmp_path):
    driver = Driver()
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    driver._call_driver_function("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
    driver.close()
    # Each record buffer takes a sixth of the GPU, so the second queued launch would pass a
    # quarter if the first one kept its buffer.
    capacity = total.value // 6 // capture.RECORD_DTYPE.itemsize
    if capacity > 1 << 26:
        pytest.skip("the GPU holds more than six of the largest record buffers")
    traces, _ = record_script(tmp_path, QUEUED_LAUNCHES, capacity=capacity)
    assert len(traces) == 2
    assert all(int((trace.space == Space.SHARED).sum()) == 2 for trace in traces)


DESTROYED_STREAM_LAUNCH = r'''
import ctypes

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, _pointers
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
extern "C" __global__ void slow_reads(unsigned* out, unsigned rounds) {
    __shared__ unsigned tile[32];
    tile[threadIdx.x] = threadIdx.x;
    __syncwarp();
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + threadIdx.x));
    unsigned sum = 0;
    for (unsigned round = 0; round < rounds; ++round) {
        unsigned value;
        asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(value) : "r"(address));
        sum += value;
    }
    out[threadIdx.x] = sum;
}
"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(SOURCE, "slow.cu", options, find_toolchain().nvrtc)
kernel = driver.function(driver.load(program.cubin), "slow_reads")
out = driver.alloc(4 * 32)
stream = ctypes.c_void_p()
driver._call_driver_function("cuStreamCreate", ctypes.byref(stream), 0)
arguments = _pointers([ctypes.c_uint64(out), ctypes.c_uint32(20000)])
driver._call_driver_function(
    "cuLaunchKernel", kernel, 1, 1, 1, 32, 1, 1, 0, stream, arguments, None
)
# The stream goes while its kernel still runs, and a second launch follows on another stream.
driver._call_driver_function("cuStreamDestroy_v2", stream)
short = _pointers([ctypes.c_uint64(out), ctypes.c_uint32(1)])
driver._call_driver_function("cuLaunchKernel", kernel, 1, 1, 1, 32, 1, 1, 0, None, short, None)
driver._call_driver_function("cuCtxSynchronize")
driver.free(out)
driver.close()
'''


@needs_gpu
def test_recorder_keeps_every_record_of_a_launch_whose_stream_goes_while_it_runs(tmp_path):
    traces, _ = record_script(tmp_path, DESTROYED_STREAM_LAUNCH)
    loads = [
        int(((trace.space == Space.SHARED) & (trace.kind == Kind.LOAD)).sum()) for trace in traces
    ]
    assert loads == [20000, 1]


DIVERGED_LOADS_LAUNCH = r'''
import ctypes

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
// A call keeps the two sides of the branch apart, where the compiler would otherwise
// predicate the two loads.
__device__ __noinline__ unsigned load_shared(unsigned address) {
    unsigned value;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(value) : "r"(address));
    return value;
}

extern "C" __global__ void diverged_loads(unsigned* out) {
    __shared__ unsigned tile[96];
    const unsigned lane = threadIdx.x % 32;
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(tile));
    const unsigned odd = base + 4 * lane;
    const unsigned even = base + 128 + 4 * (lane / 2);
    unsigned sum = 0;
    #pragma unroll 1
    for (unsigned round = 0; round < 8; ++round) {
        unsigned value;
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %3, 0; @p ld.volatile.shared.u32 %0, [%1];"
                     " @!p ld.volatile.shared.u32 %0, [%2]; }"
                     : "=r"(value) : "r"(odd), "r"(even), "r"((lane ^ round) & 1u));
        sum += value;
        if ((lane ^ round) & 1u) {
            value = load_shared(odd);
        } else {
            asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(value) : "r"(even));
        }
        sum += value;
    }
    out[threadIdx.x] = sum;
}
"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(SOURCE, "diverged.cu", options, find_toolchain().nvrtc)
kernel = driver.function(driver.load(program.cubin), "diverged_loads")
out = driver.alloc(4 * 128)
driver.launch(kernel, (1, 1, 1), (128, 1, 1), [ctypes.c_uint64(out)])
driver.free(out)
driver.close()
'''


@needs_gpu
def test_recorder_keeps_the_lanes_of_two_diverged_loads_in_records_of_their_own(tmp_path):
    (trace,), _ = record_script(tmp_path, DIVERGED_LOADS_LAUNCH)
    loads = trace.mask[trace.space == Space.SHARED].tolist()
    # Four warps run two pairs of loads in eight rounds, each load on half of the lanes.
    assert len(loads) == 4 * 8 * 4
    assert set(loads) == {0x55555555, 0xAAAAAAAA}


# Each warp of count_tile makes iters + 2 records: one shared store, iters shared loads, and
# one global store. A launch of one CTA of 64 threads therefore makes 2 * (iters + 2).
COUNT_PRELUDE = r'''
import ctypes
import os
import subprocess
import sys
import threading

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, _pointers
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
extern "C" __global__ void count_tile(float* out, int iters) {
    __shared__ float tile[64];
    volatile float* v = tile;
    const int t = threadIdx.x;
    v[t] = t;
    __syncthreads();
    float acc = 0;
    for (int i = 0; i < iters; ++i) acc += v[(t + i) & 63];
    out[blockIdx.x * blockDim.x + t] = acc;
}
"""


def count_kernel(driver, name="count_tile"):
    options = [f"--gpu-architecture={driver.arch()}", "-lineinfo"]
    source = SOURCE.replace("count_tile", name)
    program = nvrtc.compile_cuda(source, f"{name}.cu", options, find_toolchain().nvrtc)
    return driver.function(driver.load(program.cubin), name)


def launch(driver, kernel, out, iters, stream=None):
    values = [ctypes.c_uint64(out), ctypes.c_int32(iters)]
    arguments = _pointers(values)
    driver._call_driver_function(
        "cuLaunchKernel", kernel, 1, 1, 1, 64, 1, 1, 0, stream, arguments, None
    )
'''


def count_records(iters):
    return 2 * (iters + 2)


def record_counts(traces):
    return [len(trace) for trace in traces]


def recording_manifest(out_dir):
    return json.loads((out_dir / "recording.json").read_text())


# The copy waits for the second launch, and _exit then skips every exit handler.
LAUNCH_BEFORE_A_COPY = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernel = count_kernel(driver)
out = driver.alloc(4 * 64)
launch(driver, kernel, out, 5)
driver._call_driver_function("cuCtxSynchronize")
launch(driver, kernel, out, 20)
driver.download(out, 4 * 64)
os._exit(0)
"""
)


@needs_gpu
def test_recorder_saves_the_last_launch_before_a_blocking_copy(tmp_path):
    traces, _ = record_script(tmp_path, LAUNCH_BEFORE_A_COPY)
    assert record_counts(traces) == [count_records(5), count_records(20)]


LAUNCH_BEFORE_THE_END = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernel = count_kernel(driver)
out = driver.alloc(4 * 64)
launch(driver, kernel, out, 2000)
"""
)


@needs_gpu
def test_recorder_saves_the_last_launch_of_a_program_that_ends_without_a_synchronization(
    tmp_path,
):
    traces, out_dir = record_script(tmp_path, LAUNCH_BEFORE_THE_END)
    assert record_counts(traces) == [count_records(2000)]
    assert traces[0].metadata["exited"] == traces[0].metadata["threads"] == 64
    assert recording_manifest(out_dir)["unfinished"] == []


# Each thread calls the driver directly, which leaves the others the most room to launch
# between the start of a launch and its submission.
FOUR_THREADS_LAUNCH = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernel = count_kernel(driver)
out = driver.alloc(4 * 64 * 4)


start = threading.Barrier(4)


def run(thread):
    driver._call_driver_function("cuCtxSetCurrent", driver._context)
    stream = ctypes.c_void_p()
    driver._call_driver_function("cuStreamCreate", ctypes.byref(stream), 1)
    values = [ctypes.c_uint64(out + 4 * 64 * thread), ctypes.c_int32(5 + 10 * thread)]
    arguments = _pointers(values)
    start.wait()
    for _ in range(100):
        driver._lib.cuLaunchKernel(kernel, 1, 1, 1, 64, 1, 1, 0, stream, arguments, None)
    driver._call_driver_function("cuStreamSynchronize", stream)
    driver._call_driver_function("cuStreamDestroy_v2", stream)


threads = [threading.Thread(target=run, args=(thread,)) for thread in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
driver.close()
"""
)


@needs_gpu
def test_recorder_gives_each_of_the_concurrent_launches_of_four_threads_its_own_buffer(tmp_path):
    traces, _ = record_script(tmp_path, FOUR_THREADS_LAUNCH)
    expected = [count_records(5 + 10 * thread) for thread in range(4) for _ in range(100)]
    assert sorted(record_counts(traces)) == sorted(expected)


# launch_grid runs a kernel on some blocks, and end_capture instantiates the graph of a capture.
GRAPH_PRELUDE = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
call = driver._call_driver_function


def new_stream():
    stream = ctypes.c_void_p()
    call("cuStreamCreate", ctypes.byref(stream), 1)
    return stream


def launch_grid(kernel, blocks, out, iters, stream):
    arguments = _pointers([ctypes.c_uint64(out), ctypes.c_int32(iters)])
    call("cuLaunchKernel", kernel, blocks, 1, 1, 64, 1, 1, 0, stream, arguments, None)


def end_capture(stream):
    graph, instance = ctypes.c_void_p(), ctypes.c_void_p()
    call("cuStreamEndCapture", stream, ctypes.byref(graph))
    call("cuGraphInstantiateWithFlags", ctypes.byref(instance), graph, 0)
    return instance


def capture(stream, launches):
    call("cuStreamBeginCapture_v2", stream, 0)
    for kernel, blocks, iters in launches:
        launch_grid(kernel, blocks, out, iters, stream)
    return end_capture(stream)


kernels = {name: count_kernel(driver, name) for name in ("count_tile", "scale_rows", "add_rows")}
out = driver.alloc(4 * 64 * 64)
stream = new_stream()
"""
)

# A graph of one kernel and a graph that runs one kernel twice, each replayed without a
# synchronization, then a launch outside the graphs.
GRAPH_LAUNCH = (
    GRAPH_PRELUDE
    + r"""
tile = kernels["count_tile"]
one, two = capture(stream, [(tile, 1, 10)]), capture(stream, [(tile, 1, 10), (tile, 1, 15)])
for instance in (one, one, one, two, two):
    call("cuGraphLaunch", instance, stream)
launch(driver, tile, out, 3, stream)
call("cuStreamSynchronize", stream)
driver.close()
"""
)


@needs_gpu
def test_recorder_records_every_kernel_of_the_replays_of_a_graph(tmp_path):
    traces, out_dir = record_script(tmp_path, GRAPH_LAUNCH)
    iterations = [10] * 3 + [10, 15] * 2 + [3]
    assert record_counts(traces) == [count_records(iters) for iters in iterations]
    assert all(trace.metadata["exited"] == trace.metadata["threads"] == 64 for trace in traces)
    manifest = recording_manifest(out_dir)
    assert (manifest["seen"], manifest["saved"], manifest["graph_not_recorded"]) == (8, 8, 0)


# Three branches of a graph that may run at the same time, with kernels that repeat on grids of
# the same and of other sizes, and then each launch of the graph outside it.
PARALLEL_GRAPH = (
    GRAPH_PRELUDE
    + r"""
names = ["count_tile", "scale_rows", "add_rows"]
work = [(names[step % 3], 1 + step // 4, 40 + 7 * step) for step in range(12)]
work.append(work[0])
branches = [stream, new_stream(), new_stream()]
starts = [ctypes.c_void_p() for _ in range(4)]
for event in starts:
    call("cuEventCreate", ctypes.byref(event), 2)
call("cuStreamBeginCapture_v2", stream, 0)
call("cuEventRecord", starts[0], stream)
for branch in branches[1:]:
    call("cuStreamWaitEvent", branch, starts[0], 0)
for step, (name, blocks, iters) in enumerate(work):
    launch_grid(kernels[name], blocks, out, iters, branches[step % 3])
for event, branch in zip(starts[1:], branches[1:]):
    call("cuEventRecord", event, branch)
    call("cuStreamWaitEvent", stream, event, 0)
graph = end_capture(stream)
for _ in range(3):
    launch(driver, kernels["add_rows"], out, 20000, stream)
    call("cuGraphLaunch", graph, stream)
call("cuStreamSynchronize", stream)
for name, blocks, iters in work:
    launch_grid(kernels[name], blocks, out, iters, stream)
call("cuStreamSynchronize", stream)
driver.close()
"""
)


def launch_content(trace):
    """Return the kernel, the grid, and the sorted records of a launch."""
    columns = [trace.pc, trace.space, trace.kind, trace.width, trace.mask, trace.cta, trace.warp]
    rows = np.column_stack([*(column.astype(np.uint64) for column in columns), trace.addr])
    order = np.lexsort(rows.T[::-1])
    grid = tuple(trace.metadata["grid"])
    return trace.metadata["kernel"], grid, len(trace), rows[order].tobytes()


@needs_gpu
def test_the_kernels_of_a_graph_with_parallel_branches_record_as_they_do_outside_it(tmp_path):
    traces, out_dir = record_script(tmp_path, PARALLEL_GRAPH)
    assert recording_manifest(out_dir)["graph_not_recorded"] == 0
    launches = [trace for trace in traces if len(trace) != count_records(20000)]
    assert len(launches) == 4 * 13
    outside = sorted(launch_content(trace) for trace in launches[-13:])
    for replay in range(3):
        inside = launches[13 * replay : 13 * (replay + 1)]
        assert sorted(launch_content(trace) for trace in inside) == outside
    assert all(trace.metadata["dropped"] == 0 for trace in traces)


# The last kernel of the graph sets the launch data of the others.
MIXED_GRAPH = (
    GRAPH_PRELUDE
    + r"""
work = [("scale_rows", 1, 5), ("count_tile", 4, 6), ("scale_rows", 4, 7), ("add_rows", 1, 8)]
graph = capture(stream, [(kernels[name], blocks, iters) for name, blocks, iters in work])
for _ in range(2):
    call("cuGraphLaunch", graph, stream)
    call("cuStreamSynchronize", stream)
driver.close()
"""
)


@needs_gpu
@pytest.mark.parametrize(
    ("settings", "sizes", "left_out"),
    [
        ({"kernel": "scale_rows"}, [14, 4 * 18] * 2, {"filtered": 4}),
        ({"ctas": (2, 1)}, [16, 18] * 2, {"outside_ctas": 4}),
        ({"launches": 1}, [14, 4 * 16, 20], {"beyond_limit": 5}),
    ],
)
def test_the_kernels_of_a_graph_keep_the_limits_of_the_recording(
    tmp_path, settings, sizes, left_out
):
    traces, out_dir = record_script(tmp_path, MIXED_GRAPH, **settings)
    assert record_counts(traces) == sizes
    manifest = recording_manifest(out_dir)
    assert {name: manifest[name] for name in left_out} == left_out
    assert manifest["seen"] == manifest["saved"] + sum(left_out.values()) == 8


@needs_gpu
def test_the_kernels_of_a_graph_drop_only_their_own_accesses_past_the_capacity(tmp_path):
    traces, out_dir = record_script(tmp_path, MIXED_GRAPH, capacity=20)
    assert buffer_uses(out_dir) == [
        (20, 14, 0),
        (20, 20, 44),
        (20, 20, 52),
        (20, 20, 0),
        (20, 14, 0),
        (64, 64, 0),
        (72, 72, 0),
        (20, 20, 0),
    ]
    assert [set(trace.warp.tolist()) for trace in traces] == [{0, 1}] * 8


# The three kernels make 393,216 accesses each, more than the 1,048,576 records that they share.
CROWDED_GRAPH = (
    GRAPH_PRELUDE
    + r"""
graph = capture(stream, [(kernel, 64, 3070) for kernel in kernels.values()])
call("cuGraphLaunch", graph, stream)
call("cuStreamSynchronize", stream)
driver.close()
"""
)


@needs_gpu
def test_the_kernels_of_a_graph_count_the_accesses_that_their_shared_buffer_left_out(
    tmp_path, capfd
):
    _, out_dir = record_script(tmp_path, CROWDED_GRAPH, capacity=1 << 20)
    assert buffer_uses(out_dir) == [
        (1 << 20, 393_216, 0),
        (1 << 20, 393_216, 0),
        (1 << 20, 262_144, 131_072),
    ]
    err = capfd.readouterr().err
    assert "1 launch has low counts, since the kernels of one launch of a CUDA graph share" in err


# A while node runs its body three times, and an if node leaves its body out. The body of each
# holds a kernel that sets the condition and another one.
CONDITIONAL_GRAPHS = (
    GRAPH_PRELUDE
    + r"""
CONDITION = '''
extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(unsigned long long, unsigned);
extern "C" __global__ void count_down(unsigned long long handle, int* left) {
    cudaGraphSetConditional(handle, --*left > 0);
}
'''
IF, WHILE, CONDITIONAL_NODE = 0, 1, 13
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(CONDITION, "count_down.cu", options, find_toolchain().nvrtc)
count_down = driver.function(driver.load(program.cubin), "count_down")


class ConditionalNode(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int), ("reserved", ctypes.c_int * 3), ("handle", ctypes.c_uint64),
        ("condition", ctypes.c_int), ("size", ctypes.c_uint),
        ("bodies", ctypes.POINTER(ctypes.c_void_p)), ("context", ctypes.c_void_p),
        ("rest", ctypes.c_uint64 * 27),
    ]


def conditional(condition, start):
    graph, node, instance = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    handle, left = ctypes.c_uint64(), driver.alloc(4)
    driver.upload(left, (3).to_bytes(4, "little"))
    call("cuGraphCreate", ctypes.byref(graph), 0)
    context = driver._context
    call("cuGraphConditionalHandleCreate", ctypes.byref(handle), graph, context, start, 1)
    parameters = ConditionalNode(
        type=CONDITIONAL_NODE, handle=handle.value, condition=condition, size=1, context=context
    )
    call("cuGraphAddNode_v2", ctypes.byref(node), graph, None, None, 0, ctypes.byref(parameters))
    body = ctypes.c_void_p(parameters.bodies[0])
    call("cuStreamBeginCaptureToGraph", stream, body, None, None, 0, 0)
    launch_grid(kernels["scale_rows"], 1, out, 9, stream)
    arguments = _pointers([handle, ctypes.c_uint64(left)])
    call("cuLaunchKernel", count_down, 1, 1, 1, 1, 1, 1, 0, stream, arguments, None)
    call("cuStreamEndCapture", stream, ctypes.byref(ctypes.c_void_p()))
    call("cuGraphInstantiateWithFlags", ctypes.byref(instance), graph, 0)
    return instance


for condition, start in ((WHILE, 1), (IF, 0), (IF, 1)):
    call("cuGraphLaunch", conditional(condition, start), stream)
launch(driver, kernels["count_tile"], out, 3, stream)
call("cuStreamSynchronize", stream)
driver.close()
"""
)


@needs_gpu
def test_a_kernel_that_a_graph_ran_several_times_or_never_gets_no_launch_file(tmp_path, capfd):
    traces, out_dir = record_script(tmp_path, CONDITIONAL_GRAPHS)
    kernels = [trace.metadata["kernel"] for trace in traces]
    assert kernels == ["scale_rows", "count_down", "count_tile"]
    assert len(traces[0]) == count_records(9)
    manifest = recording_manifest(out_dir)
    assert (manifest["seen"], manifest["saved"], manifest["graph_not_recorded"]) == (5, 3, 2)
    err = capfd.readouterr().err
    assert "2 launches have no launch files, since they ran in CUDA graphs" in err
    assert "Turn the graphs off in the program to record their kernels" in err


CHILD_PROCESS_LAUNCH = (
    COUNT_PRELUDE
    + r"""
if sys.argv[1:] == ["child"]:
    driver = Driver()
    kernel = count_kernel(driver, "child_tile")
    out = driver.alloc(4 * 64)
    for iters in (3, 4):
        launch(driver, kernel, out, iters)
    driver._call_driver_function("cuCtxSynchronize")
    driver.close()
else:
    subprocess.run([sys.executable, __file__, "child"], check=True)
    driver = Driver()
    kernel = count_kernel(driver, "parent_tile")
    out = driver.alloc(4 * 64)
    launch(driver, kernel, out, 9)
    driver._call_driver_function("cuCtxSynchronize")
    driver.close()
"""
)


@needs_gpu
def test_recorder_keeps_the_launches_and_modules_of_two_processes_apart(tmp_path):
    traces, out_dir = record_script(tmp_path, CHILD_PROCESS_LAUNCH)
    kernels = [trace.metadata["kernel"] for trace in traces]
    assert kernels == ["child_tile", "child_tile", "parent_tile"]
    assert record_counts(traces) == [count_records(3), count_records(4), count_records(9)]
    assert len({trace.metadata["pid"] for trace in traces}) == 2
    assert all(trace.metadata["listing"] and trace.metadata["lines"] for trace in traces)
    assert len(capture.process_folders(out_dir)) == 2


CONTEXT_REPLACED_WHILE_RUNNING = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernel = count_kernel(driver)
out = driver.alloc(4 * 64)
launch(driver, kernel, out, 3000)
driver.close()
driver = Driver()
kernel = count_kernel(driver)
out = driver.alloc(4 * 64)
launch(driver, kernel, out, 7)
driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


@needs_gpu
def test_recorder_saves_a_launch_whose_context_goes_while_it_runs_and_records_the_next(tmp_path):
    traces, _ = record_script(tmp_path, CONTEXT_REPLACED_WHILE_RUNNING)
    assert record_counts(traces) == [count_records(3000), count_records(7)]


@needs_gpu
def test_recorder_skips_and_counts_launches_whose_patches_failed_across_a_new_context(tmp_path):
    driver = Driver()
    other_arch = "sm_86" if driver.arch() == "sm_80" else "sm_80"
    driver.close()
    traces, out_dir = record_script(tmp_path, CONTEXT_REPLACED_WHILE_RUNNING, arch=other_arch)
    assert traces == []
    manifest = recording_manifest(out_dir)
    assert (manifest["seen"], manifest["without_patches"], manifest["unfinished"]) == (2, 2, [])


SHARED_SIZES_LAUNCH = r'''
import ctypes

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, _pointers
from lanescope.cuda.toolchain import find_toolchain

SOURCE = """
extern "C" __global__ void static_tile(float* out) {
    __shared__ float tile[4096];
    volatile float* v = tile;
    v[threadIdx.x * 16] = threadIdx.x;
    out[threadIdx.x] = v[4095 - threadIdx.x];
}

extern "C" __global__ void dynamic_tile(float* out) {
    extern __shared__ float tile[];
    volatile float* v = tile;
    v[threadIdx.x * 16] = threadIdx.x;
    out[threadIdx.x] = v[4095 - threadIdx.x];
}
"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
module = driver.load(nvrtc.compile_cuda(SOURCE, "tiles.cu", options, find_toolchain().nvrtc).cubin)
out = driver.alloc(4 * 64)
values = [ctypes.c_uint64(out)]
for name, dynamic in (("static_tile", 0), ("dynamic_tile", 16384)):
    kernel = driver.function(module, name)
    driver._call_driver_function(
        "cuLaunchKernel", kernel, 1, 1, 1, 64, 1, 1, dynamic, None, _pointers(values), None
    )
driver._call_driver_function("cuCtxSynchronize")
driver.close()
'''
# The device limits that each launch file gives, with their numbers in CUdevice_attribute.
DEVICE_LIMITS = {
    "shared_bytes_per_sm": 81,
    "shared_bytes_per_block": 8,
    "shared_bytes_per_block_optin": 97,
    "reserved_shared_bytes_per_block": 111,
    "threads_per_sm": 39,
    "blocks_per_sm": 106,
    "registers_per_sm": 82,
    "sm_count": 16,
}


def device_attribute(driver, attribute):
    value = ctypes.c_int()
    driver._call_driver_function("cuDeviceGetAttribute", ctypes.byref(value), attribute, 0)
    return value.value


@needs_gpu
def test_recorder_gives_the_shared_memory_and_device_limits_of_each_launch(tmp_path):
    traces, _ = record_script(tmp_path, SHARED_SIZES_LAUNCH)
    static, dynamic = (trace.metadata for trace in traces)
    assert (static["kernel"], dynamic["kernel"]) == ("static_tile", "dynamic_tile")
    assert (static["static_shared_bytes"], dynamic["static_shared_bytes"]) == (16384, 0)
    driver = Driver()
    try:
        limits = {name: device_attribute(driver, number) for name, number in DEVICE_LIMITS.items()}
    finally:
        driver.close()
    block = limits["shared_bytes_per_block"]
    assert static["max_dynamic_shared_bytes"] == block - 16384
    assert dynamic["max_dynamic_shared_bytes"] == block
    for metadata in (static, dynamic):
        assert metadata["device"] == limits
        assert metadata["compiled_registers"] > 0
        # A launch without clusters gives no cluster sizes.
        assert metadata["cluster"] == [0, 0, 0]
        assert metadata["exited"] == metadata["threads"] == 64
        assert metadata["listing"] is bool(TOOLS.disassemblers)


REPEATED_LAUNCHES = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernel = count_kernel(driver, "scale_rows")
out = driver.alloc(4 * 64)
for iters in range(1, 6):
    launch(driver, kernel, out, iters)
driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


@needs_gpu
def test_recorder_records_only_the_first_launches_of_a_kernel_up_to_its_limit(tmp_path):
    traces, out_dir = record_script(tmp_path, REPEATED_LAUNCHES, launches=2)
    assert record_counts(traces) == [count_records(1), count_records(2)]
    manifest = recording_manifest(out_dir)
    assert (manifest["seen"], manifest["saved"], manifest["beyond_limit"]) == (5, 2, 3)


# A JIT compiler, such as XLA, gives kernels of the same name to the modules of many programs.
TWO_MODULES_OF_ONE_NAME = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
first = count_kernel(driver, "scale_rows")
second = count_kernel(driver, "scale_rows")
out = driver.alloc(4 * 64)
for kernel in (first, second, first, second, first, second):
    launch(driver, kernel, out, 1)
driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


@needs_gpu
def test_recorder_counts_the_launch_limit_apart_for_kernels_of_one_name_in_two_modules(tmp_path):
    _, out_dir = record_script(tmp_path, TWO_MODULES_OF_ONE_NAME, launches=2)
    manifest = recording_manifest(out_dir)
    assert (manifest["seen"], manifest["saved"], manifest["beyond_limit"]) == (6, 4, 2)


# Two copies of one kernel in two modules: the recorder takes the first two launches of the
# first, and --kernel leaves the module of the second unpatched. The script prints how much
# longer the later launches of the first take than those of the second. Where
# FROM_LIBRARY holds, the first kernel comes from cuLibraryGetKernel, and cuFuncGetModule
# refuses its handle.
LATER_LAUNCHES_TIMED = (
    COUNT_PRELUDE
    + r"""
import time

driver = Driver()
if FROM_LIBRARY:
    source = SOURCE.replace("count_tile", "timed_rows")
    options = [f"--gpu-architecture={driver.arch()}"]
    cubin = nvrtc.compile_cuda(source, "k.cu", options, find_toolchain().nvrtc).cubin
    library, recorded = ctypes.c_void_p(), ctypes.c_void_p()
    call = driver._call_driver_function
    call("cuLibraryLoadData", ctypes.byref(library), cubin, 0, None, None, 0, None, None)
    call("cuLibraryGetKernel", ctypes.byref(recorded), library, b"timed_rows")
else:
    recorded = count_kernel(driver, "timed_rows")
plain = count_kernel(driver, "plain_rows")
out = driver.alloc(4 * 64)
for _ in range(2):
    launch(driver, recorded, out, 20000)
driver._call_driver_function("cuCtxSynchronize")
seconds = []
for kernel in (recorded, plain, recorded, plain):
    start = time.perf_counter()
    for _ in range(20):
        launch(driver, kernel, out, 20000)
    driver._call_driver_function("cuCtxSynchronize")
    seconds.append(time.perf_counter() - start)
print("ratio", min(seconds[0::2]) / min(seconds[1::2]))
driver.close()
"""
)


@needs_gpu
@pytest.mark.parametrize("from_library", [False, True])
def test_launches_past_the_launch_limit_run_as_fast_as_unrecorded_kernels(tmp_path, from_library):
    script = LATER_LAUNCHES_TIMED.replace("FROM_LIBRARY", str(from_library))
    traces, _, done = record_within(tmp_path, script, 300, kernel="timed_rows", launches=2)
    assert done.returncode == 0, done.stderr
    assert record_counts(traces) == [count_records(20000)] * 2
    assert float(done.stdout.split()[-1]) < 3, done.stdout


# The launches of two kernels of one module take turns, so the module goes without its patches
# after the third launch of the first and needs them again for the second.
ONE_MODULE_TWO_KERNELS = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
source = SOURCE + SOURCE.replace("count_tile", "other_tile")
program = nvrtc.compile_cuda(source, "two.cu", options, find_toolchain().nvrtc)
module = driver.load(program.cubin)
first = driver.function(module, "count_tile")
second = driver.function(module, "other_tile")
out = driver.alloc(4 * 64)
for kernel, iters in ((first, 1), (first, 2), (first, 3), (second, 4), (first, 5), (second, 6)):
    launch(driver, kernel, out, iters)
    driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


@needs_gpu
def test_a_module_past_the_limit_of_one_kernel_records_the_next_launches_of_another(tmp_path):
    traces, out_dir = record_script(tmp_path, ONE_MODULE_TWO_KERNELS, launches=2)
    assert [(trace.metadata["kernel"], len(trace)) for trace in traces] == [
        ("count_tile", count_records(1)),
        ("count_tile", count_records(2)),
        ("other_tile", count_records(4)),
        ("other_tile", count_records(6)),
    ]
    manifest = recording_manifest(out_dir)
    assert (manifest["saved"], manifest["beyond_limit"], manifest["without_patches"]) == (4, 2, 0)


# Three threads each launch the kernels of a module in turn, always after launches of a kernel
# past its limit that may still run, while a fourth thread loads modules. Every launch writes
# to memory of its own, whose values show whether it ran whole.
SWITCHES_WHILE_LAUNCHING = (
    COUNT_PRELUDE
    + r"""
import numpy as np

KERNELS = 12
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
library = find_toolchain().nvrtc
names = [f"tile_{number}" for number in range(KERNELS)]
source = "".join(SOURCE.replace("count_tile", name) for name in names)
cubin = nvrtc.compile_cuda(source, "tiles.cu", options, library).cubin
expected = np.array([sum((t + i) % 64 for i in range(500)) for t in range(64)], dtype=np.float32)
wrong = []
loading = True


def launch_in_turn(stream, module, outs):
    driver._call_driver_function("cuCtxSetCurrent", driver._context)
    first, *others = [driver.function(module, name) for name in names]
    slot = 0
    for kernel in (first, first, *others):
        for turn in (kernel, first, first, kernel, first):
            launch(driver, turn, outs + 256 * slot, 500, stream)
            slot += 1
    driver._call_driver_function("cuStreamSynchronize", stream)


def keep_loading():
    driver._call_driver_function("cuCtxSetCurrent", driver._context)
    for _ in range(100):
        if loading:
            driver.load(cubin)


launches = 5 * (KERNELS + 1)
work = []
for _ in range(3):
    stream = ctypes.c_void_p()
    driver._call_driver_function("cuStreamCreate", ctypes.byref(stream), 0)
    work.append((stream, driver.load(cubin), driver.alloc(256 * launches)))
loader = threading.Thread(target=keep_loading)
threads = [threading.Thread(target=launch_in_turn, args=item) for item in work]
for thread in (loader, *threads):
    thread.start()
for thread in threads:
    thread.join()
loading = False
loader.join()
for _, _, outs in work:
    values = np.frombuffer(driver.download(outs, 256 * launches), dtype=np.float32)
    wrong.append(int((values.reshape(launches, 64) != expected).any(axis=1).sum()))
print("wrong", *wrong)
driver.close()
"""
)


@needs_gpu
def test_modules_lose_and_regain_their_patches_while_other_threads_launch_and_load(tmp_path):
    traces, out_dir, done = record_within(
        tmp_path, SWITCHES_WHILE_LAUNCHING, 240, launches=2, capacity=4096
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["wrong", "0", "0", "0"]
    assert record_counts(traces) == [count_records(500)] * (3 * 12 * 2)
    manifest = recording_manifest(out_dir)
    assert (manifest["unfinished"], manifest["without_patches"]) == ([], 0)


# The third launch of count_tile is past its limit, which takes the patches off its module
# before a graph launches the other kernel of the module. A second module loses its patches and
# goes before the graph.
GRAPH_AFTER_THE_LIMIT = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
source = SOURCE + SOURCE.replace("count_tile", "other_tile")
module = driver.load(nvrtc.compile_cuda(source, "two.cu", options, find_toolchain().nvrtc).cubin)
first, second = driver.function(module, "count_tile"), driver.function(module, "other_tile")
out = driver.alloc(4 * 64)
stream, graph, instance = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
driver._call_driver_function("cuStreamCreate", ctypes.byref(stream), 1)
for iters in (1, 2, 3, 4):
    launch(driver, first, out, iters, stream)
    driver._call_driver_function("cuStreamSynchronize", stream)
unloaded = driver.load(nvrtc.compile_cuda(SOURCE, "one.cu", options, find_toolchain().nvrtc).cubin)
for _ in range(4):
    launch(driver, driver.function(unloaded, "count_tile"), out, 1, stream)
    driver._call_driver_function("cuStreamSynchronize", stream)
driver._call_driver_function("cuModuleUnload", unloaded)
driver._call_driver_function("cuStreamBeginCapture_v2", stream, 0)
launch(driver, second, out, 10, stream)
driver._call_driver_function("cuStreamEndCapture", stream, ctypes.byref(graph))
driver._call_driver_function("cuGraphInstantiateWithFlags", ctypes.byref(instance), graph, 0)
for _ in range(2):
    driver._call_driver_function("cuGraphLaunch", instance, stream)
driver._call_driver_function("cuStreamSynchronize", stream)
driver.close()
"""
)


@needs_gpu
def test_a_graph_records_a_kernel_whose_module_had_lost_its_patches(tmp_path):
    traces, out_dir = record_script(tmp_path, GRAPH_AFTER_THE_LIMIT, launches=2)
    assert record_counts(traces) == [count_records(iters) for iters in (1, 2, 1, 1, 10, 10)]
    manifest = recording_manifest(out_dir)
    assert (manifest["unfinished"], manifest["modules_without_patches"]) == ([], 0)


@needs_gpu
def test_recorder_reuses_one_slot_larger_than_its_pinned_limit(tmp_path):
    # 4,194,304 records take 1.17 GB, above the 1 GiB that the recorder pins at most.
    traces, out_dir = record_script(tmp_path, REPEATED_LAUNCHES, capacity=1 << 22)
    assert record_counts(traces) == [count_records(iters) for iters in range(1, 6)]
    (process,) = out_dir.glob("process-*/process.json")
    assert json.loads(process.read_text())["pinned_slots"] == 1


@needs_gpu
def test_recorder_names_the_kernels_it_saw_when_its_filter_matches_none(tmp_path):
    traces, out_dir = record_script(tmp_path, REPEATED_LAUNCHES, kernel="nothing")
    assert traces == []
    manifest = recording_manifest(out_dir)
    assert (manifest["seen"], manifest["filtered"], manifest["kernels"]) == (5, 5, ["scale_rows"])


@needs_gpu
def test_recorder_counts_the_accesses_past_the_capacity_as_dropped(tmp_path):
    traces, _ = record_script(tmp_path, REPEATED_LAUNCHES, capacity=2, launches=1)
    taken = count_records(1)
    assert [(len(trace), trace.metadata["dropped"]) for trace in traces] == [(2, taken - 2)]


# Each launch waits for the one before it. The last runs the first kernel on two blocks.
LAUNCHES_PAST_THE_CAPACITY = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernels = {name: count_kernel(driver, name) for name in ("scale_rows", "other_rows")}
out = driver.alloc(4 * 128)
turns = [("scale_rows", 100), ("scale_rows", 100), ("other_rows", 100), ("scale_rows", 150),
         ("scale_rows", 150), ("scale_rows", 1), ("other_rows", 100)]
for name, iters in turns:
    launch(driver, kernels[name], out, iters)
    driver._call_driver_function("cuCtxSynchronize")
arguments = _pointers([ctypes.c_uint64(out), ctypes.c_int32(100)])
driver._call_driver_function(
    "cuLaunchKernel", kernels["scale_rows"], 2, 1, 1, 64, 1, 1, 0, None, arguments, None
)
driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


def buffer_uses(out_dir):
    """Return the capacity, the kept records, and the dropped ones of each launch."""
    launches = [json.loads(path.read_text()) for path in capture.launch_files(out_dir)]
    return [(info["capacity"], info["records"], info["dropped"]) for info in launches]


@needs_gpu
def test_a_launch_after_an_overflow_gets_a_buffer_for_every_access_of_its_kernel_and_shape(
    tmp_path,
):
    traces, out_dir = record_script(tmp_path, LAUNCHES_PAST_THE_CAPACITY, capacity=20)
    assert (count_records(100), count_records(150)) == (204, 304)
    assert buffer_uses(out_dir) == [
        (20, 20, 184),
        (204, 204, 0),
        (20, 20, 184),
        (204, 204, 100),
        (304, 304, 0),
        (304, count_records(1), 0),
        (204, 204, 0),
        (20, 20, 2 * 204 - 20),
    ]
    assert record_counts(traces) == [20, 204, 20, 204, 304, 6, 204, 20]
    assert recording_manifest(out_dir)["capacity"] == 20


@needs_gpu
def test_a_kernel_with_more_accesses_than_the_largest_capacity_keeps_the_first_size(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(capture, "largest_capacity", lambda: 250)
    _, out_dir = record_script(tmp_path, LAUNCHES_PAST_THE_CAPACITY, capacity=20)
    assert buffer_uses(out_dir)[3:6] == [(204, 204, 100), (20, 20, 284), (20, 6, 0)]


# Each launch waits for the one before it.
TWO_REPEATED_KERNELS = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
out = driver.alloc(4 * 64)
for name, launches in (("scale_rows", 4), ("other_rows", 3)):
    kernel = count_kernel(driver, name)
    for _ in range(launches):
        launch(driver, kernel, out, 100)
        driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


@needs_gpu
@pytest.mark.parametrize(
    ("whole_launches", "first_kernel", "second_kernel"),
    [(16, [20, 204, 204, 20], [20, 204, 20]), (0.9, [20] * 4, [20] * 3)],
)
def test_repeated_launches_take_an_eighth_of_the_disk_space_for_larger_buffers(
    tmp_path, monkeypatch, whole_launches, first_kernel, second_kernel
):
    whole = count_records(100) * capture.RECORD_DTYPE.itemsize
    limit = int(whole_launches * whole)
    monkeypatch.setattr(capture, "larger_record_bytes", lambda folder: limit)
    _, out_dir = record_script(tmp_path, TWO_REPEATED_KERNELS, capacity=20)
    assert [records for _, records, _ in buffer_uses(out_dir)] == first_kernel + second_kernel


# The second launches of the three kernels take 1.09 GB of records together, more than the
# 1 GiB that the recorder pins at most, and none waits for the one before it.
THREE_LARGE_KERNELS = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernels = [count_kernel(driver, name) for name in ("first", "second", "third")]
out = driver.alloc(4 * 64)
for _ in range(2):
    for kernel, iters in zip(kernels, (600_000, 650_000, 700_000)):
        launch(driver, kernel, out, iters)
    driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


@needs_gpu
def test_the_larger_buffers_of_several_kernels_stay_within_the_pinned_limit_together(tmp_path):
    build = build_recorder(tmp_path / "build", local_arch(), TOOLS)
    script = tmp_path / "launch.py"
    script.write_text(THREE_LARGE_KERNELS)
    out_dir = tmp_path / "record"
    command = [sys.executable, str(script)]
    assert capture.record_command(command, build, out_dir, capacity=1000) == 0
    needs = [count_records(iters) for iters in (600_000, 650_000, 700_000)]
    uses = [(1000, 1000, need - 1000) for need in needs] + [(need, need, 0) for need in needs]
    assert buffer_uses(out_dir) == uses
    (process,) = out_dir.glob("process-*/process.json")
    assert json.loads(process.read_text())["most_pinned_bytes"] <= 1 << 30
    for records in out_dir.glob("process-*/launch-*.bin"):
        records.unlink()


# The program ends after an event synchronization and keeps its context, as a program of the
# CUDA runtime does at exit.
EVENT_SYNCHRONIZED_LAUNCHES = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernel = count_kernel(driver)
out = driver.alloc(4 * 64)
driver.time_launches(kernel, (1, 1, 1), (64, 1, 1), [ctypes.c_uint64(out), ctypes.c_int32(4)], 3)
os._exit(0)
"""
)


@needs_gpu
def test_recorder_saves_the_launches_that_an_event_synchronization_finished(tmp_path):
    traces, _ = record_script(tmp_path, EVENT_SYNCHRONIZED_LAUNCHES)
    assert record_counts(traces) == [count_records(4)] * 3


def record_within(tmp_path, text, seconds, **settings):
    """Run a launch script under a new recorder within a time limit.

    Returns the traces, their folder, and the finished script, whose output the test reads.
    """
    build = build_recorder(tmp_path / "build", local_arch(), TOOLS)
    script = tmp_path / "launch.py"
    script.write_text(text)
    out_dir = tmp_path / "record"
    out_dir.mkdir()
    settings.setdefault("ctas", (0, 1 << 30))
    env = capture.environment(build, out_dir, **settings)
    done = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=seconds,
        check=False,
    )
    paths = capture.import_recording(out_dir, TOOLS.disassemblers)
    return [Trace.load(path) for path in paths], out_dir, done


def gpu_major():
    driver = Driver()
    try:
        return int(driver.arch().removeprefix("sm_")) // 10
    finally:
        driver.close()


needs_grid_cancel = pytest.mark.skipif(
    TOOLS.cuda_include is None or not has_gpu() or gpu_major() < 10,
    reason="a GPU of sm_100 or newer, whose blocks can cancel the rest of the grid, is needed",
)
# Each block of steal_blocks takes the blocks that have not started yet, and those never run,
# which leaves the exit count of the launch below its thread count. Each of the 4 warps of a
# block makes one global store for each block it takes.
STEAL_PRELUDE = r"""
import ctypes
import pathlib

from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, _pointers
from lanescope.cuda.toolchain import find_toolchain

SOURCE = '''
#include <cuda/work_stealing>
extern "C" __global__ void steal_blocks(float* out) {
    cuda::device::for_each_canceled_block<1>([&](dim3 block) {
        out[block.x * blockDim.x + threadIdx.x] = threadIdx.x;
    });
}
'''
BLOCKS = 4096
tools = find_toolchain()
driver = Driver()
options = [
    f"--gpu-architecture={driver.arch()}",
    f"--include-path={pathlib.Path(tools.cuda_include) / 'cccl'}",
    "-std=c++17",
]
program = nvrtc.compile_cuda(SOURCE, "steal.cu", options, tools.nvrtc)
kernel = driver.function(driver.load(program.cubin), "steal_blocks")
out = driver.alloc(4 * 128 * BLOCKS)
"""
STOLEN_STORES = 4 * 4096


def global_stores(traces):
    return [int((trace.space == Space.GLOBAL).sum()) for trace in traces]


@needs_grid_cancel
def test_recorder_saves_a_grid_cancelling_launch_that_nothing_synchronized_at_exit(tmp_path):
    text = (
        STEAL_PRELUDE
        + r"""
values = [ctypes.c_uint64(out)]
driver._call_driver_function(
    "cuLaunchKernel", kernel, BLOCKS, 1, 1, 128, 1, 1, 0, None, _pointers(values), None
)
"""
    )
    traces, _, done = record_within(tmp_path, text, 120)
    assert done.returncode == 0, done.stderr
    assert global_stores(traces) == [STOLEN_STORES]


@needs_grid_cancel
def test_recorder_saves_every_grid_cancelling_launch_that_an_event_synchronization_waited_for(
    tmp_path,
):
    text = (
        STEAL_PRELUDE
        + r"""
for _ in range(20):
    driver.time_launches(kernel, (BLOCKS, 1, 1), (128, 1, 1), [ctypes.c_uint64(out)], 1)
"""
    )
    traces, out_dir, done = record_within(tmp_path, text, 300)
    assert done.returncode == 0, done.stderr
    assert global_stores(traces) == [STOLEN_STORES] * 20
    assert any(trace.metadata["exited"] < trace.metadata["threads"] for trace in traces)
    manifest = recording_manifest(out_dir)
    assert (manifest["memory_limit"], manifest["unfinished"]) == (0, [])


# A second thread records launches while the main thread forks children that end through exit(),
# which runs the exit handlers in each child. A child still alive after 5 s gets its stack read
# by gdb, which the child allows. The program prints how many hung, how many of these hung inside
# the recorder, and how many lost their exit status or the text in the buffer of the C library.
FORK_WHILE_RECORDING = (
    COUNT_PRELUDE
    + r"""
import time

driver = Driver()
kernel = count_kernel(driver)
out = driver.alloc(4 * 64)
running = True


def keep_launching():
    driver._call_driver_function("cuCtxSetCurrent", driver._context)
    while running:
        launch(driver, kernel, out, 200)
        driver._call_driver_function("cuCtxSynchronize")


worker = threading.Thread(target=keep_launching)
worker.start()
time.sleep(0.5)
hung = in_recorder = lost = 0
for _ in range(10):
    reader, writer = os.pipe()
    child = os.fork()
    if child == 0:
        libc = ctypes.CDLL(None)
        libc.prctl(0x59616D61, ctypes.c_ulong(-1).value, 0, 0, 0)
        os.dup2(writer, 1)
        libc.printf(b"buffered")
        sys.exit(3)
    os.close(writer)
    deadline = time.time() + 5
    ended = (0, 0)
    while time.time() < deadline and ended == (0, 0):
        time.sleep(0.01)
        ended = os.waitpid(child, os.WNOHANG)
    if ended != (0, 0):
        lost += os.waitstatus_to_exitcode(ended[1]) != 3 or os.read(reader, 99) != b"buffered"
    else:
        hung += 1
        stack = subprocess.run(
            ["gdb", "-q", "-batch", "-p", str(child), "-ex", "bt"],
            capture_output=True, text=True, timeout=120, check=False,
        ).stdout
        in_recorder += "liblanescope_recorder" in stack
        os.kill(child, 9)
        os.waitpid(child, 0)
running = False
worker.join()
print("hung", hung, "in_recorder", in_recorder, "lost", lost)
"""
)


@needs_gpu
@pytest.mark.skipif(shutil.which("gdb") is None, reason="gdb reads the stack of a hung child")
def test_a_forked_child_exits_with_its_status_and_output_while_another_thread_records(
    tmp_path,
):
    traces, _, done = record_within(tmp_path, FORK_WHILE_RECORDING, 600)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["hung", "0", "in_recorder", "0", "lost", "0"]
    assert traces
    assert set(record_counts(traces)) == {count_records(200)}


MANY_LAUNCHES = (
    COUNT_PRELUDE
    + r"""
driver = Driver()
kernel = count_kernel(driver)
out = driver.alloc(4 * 64)
for _ in range(10_050):
    launch(driver, kernel, out, 1)
driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


@needs_gpu
@pytest.mark.parametrize(("launches", "warnings"), [(0, 1), (10_040, 0)])
def test_recorder_warns_once_about_many_launches_without_a_limit(tmp_path, launches, warnings):
    _, _, done = record_within(tmp_path, MANY_LAUNCHES, 300, capacity=8, launches=launches)
    assert done.returncode == 0, done.stderr
    assert done.stderr.count("has recorded 10,000 launches") == warnings
    assert ("--launches" in done.stderr) == bool(warnings)


CPP_KERNEL_LAUNCH = (
    COUNT_PRELUDE.replace('extern "C" ', "")
    + r"""
driver = Driver()
options = [f"--gpu-architecture={driver.arch()}"]
program = nvrtc.compile_cuda(SOURCE, "count.cu", options, find_toolchain().nvrtc)
kernel = driver.function(driver.load(program.cubin), "_Z10count_tilePfi")
out = driver.alloc(4 * 64)
launch(driver, kernel, out, 1)
driver._call_driver_function("cuCtxSynchronize")
driver.close()
"""
)


@needs_gpu
def test_recorder_matches_its_kernel_filter_with_the_cpp_name_of_a_kernel(tmp_path):
    traces, _ = record_script(tmp_path, CPP_KERNEL_LAUNCH, kernel="count_tile(float")
    assert [trace.metadata["kernel"] for trace in traces] == ["_Z10count_tilePfi"]


SPLIT_SOURCE = """
#include "patches.cu"

extern "C" __global__ void two_pcs(void* buffer) {
    const unsigned lane = threadIdx.x % 32;
    LaneScopeSharedAccess(buffer, 0x1000 + 0x10 * (lane & 1),
                          reinterpret_cast<void*>(4ull * lane), 4, 0x1, nullptr);
}
"""


@needs_gpu
def test_patches_split_the_lanes_of_one_call_by_pc():
    assert TOOLS.nvrtc is not None
    driver = Driver()
    try:
        options = [f"--gpu-architecture={driver.arch()}", f"--include-path={RECORDER_DIR}"]
        program = nvrtc.compile_cuda(SPLIT_SOURCE, "two_pcs.cu", options, TOOLS.nvrtc)
        assert program.cubin is not None
        kernel = driver.function(driver.load(program.cubin), "two_pcs")
        size = capture.BUFFER_BYTES + 4 * capture.RECORD_DTYPE.itemsize
        buffer = driver.alloc(size)
        # The first CTA, the CTA count, the address of the counters, the address of the
        # records, the records taken, the exits, the capacity, and a reserved word, then the
        # counters, count and exited.
        header = struct.pack("<6Q2I", 0, 1, buffer + 56, buffer + 72, 0, 0, 4, 0)
        driver.upload(buffer, header + struct.pack("<2Q", 0, 0))
        driver.launch(kernel, (1, 1, 1), (32, 1, 1), [ctypes.c_uint64(buffer)])
        data = driver.download(buffer, size)
        driver.free(buffer)
    finally:
        driver.close()
    # Without a block exit, which gives the host the count, the header holds the records taken.
    (count,) = struct.unpack_from("<Q", data, 32)
    records = np.frombuffer(data[capture.BUFFER_BYTES :], dtype=capture.RECORD_DTYPE)[:count]
    assert sorted(zip(records["pc"].tolist(), records["mask"].tolist(), strict=True)) == [
        (0x1000, 0x55555555),
        (0x1010, 0xAAAAAAAA),
    ]
