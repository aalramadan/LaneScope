import copy
import json
import os
import pathlib
import shutil
from collections.abc import Iterator
from typing import Any

import pytest
from conftest import served
from test_gui_server import get_json

from lanescope import demos
from lanescope.gui import server as gui
from lanescope.gui import tpu_results

RANKINGS = pathlib.Path(__file__).parent / "data" / "tpu_rankings"
CHECK: dict[str, Any] = {
    "target": {"path": "kernel.py", "function": "matmul", "inputs": "inputs"},
    "chip": {
        "name": "v5e",
        "topology": "v5e:1x1",
        "vmem_limit": 16777216,
        "physical_vmem": 134217728,
        "tensor_cores": 1,
        "megacore": False,
    },
    "defaults": {"bm": 256},
    "current": {
        "params": {"bm": 256},
        "seconds": 1.5,
        "error": "",
        "vmem_limit": 16777216,
        "kernels": [
            {
                "name": "kernel.1",
                "cycles": 320042,
                "bundles": 800,
                "units": {"MATMUL": [1600, 3200]},
                "spill_stores": 19,
                "fills": 18,
                "vector_registers": 70,
                "vmem": [
                    {"role": "scratch", "shape": "f32[256,256]", "size": 262144},
                    {"role": "input 0", "shape": "bf16[256,512]", "size": 524288},
                ],
                "lines": [
                    {
                        "path": "kernel.py",
                        "line": 14,
                        "instructions": 900,
                        "bundles": 400,
                        "opcodes": {"vor": 1, "vld": 400, "vst": 3, "vadd": 2},
                        "text": "total += jnp.dot(x, y)",
                    }
                ],
                "unplaced_instructions": 4,
            }
        ],
        "grid_gaps": ["the grid reaches 1 of 2 along dimension 0 of args[0]"],
        "loaded_decisions": [{"kind": "branch", "path": "kernel.py", "line": 9}],
    },
    "others": [],
    "seconds": 1.6,
    "jobs": 1,
    "versions": {"jax": "0.12.2"},
}


def listing(*roots):
    return tpu_results.listing(roots, [root.name for root in roots])


def saved(folder, name, data):
    path = folder / name
    path.write_text(json.dumps(data))
    return path


def compiled(cycles, spills=0, gaps=(), vmem=0, **params) -> dict[str, Any]:
    kernel: dict[str, Any] = {"name": "k", "cycles": cycles, "fills": spills}
    kernel["vmem"] = [{"role": "input 0", "shape": "", "size": vmem}]
    return {
        "params": params,
        "vmem_limit": 16777216,
        "kernels": [kernel],
        "grid_gaps": list(gaps),
    }


def test_a_check_gives_the_facts_and_the_warnings_that_the_command_prints(tmp_path):
    saved(tmp_path, "check.json", CHECK)

    [result] = listing(tmp_path)["results"]

    assert (result["id"], result["kind"], result["chip"]) == ("0/check.json", "check", "v5e")
    assert result["target"] == "kernel.py:matmul"
    assert result["notes"] == [
        "The result may be wrong, since the grid reaches 1 of 2 along dimension 0 of args[0]."
    ]
    assert result["loaded"] == [
        "The estimate takes each value that a kernel loads from memory as zero. Such a value"
        " decides the branch at kernel.py:9, and a run on real data may take more or fewer cycles."
    ]
    [kernel] = result["kernels"]
    assert (kernel["cycles"], kernel["spill_stores"], kernel["fills"]) == (320042, 19, 18)
    assert (kernel["vmem_bytes"], kernel["vmem_limit"]) == (786432, 16777216)
    assert [buffer["role"] for buffer in kernel["buffers"]] == ["input 0", "scratch"]
    [line] = kernel["lines"]
    assert (line["place"], line["text"]) == ("kernel.py:14", "total += jnp.dot(x, y)")
    assert line["opcodes"] == [("vld", 400), ("vst", 3), ("vadd", 2)]


def test_a_result_never_makes_the_page_read_the_files_that_it_names(tmp_path):
    secret = tmp_path / "secret.py"
    secret.write_text("password = 1\n")
    data = copy.deepcopy(CHECK)
    data["current"]["kernels"][0]["lines"] = [{"path": str(secret), "line": 1, "bundles": 1}]
    saved(tmp_path, "check.json", data)

    assert "password" not in json.dumps(listing(tmp_path))


def test_a_check_that_fails_says_why(tmp_path):
    data = copy.deepcopy(CHECK)
    data["current"] |= {"error": "ValueError: bad block", "kernels": []}
    saved(tmp_path, "check.json", data)

    [result] = listing(tmp_path)["results"]

    assert result["failure"] == "does not compile: ValueError: bad block"


def test_a_search_ranks_by_cycles_and_lists_its_failures_with_the_reason():
    [result] = listing(RANKINGS / "suggest.json")["results"]

    assert result["kind"] == "suggest"
    assert result["names"] == ["bm", "bk", "bn"]
    assert [row["cycles"] for row in result["settings"]] == [100, 200, 300, 400, 500, 600]
    assert result["settings"][0]["marks"] == ["fewest cycles"]
    assert result["settings"][0]["current"] is True
    [failed] = result["failed"]
    assert failed["values"] == ["1024", "1024", "1024"]
    assert failed["reason"].startswith("does not fit in the VMEM limit of 16.00 MiB")


def test_a_search_marks_the_best_whole_and_spill_free_settings_and_no_empty_grid(tmp_path):
    data = CHECK | {
        "current": compiled(400, bm=1, bk=8),
        "others": [
            compiled(0, bm=9, bk=8),
            compiled(100, spills=5, gaps=["the grid falls short"], bm=2, bk=8),
            compiled(200, spills=3, vmem=2**25, bm=3, bk=8),
        ],
    }
    saved(tmp_path, "suggest.json", data)

    [result] = listing(tmp_path)["results"]

    rows = {row["values"][0]: row for row in result["settings"]}
    assert result["fixed"] == "bk=8"
    assert {name: row["marks"] for name, row in rows.items()} == {
        "9": [],
        "2": ["fewest cycles"],
        "3": ["fewest over the whole arrays"],
        "1": ["fewest without spills"],
    }
    assert "no cycles" in rows["9"]["notes"][0]
    assert rows["2"]["notes"] == ["The result may be wrong, since the grid falls short."]
    assert rows["3"]["notes"] == [
        "The buffers exceed the VMEM limit, yet the compiler accepted them."
    ]


def test_a_long_error_is_cut_and_kept_whole_beside_it(tmp_path):
    error = "ValueError: " + "x" * 400
    data = CHECK | {"others": [compiled(1, bm=2) | {"error": error, "kernels": []}]}
    saved(tmp_path, "suggest.json", data)

    [failed] = listing(tmp_path)["results"][0]["failed"]

    assert len(failed["reason"]) < 230
    assert failed["whole"] == error


def test_a_timing_compares_the_outputs_and_holds_no_estimate_of_its_own():
    [result] = listing(RANKINGS / "time.json")["results"]

    assert result["kind"] == "time"
    assert result["estimate"] is None
    assert result["settings"][0]["median_seconds"] == 9e-05
    outputs = {tuple(row["values"]): row["output"] for row in result["settings"]}
    assert outputs["256", "512", "256"] == "reference"
    assert outputs["512", "1024", "256"] == "differs"
    assert outputs["512", "512", "256"] == "-"
    assert result["failed"][0]["reason"] == "fails: RESOURCE_EXHAUSTED: out of memory"


def test_a_timing_takes_its_estimates_from_the_search_of_the_same_function_beside_it(tmp_path):
    for name in ("suggest.json", "time.json"):
        shutil.copy(RANKINGS / name, tmp_path / name)
    search = json.loads((RANKINGS / "suggest.json").read_text())
    saved(tmp_path, "check.json", search | {"others": []})

    timed = next(item for item in listing(tmp_path)["results"] if item["kind"] == "time")

    assert timed["estimate"]["file"] == "suggest.json"
    pairs = {
        tuple(row["values"]): cycles
        for row, cycles in zip(timed["settings"], timed["estimate"]["cycles"], strict=True)
    }
    assert pairs["256", "512", "256"] == 100
    assert pairs["512", "1024", "256"] == 500
    assert pairs["1024", "1024", "1024"] is None


def test_a_timing_takes_no_estimate_from_another_function(tmp_path):
    shutil.copy(RANKINGS / "time.json", tmp_path / "time.json")
    search = json.loads((RANKINGS / "suggest.json").read_text())
    search["target"]["function"] = "other"
    saved(tmp_path, "suggest.json", search)

    timed = next(item for item in listing(tmp_path)["results"] if item["kind"] == "time")

    assert timed["estimate"] is None


def test_broken_and_foreign_files_are_skipped_with_their_reason(tmp_path):
    saved(tmp_path, "check.json", CHECK)
    saved(tmp_path, "package.json", {"name": "x"})
    saved(tmp_path, "run.json", {"command": ["./app"]})
    (tmp_path / "broken.json").write_text("{")
    os.mkfifo(tmp_path / "pipe.json")
    with (tmp_path / "large.json").open("wb") as file:
        file.truncate(tpu_results.MAX_BYTES + 1)
    (tmp_path / "gone.json").symlink_to(tmp_path / "nowhere")

    data = listing(tmp_path)

    assert [result["name"] for result in data["results"]] == ["check.json"]
    reasons = {file["name"]: file["reason"] for file in data["skipped"]}
    assert set(reasons) == {
        "package.json", "broken.json", "pipe.json", "large.json", "gone.json"
    }  # fmt: skip
    assert reasons["package.json"] == "it holds no result of lanescope tpu"
    assert reasons["pipe.json"] == "it is no regular file"
    assert reasons["large.json"] == "it is larger than 16 MiB"


def places(value: Any, path: tuple = ()) -> Iterator[tuple]:
    """Yield the path of every value inside a JSON value."""
    yield path
    items = value.items() if isinstance(value, dict) else ()
    if isinstance(value, list):
        items = enumerate(value)
    for key, item in items:
        yield from places(item, (*path, key))


@pytest.mark.parametrize("odd", [None, [], {}, "x", "9" * 5000, -1, 2**70, float("nan"), [[]]])
def test_any_odd_value_in_a_result_is_shown_or_skipped_without_a_crash(tmp_path, odd):
    timing = json.loads((RANKINGS / "time.json").read_text())
    for number, sample in enumerate((CHECK, timing)):
        for index, path in enumerate(list(places(sample))[1:]):
            data = copy.deepcopy(sample)
            holder = data
            for key in path[:-1]:
                holder = holder[key]
            holder[path[-1]] = odd
            saved(tmp_path, f"{number}-{index}.json", data)

    data = listing(tmp_path)

    json.dumps(data, allow_nan=False)
    assert len(data["results"]) + len(data["skipped"]) > 50


def test_an_overflow_error_with_an_odd_size_is_skipped(tmp_path):
    data = copy.deepcopy(CHECK)
    error = "out of memory space vmem. Scoped allocation with size 1.2.3M"
    data["current"] |= {"error": error, "kernels": []}
    saved(tmp_path, "check.json", data)

    assert [file["name"] for file in listing(tmp_path)["skipped"]] == ["check.json"]


def test_a_folder_lists_only_its_first_files_and_says_it(tmp_path, monkeypatch):
    monkeypatch.setattr(tpu_results, "MAX_FILES", 2)
    for name in ("a.json", "b.json", "c.json"):
        saved(tmp_path, name, CHECK)

    data = listing(tmp_path)

    assert [result["name"] for result in data["results"]] == ["a.json", "b.json"]
    assert data["cut"] == 2


def test_the_server_answers_the_results_of_a_file_and_of_a_folder(tmp_path):
    demos.transpose_trace().save(tmp_path / "transpose.npz")
    (tmp_path / "tpu").mkdir()
    saved(tmp_path / "tpu", "check.json", CHECK)
    with served([tmp_path, RANKINGS / "suggest.json"]) as server:
        data = get_json(server, "/api/tpu")
        traces = get_json(server, "/api/traces")["traces"]

    assert [result["id"] for result in data["results"]] == ["0/tpu/check.json", "1/suggest.json"]
    assert [trace["name"] for trace in traces] == ["transpose.npz"]


@pytest.fixture
def started(monkeypatch, capsys):
    """Return a function that starts and stops the page for paths and returns its messages."""
    monkeypatch.setattr(gui.GuiServer, "serve_forever", lambda self: None)

    def start(*paths):
        gui.serve(list(paths), port=0)
        return capsys.readouterr().err

    return start


def test_starting_the_page_on_tpu_results_alone_warns_of_no_missing_trace(started):
    assert started(RANKINGS) == ""


def test_starting_the_page_names_the_skipped_files_and_the_missing_traces(started, tmp_path):
    paths = [saved(tmp_path, f"{number}.json", {}) for number in range(7)]

    messages = started(*paths)

    assert "lanescope: skipped 0.json, since it holds no result of lanescope tpu" in messages
    assert "lanescope: skipped 2 more JSON files without a TPU result" in messages
    assert "found no trace files" in messages
