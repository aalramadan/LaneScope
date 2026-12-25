import asyncio
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading

import pytest
from conftest import lane_exchange

import lanescope
from lanescope import demos, mcp_server
from lanescope.cuda import toolchain
from lanescope.cuda.driver import Driver, DriverError
from lanescope.trace import Access, Kind, Space, Trace

try:
    from mcp.client.client import Client
    from mcp.types import ListRootsResult, Root, TextContent
except ImportError:  # The MCP SDK is an optional dependency.
    Client = ListRootsResult = Root = TextContent = None

SOURCE = pathlib.Path(__file__).parent.parent / "src"
pytestmark = pytest.mark.skipif(mcp_server.MCPServer is None, reason="the MCP SDK is needed")


def call(name, arguments, allow_run=False, roots=None):
    """Call a tool through a client that names the given folders as its roots, if any."""
    assert Client is not None and ListRootsResult is not None and Root is not None
    client_type, result_type, root_type = Client, ListRootsResult, Root

    async def list_roots(context):
        return result_type(roots=[root_type(uri=folder.as_uri()) for folder in roots])

    async def run():
        server = mcp_server.build_mcp_server(allow_run)
        callback = list_roots if roots is not None else None
        async with client_type(server, list_roots_callback=callback) as client:
            tools = await client.list_tools()
            result = await client.call_tool(name, arguments)
            return [tool.name for tool in tools.tools], result

    return asyncio.run(run())


def test_server_lists_the_six_tools(tmp_path):
    path = tmp_path / "t.npz"
    demos.transpose_trace().save(path)
    names, _ = call("explain", {"trace_path": str(path)})
    assert sorted(names) == ["compare", "explain", "lanes", "suggest", "summary", "whatif"]


def test_summary_tool_ranks_the_lines_of_a_recording_and_names_their_trace(tmp_path):
    demos.transpose_trace().save(tmp_path / "trace-0.npz")
    demos.row_sums_trace().save(tmp_path / "trace-1.npz")
    _, result = call("summary", {"recording_path": str(tmp_path), "limit": 1})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    data = json.loads(content.text)
    assert data["traces"] == 2
    shared = [line for line in data["lines"] if line["unit"] == "wavefronts"]
    assert len(shared) == 1
    assert shared[0]["worst"]["id"] == str(tmp_path / "trace-0.npz")
    assert shared[0]["excessive"] == 3968


def test_summary_tool_adds_up_one_named_kernel_on_request(tmp_path):
    demos.transpose_trace().save(tmp_path / "trace-0.npz")
    demos.histogram_trace().save(tmp_path / "trace-1.npz")
    data = mcp_server.summary(str(tmp_path), kernel="hist")
    assert [entry["name"] for entry in data["kernels"]] == ["histogram"]


def test_summary_tool_gives_one_entry_per_template_with_its_instances(tmp_path):
    for index, kernel in enumerate(["void ns::tile<4>(float*)", "void ns::tile<8>(float*)"]):
        trace = demos.transpose_trace()
        trace.metadata["kernel"] = kernel
        trace.save(tmp_path / f"trace-{index}.npz")
    (entry,) = mcp_server.summary(str(tmp_path))["kernels"]
    assert entry["template"] == "ns::tile"
    assert sorted(found["name"] for found in entry["instances"]) == ["tile<4>", "tile<8>"]


def test_summary_tool_gives_the_kernel_times_stored_with_the_recording(tmp_path):
    demos.transpose_trace().save(tmp_path / "trace-0.npz")
    times = {"launches": [1, 1], "nanoseconds": [800, 1_000], "shortest": 800, "longest": 1_000}
    result = {"format": 1, "rounds": 2, "kernels": {"transpose": times}}
    (tmp_path / "kernel-times.json").write_text(json.dumps(result))
    data = mcp_server.summary(str(tmp_path))
    assert data["kernels"][0]["time_ns"] == 900
    assert data["times"][0]["total_ns"] == 900


def test_summary_and_compare_tools_keep_the_counts_of_a_run_with_broken_kernel_times(tmp_path):
    for name in ("before", "after"):
        (tmp_path / name).mkdir()
        demos.transpose_trace().save(tmp_path / name / "trace-0.npz")
    broken = tmp_path / "after" / "kernel-times.json"
    broken.write_text('{"format": 1, "rounds": 2, "kern')
    data = mcp_server.summary(str(tmp_path / "after"))
    assert (data["traces"], data["times"]) == (1, [])
    assert [unread["file"] for unread in data["unreadable_times"]] == [str(broken)]
    compared = mcp_server.compare(str(tmp_path / "before"), str(tmp_path / "after"))
    assert compared["kernels"][0]["after"]["wavefronts"]["excessive"] == 3968
    assert [unread["file"] for unread in compared["unreadable_times"]] == [str(broken)]


def test_compare_tool_gives_the_counts_of_each_template_before_and_after(tmp_path):
    for name in ("before", "after"):
        (tmp_path / name).mkdir()
        demos.transpose_trace().save(tmp_path / name / "trace-0.npz")
    demos.histogram_trace().save(tmp_path / "after" / "trace-1.npz")
    _, result = call(
        "compare",
        {"before_path": str(tmp_path / "before"), "after_path": str(tmp_path / "after")},
    )
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    data = json.loads(content.text)
    (row,) = data["kernels"]
    assert row["before"]["wavefronts"] == row["after"]["wavefronts"]
    assert [entry["name"] for entry in data["only_after"]] == ["histogram"]
    assert data["timed"] == {"before": None, "after": None}


def test_summary_tool_names_a_missing_folder():
    with pytest.raises(ValueError, match="no such file or folder"):
        mcp_server.summary("/no/such/recording")


def test_explain_tool_returns_the_counters(tmp_path):
    path = tmp_path / "t.npz"
    demos.transpose_trace().save(path)
    _, result = call("explain", {"trace_path": str(path)})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    data = json.loads(content.text)
    assert data["instructions"][0]["excessive"] == 3968


def test_whatif_tool_needs_a_change():
    with pytest.raises(ValueError, match="pad_row_bytes"):
        mcp_server.whatif("unused.npz", 0, 4096)


def test_tool_errors_reach_the_agent_with_their_reason(tmp_path):
    path = tmp_path / "t.npz"
    demos.transpose_trace().save(path)
    _, result = call("lanes", {"trace_path": str(path), "pc": "0x999"})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    assert result.is_error
    assert "no memory access at pc 0x999" in content.text


def test_suggest_tool_takes_a_known_buffer(tmp_path):
    path = tmp_path / "t.npz"
    demos.transpose_trace().save(path)
    data = mcp_server.suggest(str(path), buffer_start=0, buffer_size=4096, limit=1)
    assert data["buffer"] == {"start": 0, "size": 4096}


def test_whatif_tool_needs_the_swizzle_base():
    with pytest.raises(ValueError, match="swizzle_base"):
        mcp_server.whatif("unused.npz", 0, 4096, swizzle_bits=5, swizzle_shift=5)


def test_whatif_tool_rejects_a_padding_and_a_swizzle_together():
    with pytest.raises(ValueError, match="only one of a padding, a swizzle, a column layout"):
        mcp_server.whatif("unused.npz", 0, 4096, pad_row_bytes=128, pad_bytes=4, swizzle_bits=5)


def test_whatif_tool_needs_the_pad_of_a_padding():
    with pytest.raises(ValueError, match="pad_bytes above zero"):
        mcp_server.whatif("unused.npz", 0, 4096, pad_row_bytes=128)


def test_suggest_tool_needs_the_size_of_a_buffer_with_a_start():
    with pytest.raises(ValueError, match="buffer_size"):
        mcp_server.suggest("unused.npz", buffer_start=4096)


def test_suggest_tool_rejects_a_negative_limit(tmp_path):
    path = tmp_path / "t.npz"
    demos.transpose_trace().save(path)
    _, result = call("suggest", {"trace_path": str(path), "limit": -1})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    assert result.is_error
    assert "limit" in content.text


def test_server_reports_the_version_of_lanescope():
    assert Client is not None
    client_type = Client

    async def run():
        async with client_type(mcp_server.build_mcp_server()) as client:
            return client.server_info

    info = asyncio.run(run())
    assert info is not None and info.version == lanescope.__version__


@pytest.mark.parametrize(
    ("options", "added"),
    [([], []), (["--allow-run"], ["record", "time", "tpu_check", "tpu_suggest"])],
)
def test_lanescope_mcp_serves_the_tools_over_standard_input_and_output(options, added):
    client = {"name": "test", "version": "1"}
    hello = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": client}
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": hello},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    process = subprocess.Popen(
        [sys.executable, "-m", "lanescope", "mcp", *options],
        env=dict(os.environ, PYTHONPATH=str(SOURCE)),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None and process.stdout is not None
    # The server drops the requests still open when its input ends, so the input stays open
    # until the last reply arrives.
    watchdog = threading.Timer(120, process.kill)
    watchdog.start()
    replies = {}
    try:
        for message in messages:
            process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()
        while 2 not in replies and (line := process.stdout.readline()):
            reply = json.loads(line)
            replies[reply["id"]] = reply["result"]
    finally:
        process.stdin.close()
        process.wait()
        watchdog.cancel()
    assert process.returncode == 0
    assert replies[1]["serverInfo"]["name"] == "lanescope"
    assert sorted(tool["name"] for tool in replies[2]["tools"]) == sorted(
        ["compare", "explain", "lanes", "suggest", "summary", "whatif", *added]
    )


def test_whatif_tool_stores_the_rows_of_a_buffer_by_columns(tmp_path):
    path = tmp_path / "t.npz"
    demos.transpose_trace().save(path)
    data = mcp_server.whatif(str(path), 0, 4096, columns_row_bytes=128, columns_element_bytes=4)
    assert data["params"] == {"kind": "columns", "row_bytes": 128, "element_bytes": 4, "rows": 32}


def test_whatif_tool_needs_the_element_size_of_a_column_layout():
    with pytest.raises(ValueError, match="columns_element_bytes"):
        mcp_server.whatif("unused.npz", 0, 4096, columns_row_bytes=128)


def test_whatif_tool_rejects_a_swizzle_and_a_column_layout_together():
    with pytest.raises(ValueError, match="only one of"):
        mcp_server.whatif(
            "unused.npz", 0, 4096, swizzle_bits=5, swizzle_base=2, columns_row_bytes=128
        )


def test_suggest_tool_gives_the_code_for_a_chosen_element_size(tmp_path):
    path = tmp_path / "t.npz"
    demos.matmul_tile_trace().save(path)
    data = mcp_server.suggest(str(path), limit=1, element_bytes=2)
    labels = [form["label"] for form in data["changes"][0]["forms"]]
    assert "Index i of 2-byte elements" in labels


@pytest.mark.parametrize("limit", [-1, -3])
def test_summary_tool_rejects_a_negative_limit(tmp_path, limit):
    demos.transpose_trace().save(tmp_path / "trace-0.npz")
    _, result = call("summary", {"recording_path": str(tmp_path), "limit": limit})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    assert result.is_error
    assert "limit must be zero or more" in content.text


def test_the_server_says_on_stderr_that_it_speaks_mcp_and_how_a_client_adds_it(monkeypatch, capsys):
    class Idle:
        def __init__(self, allow_run=False):
            self.allow_run = allow_run

        def run(self, transport):
            assert transport == "stdio"

    monkeypatch.setattr(mcp_server, "build_mcp_server", Idle)
    mcp_server.serve()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "lanescope: this server speaks MCP on stdio and waits for a client. A client adds it "
        "as the command lanescope with the argument mcp. It offers the tools that read "
        "recordings; lanescope mcp --allow-run adds record, time, tpu_check, and "
        "tpu_suggest, which run programs.\n"
    )
    mcp_server.serve(allow_run=True)
    assert "It offers record, time, tpu_check, and tpu_suggest, which run programs" in (
        capsys.readouterr().err
    )


def test_the_tool_descriptions_name_every_key_of_the_fix_search():
    description = mcp_server.suggest.__doc__ or ""
    for key in (
        "note",
        "tried",
        "screened",
        "passed_over",
        "split_pcs",
        "split_accesses",
        "wide_accesses",
        "storage_order",
        "counts_above",
        "dependent_instructions",
        "ranks_dependent",
        "forms",
    ):
        assert key in description


def test_the_whatif_description_names_the_accesses_that_a_change_needs_split():
    assert "split_accesses" in (mcp_server.whatif.__doc__ or "")


@pytest.mark.parametrize(("kept", "excess"), [(["0x930", "0x1110"], 0), (None, 19200)])
def test_whatif_leaves_the_stores_of_the_kept_pcs_in_place(tmp_path, coarse_bin_mask, kept, excess):
    coarse_bin_mask.save(tmp_path / "mask.npz")
    data = mcp_server.whatif(
        str(tmp_path / "mask.npz"), 0x400, 16384, columns_row_bytes=64, columns_element_bytes=4,
        kept_pcs=kept,
    )  # fmt: skip
    assert sum(item["after"]["excessive"] for item in data["instructions"]) == excess


def descriptions():
    """Return the description of each tool as a client lists it."""
    assert Client is not None
    client_type = Client

    async def run():
        async with client_type(mcp_server.build_mcp_server()) as client:
            return {tool.name: tool.description or "" for tool in (await client.list_tools()).tools}

    return asyncio.run(run())


def test_each_tool_description_names_what_the_tool_adds_since_the_launch_and_scope_checks():
    found = descriptions()
    keys = {
        "explain": [
            "limited_by", "registers", "data_dependent", "excess_range", "without_opcode_rules",
        ],
        "lanes": ["lanescope suggest", "recorded values"],
        "whatif": ["by_registers", "blocks_before", "limit_after"],
        "suggest": [
            "warps_lowered", "warps_with_excess", "dependent_fewest", "layout_helps",
            "fewest_warps_lowered", "limited_by", "registers",
        ],
        "summary": [
            "beyond_ctas", "largest_grid", "launch_blocks", "excess_range", "guessed_zero_fill",
            "suggest ranks",
        ],
        "compare": ["commands", "only_before", "beyond_ctas"],
    }  # fmt: skip
    for tool, names in keys.items():
        missing = [name for name in names if name not in found[tool]]
        assert missing == [], tool
    assert "which no layout removes" not in found["summary"]


def test_lanes_tool_of_an_instruction_that_follows_its_values_points_to_suggest(tmp_path):
    path = tmp_path / "histogram.npz"
    demos.histogram_trace().save(path)
    _, result = call("lanes", {"trace_path": str(path), "pc": hex(demos.PC_ADD_BIN)})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    assert "lanescope suggest ranks each change on the recorded values" in content.text


def test_summary_and_compare_tools_give_the_blocks_a_recording_left_out_and_each_command(
    tmp_path,
):
    for name in ("before", "after"):
        folder = tmp_path / name
        folder.mkdir()
        trace = demos.transpose_trace()
        trace.metadata["grid"] = [3_125, 1, 1]
        trace.save(folder / "trace-0.npz")
        run = {"format": 1, "command": ["./app", name], "cwd": "/", "kernel": "", "ctas": [0, 64]}
        (folder / "run.json").write_text(json.dumps(run))
    _, result = call("summary", {"recording_path": str(tmp_path / "after")})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    (scope,) = json.loads(content.text)["partial_recordings"]
    assert (scope["ctas"], scope["beyond_ctas"], scope["largest_grid"]) == ([0, 64], 1, 3_125)
    _, result = call(
        "compare",
        {"before_path": str(tmp_path / "before"), "after_path": str(tmp_path / "after")},
    )
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    data = json.loads(content.text)
    assert data["commands"] == {"before": ["./app", "before"], "after": ["./app", "after"]}
    assert data["partial_recordings"]["before"][0]["beyond_ctas"] == 1


def test_explain_tool_gives_the_limits_that_set_the_blocks_per_sm(tmp_path, crowded_transpose):
    path = tmp_path / "crowded.npz"
    crowded_transpose.save(path)
    _, result = call("explain", {"trace_path": str(path)})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    assert json.loads(content.text)["launch"]["limited_by"] == ["shared", "threads"]


def test_suggest_tool_gives_the_launch_of_each_change_and_keeps_only_the_same_launch(
    tmp_path, crowded_transpose
):
    path = tmp_path / "crowded.npz"
    crowded_transpose.save(path)
    every = mcp_server.suggest(str(path), limit=2)
    assert [change["launch"]["outcome"] for change in every["changes"]] == [
        "same launch",
        "fewer blocks",
    ]
    kept = mcp_server.suggest(str(path), limit=2, same_launch=True)
    assert all(change["launch"]["outcome"] == "same launch" for change in kept["changes"])
    assert kept["launch_left_out"] > 0


def test_explain_suggest_and_whatif_tools_take_the_launch_that_lanescope_time_measured(
    tmp_path, crowded_transpose, timed
):
    path = tmp_path / "trace-0.npz"
    crowded_transpose.save(path)
    timed(tmp_path, "transpose", dynamic=2048)
    assert mcp_server.explain(str(path))["launch"]["shared_bytes"] == 18_048
    changes = mcp_server.suggest(str(path), limit=2)["changes"]
    assert not any(change["launch"]["lower_bound"] for change in changes)
    changed = mcp_server.whatif(str(path), 0, 4096, pad_row_bytes=128, pad_bytes=4)
    assert (changed["launch"]["bytes_before"], changed["launch"]["lower_bound"]) == (18_048, False)


def test_explain_and_whatif_tools_give_the_launch(tmp_path, crowded_transpose):
    path = tmp_path / "crowded.npz"
    crowded_transpose.save(path)
    assert mcp_server.explain(str(path))["launch"]["blocks"]["blocks"] == 6
    changed = mcp_server.whatif(str(path), 0, 4096, pad_row_bytes=128, pad_bytes=4)
    assert changed["launch"]["blocks_after"]["blocks"] == 5


def test_summary_and_compare_tools_say_what_a_recording_left_out_and_how_two_differ(tmp_path):
    for name, ctas in (("before", [0, 64]), ("after", [0, 8])):
        (tmp_path / name).mkdir()
        demos.transpose_trace().save(tmp_path / name / "trace-0.npz")
        run = {"format": 1, "command": ["./app"], "cwd": "/", "kernel": "", "ctas": ctas}
        (tmp_path / name / "run.json").write_text(json.dumps(run))
    (scope,) = mcp_server.summary(str(tmp_path / "after"))["partial_recordings"]
    assert scope["ctas"] == [0, 8]
    data = mcp_server.compare(str(tmp_path / "before"), str(tmp_path / "after"))
    assert data["options"] == [{"option": "ctas", "before": [0, 64], "after": [0, 8]}]
    assert data["same_recording"] is False
    assert data["commands"] == {"before": ["./app"], "after": ["./app"]}


# Stands in for the lanescope command line: it keeps its arguments and writes what record
# and time leave in a folder, or waits on a child process when the command is "hang".
FAKE_LANESCOPE = """
import json, pathlib, subprocess, sys

arguments = sys.argv[1:]
pathlib.Path(sys.argv[0]).with_name("arguments.json").write_text(json.dumps(arguments))
if "hang" in arguments:
    child = subprocess.Popen(["sleep", "60"])
    pathlib.Path(sys.argv[0]).with_name("child.txt").write_text(str(child.pid))
    child.wait()
if arguments[0] == "record":
    out = pathlib.Path(arguments[arguments.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "recording.json").write_text(json.dumps({"format": 1, "seen": 2, "saved": 2}))
    (out / "run.json").write_text(json.dumps({"format": 1, "command": arguments[-1:]}))
    for index in range(2):
        (out / f"trace-{index}.npz").write_bytes(b"")
    print("lanescope: the record buffer filled up", file=sys.stderr)
if arguments[0] == "time":
    for folder in arguments[3:]:
        times = {"launches": [1], "nanoseconds": [700]}
        result = {"format": 1, "rounds": 1, "kernels": {"k": times}}
        (pathlib.Path(folder) / "kernel-times.json").write_text(json.dumps(result))
if arguments[0] == "tpu":
    broken = any("broken" in part for part in arguments)
    result = {"target": arguments[2], "current": {"error": broken}}
    pathlib.Path(arguments[arguments.index("--json") + 1]).write_text(json.dumps(result))
    print(f"{arguments[2]} for TPU v5e")
    if broken:
        sys.exit(1)
if "fail" in arguments:
    print("cudaErrorNoDevice", file=sys.stderr)
    print("lanescope: the program exited with status 1.", file=sys.stderr)
    sys.exit(2)
"""


@pytest.fixture
def fake_lanescope(tmp_path, monkeypatch):
    """Make record and time run a stand-in for the command line and return its folder."""
    folder = tmp_path / "fake"
    folder.mkdir()
    script = folder / "lanescope_cli.py"
    script.write_text(FAKE_LANESCOPE)
    monkeypatch.setattr(mcp_server, "LANESCOPE", [sys.executable, str(script)])
    return folder


def answer(result) -> dict:
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    assert not result.is_error, content.text
    return json.loads(content.text)


def error_text(result) -> str:
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    assert result.is_error
    # The SDK opens the message of an error with the name of the tool.
    return re.sub(r"^Error executing tool \w+: ", "", content.text)


def test_the_run_tools_exist_only_on_a_server_that_allows_runs(tmp_path):
    demos.transpose_trace().save(tmp_path / "t.npz")
    names, _ = call("explain", {"trace_path": str(tmp_path / "t.npz")})
    assert "record" not in names and "time" not in names
    names, _ = call("explain", {"trace_path": str(tmp_path / "t.npz")}, allow_run=True)
    assert {"record", "time"} <= set(names)


def test_record_tool_runs_the_command_line_and_returns_what_the_recording_holds(
    tmp_path, fake_lanescope
):
    arguments = {
        "command": ["./app", "--size", "64"],
        "working_folder": str(tmp_path),
        "out_folder": "rec",
        "kernel": "gemm",
        "ctas": "0:8",
        "launches": 2,
        "capacity": 4096,
    }
    _, result = call("record", arguments, allow_run=True)
    data = answer(result)
    out = tmp_path / "rec"
    assert json.loads((fake_lanescope / "arguments.json").read_text()) == [
        "record", "--out", str(out), "--kernel", "gemm", "--ctas", "0:8", "--launches", "2",
        "--capacity", "4096", "--", "./app", "--size", "64",
    ]  # fmt: skip
    assert data["out"] == str(out)
    assert data["traces"] == [str(out / "trace-0.npz"), str(out / "trace-1.npz")]
    assert data["trace_count"] == 2
    assert data["recording"]["saved"] == 2
    assert data["messages"] == ["the record buffer filled up"]


def test_record_tool_gives_the_reason_of_a_failed_run_with_the_last_lines_of_the_program(
    tmp_path, fake_lanescope
):
    arguments = {"command": ["fail"], "working_folder": str(tmp_path), "out_folder": "rec"}
    _, result = call("record", arguments, allow_run=True)
    assert error_text(result) == (
        "the program exited with status 1. The last lines of its error output: cudaErrorNoDevice"
    )


def test_record_tool_stops_a_program_that_hangs_at_its_time_limit(tmp_path, fake_lanescope):
    arguments = {
        "command": ["hang"],
        "working_folder": str(tmp_path),
        "out_folder": "rec",
        "timeout_seconds": 1,
    }
    _, result = call("record", arguments, allow_run=True)
    assert error_text(result).startswith("the program still ran after 1 s and was stopped.")
    child = int((fake_lanescope / "child.txt").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


@pytest.mark.parametrize("ctas", ["8", "0:0", "-1:4", "a:b"])
def test_record_tool_names_the_form_of_a_wrong_ctas_range(tmp_path, ctas):
    with pytest.raises(ValueError, match="ctas .*FIRST:COUNT"):
        mcp_server.record(["./a.out"], str(tmp_path), "run", ctas=ctas)


def test_record_tool_needs_a_command_as_a_list_of_arguments(tmp_path):
    with pytest.raises(ValueError, match="list of strings"):
        mcp_server.record([], str(tmp_path), "rec")


def test_time_tool_returns_the_kernel_times_of_each_folder(tmp_path, fake_lanescope):
    folders = [tmp_path / "before", tmp_path / "after"]
    for folder in folders:
        folder.mkdir()
    _, result = call(
        "time", {"folders": [str(folder) for folder in folders], "rounds": 3}, allow_run=True
    )
    data = answer(result)
    assert json.loads((fake_lanescope / "arguments.json").read_text()) == [
        "time", "--rounds", "3", *map(str, folders),
    ]  # fmt: skip
    assert [entry["folder"] for entry in data["folders"]] == [str(folder) for folder in folders]
    assert data["folders"][0]["times"]["kernels"]["k"]["nanoseconds"] == [700]


def _has_gpu():
    try:
        Driver().close()
    except DriverError:
        return False
    return True


GPU_TOOLS = toolchain.find_toolchain()


@pytest.mark.skipif(
    GPU_TOOLS.nvrtc is None
    or GPU_TOOLS.cupti_lib is None
    or shutil.which("g++") is None
    or not _has_gpu(),
    reason="NVRTC, CUPTI, g++, and a GPU are needed",
)
def test_an_agent_records_a_fix_times_both_sides_and_compares_them_through_the_tools(tmp_path):
    example = pathlib.Path(__file__).parent.parent / "examples" / "conflict_kinds.py"
    assert Client is not None
    client_type = Client

    async def run():
        async with client_type(mcp_server.build_mcp_server(allow_run=True)) as client:
            results = []
            for out, extra in (("before", []), ("after", ["--padded"])):
                command = [sys.executable, str(example), *extra]
                arguments = {"command": command, "working_folder": str(tmp_path), "out_folder": out}
                results.append(await client.call_tool("record", arguments))
            folders = [str(tmp_path / "before"), str(tmp_path / "after")]
            results.append(await client.call_tool("time", {"folders": folders, "rounds": 2}))
            results.append(
                await client.call_tool(
                    "compare", {"before_path": folders[0], "after_path": folders[1]}
                )
            )
            return results

    before, after, timed, compared = [answer(result) for result in asyncio.run(run())]
    assert before["trace_count"] == after["trace_count"] == 8
    assert before["run"]["command"][-1] == str(example)
    times = timed["folders"][0]["times"]["kernels"]["transpose"]
    assert times["launch_resources"][0]["static_shared_bytes"] == 4096
    transpose = next(row for row in compared["kernels"] if row["name"] == "transpose")
    assert transpose["before"]["wavefronts"]["excessive"] == 31_744
    assert transpose["after"]["wavefronts"]["excessive"] == 0
    assert transpose["before"]["time_ns"] > 0


def recording_folder(folder: pathlib.Path) -> pathlib.Path:
    """Write a recording whose worst line lies in its second trace and return its folder."""
    demos.row_sums_trace().save(folder / "trace-0.npz")
    demos.transpose_trace().save(folder / "trace-1.npz")
    return folder


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("explain", {}),
        ("suggest", {"limit": 1}),
        ("whatif", {"buffer_start": 0, "buffer_size": 4096, "pad_row_bytes": 128, "pad_bytes": 4}),
    ],
)
def test_reading_tools_take_a_recording_folder_and_name_the_trace_of_its_worst_line(
    tmp_path, tool, arguments
):
    folder = recording_folder(tmp_path)
    _, result = call(tool, {"trace_path": str(folder), **arguments})
    data = answer(result)
    assert data["picked"]["trace"] == str(folder / "trace-1.npz")
    assert data["picked"]["pc"] == hex(demos.PC_LOAD_TILE)


def test_whatif_and_suggest_tools_pick_the_same_line_of_a_recording_folder(tmp_path):
    demos.histogram_trace().save(tmp_path / "trace-0.npz")
    row = tuple(128 * (lane % 2) for lane in range(32))
    fixed = [Access(0x20, Space.SHARED, Kind.LOAD, 4, row)]
    Trace.from_accesses(fixed, {"kernel": "two_rows"}).save(tmp_path / "trace-1.npz")
    suggested = mcp_server.suggest(str(tmp_path), limit=1)
    changed = mcp_server.whatif(str(tmp_path), 0, 256, pad_row_bytes=128, pad_bytes=4)
    assert suggested["picked"]["trace"] == str(tmp_path / "trace-1.npz")
    assert changed["picked"] == suggested["picked"]


@pytest.mark.parametrize(("tool", "pc"), [("lanes", "0x121"), ("suggest", "0xa0")])
def test_a_tool_given_a_wrong_pc_names_the_instructions_of_the_trace(tmp_path, tool, pc):
    demos.transpose_trace().save(tmp_path / "t.npz")
    _, result = call(tool, {"trace_path": str(tmp_path / "t.npz"), "pc": pc})
    text = error_text(result)
    assert f"access at pc {pc}" in text and "instructions are at 0x120" in text


def test_lanes_tool_takes_a_recording_folder_and_shows_its_worst_line(tmp_path):
    folder = recording_folder(tmp_path)
    _, result = call("lanes", {"trace_path": str(folder)})
    content = result.content[0]
    assert TextContent is not None and isinstance(content, TextContent)
    assert not result.is_error, content.text
    first, *_ = content.text.splitlines()
    assert str(folder / "trace-1.npz") in first and hex(demos.PC_LOAD_TILE) in first


def test_a_relative_path_names_a_file_inside_a_root_of_the_client(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "run1").mkdir()
    recording_folder(tmp_path / "run1")
    roots = [tmp_path / "other", tmp_path]
    for arguments in ({"trace_path": "run1/trace-1.npz"}, {"trace_path": "run1"}):
        _, result = call("explain", arguments, roots=roots)
        assert answer(result)["instructions"][0]["excessive"] == 3968
    _, result = call("summary", {"recording_path": "run1"}, roots=roots)
    assert answer(result)["traces"] == 2


def test_a_missing_relative_path_names_the_roots_of_the_client(tmp_path):
    roots = [tmp_path / "a", tmp_path / "b"]
    _, result = call("explain", {"trace_path": "run1/trace-0.npz"}, roots=roots)
    text = error_text(result)
    assert "run1/trace-0.npz" in text and str(roots[0]) in text and str(roots[1]) in text
    assert "absolute path" in text


def test_a_relative_path_without_client_roots_names_the_folder_of_the_server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    demos.transpose_trace().save(tmp_path / "t.npz")
    _, result = call("explain", {"trace_path": "t.npz"})
    assert answer(result)["instructions"][0]["excessive"] == 3968
    _, result = call("compare", {"before_path": "t.npz", "after_path": "missing"})
    text = error_text(result)
    assert "missing" in text and str(tmp_path) in text and "absolute path" in text


def test_a_missing_absolute_path_names_the_closest_folder_that_exists(tmp_path):
    _, result = call("explain", {"trace_path": str(tmp_path / "run1" / "trace-0.npz")})
    assert error_text(result) == (
        f"no such file or folder: {tmp_path / 'run1' / 'trace-0.npz'}. The closest folder that "
        f"exists is {tmp_path}."
    )


def test_lanes_tool_names_a_pc_that_is_no_number(tmp_path):
    demos.transpose_trace().save(tmp_path / "t.npz")
    _, result = call("lanes", {"trace_path": str(tmp_path / "t.npz"), "pc": "zz"})
    assert error_text(result) == "pc takes an address such as 0x120, not 'zz'"


def test_lanescope_mcp_asks_a_client_of_the_handshake_protocol_for_its_roots(tmp_path):
    demos.transpose_trace().save(tmp_path / "t.npz")
    client = {"name": "test", "version": "1"}
    hello = {"protocolVersion": "2025-06-18", "capabilities": {"roots": {}}, "clientInfo": client}
    explain = {"name": "explain", "arguments": {"trace_path": "t.npz"}}
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": hello},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": explain},
    ]
    process = subprocess.Popen(
        [sys.executable, "-m", "lanescope", "mcp"],
        cwd=SOURCE,
        env=dict(os.environ, PYTHONPATH=str(SOURCE)),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None and process.stdout is not None
    watchdog = threading.Timer(120, process.kill)
    watchdog.start()
    replies = {}
    try:
        for message in messages:
            process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()
        while 2 not in replies and (line := process.stdout.readline()):
            message = json.loads(line)
            if message.get("method") == "roots/list":
                roots = {"roots": [{"uri": tmp_path.as_uri()}]}
                reply = {"jsonrpc": "2.0", "id": message["id"], "result": roots}
                process.stdin.write(json.dumps(reply) + "\n")
                process.stdin.flush()
            elif "id" in message:
                replies[message["id"]] = message["result"]
    finally:
        process.stdin.close()
        process.wait()
        watchdog.cancel()
    assert not replies[2]["isError"], replies[2]
    assert json.loads(replies[2]["content"][0]["text"])["instructions"][0]["excessive"] == 3968


def test_the_server_marks_the_tools_that_read_recordings_as_read_only():
    assert Client is not None
    client_type = Client

    async def run():
        async with client_type(mcp_server.build_mcp_server(allow_run=True)) as client:
            return (await client.list_tools()).tools

    hints = {
        tool.name: tool.annotations.read_only_hint if tool.annotations else None
        for tool in asyncio.run(run())
    }
    assert hints == {tool.__name__: True for tool in mcp_server.TOOLS} | {
        "record": False,
        "time": False,
        "tpu_check": True,
        "tpu_suggest": True,
    }


def test_the_instructions_give_the_loop_of_a_fix_with_when_to_use_each_tool():
    assert Client is not None
    client_type = Client

    async def run():
        async with client_type(mcp_server.build_mcp_server()) as client:
            return client.instructions

    instructions = asyncio.run(run())
    assert instructions is not None
    loop = ["record", "summary", "suggest", "whatif", "time", "compare"]
    places = [re.search(rf"\b{name}\b", instructions) for name in loop]
    assert all(places), instructions
    assert [place.start() for place in places if place] == sorted(
        place.start() for place in places if place
    )
    assert "--allow-run" in instructions and "root" in instructions


def test_tpu_check_tool_runs_the_command_line_and_returns_its_report_and_result(
    tmp_path, fake_lanescope
):
    arguments = {
        "target": "kernels.py:matmul",
        "working_folder": str(tmp_path),
        "inputs": "shapes",
        "settings": ["bm=128"],
        "chip": "v6e",
    }
    data = answer(call("tpu_check", arguments, allow_run=True)[1])
    called = json.loads((fake_lanescope / "arguments.json").read_text())
    assert called[:3] == ["tpu", "check", "kernels.py:matmul"]
    assert called[3:] == [
        "--inputs", "shapes", "--set", "bm=128", "--chip", "v6e", "--lines", "8", "--json",
        called[-1],
    ]  # fmt: skip
    assert data["report"] == "kernels.py:matmul for TPU v5e\n"
    assert data["result"] == {"target": "kernels.py:matmul", "current": {"error": False}}
    assert data["compiled"] is True


def test_tpu_suggest_tool_ranks_the_tried_values_and_keeps_a_failed_compile(
    tmp_path, fake_lanescope
):
    arguments = {"target": "kernels.py", "working_folder": str(tmp_path), "tries": ["bm=64,broken"]}
    data = answer(call("tpu_suggest", arguments, allow_run=True)[1])
    called = json.loads((fake_lanescope / "arguments.json").read_text())
    assert called[:3] == ["tpu", "suggest", "kernels.py"]
    assert ["--try", "bm=64,broken"] == called[called.index("--try") : called.index("--try") + 2]
    assert data["compiled"] is False
    assert data["result"]["current"]["error"] is True


def test_tpu_tools_name_their_gaps(tmp_path):
    with pytest.raises(ValueError, match="tries needs at least one NAME=V1,V2"):
        mcp_server.tpu_suggest("kernels.py", str(tmp_path), tries=[])
    with pytest.raises(ValueError, match="chip takes one of"):
        mcp_server.tpu_check("kernels.py", str(tmp_path), chip="v99")


def test_whatif_tool_takes_the_params_of_a_suggested_change(tmp_path):
    path = tmp_path / "exchange.npz"
    lane_exchange(3, 0b10110).save(path)
    best = mcp_server.suggest(str(path), pc="0x20")["changes"][0]
    data = mcp_server.whatif(str(path), 0x600, 1148, params=best["params"])
    assert data["params"] == best["params"]
    assert all(item["after"]["excessive"] == 0 for item in data["instructions"])
