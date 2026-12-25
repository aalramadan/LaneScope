import json
import pathlib
import re
import shutil
import sys

import pytest

from lanescope import comparison_text, demos, kernel_times
from lanescope.cli import main
from lanescope.cuda import toolchain
from lanescope.cuda.driver import Driver, DriverError
from lanescope.fixes import layouts
from lanescope.recorder import capture
from lanescope.recorder.build import build_kernel_timer, build_recorder

CONFLICT_KINDS = pathlib.Path(__file__).parent.parent / "examples" / "conflict_kinds.py"


def padded_transpose():
    """Return the transpose with each row of its tile padded by one float, free of conflicts."""
    trace = demos.transpose_trace()
    return layouts.apply_layout_change(trace, layouts.infer_buffer(trace), layouts.Padding(128, 4))


def write_times(folder, **kernels):
    """Write the kernel-times.json of lanescope time, with the nanoseconds of each round."""
    rounds = len(next(iter(kernels.values())))
    result = {
        "format": 1,
        "rounds": rounds,
        "kernels": {
            name: {"launches": [1] * rounds, "nanoseconds": values, "shortest": 1, "longest": 1}
            for name, values in kernels.items()
        },
    }
    (folder / "kernel-times.json").write_text(json.dumps(result))


@pytest.fixture
def sides(tmp_path):
    """Return two folders: the transpose and a histogram, then the padded transpose and a sum."""
    before, after = tmp_path / "before", tmp_path / "after"
    for folder in (before, after):
        folder.mkdir()
        demos.histogram_trace().save(folder / "trace-1.npz")
    demos.transpose_trace().save(before / "trace-0.npz")
    padded_transpose().save(after / "trace-0.npz")
    demos.row_sums_trace().save(before / "trace-2.npz")
    return before, after


def test_compare_prints_the_passes_and_the_times_of_each_kernel_before_and_after(sides, capsys):
    before, after = sides
    write_times(
        before,
        transpose=[1_600_000, 1_700_000, 1_650_000],
        histogram=[500_000, 520_000, 510_000],
        row_sums=[10_000, 10_000, 10_000],
    )
    write_times(after, transpose=[410_000, 420_000, 400_000], histogram=[505_000, 515_000, 500_000])
    assert main(["compare", str(before), str(after)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[:4] == [
        f"before: {before}, kernel times of 3 rounds",
        f"after: {after}, kernel times of 3 rounds",
        "Shared memory: 6,885 passes before and 613 after. Bank conflicts add 5,925 before and "
        "165 after.",
        "Kernel time: 2.17 ms before and 915 us after, a speedup of 2.37x.",
    ]
    counts = out[out.index("Extra passes by kernel") + 1 :]
    assert counts[0].split() == (
        "launches passes before passes after extra before extra after kernel".split()
    )
    assert counts[1].split() == ["1", "4,224", "256", "3,968", "0", "transpose"]
    assert counts[3].split() == ["3/2", "6,885", "613", "5,925", "165", "all", "kernels"]
    times = out[out.index("Kernel time by kernel") + 1 :]
    assert times[1].split() == [
        "1.65", "ms", "1.60-1.70", "ms", "410", "us", "400-420", "us", "4.02x", "transpose"
    ]  # fmt: skip
    assert times[2].split()[-3:] == ["within", "spread", "histogram"]
    (footnote,) = [line for line in out if line.startswith("within spread: the rounds")]
    assert "a rank test of the rounds, the Mann-Whitney U test, finds no difference" in footnote
    assert footnote.endswith(
        f"lanescope time --rounds 15 {before} {after} times the two sides again."
    )
    alone = out[out.index("Kernels of one side alone") + 2]
    assert alone.split() == ["before", "only", "1", "1,792", "10.0", "us", "row_sums"]
    assert not any(line.startswith("Next step") for line in out)


def test_compare_without_times_names_lanescope_time_as_the_next_step(sides, capsys):
    before, after = sides
    for folder in sides:
        kernel_times.write_stored_command(folder, ["./my_app"])
    assert main(["compare", str(before), str(after)]) == 0
    out = capsys.readouterr().out
    assert "Kernel time by kernel" not in out
    assert out.rstrip().endswith(
        f"Next step: lanescope time {before} {after} times the kernels of the two sides in turns, "
        "and lanescope compare then gives their times."
    )


def test_compare_of_trace_files_names_their_folders_for_lanescope_time(tmp_path, capsys):
    for name, trace in (("a", demos.transpose_trace()), ("b", padded_transpose())):
        (tmp_path / name).mkdir()
        trace.save(tmp_path / name / "transpose.npz")
        kernel_times.write_stored_command(tmp_path / name, ["./my_app"])
    files = [str(tmp_path / name / "transpose.npz") for name in ("a", "b")]
    assert main(["compare", *files]) == 0
    out = capsys.readouterr().out
    assert f"Next step: lanescope time {tmp_path / 'a'} {tmp_path / 'b'} times" in out


def test_compare_of_folders_without_their_command_names_the_step_that_times_each(sides, capsys):
    before, after = sides
    assert main(["compare", str(before), str(after)]) == 0
    out = capsys.readouterr().out.rstrip().splitlines()
    assert out[-2:] == [
        f"Next step for the before side: {before} holds no run.json with the command of its "
        f"recording. lanescope time {before} -- ./my_app times the kernels of the program given "
        f"after --, and a new recording with lanescope record --out {before} keeps its command "
        "for lanescope time.",
        f"Next step for the after side: {after} holds no run.json with the command of its "
        f"recording. lanescope time {after} -- ./my_app times the kernels of the program given "
        f"after --, and a new recording with lanescope record --out {after} keeps its command "
        "for lanescope time.",
    ]


def test_compare_names_lanescope_time_for_the_untimed_side_alone_when_the_other_lacks_run_json(
    sides, capsys
):
    before, after = sides
    write_times(before, transpose=[1_000])
    kernel_times.write_stored_command(after, ["./my_app"])
    assert main(["compare", str(before), str(after)]) == 0
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == (
        f"Next step for the after side: lanescope time {after} times its kernels with the "
        "command of its recording, and lanescope compare then gives their times."
    )


def test_compare_lists_an_instance_of_one_side_alone_and_compares_the_shared_ones(tmp_path, capsys):
    before, after = tmp_path / "before", tmp_path / "after"
    scale_4, scale_8 = "void scale<4>(float*)", "void scale<8>(float*)"
    for folder, kernels in ((before, (scale_4, scale_8)), (after, (scale_4,))):
        folder.mkdir()
        for index, kernel in enumerate(kernels):
            trace = demos.transpose_trace()
            trace.metadata["kernel"] = kernel
            trace.save(folder / f"trace-{index}.npz")
        write_times(folder, **{kernel: [4_200, 4_300, 4_250] for kernel in kernels})
    assert main(["compare", str(before), str(after)]) == 0
    out = capsys.readouterr().out.splitlines()
    counts = out[out.index("Extra passes by kernel") + 2 :]
    assert counts[0].split() == "1 4,224 4,224 3,968 3,968 scale<4> (shared instances)".split()
    times = out[out.index("Kernel time by kernel") + 2 :]
    assert times[0].split()[-5:] == "within spread scale<4> (shared instances)".split()
    assert any(line.startswith("shared instances: the row adds up only") for line in out)
    alone = out[out.index("Kernels of one side alone") + 2]
    assert alone.split() == ["before", "only", "1", "3,968", "4.25", "us", "scale<8>"]


def test_compare_keeps_the_counts_of_a_side_whose_file_of_kernel_times_is_broken(sides, capsys):
    before, after = sides
    (after / "kernel-times.json").write_text('{"format": 1, "rounds": 2, "kern')
    assert main(["compare", str(before), str(after)]) == 0
    captured = capsys.readouterr()
    assert "Shared memory: 6,885 passes before and 613 after." in captured.out
    assert (
        f"lanescope: after: {after / 'kernel-times.json'} holds no kernel times (" in captured.err
    )
    assert f"The counts of {after} stay, without its kernel times." in captured.err
    assert main(["compare", str(before), str(after), "--json"]) == 0
    (unread,) = json.loads(capsys.readouterr().out)["unreadable_times"]
    assert unread["file"] == str(after / "kernel-times.json")


def test_compare_of_global_memory_lists_the_kernels_with_sectors(sides, capsys):
    before, after = sides
    assert main(["compare", str(before), str(after), "--global"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[2].startswith("Global memory: ")
    counts = out[out.index("Extra sectors by kernel") + 1 :]
    assert counts[0].split()[1:3] == ["sectors", "before"]


def test_compare_limits_the_kernels_it_lists(sides, capsys):
    before, after = sides
    assert main(["compare", str(before), str(after), "--limit", "1"]) == 0
    out = capsys.readouterr().out.splitlines()
    counts = out[out.index("Extra passes by kernel") + 2 :]
    assert counts[0].split()[-1] == "transpose"
    assert counts[1].split() == ["and", "1", "more", "kernel"]


def test_compare_json_gives_the_whole_comparison_for_tools(sides, capsys):
    before, after = sides
    assert main(["compare", str(before), str(after), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert (data["before"], data["after"]) == (str(before), str(after))
    assert [row["name"] for row in data["kernels"]] == ["transpose", "histogram"]
    assert data["total"]["after"]["launches"] == 2


def test_compare_names_a_side_without_traces(sides, tmp_path, capsys):
    before, _ = sides
    assert main(["compare", str(before), str(tmp_path / "missing")]) == 2
    assert f"no such file or folder: {tmp_path / 'missing'}" in capsys.readouterr().err


def _has_gpu() -> bool:
    try:
        Driver().close()
    except DriverError:
        return False
    return True


TOOLS = toolchain.find_toolchain()
needs_gpu = pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.cupti_lib is None or shutil.which("g++") is None or not _has_gpu(),
    reason="NVRTC, CUPTI, g++, and a GPU are needed",
)


@needs_gpu
def test_the_example_and_its_padded_tile_timed_together_compare_kernel_by_kernel(tmp_path, capsys):
    driver = Driver()
    arch = driver.arch()
    driver.close()
    built = build_recorder(tmp_path / "build", arch, TOOLS)
    plain = [sys.executable, str(CONFLICT_KINDS)]
    folders = [tmp_path / "before", tmp_path / "after"]
    for folder, command in zip(folders, (plain, [*plain, "--padded"]), strict=True):
        assert capture.record_command(command, built, folder) == 0
        capture.import_recording(folder, TOOLS.disassemblers)
        kernel_times.write_stored_command(folder, command)
    timer = build_kernel_timer(tmp_path / "build", TOOLS)
    kernel_times.time_folders(folders, timer, 2)
    assert main(["compare", *map(str, folders), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert sorted(row["name"] for row in data["kernels"]) == [
        "histogram",
        "scale",
        "transpose",
        "tree_sum",
    ]
    assert data["only_before"] == data["only_after"] == []
    transpose = next(row for row in data["kernels"] if row["name"] == "transpose")
    assert transpose["before"]["wavefronts"]["excessive"] == 31_744
    assert transpose["after"]["wavefronts"]["excessive"] == 0
    for row in data["kernels"]:
        assert row["before"]["launches"] == row["after"]["launches"]
        assert row["before"]["time_ns"] > 0 and row["after"]["time_ns"] > 0
        assert row["time"]["speedup"] is not None
    assert main(["compare", *map(str, folders)]) == 0
    out = capsys.readouterr().out
    assert "Kernel time by kernel" in out
    assert "Next step" not in out


def test_compare_fails_for_a_side_without_a_readable_trace(sides, tmp_path, capsys):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "trace-0.npz").write_bytes(b"not a trace")
    assert main(["compare", str(broken), str(sides[1])]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"lanescope: found no readable trace: {broken / 'trace-0.npz'} is no ")


def test_compare_names_the_files_without_a_trace_of_each_side(sides, capsys):
    before, after = sides
    (before / "trace-3.npz").write_bytes(b"not a trace")
    assert main(["compare", str(before), str(after)]) == 0
    err = capsys.readouterr().err
    assert (
        f"lanescope: before: skipped 1 file without a trace: {before / 'trace-3.npz'} is no " in err
    )


def test_compare_names_the_timing_of_both_sides_when_each_holds_its_command(sides, capsys):
    before, after = sides
    write_times(before, transpose=[1_000])
    for folder in sides:
        kernel_times.write_stored_command(folder, ["./my_app"])
    write_times(before, transpose=[1_000])
    assert main(["compare", str(before), str(after)]) == 0
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == (
        f"Next step: lanescope time {before} {after} times the kernels of the two sides in "
        "turns, and lanescope compare then gives their times."
    )


def test_compare_quotes_the_folders_of_its_next_step(tmp_path, capsys):
    folders = [tmp_path / "before run", tmp_path / "after run"]
    for folder, trace in zip(folders, (demos.transpose_trace(), padded_transpose()), strict=True):
        folder.mkdir()
        trace.save(folder / "trace-0.npz")
        kernel_times.write_stored_command(folder, ["./my_app"])
    assert main(["compare", *map(str, folders)]) == 0
    shown = " ".join(f"'{folder}'" for folder in folders)
    assert f"Next step: lanescope time {shown} times" in capsys.readouterr().out


def test_compare_of_two_trace_files_of_one_timed_folder_gives_no_times(tmp_path, capsys):
    demos.transpose_trace().save(tmp_path / "before.npz")
    padded_transpose().save(tmp_path / "after.npz")
    write_times(tmp_path, transpose=[1_000, 1_100, 1_050])
    assert main(["compare", str(tmp_path / "before.npz"), str(tmp_path / "after.npz")]) == 0
    captured = capsys.readouterr()
    assert "Kernel time" not in captured.out
    assert "Next step" not in captured.out
    assert f"lanescope: before: The kernel times of {tmp_path} cover its whole run" in captured.err


def test_compare_marks_times_of_too_few_rounds_and_names_more_rounds(sides, capsys):
    before, after = sides
    write_times(before, transpose=[1_000_000], histogram=[500_000], row_sums=[10_000])
    write_times(after, transpose=[400_000], histogram=[500_000])
    assert main(["compare", str(before), str(after)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[3] == (
        "Kernel time: 1.51 ms before and 900 us after. Times of fewer than 3 rounds claim no "
        "speedup."
    )
    times = out[out.index("Kernel time by kernel") + 1 :]
    assert times[1].split()[-4:] == ["too", "few", "rounds", "transpose"]
    assert (
        f"too few rounds: a side has kernel times of fewer than 3 rounds, whose spread says "
        f"nothing of the noise. lanescope time --rounds 5 {before} {after} times the two sides "
        "again." in out
    )


def test_compare_explains_the_launches_that_differ_between_the_sides(sides, capsys):
    before, after = sides
    assert main(["compare", str(before), str(after)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert (
        "launches 3/2: 3 launches before the change and 2 after it. One number stands for the "
        "same count on the two sides." in out
    )


def test_compare_markdown_gives_every_number_of_its_text_in_whole_tables(sides, capsys):
    before, after = sides
    renamed = demos.transpose_trace(tiles_per_side=1)
    renamed.metadata["kernel"] = "pipe|and`tick"
    renamed.save(before / "trace-4.npz")
    write_times(before, transpose=[1_600_000, 1_700_000], histogram=[500_000, 520_000])
    write_times(after, transpose=[410_000, 420_000], histogram=[505_000, 515_000])
    assert main(["compare", str(before), str(after)]) == 0
    text = capsys.readouterr().out
    assert main(["compare", str(before), str(after), "--markdown"]) == 0
    markdown = capsys.readouterr().out
    number = re.compile(r"\d[\d,.]*\d|\d")
    assert set(number.findall(text)) <= set(number.findall(markdown))
    assert "Kernel time by kernel" in text
    tables = []
    for block in markdown.split("\n\n"):
        if block.startswith("|"):
            tables.append({len(re.findall(r"(?<!\\)\|", row)) for row in block.splitlines()})
    assert len(tables) == 3
    assert all(len(widths) == 1 for widths in tables)
    assert "``pipe\\|and`tick``" in markdown


def store_recording(folder, command=("./app",), **options):
    """Write the run.json and recording.json that lanescope record leaves in a folder."""
    settings = {"kernel": "", "ctas": [0, 64], "capacity": 1 << 18, "launches": 0} | options
    run = {"format": 1, "command": list(command), "cwd": "/"} | settings
    (folder / "run.json").write_text(json.dumps(run))
    manifest = {"format": 1, "kernel": settings["kernel"], "ctas": settings["ctas"]}
    manifest |= {"launch_limit": settings["launches"], "unfinished": []}
    (folder / "recording.json").write_text(json.dumps(manifest))


def test_compare_says_in_its_header_what_a_partial_recording_left_out(sides, capsys):
    before, after = sides
    store_recording(before)
    store_recording(after, ctas=[0, 8])
    assert main(["compare", str(before), str(after)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:5] == [
        f"before: {before}, no kernel times",
        "command: ./app",
        f"after: {after}, no kernel times",
        "command: ./app",
        "Partial recording: the first 8 thread blocks of each launch.",
    ]
    assert main(["compare", str(before), str(after), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["partial_recordings"]["before"] == []
    assert data["partial_recordings"]["after"][0]["ctas"] == [0, 8]


def test_compare_says_in_its_header_that_counts_cover_the_recorded_blocks_of_timed_sides(
    sides, capsys
):
    before, after = sides
    store_recording(before)
    store_recording(after)
    for folder in sides:
        trace = demos.histogram_trace()
        trace.metadata["grid"] = [3_125, 1, 1]
        trace.save(folder / "trace-1.npz")
    write_times(before, transpose=[5_000] * 3, histogram=[5_000] * 3, row_sums=[1_000] * 3)
    write_times(after, transpose=[4_000] * 3, histogram=[5_000] * 3)
    assert main(["compare", str(before), str(after)]) == 0
    lines = capsys.readouterr().out.splitlines()
    note = (
        "Partial recording: the first 64 thread blocks of each launch (1 launch has 3,125). The "
        "kernel times cover all thread blocks, and the counts only those recorded. Record again "
        "with --ctas to choose other blocks."
    )
    assert lines[2] == lines[5] == note


def test_compare_of_two_complete_recordings_with_the_same_run_prints_no_warning(sides, capsys):
    before, after = sides
    (before / "trace-2.npz").unlink()
    store_recording(before)
    store_recording(after)
    assert main(["compare", str(before), str(after)]) == 0
    out, err = capsys.readouterr()
    assert "Partial" not in out
    assert err == ""


def test_compare_names_the_command_of_each_side_under_its_header_without_a_warning(sides, capsys):
    before, after = sides
    store_recording(before, command=("./app", "--n", "64"))
    store_recording(after, command=("./app", "--n", "64", "--padded"))
    assert main(["compare", str(before), str(after)]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[:4] == [
        f"before: {before}, no kernel times",
        "command: ./app --n 64",
        f"after: {after}, no kernel times",
        "command: ./app --n 64 --padded",
    ]
    assert "different commands" not in err
    assert main(["compare", str(before), str(after), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["commands"] == {
        "before": ["./app", "--n", "64"],
        "after": ["./app", "--n", "64", "--padded"],
    }


def test_compare_shortens_a_long_command_in_its_middle(sides, capsys):
    before, after = sides
    program = "/opt/builds/before/infer_random_forest"
    store_recording(before, command=(program, "breadth", "f32", *["100000"] * 12, "32", "1"))
    assert main(["compare", str(before), str(after)]) == 0
    shown = capsys.readouterr().out.splitlines()[1]
    assert shown == f"command: {program} … {' '.join(['100000'] * 6)} 32 1"
    assert len(shown) <= comparison_text.COMMAND_WIDTH


def test_a_command_whose_program_fills_the_width_loses_the_middle_of_its_text():
    program = "/opt/builds/" + "nested/" * 20 + "infer_random_forest"
    shown = comparison_text.shortened_command([program, "breadth"], 91)
    assert len(shown) <= 91
    assert shown.startswith("/opt/builds/nested/")
    assert shown.endswith("infer_random_forest breadth")
    assert " … " in shown


def test_compare_warns_about_the_kernels_of_one_side_alone_by_name(tmp_path, capsys):
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    demos.transpose_trace().save(before / "trace-0.npz")
    demos.row_sums_trace().save(before / "trace-1.npz")
    padded_transpose().save(after / "trace-0.npz")
    demos.histogram_trace().save(after / "trace-1.npz")
    demos.column_sums_trace().save(after / "trace-2.npz")
    assert main(["compare", str(before), str(after)]) == 0
    err = capsys.readouterr().err
    assert (
        "lanescope: 3 kernels ran on one side alone: row_sums before, and histogram and "
        "column_sums after. The totals of each side include them."
    ) in err


def test_compare_warns_about_recordings_of_different_record_options(sides, capsys):
    before, after = sides
    store_recording(before, command=("./app", "--n", "64"))
    store_recording(after, command=("./app", "--n", "128"), kernel="gemm", launches=2)
    assert main(["compare", str(before), str(after)]) == 0
    err = capsys.readouterr().err
    assert "different commands" not in err
    assert (
        "lanescope: the two recordings used different record options: no --kernel before and "
        "--kernel gemm after, no --launches before and --launches 2 after. Their counts compare "
        "only over the same kernels, CTAs, and launches."
    ) in err


def test_compare_warns_when_a_recording_is_compared_with_itself(sides, capsys):
    before, _ = sides
    assert main(["compare", str(before), str(before) + "/"]) == 0
    assert f"lanescope: before and after name the same recording, {before}, therefore" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize("stored", [False, True])
def test_compare_of_two_trace_files_of_one_folder_gives_one_step_into_folders_of_their_own(
    tmp_path, capsys, stored
):
    demos.transpose_trace().save(tmp_path / "before.npz")
    padded_transpose().save(tmp_path / "after.npz")
    if stored:
        kernel_times.write_stored_command(tmp_path, ["./my_app"])
    assert main(["compare", str(tmp_path / "before.npz"), str(tmp_path / "after.npz")]) == 0
    steps = [line for line in capsys.readouterr().out.splitlines() if "Next step" in line]
    assert len(steps) == 1
    assert "lanescope record --out before -- ./my_app" in steps[0]
    assert "lanescope time before after" in steps[0]
    assert f"--out {tmp_path}" not in steps[0]


def test_compare_does_not_record_into_a_folder_that_holds_other_traces(tmp_path, capsys):
    shared, own = tmp_path / "shared", tmp_path / "own"
    shared.mkdir()
    own.mkdir()
    demos.transpose_trace().save(shared / "before.npz")
    demos.row_sums_trace().save(shared / "other.npz")
    padded_transpose().save(own / "trace-0.npz")
    assert main(["compare", str(shared / "before.npz"), str(own)]) == 0
    out = capsys.readouterr().out
    assert f"--out {shared}" not in out
    assert "lanescope record --out before -- ./my_app" in out
    assert f"lanescope record --out {own}" in out


def test_compare_writes_a_page_with_the_totals_and_warnings_and_names_the_file(sides, capsys):
    before, after = sides
    out = before.parent / "pages" / "comparison.html"
    assert main(["compare", str(before), str(after), "-o", str(out)]) == 0
    printed = capsys.readouterr()
    assert printed.out == f"wrote {out}\n"
    page = out.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert ">5,925</td>" in page and ">165</td>" in page
    assert "1 kernel ran on one side alone: row_sums before." in page
    assert "1 kernel ran on one side alone: row_sums before." in printed.err


def test_compare_writes_the_markdown_of_its_markdown_option_into_a_file(sides, capsys):
    before, after = sides
    out = before.parent / "comparison.md"
    assert main(["compare", str(before), str(after), "-o", str(out)]) == 0
    capsys.readouterr()
    assert main(["compare", str(before), str(after), "--markdown"]) == 0
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out


@pytest.mark.parametrize(
    ("name", "options", "reason"),
    [
        ("comparison.txt", [], "ends in .html"),
        ("comparison", [], "ends in neither"),
        ("", [], "is a folder"),
        ("comparison.html", ["--json"], "--json does not go with -o"),
        ("comparison.html", ["--markdown"], "--markdown does not go with -o"),
    ],
)
def test_compare_refuses_a_file_it_cannot_write_before_it_reads_the_sides(
    tmp_path, capsys, name, options, reason
):
    out = tmp_path / name
    assert main(["compare", "no-before", "no-after", "-o", str(out), *options]) == 2
    assert reason in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
