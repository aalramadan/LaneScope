import json
import os
import pathlib
import subprocess
import sys
import types

import pytest
from conftest import StandInMetric, has_gpu

from lanescope import kernel_names
from lanescope.cli import main
from lanescope.cuda import toolchain
from lanescope.nsight import counter_comparison, report_summary

ROOT = pathlib.Path(__file__).resolve().parent.parent
START = 0x7FD4_A325_D200
SHARED = "memory_l1_wavefronts_shared"
GLOBAL = "memory_l2_theoretical_sectors_global"
GATHER_32 = "_ZN3app6gatherILi32ENS_5PlainEEEvPKfPf"
GATHER_8 = "_ZN3app6gatherILi8ENS_5PlainEEEvPKfPf"


class StandInLaunch:
    """One launch of a report, from rows of offset, SASS, file, line, runs, passes, and sectors.

    The passes and the sectors are pairs of a measured and an ideal count, or None.
    """

    def __init__(self, mangled, rows, collected=(SHARED, GLOBAL), texts=None):
        self.mangled, self.texts = mangled, texts or {}
        self.sass = {START + offset: sass for offset, sass, *_ in rows}
        self.places = {START + row[0]: row[2:4] for row in rows if row[2]}
        columns = {"inst_executed": {row[0]: row[4] for row in rows}}
        for name, column in ((SHARED, 5), (GLOBAL, 6)):
            if name in collected:
                counts = {row[0]: row[column] for row in rows if row[column] is not None}
                columns[name] = {offset: found[0] for offset, found in counts.items()}
                columns[f"{name}_ideal"] = {offset: found[1] for offset, found in counts.items()}
        self.metrics = {
            name: StandInMetric({START + offset: value for offset, value in values.items()})
            for name, values in columns.items()
        } | {"launch__function_pcs": StandInMetric({0: START})}

    def name(self, base=None):
        return self.mangled if base == "mangled" else "short"

    def metric_names(self):
        return list(self.metrics)

    def metric_by_name(self, name):
        return self.metrics.get(name)

    def sass_by_pc(self, pc):
        return self.sass.get(pc, "")

    def source_info(self, pc):
        if pc not in self.places:
            return None
        file, line = self.places[pc]
        return types.SimpleNamespace(file_name=lambda: file, line=lambda: line)

    def source_files(self):
        return self.texts


ENTRY = (0x0, "LDC R1, c[0x0][0x37c]", "/src/app.cu", 5, 16, None, None)


def gather(mangled, column_passes, **options):
    """Return a launch that reads a tile through a header and on a line of its own file."""
    rows = [
        ENTRY,
        (0x300, "STS [R6], R9", "/src/app.cu", 7, 0, (0, 0), None),
        (0x410, "LDG.E R7, desc[UR6][R6.64]", "/src/app.cu", 7, 16, None, (128, 64)),
        (0x500, "STS [R18], R7", "/src/app.cu", 7, 16, (16, 16), None),
        (0x610, "@P0 LDS R4, [R4+UR4]", "/src/bins.h", 4, 16, (column_passes, 16), None),
        (0x630, "LDS R6, [R6+UR4]", "/src/app.cu", 10, 16, (256, 16), None),
    ]
    return StandInLaunch(mangled, rows, **options)


def histogram():
    return StandInLaunch(
        "histogram",
        [ENTRY, (0x90, "ATOMS.POPC.INC.32 RZ, [R5]", "/src/app.cu", 21, 16, (90, 16), None)],
    )


def idle():
    return StandInLaunch("idle", [ENTRY])


@pytest.fixture
def reports(tmp_path, monkeypatch):
    """Return a function that makes report files, which the stand-in reader reads."""
    launches = {}

    def load_report(path):
        found = launches[pathlib.Path(path).name]
        only = types.SimpleNamespace(
            num_actions=lambda: len(found), action_by_idx=lambda index: found[index]
        )
        return types.SimpleNamespace(num_ranges=lambda: 1, range_by_idx=lambda index: only)

    reader = types.SimpleNamespace(
        load_report=load_report, IAction=types.SimpleNamespace(NameBase_MANGLED="mangled")
    )
    monkeypatch.setattr(counter_comparison, "ncu_report", reader)

    def make(name, *found):
        launches[name] = found
        (tmp_path / name).touch()
        return tmp_path / name

    return make


@pytest.fixture
def app(reports):
    """Return a report of two instances of a template, a histogram, and an idle kernel."""
    return reports(
        "app.ncu-rep", gather(GATHER_32, 512), gather(GATHER_8, 128), histogram(), idle()
    )


def test_a_report_adds_up_one_named_kernel_on_request(app):
    data = report_summary.summarize_reports([app], kernel="hist")
    assert [kernel["name"] for kernel in data["kernels"]] == ["histogram"]
    with pytest.raises(ValueError, match="no kernel name holds 'gemm'"):
        report_summary.summarize_reports([app], kernel="gemm")


needs_demangler = pytest.mark.skipif(
    kernel_names.demangler() is None, reason="a C++ demangler is needed"
)


@needs_demangler
def test_the_kernels_of_a_report_rank_by_their_measured_extra_passes(app):
    data = report_summary.summarize_reports([app])
    assert data["measured_by"] == "Nsight Compute"
    assert (data["traces"], data["runs"]) == (4, [str(app)])
    found = {
        kernel["name"]: (
            kernel["launches"],
            kernel["totals"]["wavefronts"]["achieved"],
            kernel["totals"]["wavefronts"]["excessive"],
        )
        for kernel in data["kernels"]
    }
    assert list(found.items()) == [
        ("gather", (2, 1184, 1088)),
        ("histogram", (1, 90, 74)),
        ("idle", (1, 0, 0)),
    ]


@needs_demangler
def test_the_lines_of_a_report_add_up_over_the_instances_also_for_lines_of_a_header(app):
    lines = report_summary.summarize_reports([app])["lines"]
    shared = [line for line in lines if line["unit"] == "wavefronts"]
    assert [
        (line["origin"]["file"] if line["origin"] else line["file"], line["kind"])
        for line in shared
    ] == [("/src/bins.h", "load"), ("/src/app.cu", "load"), ("/src/app.cu", "atomic")]
    assert [(line["excessive"], line["instances"]) for line in shared] == [
        (608, 2),
        (480, 2),
        (74, 1),
    ]
    assert shared[0]["instruction"] == "LDS"
    assert shared[0]["worst"] == {"id": f"{app}#0", "pc": "0x610", "space": "shared"}


def test_the_instructions_that_never_ran_stay_out_of_the_facts_of_a_launch():
    facts = report_summary.launch_facts(gather(GATHER_32, 512))
    assert [item.pc for item in facts.instructions] == [0x500, 0x610, 0x630, 0x410]
    assert [item.requests for item in facts.instructions] == [16] * 4


def test_a_report_with_imported_sources_gives_the_text_of_each_line():
    texts = {"/src/app.cu": "\n" * 9 + "    sum += tile[16 * t];\n"}
    facts = report_summary.launch_facts(gather(GATHER_32, 512, texts=texts))
    assert {item.line: item.source for item in facts.instructions if item.line} == {
        7: "",
        10: "sum += tile[16 * t];",
    }


def test_a_copy_from_global_into_shared_memory_loads_from_one_and_stores_into_the_other():
    launch = StandInLaunch(
        "copy", [ENTRY, (0x40, "LDGSTS.E [R2], desc[UR4][R6]", "", 0, 4, (8, 4), (32, 16))]
    )
    facts = report_summary.launch_facts(launch)
    assert {(item.space, item.kind) for item in facts.instructions} == {
        ("shared", "store"),
        ("global", "load"),
    }


@needs_demangler
def test_summary_of_a_report_prints_the_layout_of_a_recording_and_ends_with_record(app, capsys):
    assert main(["summary", str(app)]) == 0
    captured = capsys.readouterr()
    out = captured.out.splitlines()
    assert out[:2] == [
        f"{app}: 4 launches of 4 kernels in 3 templates, measured by Nsight Compute",
        "Shared memory: 1,274 passes where 112 would do. Bank conflicts add 1,162 of them (91.2%).",
    ]
    rows = out[out.index("Kernels by extra passes") + 2 :]
    assert rows[0].split() == ["1,088", "91.9%", "2", "gather", "(2", "instances)"]
    lines = out[out.index("Lines by extra passes") + 2 :]
    assert lines[0].split()[:6] == ["608", "20.0x", "51.4%", "2", "bins.h:4", "load"]
    assert out[-3].startswith("A report of Nsight Compute holds no addresses. A recording shows")
    assert out[-2:] == [
        "lanescope record --out FOLDER --kernel gather -- ./my_app",
        "lanescope record --out FOLDER --kernel histogram -- ./my_app",
    ]
    assert "lanescope suggest" not in captured.out
    assert captured.err == ""


@needs_demangler
def test_summary_of_a_report_quotes_the_instance_that_the_record_command_names(app, capsys):
    assert main(["summary", str(app), "--instances", "--limit", "1"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "and 4 more lines (--limit 5 lists them)" in " ".join(out)
    assert out[-1] == (
        "lanescope record --out FOLDER --kernel 'gather<32, app::Plain>' -- ./my_app"
    )
    assert "this command records the worst kernel:" in out[-2]


def test_summary_of_a_report_ranks_the_sectors_of_global_memory_on_request(app, capsys):
    assert main(["summary", str(app), "--global"]) == 0
    out = capsys.readouterr().out
    assert "Global memory: 256 sectors where 128 would do." in out
    assert "app.cu:7 load" in out


def test_summary_of_a_report_gives_json_and_markdown(app, capsys):
    assert main(["summary", str(app), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["totals"]["wavefronts"]["excessive"] == 1162
    assert len(data["record_commands"]) == 2 + (kernel_names.demangler() is None)
    assert main(["summary", str(app), "--markdown", "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "| extra passes | of kernel | launches | kernel |" in out
    assert out.rstrip().endswith("-- ./my_app`")


def test_summary_counts_a_report_once_when_two_paths_name_it(app, reports, capsys):
    other = reports("other.ncu-repz", histogram())
    paths = [str(app), str(other), f"{app.parent}/./{app.name}"]
    assert main(["summary", *paths]) == 0
    assert capsys.readouterr().out.startswith(f"{app}, {other}: 5 launches of 5 kernels")


def test_summary_of_a_report_without_the_counts_names_the_ncu_command(reports, capsys):
    bare = reports("bare.ncu-rep", gather(GATHER_32, 512, collected=()))
    assert main(["summary", str(bare)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        f"lanescope: {bare} holds no passes of shared memory per instruction. "
        "ncu --section SourceCounters -o report ./my_app collects them, and "
        "--section SourceCounters also adds them to other options of ncu.\n"
    )


def test_summary_of_reports_names_the_one_whose_launches_lack_the_counts(app, reports, capsys):
    bare = reports("bare.ncu-rep", gather(GATHER_32, 512, collected=(GLOBAL,)), histogram())
    assert main(["summary", str(app), str(bare)]) == 0
    captured = capsys.readouterr()
    assert "5 launches of 5 kernels" in captured.out
    assert (
        f"lanescope: {bare} holds no counts per instruction for 1 of its 2 launches, which this "
        "summary leaves out. ncu --section SourceCounters" in captured.err
    )
    assert main(["summary", str(bare), "--global"]) == 0


def test_summary_of_a_report_without_launches_or_without_a_file_says_so(reports, capsys):
    empty = reports("empty.ncu-rep")
    assert main(["summary", str(empty)]) == 2
    assert f"{empty} holds no kernel launch that Nsight Compute profiled." in (
        capsys.readouterr().err
    )
    missing = empty.with_name("missing.ncu-rep")
    assert main(["summary", str(missing)]) == 2
    assert f"no such report of Nsight Compute: {missing}" in capsys.readouterr().err


def test_summary_rejects_a_report_beside_a_recording(app, tmp_path, capsys):
    assert main(["summary", str(tmp_path), str(app)]) == 2
    assert (
        "summary reads reports of Nsight Compute or recordings, not both in one call. "
        f"{app} is a report and {tmp_path} is none." in capsys.readouterr().err
    )


def test_summary_of_a_report_names_the_package_that_reads_it(app, monkeypatch, capsys):
    monkeypatch.setattr(counter_comparison, "ncu_report", None)
    assert main(["summary", str(app)]) == 2
    assert "needs pip install ncu-report" in capsys.readouterr().err


def test_a_report_without_line_tables_ranks_its_instructions_by_their_pc(reports, capsys):
    rows = [
        (0x0, "LDC R1, c[0x0][0x37c]", "", 0, 16, None, None),
        (0x90, "LDS R4, [R4]", "", 0, 16, (512, 16), None),
    ]
    path = reports("plain.ncu-rep", StandInLaunch("transpose", rows))
    assert main(["summary", str(path)]) == 0
    captured = capsys.readouterr()
    assert "pc 0x90 load" in captured.out
    assert "No source lines in 1 of 1 launch. For kernels that you build, -lineinfo" in captured.err


TOOLS = toolchain.find_toolchain()
needs_ncu = pytest.mark.skipif(
    TOOLS.ncu is None
    or TOOLS.nvrtc is None
    or counter_comparison.ncu_report is None
    or not has_gpu(),
    reason="Nsight Compute with its report reader, NVRTC, and a GPU are needed",
)


@needs_ncu
def test_the_named_ncu_command_makes_a_report_that_summary_ranks(tmp_path):
    options = report_summary.COLLECT.split()[1:-3]
    subprocess.run(
        [
            *(str(TOOLS.ncu), *options, "-o", str(tmp_path / "report")),
            *(sys.executable, str(ROOT / "examples" / "conflict_kinds.py")),
        ],
        env=os.environ | {"PYTHONPATH": str(ROOT / "src")},
        check=True,
        capture_output=True,
    )
    (path,) = (path for path in tmp_path.iterdir() if path.suffix in report_summary.SUFFIXES)
    data = report_summary.summarize_reports([path])
    excess = {
        kernel["name"]: kernel["totals"]["wavefronts"]["excessive"] for kernel in data["kernels"]
    }
    assert list(excess) == ["transpose", "histogram", "tree_sum", "scale"]
    # The values of the histogram come from a fixed seed, and the other layouts from the code.
    assert (excess["transpose"], excess["tree_sum"], excess["scale"]) == (31_744, 1_680, 0)
