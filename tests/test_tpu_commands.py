import importlib.metadata
import importlib.util
import json
import pathlib
import tempfile
import tomllib

import pytest
from packaging.requirements import Requirement

from lanescope import cli
from lanescope.tpu import chips, compiler_dumps, targets, variant_runs

EXAMPLE = str(pathlib.Path(__file__).parents[1] / "examples" / "tpu_matmul.py")
DEVICE_QUERY = """
import jax
import jax.numpy as jnp
from jax._src import tpu_info


def kernel(x):
    seen = (jax.devices()[0].device_kind, tpu_info.get_tpu_info().chip_version.name)
    if seen != ("TPU v6 lite", "TPU_V6E"):
        raise ValueError(f"JAX sees {seen}")
    return x + 1


inputs = [jax.ShapeDtypeStruct((8, 128), jnp.float32)]
"""
BRANCH_ON_FLAG = """
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def heavy(x):
    for _ in range(20):
        x = jnp.tanh(x) * 1.5
    return x


def kernel(x, wanted=1.0):
    def body(x_ref, o_ref):
        o_ref[...] = jax.lax.cond(x_ref[0, 0] == wanted, heavy, jnp.abs, x_ref[...])

    return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(x)


inputs = [jax.ShapeDtypeStruct((256, 512), jnp.float32)]
"""
needs_tpu_compiler = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("jax", "libtpu")),
    reason="needs JAX and the TPU compiler, pip install 'lanescope[tpu]'",
)


def _installed(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


INSTALLED = {name: _installed(name) for name in ("jax", "jaxlib", "libtpu")}


def test_tpu_without_an_action_prints_its_help(capsys):
    assert cli.main(["tpu"]) == 0
    assert "check" in capsys.readouterr().out


def test_suggest_needs_a_try(capsys):
    assert cli.main(["tpu", "suggest", EXAMPLE]) == 2
    assert "needs at least one --try" in capsys.readouterr().err


def test_a_name_takes_set_or_try(capsys):
    assert cli.main(["tpu", "suggest", EXAMPLE, "--set", "bm=128", "--try", "bm=256"]) == 2
    assert "bm takes --set or --try, not both" in capsys.readouterr().err


def test_a_malformed_try_is_a_usage_error(capsys):
    with pytest.raises(SystemExit):
        cli.main(["tpu", "suggest", EXAMPLE, "--try", "bm"])
    assert "bm is no NAME=VALUE" in capsys.readouterr().err


def test_a_missing_tpu_compiler_names_the_install(monkeypatch, capsys):
    monkeypatch.setattr(variant_runs.importlib.util, "find_spec", lambda name: None)

    assert cli.main(["tpu", "check", EXAMPLE]) == 2
    assert "pip install 'lanescope[tpu]'" in capsys.readouterr().err


@needs_tpu_compiler
def test_check_compiles_the_example_and_shows_its_buffers_and_lines(capsys, tmp_path, monkeypatch):
    # Other tests compile in the shared temporary folder at the same time.
    compiles = tmp_path / "compiles"
    compiles.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(compiles))

    status = cli.main(
        ["tpu", "check", EXAMPLE, "--chip", "v6e", "--json", str(tmp_path / "r.json")]
    )

    text = capsys.readouterr().out
    assert status == 0
    assert "for TPU v6e, compiled without a TPU" in text
    assert "VMEM       1.5" in text and "of 32.00 MiB" in text
    assert "input 0            bf16[256,512]" in text
    assert "tpu_matmul.py:14" in text
    result = json.loads((tmp_path / "r.json").read_text())
    assert result["current"]["params"] == {"bm": 256, "bk": 512, "bn": 256}
    assert result["current"]["kernels"][0]["cycles"] > 0
    assert list(compiles.iterdir()) == []


@needs_tpu_compiler
def test_suggest_ranks_the_settings_and_names_those_that_exceed_vmem(capsys):
    status = cli.main(
        [
            "tpu",
            "suggest",
            EXAMPLE,
            "--try",
            "bm=256,1024",
            "--try",
            "bk=512,2048",
            "--set",
            "bn=1024",
        ]
    )

    text = capsys.readouterr().out
    assert status == 0
    assert "4 settings of" in text
    assert "current" in text
    assert "1 setting exceeds the VMEM limit of 16.00 MiB: bm=1024 bk=2048" in text


@needs_tpu_compiler
def test_a_keyword_that_the_function_lacks_is_an_error(capsys):
    assert cli.main(["tpu", "suggest", EXAMPLE, "--try", "block=1,2"]) == 2
    assert "takes no keyword block. Its keywords are bk, bm, and bn" in capsys.readouterr().err


@needs_tpu_compiler
def test_time_needs_a_tpu(capsys):
    assert cli.main(["tpu", "time", EXAMPLE]) == 2
    assert "this machine has no TPU" in capsys.readouterr().err


@needs_tpu_compiler
def test_check_shows_the_chip_to_the_device_queries_of_jax(capsys, tmp_path):
    target = tmp_path / "device_query.py"
    target.write_text(DEVICE_QUERY)

    status = cli.main(["tpu", "check", str(target), "--chip", "v6e"])

    text = capsys.readouterr().out
    assert status == 0, text
    assert "for TPU v6e, compiled without a TPU" in text


@needs_tpu_compiler
def test_suggest_warns_of_a_block_size_whose_grid_misses_rows(capsys):
    status = cli.main(["tpu", "suggest", EXAMPLE, "--try", "bm=256,384", "--jobs", "1"])

    text = capsys.readouterr().out
    assert status == 0
    assert "1 setting leaves part of an array outside its grid" in text
    assert "bm=384: the grid reaches 1,920 of 2,048 along dimension 0 of args[0]" in text


@pytest.mark.parametrize("action", ["check", "suggest"])
def test_the_json_of_a_compile_names_the_versions_of_jax_and_libtpu(
    monkeypatch, tmp_path, capsys, action
):
    kernels = [compiler_dumps.KernelDump("kernel.1", 100)]
    variant = variant_runs.CompiledVariant({"bm": 256}, 1.0, "", 16 * chips.MIB, kernels)
    compiled = variant_runs.CompiledTarget(
        targets.Target(pathlib.Path(EXAMPLE)), chips.CHIPS["v5e"], {}, variant, [], 1.0, 1
    )
    monkeypatch.setattr(variant_runs, "compile_target", lambda *args, **options: compiled)
    path = tmp_path / "result.json"
    extra = ["--try", "bm=256"] if action == "suggest" else []

    assert cli.main(["tpu", action, EXAMPLE, "--json", str(path), *extra]) == 0

    result = json.loads(path.read_text())
    assert result["versions"] == INSTALLED
    assert result["chip"]["physical_vmem"] == 128 * chips.MIB


def test_the_json_of_time_names_the_versions_of_jax_and_libtpu(monkeypatch, tmp_path, capsys):
    timed = [variant_runs.TimedVariant({"bm": 256}, "", 1.0, 2e-4, 1.9e-4)]
    monkeypatch.setattr(variant_runs, "time_target", lambda *args: ("TPU v5 lite", timed))
    path = tmp_path / "result.json"

    assert cli.main(["tpu", "time", EXAMPLE, "--json", str(path)]) == 0

    result = json.loads(path.read_text())
    assert result["versions"] == INSTALLED
    assert result["device"] == "TPU v5 lite"


def test_the_tpu_extra_pins_a_range_of_jax_that_holds_the_tested_release():
    project = tomllib.loads((pathlib.Path(__file__).parents[1] / "pyproject.toml").read_text())
    (requirement,) = map(Requirement, project["project"]["optional-dependencies"]["tpu"])

    assert requirement.name == "jax" and requirement.extras == {"tpu"}
    assert requirement.specifier.contains("0.12.2")
    assert not requirement.specifier.contains("0.12.1")
    assert not requirement.specifier.contains("0.13.0")


def test_the_workflow_runs_the_tpu_tests_with_the_tpu_extra_and_weekly_on_the_newest_jax():
    workflows = pathlib.Path(__file__).parents[1] / ".github/workflows"
    tests = (workflows / "tests.yml").read_text()
    tpu_job = tests.split("\n  tpu:\n", 1)[1].split("\n  docker:\n", 1)[0]
    weekly = (workflows / "tpu-newest-jax.yml").read_text()

    assert 'pip install -e ".[tpu]" pytest' in tpu_job
    assert "pytest -q -rs tests/test_tpu_*.py" in tpu_job
    assert "schedule:" not in tests
    assert 'pip install --upgrade "jax[tpu]"' in weekly
    assert "pytest -q -rs tests/test_tpu_*.py" in weekly
    assert "schedule:\n    - cron:" in weekly


def test_suggest_fails_when_no_setting_compiles(monkeypatch, capsys):
    variant = variant_runs.CompiledVariant({"bm": 256}, 1.0, "ValueError: boom", 16 * chips.MIB, [])
    compiled = variant_runs.CompiledTarget(
        targets.Target(pathlib.Path(EXAMPLE)), chips.CHIPS["v5e"], {}, variant, [], 1.0, 1
    )
    monkeypatch.setattr(variant_runs, "compile_target", lambda *args, **options: compiled)

    assert cli.main(["tpu", "suggest", EXAMPLE, "--try", "bm=256"]) == 1
    assert "No setting compiles." in capsys.readouterr().out


def test_v4_is_no_chip_since_libtpu_cannot_estimate_its_cycles(capsys):
    with pytest.raises(SystemExit):
        cli.main(["tpu", "check", EXAMPLE, "--chip", "v4"])
    assert "invalid choice: 'v4'" in capsys.readouterr().err


@needs_tpu_compiler
def test_check_names_a_branch_on_loaded_data_whose_work_the_estimate_leaves_out(tmp_path, capsys):
    target = tmp_path / "branch_on_flag.py"
    target.write_text(BRANCH_ON_FLAG)
    cycles = {}
    for wanted in ("1.0", "0.0"):
        result = tmp_path / "result.json"
        command = ["tpu", "check", str(target), "--set", f"wanted={wanted}", "--json", str(result)]
        assert cli.main(command) == 0
        current = json.loads(result.read_text())["current"]
        cycles[wanted] = sum(kernel["cycles"] for kernel in current["kernels"])
        assert [(d["kind"], d["line"]) for d in current["loaded_decisions"]] == [("branch", 15)]
    assert "branch_on_flag.py:15, and a run on real data" in capsys.readouterr().out
    # The estimate loads a zero, and only the second kernel then does its work.
    assert cycles["0.0"] > cycles["1.0"]
