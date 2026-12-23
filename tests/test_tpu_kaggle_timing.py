import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "data" / "tpu_rankings"


@pytest.fixture(scope="module")
def timing():
    spec = importlib.util.spec_from_file_location(
        "tpu_kaggle_timing", ROOT / "scripts" / "tpu_kaggle_timing.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def comparison(timing):
    suggest = json.loads((FIXTURE / "suggest.json").read_text())
    timed = json.loads((FIXTURE / "time.json").read_text())
    return timing.compare_rankings(suggest, timed)


def test_ties_share_the_mean_of_their_ranks(timing):
    assert timing.ranks([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ([1, 2, 3, 4], [10, 20, 30, 40], 1.0),
        ([1, 2, 3, 4], [40, 30, 20, 10], -1.0),
        ([1, 2, 3, 4, 5], [1.0, 3.0, 2.0, 4.0, 1.5], 0.3),
        ([1], [2], None),
        ([1, 2, 3], [5, 5, 5], None),
    ],
)
def test_spearman_correlates_the_ranks(timing, first, second, expected):
    rho = timing.spearman(first, second)

    assert rho == (None if expected is None else pytest.approx(expected))


def test_the_comparison_ranks_only_the_settings_that_compiled_and_ran(comparison):
    assert comparison["settings"] == 5
    assert comparison["only_compiled"] == [[1024, 256, 256]]
    assert comparison["only_timed"] == [[1024, 1024, 1024]]


def test_the_comparison_gives_the_correlation_and_the_overlap_of_the_first_three(comparison):
    assert comparison["spearman"] == pytest.approx(0.3)
    assert (comparison["top"], comparison["top_overlap"]) == (3, 2)
    assert [(row["bm"], row["bk"], row["bn"], row["time_rank"]) for row in comparison["rows"]] == [
        (256, 512, 256, 1),
        (512, 512, 256, 4),
        (256, 1024, 256, 3),
        (256, 512, 512, 5),
        (512, 1024, 256, 2),
    ]


def test_the_table_names_the_correlation_the_overlap_and_a_differing_output(timing, comparison):
    table = timing.comparison_table(comparison)

    assert table.splitlines()[0] == (
        "Spearman rank correlation 0.30 over 5 settings that compiled and ran;"
        " 2 of the first 3 settings agree"
    )
    assert "  512  1024   256        500     5      150.0     2  output differs" in table
    assert "compiled, did not run: 1024 256 256" in table
    assert "ran only: 1024 1024 1024" in table


def test_a_run_writes_one_json_with_the_versions_and_the_device(timing, monkeypatch, tmp_path):
    commands = []

    def run(command, log):
        commands.append(command)
        path = pathlib.Path(command[command.index("--json") + 1])
        path.write_text((FIXTURE / path.name).read_text())

    monkeypatch.setattr(timing, "_run", run)
    monkeypatch.setattr(timing, "_output", lambda command: "0123abc\n")

    assert timing.main(["develop", "--out", str(tmp_path), "--skip-install"]) == 0

    result = json.loads((tmp_path / "ranking-comparison.json").read_text())
    assert (result["ref"], result["commit"], result["device"]) == (
        "develop",
        "0123abc",
        "TPU v5 lite",
    )
    assert result["versions"]["time"] == {"jax": "0.12.2", "jaxlib": "0.12.2", "libtpu": "0.0.55"}
    assert [command[4] for command in commands] == ["suggest", "time"]
    assert commands[0].count("--try") == 3 and "bm=256,512,1024" in commands[0]
