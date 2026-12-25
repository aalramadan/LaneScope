import json
import math
import pathlib

import pytest

from lanescope.tpu import saved_results, variant_runs

RANKINGS = pathlib.Path(__file__).parent / "data" / "tpu_rankings"


def changed(name, change):
    """Return the text of a sample result after a function changed its data."""
    data = json.loads((RANKINGS / name).read_text())
    change(data)
    return json.dumps(data)


def test_a_saved_search_gives_back_its_settings_with_their_cycles():
    result = saved_results.read_result((RANKINGS / "suggest.json").read_bytes())

    assert isinstance(result, variant_runs.CompiledTarget)
    assert str(result.target) == "examples/tpu_matmul.py:kernel"
    assert result.chip.name == "v5e"
    assert result.current.params == {"bm": 256, "bk": 512, "bn": 256}
    assert [variant.cycles for variant in result.others] == [200, 300, 400, 500, None, 600]


def test_a_saved_timing_gives_back_its_settings_with_their_times():
    result = saved_results.read_result((RANKINGS / "time.json").read_bytes())

    assert isinstance(result, saved_results.TimedTarget)
    assert result.device == "TPU v5 lite"
    assert result.settings[0].median_seconds == 0.0001
    assert result.settings[-1].error == "RESOURCE_EXHAUSTED: out of memory"


def test_an_output_of_another_shape_keeps_its_infinite_error():
    text = changed("time.json", lambda data: data["settings"][1].update(output_error=math.inf))

    result = saved_results.read_result(text)

    assert isinstance(result, saved_results.TimedTarget)
    assert result.settings[1].output_error == math.inf


@pytest.mark.parametrize("text", ["[]", "{}", "3", '{"target": 1}', '{"name": "a package"}'])
def test_a_foreign_json_text_is_no_tpu_result(text):
    with pytest.raises(saved_results.NotTpuResult, match="holds no result of lanescope tpu"):
        saved_results.read_result(text)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (b"{", "it is no JSON"),
        (b"\xff\xfe\x00", "it is no JSON"),
        ("[" * 200_000, "it nests too deeply"),
        (changed("suggest.json", lambda d: d.update(chip=[])), "chip is no dict"),
        (changed("suggest.json", lambda d: d.update(others=[1])), "others hold an item"),
        (changed("suggest.json", lambda d: d["current"].update(vmem_limit=-1)), "no count"),
        (changed("suggest.json", lambda d: d["current"].update(vmem_limit=10**400)), "no count"),
        (changed("suggest.json", lambda d: d["current"].update(params={"a": []})), "params hold"),
        (changed("suggest.json", lambda d: d["current"].update(grid_gaps=[1])), "grid_gaps hold"),
        (changed("time.json", lambda d: d["settings"][0].update(median_seconds=math.nan)), "range"),
        (changed("time.json", lambda d: d["settings"][0].update(median_seconds=math.inf)), "range"),
        (changed("time.json", lambda d: d["settings"][0].update(error=5)), "error is no str"),
    ],
)
def test_a_broken_result_names_what_is_wrong_with_it(text, reason):
    with pytest.raises(ValueError, match=reason):
        saved_results.read_result(text)


def test_control_characters_of_a_result_become_question_marks():
    text = changed("time.json", lambda data: data.update(device="TPU\x1b[31m\u202e"))

    result = saved_results.read_result(text)

    assert isinstance(result, saved_results.TimedTarget)
    assert result.device == "TPU?[31m?"
