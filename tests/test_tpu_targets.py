import pytest

from lanescope.tpu import targets
from lanescope.tpu.targets import Target

TARGET = """
import types

def kernel(x, y, bm=256, bk=512, name="fast", exact=False, *, scale=0.5):
    return x

def other(x, **options):
    return x

def make_inputs():
    return [types.SimpleNamespace(shape=(8, 128), dtype="float32")]

inputs = make_inputs()
shapes = make_inputs
"""


@pytest.fixture
def target_file(tmp_path):
    path = tmp_path / "my_kernel.py"
    path.write_text(TARGET)
    return path


def test_a_file_alone_names_the_function_kernel(target_file):
    assert targets.parse_target(str(target_file)) == Target(target_file, "kernel", "inputs")


def test_a_colon_names_another_function(target_file):
    assert targets.parse_target(f"{target_file}:other").function == "other"


def test_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(ValueError, match=r"is no file. Give FILE.py or FILE.py:FUNCTION"):
        targets.parse_target(str(tmp_path / "missing.py"))


def test_a_function_name_must_be_a_python_name(target_file):
    with pytest.raises(ValueError, match="names no Python function"):
        targets.parse_target(f"{target_file}:not-a-name")


def test_load_returns_the_function_and_the_inputs(target_file):
    function, inputs = targets.load(Target(target_file))

    assert function.__name__ == "kernel"
    assert [item.shape for item in inputs] == [(8, 128)]


def test_inputs_may_be_a_function_that_returns_the_list(target_file):
    _, inputs = targets.load(Target(target_file, "kernel", "shapes"))

    assert [item.dtype for item in inputs] == ["float32"]


def test_a_target_without_inputs_is_an_error(target_file):
    with pytest.raises(ValueError, match="defines no missing"):
        targets.load(Target(target_file, "kernel", "missing"))


def test_a_target_without_the_function_is_an_error(target_file):
    with pytest.raises(
        ValueError, match=r"defines no function absent. Give one of its functions: kernel"
    ):
        targets.load(Target(target_file, "absent"))


def test_keyword_defaults_keep_numbers_strings_and_truth_values(target_file):
    function, _ = targets.load(Target(target_file))

    assert targets.keyword_defaults(function) == {
        "bm": 256,
        "bk": 512,
        "name": "fast",
        "exact": False,
        "scale": 0.5,
    }


def test_keyword_names_tell_whether_any_keyword_is_taken(target_file):
    kernel, _ = targets.load(Target(target_file))
    other, _ = targets.load(Target(target_file, "other"))

    assert targets.keyword_names(kernel) == (
        ["x", "y", "bm", "bk", "name", "exact", "scale"],
        False,
    )
    assert targets.keyword_names(other) == (["x"], True)


@pytest.mark.parametrize(
    ("text", "value"),
    [("128", 128), ("0.5", 0.5), ("true", True), ("False", False), ("fast", "fast")],
)
def test_a_value_reads_as_a_number_a_truth_value_or_a_string(text, value):
    assert targets.parse_value(text) == value


def test_choices_drop_repeated_values():
    assert targets.parse_choices("bm=128,256,128") == ("bm", [128, 256])


@pytest.mark.parametrize("text", ["bm", "=128", "2x=1", "bm=,"])
def test_a_malformed_choice_is_an_error(text):
    with pytest.raises(ValueError):
        targets.parse_choices(text)


def test_variants_give_every_combination_with_the_fixed_values():
    choices = [("bm", [128, 256]), ("bk", [512, 1024])]

    assert targets.variants(choices, {"bn": 64}) == [
        {"bn": 64, "bm": 128, "bk": 512},
        {"bn": 64, "bm": 128, "bk": 1024},
        {"bn": 64, "bm": 256, "bk": 512},
        {"bn": 64, "bm": 256, "bk": 1024},
    ]


def test_a_name_takes_one_list_of_choices():
    with pytest.raises(ValueError, match="one --try"):
        targets.variants([("bm", [1]), ("bm", [2])], {})


def test_a_keyword_that_defaults_to_none_keeps_its_default():
    def kernel(x, block=None, scale=0.5, options=()):
        return x

    assert targets.keyword_defaults(kernel) == {"block": None, "scale": 0.5}
