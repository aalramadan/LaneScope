import json
import pathlib
import sys

from lanescope.nsight import example_checks
from lanescope.nsight.validate import ValidationError

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"


def test_each_example_check_runs_a_script_of_the_examples_folder():
    for check in example_checks.EXAMPLE_CHECKS:
        assert (EXAMPLES / check.script).is_file(), check.name
    names = [check.name for check in example_checks.EXAMPLE_CHECKS]
    assert len(names) == len(set(names))


def test_validating_the_examples_checks_each_one_in_a_folder_of_its_own(tmp_path, monkeypatch):
    runs = []

    def check(out, command, arch=None, tools=None, progress=None):
        runs.append((out.name, command))
        if out.name == "triton_matmul":
            raise ValidationError("the recorded run failed")
        out.mkdir(parents=True)
        rows = [{"matches": True}, {"matches": True}, {"matches": False}]
        (out / "validation.json").write_text(json.dumps({"rows": rows}))
        (out / "validation.md").write_text("report")
        return out / "validation.md"

    found = {"torch", "triton"}
    monkeypatch.setattr(example_checks, "validate_program", check)
    monkeypatch.setattr(
        example_checks.importlib.util, "find_spec", lambda name: name if name in found else None
    )
    found.discard("triton")
    summary = example_checks.validate_examples(EXAMPLES, tmp_path)
    lines = summary.read_text().splitlines()
    assert [name for name, _ in runs] == [
        "conflict_kinds",
        "pytorch_ops-matmul",
        "pytorch_ops-softmax",
        "pytorch_ops-layer_norm",
        "pytorch_ops-conv2d",
    ]
    assert runs[1][1] == [sys.executable, str(EXAMPLES / "pytorch_ops.py"), "matmul"]
    report = tmp_path / "conflict_kinds" / "validation.md"
    assert lines[2] == f"- conflict_kinds: 2 of 3 counts match, in {report}."
    assert lines[3] == "- triton_matmul: not run, it needs triton."
    found.add("triton")
    lines = example_checks.validate_examples(EXAMPLES, tmp_path / "again").read_text().splitlines()
    assert lines[3] == "- triton_matmul: stopped, the recorded run failed"
