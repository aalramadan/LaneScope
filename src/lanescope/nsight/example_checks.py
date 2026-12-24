import dataclasses
import importlib.util
import json
import pathlib
import sys
from collections.abc import Callable

from lanescope.cuda.toolchain import Toolchain
from lanescope.nsight.validate import SUMMARY, ValidationError, matched_counts, validate_program
from lanescope.text_view import listed

EXAMPLES_SUMMARY = "examples.md"


@dataclasses.dataclass(frozen=True)
class ExampleCheck:
    """One run of an example program of a LaneScope checkout, with the modules it imports."""

    name: str
    script: str
    arguments: tuple[str, ...] = ()
    modules: tuple[str, ...] = ()


# The examples that run in seconds on a laptop GPU. The TPU example needs a TPU, and the
# llama.cpp and nvForest examples build programs of other projects.
EXAMPLE_CHECKS = (
    ExampleCheck("conflict_kinds", "conflict_kinds.py"),
    ExampleCheck("triton_matmul", "triton_matmul.py", modules=("torch", "triton")),
    ExampleCheck("triton_softmax", "triton_softmax.py", modules=("torch", "triton")),
    ExampleCheck("triton_attention", "triton_attention.py", modules=("torch", "triton")),
    *(
        ExampleCheck(f"pytorch_ops-{op}", "pytorch_ops.py", (op,), ("torch",))
        for op in ("matmul", "softmax", "layer_norm", "conv2d")
    ),
)


def validate_examples(
    folder: pathlib.Path,
    out_dir: pathlib.Path,
    arch: str | None = None,
    tools: Toolchain | None = None,
    progress: Callable[[str], None] | None = None,
) -> pathlib.Path:
    """Validate each example of `folder` in a folder of `out_dir` of its own, and sum them up.

    An example whose modules are missing, or whose check stops, gets a line that says why.
    Returns the path of the summary.
    """
    scripts = dict.fromkeys(check.script for check in EXAMPLE_CHECKS)
    if absent := [script for script in scripts if not (folder / script).is_file()]:
        raise ValueError(
            f"{folder} lacks {listed(absent)}. --examples takes the examples folder of a "
            "LaneScope checkout."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# LaneScope validation of the examples in {folder}", ""]
    for check in EXAMPLE_CHECKS:
        missing = [module for module in check.modules if importlib.util.find_spec(module) is None]
        if missing:
            lines.append(f"- {check.name}: not run, it needs {' and '.join(missing)}.")
            continue
        command = [sys.executable, str(folder / check.script), *check.arguments]
        try:
            summary = validate_program(
                out_dir / check.name, command, arch=arch, tools=tools, progress=progress
            )
        except ValidationError as error:
            lines.append(f"- {check.name}: stopped, {error}")
            continue
        matched, total = matched_counts(json.loads((summary.parent / SUMMARY).read_text())["rows"])
        lines.append(f"- {check.name}: {matched:,} of {total:,} counts match, in {summary}.")
    path = out_dir / EXAMPLES_SUMMARY
    path.write_text("\n".join(lines) + "\n")
    return path
