import dataclasses
import importlib.util
import inspect
import itertools
import pathlib
import sys
from collections.abc import Callable, Sequence
from typing import Any

Value = int | float | bool | str | None


@dataclasses.dataclass(frozen=True)
class Target:
    """A Python file with the function to compile and the inputs to compile it for."""

    path: pathlib.Path
    function: str = "kernel"
    inputs: str = "inputs"

    def __str__(self) -> str:
        """Return the target as the command line names it."""
        return f"{self.path}:{self.function}"


def parse_target(text: str, inputs: str = "inputs") -> Target:
    """Read FILE.py or FILE.py:FUNCTION, where the function defaults to kernel."""
    path, function = text, "kernel"
    if not text.endswith(".py") and ":" in text:
        path, function = text.rsplit(":", 1)
    if not pathlib.Path(path).is_file():
        raise ValueError(
            f"{path} is no file. Give FILE.py or FILE.py:FUNCTION, with the path from the folder "
            "of the command"
        )
    if not function.isidentifier() or not inputs.isidentifier():
        raise ValueError(f"{text} names no Python function")
    return Target(pathlib.Path(path), function, inputs)


def load(target: Target) -> tuple[Callable[..., Any], list[Any]]:
    """Import the file of the target and return its function and its inputs."""
    folder = str(target.path.resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    name = f"lanescope_target_{target.path.stem}"
    spec = importlib.util.spec_from_file_location(name, target.path)
    if spec is None or spec.loader is None:
        raise ValueError(f"{target.path} is no Python module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    function = getattr(module, target.function, None)
    if not callable(function):
        own = [
            key
            for key, value in vars(module).items()
            if inspect.isfunction(value) and value.__module__ == name
        ]
        found = f". Give one of its functions: {', '.join(own)}" if own else ""
        raise ValueError(f"{target.path} defines no function {target.function}{found}")
    inputs = getattr(module, target.inputs, None)
    if callable(inputs):
        inputs = inputs()
    if not isinstance(inputs, Sequence) or not all(_has_shape(item) for item in inputs):
        raise ValueError(
            f"{target.path} defines no {target.inputs}, a list with the shape and dtype of each"
            f" argument of {target.function}, such as"
            " jax.ShapeDtypeStruct((1024, 1024), jnp.bfloat16)"
        )
    return function, list(inputs)


def keyword_defaults(function: Callable[..., Any]) -> dict[str, Value]:
    """Return the parameters of the function that default to a number, a string, a bool, or None."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return {}
    return {
        parameter.name: parameter.default
        for parameter in parameters
        if parameter.default is None or isinstance(parameter.default, int | float | bool | str)
    }


def keyword_names(function: Callable[..., Any]) -> tuple[list[str], bool]:
    """Return the keyword parameters of the function, and whether it takes any keyword."""
    try:
        parameters = list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError):
        return [], True
    kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    names = [parameter.name for parameter in parameters if parameter.kind in kinds]
    return names, any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters)


def parse_value(text: str) -> Value:
    """Read a whole number, a decimal number, true or false, or else a string."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)


def parse_assignment(text: str) -> tuple[str, Value]:
    """Read NAME=VALUE."""
    name, value = _split(text)
    return name, parse_value(value)


def parse_choices(text: str) -> tuple[str, list[Value]]:
    """Read NAME=VALUE,VALUE,..."""
    name, values = _split(text)
    choices = [parse_value(value) for value in values.split(",") if value]
    if not choices:
        raise ValueError(f"{text} lists no value after =")
    return name, list(dict.fromkeys(choices))


def variants(
    choices: list[tuple[str, list[Value]]], fixed: dict[str, Value]
) -> list[dict[str, Value]]:
    """Return every combination of the choices, each with the fixed values."""
    names = [name for name, _ in choices]
    if len(set(names)) != len(names):
        raise ValueError("each name takes one --try")
    return [
        {**fixed, **dict(zip(names, values, strict=True))}
        for values in itertools.product(*(values for _, values in choices))
    ]


def _split(text: str) -> tuple[str, str]:
    name, equals, value = text.partition("=")
    if not equals or not name.isidentifier():
        raise ValueError(f"{text} is no NAME=VALUE")
    return name, value


def _has_shape(item: object) -> bool:
    return hasattr(item, "shape") and hasattr(item, "dtype")
