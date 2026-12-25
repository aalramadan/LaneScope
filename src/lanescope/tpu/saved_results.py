"""Read the JSON files that lanescope tpu check, suggest, and time write with --json."""

import dataclasses
import json
import math
import pathlib
from collections.abc import Callable
from typing import Any, TypeVar

from lanescope.text_view import printable
from lanescope.tpu import chips
from lanescope.tpu.compiler_dumps import KernelDump, SourceLine, VmemBuffer
from lanescope.tpu.targets import Target, Value
from lanescope.tpu.variant_runs import CompiledTarget, CompiledVariant, TimedVariant

# JavaScript holds whole numbers exactly up to this one, and no count of a compile comes near it.
LARGEST_COUNT = 2**53
LONGEST_TEXT = 20_000
Item = TypeVar("Item")


class NotTpuResult(ValueError):
    """A JSON file that no lanescope tpu command wrote."""


@dataclasses.dataclass
class TimedTarget:
    """The run times of a target on one TPU, the current setting first."""

    target: str
    device: str
    settings: list[TimedVariant]


def read_result(text: str | bytes) -> CompiledTarget | TimedTarget:
    """Return the result in a JSON text, raising ValueError for a broken or a foreign one."""
    try:
        data = json.loads(text)
    except RecursionError:
        raise ValueError("it nests too deeply") from None
    except ValueError as error:
        raise ValueError(f"it is no JSON ({error})") from None
    if isinstance(data, dict) and "target" in data:
        if "current" in data and "chip" in data:
            return _compiled_target(data)
        if "settings" in data and "device" in data:
            settings = _items(data, "settings", _timed_variant)
            return TimedTarget(_text(data, "target"), _text(data, "device"), settings)
    raise NotTpuResult("it holds no result of lanescope tpu")


def _compiled_target(data: dict[str, Any]) -> CompiledTarget:
    target, chip = _object(data, "target"), _object(data, "chip")
    return CompiledTarget(
        Target(
            pathlib.Path(_text(target, "path")), _text(target, "function"), _text(target, "inputs")
        ),
        chips.Chip(
            _text(chip, "name"),
            _text(chip, "topology"),
            _count(chip, "vmem_limit"),
            _count(chip, "physical_vmem"),
            _count(chip, "tensor_cores"),
            _flag(chip, "megacore"),
        ),
        _params(data, "defaults"),
        _compiled_variant(_object(data, "current")),
        _items(data, "others", _compiled_variant),
        _number(data, "seconds") or 0.0,
        _count(data, "jobs"),
    )


def _compiled_variant(data: dict[str, Any]) -> CompiledVariant:
    return CompiledVariant(
        _params(data, "params"),
        _number(data, "seconds") or 0.0,
        _text(data, "error"),
        _count(data, "vmem_limit"),
        _items(data, "kernels", _kernel),
        _texts(data, "grid_gaps"),
        _items(data, "loaded_decisions", _loaded_decision),
    )


def _loaded_decision(data: dict[str, Any]) -> dict[str, Any]:
    return {"kind": _text(data, "kind"), "path": _text(data, "path"), "line": _count(data, "line")}


def _kernel(data: dict[str, Any]) -> KernelDump:
    return KernelDump(
        name=_text(data, "name"),
        cycles=_optional_count(data, "cycles"),
        bundles=_count(data, "bundles"),
        spill_stores=_count(data, "spill_stores"),
        fills=_count(data, "fills"),
        vector_registers=_optional_count(data, "vector_registers"),
        vmem=_items(data, "vmem", _vmem_buffer),
        lines=_items(data, "lines", _source_line),
        unplaced_instructions=_count(data, "unplaced_instructions"),
    )


def _vmem_buffer(data: dict[str, Any]) -> VmemBuffer:
    return VmemBuffer(_text(data, "role"), _text(data, "shape"), _count(data, "size"))


def _source_line(data: dict[str, Any]) -> SourceLine:
    opcodes = _object(data, "opcodes")
    return SourceLine(
        _text(data, "path"),
        _count(data, "line"),
        _count(data, "instructions"),
        _count(data, "bundles"),
        {printable(name): _count(opcodes, name) for name in opcodes},
        _text(data, "text"),
    )


def _timed_variant(data: dict[str, Any]) -> TimedVariant:
    return TimedVariant(
        _params(data, "params"),
        _text(data, "error"),
        _number(data, "first_seconds"),
        _number(data, "median_seconds"),
        _number(data, "min_seconds"),
        # An output whose shape differs from the current one has an infinite error.
        _number(data, "output_error", largest=math.inf),
        _flag(data, "output_differs"),
        _texts(data, "grid_gaps"),
    )


def _object(data: dict[str, Any], name: str) -> dict[str, Any]:
    return _typed(data, name, dict, {})


def _text(data: dict[str, Any], name: str) -> str:
    return printable(_typed(data, name, str, "")[:LONGEST_TEXT])


def _flag(data: dict[str, Any], name: str) -> bool:
    return _typed(data, name, bool, False)


def _items(data: dict[str, Any], name: str, read: Callable[[dict[str, Any]], Item]) -> list[Item]:
    items = _typed(data, name, list, [])
    if not all(isinstance(item, dict) for item in items):
        raise ValueError(f"its {name} hold an item that is no object")
    return [read(item) for item in items]


def _texts(data: dict[str, Any], name: str) -> list[str]:
    items = _typed(data, name, list, [])
    if not all(isinstance(item, str) for item in items):
        raise ValueError(f"its {name} hold an item that is no text")
    return [printable(item[:LONGEST_TEXT]) for item in items]


def _params(data: dict[str, Any], name: str) -> dict[str, Value]:
    params = _object(data, name)
    if not all(value is None or isinstance(value, int | float | str) for value in params.values()):
        raise ValueError(f"its {name} hold a value that is no number or text")
    return {
        printable(key): printable(value[:LONGEST_TEXT]) if isinstance(value, str) else value
        for key, value in params.items()
    }


def _count(data: dict[str, Any], name: str) -> int:
    return _optional_count(data, name) or 0


def _optional_count(data: dict[str, Any], name: str) -> int | None:
    value = data.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= LARGEST_COUNT:
        raise ValueError(f"its {name} is no count")
    return value


def _number(data: dict[str, Any], name: str, largest: float = LARGEST_COUNT) -> float | None:
    value = data.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= largest:
        raise ValueError(f"its {name} is no number in its range")
    return float(value)


def _typed(data: dict[str, Any], name: str, kind: type[Item], default: Item) -> Item:
    value = data.get(name)
    if value is None:
        return default
    if not isinstance(value, kind):
        raise ValueError(f"its {name} is no {kind.__name__}")
    return value
