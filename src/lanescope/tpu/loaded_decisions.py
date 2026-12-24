from typing import Any

from jax._src import core as jax_core
from jax._src import source_info_util
from jax._src.state.types import AbstractRef

from lanescope.tpu.pallas_calls import inner_jaxprs


def loaded_decisions(calls: list[Any]) -> list[dict[str, Any]]:
    """Name the branches and loops of the Pallas kernels that a value loaded from memory decides.

    The static profile of libtpu takes every such value as zero, and its cycles then follow
    one way through the kernel that a run with real data may leave.
    """
    found: dict[tuple[str, str, int], None] = {}
    for equation in calls:
        kernel = equation.params["jaxpr"]
        _follow(kernel, [False] * len(kernel.invars), found)
    return [{"kind": kind, "path": path, "line": line} for kind, path, line in found]


def _follow(jaxpr: Any, inputs: list[bool], found: dict[tuple[str, str, int], None]) -> list[bool]:
    """Return which outputs of a jaxpr depend on loaded values, given which inputs do."""
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    loaded = {variable for variable, known in zip(jaxpr.invars, inputs, strict=True) if known}
    for equation in jaxpr.eqns:
        operands = [_is_loaded(atom, loaded) for atom in equation.invars]
        known = {"cond": _branch, "while": _while, "scan": _scan}
        step = known.get(equation.primitive.name, _plain)
        results = step(equation, operands, found)
        for variable, value in zip(equation.outvars, results, strict=True):
            if value and not isinstance(variable.aval, AbstractRef):
                loaded.add(variable)
    return [_is_loaded(atom, loaded) for atom in jaxpr.outvars]


def _is_loaded(atom: Any, loaded: set[Any]) -> bool:
    return not isinstance(atom, jax_core.Literal) and atom in loaded


def _branch(equation: Any, operands: list[bool], found: dict) -> list[bool]:
    if operands[0]:
        _add("branch", equation, found)
    ways = [_follow(way, operands[1:], found) for way in equation.params["branches"]]
    return [operands[0] or any(outputs) for outputs in zip(*ways, strict=True)]


def _while(equation: Any, operands: list[bool], found: dict) -> list[bool]:
    params = equation.params
    first, second = params["cond_nconsts"], params["cond_nconsts"] + params["body_nconsts"]
    test_constants, constants = operands[:first], operands[first:second]
    carried = _settle(
        operands[second:], lambda c: _follow(params["body_jaxpr"], constants + c, found)
    )
    if _follow(params["cond_jaxpr"], test_constants + carried, found)[0]:
        _add("loop", equation, found)
        return [True] * len(carried)
    return carried


def _scan(equation: Any, operands: list[bool], found: dict) -> list[bool]:
    params = equation.params
    constants, carried, slices = (list(p) for p in params["ft_in"].update(operands).unpack())
    count = len(carried)
    carried = _settle(
        carried, lambda c: _follow(params["jaxpr"], constants + c + slices, found)[:count]
    )
    return carried + _follow(params["jaxpr"], constants + carried + slices, found)[count:]


def _settle(carried: list[bool], step: Any) -> list[bool]:
    """Run a loop body until the set of carried values that depend on loaded ones stays."""
    while True:
        after = [before or now for before, now in zip(carried, step(carried), strict=True)]
        if after == carried:
            return carried
        carried = after


def _plain(equation: Any, operands: list[bool], found: dict) -> list[bool]:
    inner = list(inner_jaxprs(equation.params.values()))
    if len(inner) == 1 and len(inner[0].invars) == len(operands):
        return _follow(inner[0], operands, found)
    reads = any(isinstance(atom.aval, AbstractRef) for atom in equation.invars)
    return [reads or any(operands)] * len(equation.outvars)


def _add(kind: str, equation: Any, found: dict) -> None:
    frame = source_info_util.user_frame(equation.source_info.traceback)
    if frame:
        found[kind, frame.file_name, frame.start_line] = None
