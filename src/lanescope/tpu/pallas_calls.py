import itertools
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import jax
from jax._src import core as jax_core
from jax._src.pallas import core as pallas_core


def traced_calls(call: Callable[..., Any], shapes: list[Any]) -> list[Any]:
    """Return the pallas_call equations of the traced function, inner functions included."""
    try:
        traced = jax.make_jaxpr(call)(*shapes)
    except Exception:  # the compile that follows reports the same error in full
        return []
    calls = []
    pending = [traced.jaxpr]
    while pending:
        for equation in pending.pop().eqns:
            if equation.primitive.name == "pallas_call":
                calls.append(equation)
            else:
                pending.extend(inner_jaxprs(equation.params.values()))
    return calls


def vmem_limits(calls: list[Any]) -> list[int | None]:
    """Return the VMEM limit that each Pallas call sets, None for none."""
    return [_limit(equation.params.get("compiler_params")) for equation in calls]


def grid_gaps(calls: list[Any]) -> list[str]:
    """Say where the grid of a Pallas call misses a part of an array or has no steps at all."""
    gaps = []
    for equation in calls:
        mapping = equation.params["grid_mapping"]
        if mapping.num_index_operands or not all(isinstance(n, int) for n in mapping.grid):
            continue
        empty = next((axis for axis, steps in enumerate(mapping.grid) if steps < 1), None)
        if empty is not None:
            gaps.append(f"dimension {empty} of its grid has no steps and the kernel never runs")
            continue
        # The corners of the grid bound the blocks that an index map of steps in order reaches.
        corners = list(itertools.product(*((0, n - 1) for n in mapping.grid)))
        for block in mapping.block_mappings:
            sizes = zip(block.array_aval.shape, _reached(block, corners), strict=False)
            for dimension, (size, covered) in enumerate(sizes):
                if covered is not None and covered < size:
                    gaps.append(
                        f"the grid reaches {covered:,} of {size:,} along dimension {dimension}"
                        f" of {block.origin}"
                    )
    return gaps


def _reached(block: Any, corners: list[tuple[int, ...]]) -> list[int | None]:
    index_map = block.index_map_jaxpr
    try:
        indices = [
            [int(i) for i in jax_core.eval_jaxpr(index_map.jaxpr, index_map.consts, *corner)]
            for corner in corners
        ]
    except Exception:  # an index map that needs more than the grid indices is left unchecked
        return [None] * len(block.block_shape)
    reached: list[int | None] = []
    for dimension, kind in enumerate(block.block_shape):
        last = max(index[dimension] for index in indices)
        if isinstance(kind, pallas_core.Blocked):
            reached.append((last + 1) * kind.block_size)
        elif isinstance(kind, pallas_core.Squeezed) or kind is None:
            reached.append(last + 1)
        else:
            reached.append(None)
    return reached


def _limit(params: object) -> int | None:
    if isinstance(params, dict):
        if params.get("vmem_limit_bytes"):
            return params["vmem_limit_bytes"]
        return next(filter(None, map(_limit, params.values())), None)
    return getattr(params, "vmem_limit_bytes", None)


def inner_jaxprs(values: Iterable[object]) -> Iterator[Any]:
    """Yield the jaxprs among the parameters of an equation, such as the body of a loop."""
    for value in values:
        if isinstance(value, list | tuple):
            yield from inner_jaxprs(value)
        elif hasattr(getattr(value, "jaxpr", value), "eqns"):
            yield getattr(value, "jaxpr", value)
