import functools
import json
import pathlib
import statistics
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lanescope.tpu import pallas_calls, targets


def time_on_device(spec: dict[str, Any]) -> dict[str, Any]:
    """Run each set of keyword values of spec on the TPU of this machine and time the runs."""
    device = jax.devices()[0]
    if device.platform != "tpu":
        return {"load_error": f"this machine has no TPU, and JAX finds only {device.platform}"}
    target = targets.Target(pathlib.Path(spec["path"]), spec["function"], spec["inputs"])
    try:
        function, inputs = targets.load(target)
    except Exception as error:  # the target is the user's code, which may fail in any way
        return {"load_error": f"{type(error).__name__}: {error}"}
    rows = time_variants(function, inputs, spec["variants"], spec["repeats"], spec["calls"])
    return {"device": device.device_kind, "rows": rows}


def time_variants(
    function: Any, inputs: list[Any], variants: list[dict[str, Any]], repeats: int, calls: int
) -> list[dict[str, Any]]:
    """Time each distinct set of keyword values of the function on the default device.

    The repeats go in rounds over the settings, which spreads a drift of the clock over all.
    """
    arrays = [_array(item, seed) for seed, item in enumerate(inputs)]
    defaults = targets.keyword_defaults(function)
    rows = []
    timed: list[tuple[dict[str, Any], Any, list[float]]] = []
    seen = set()
    reference = None
    for chosen in variants:
        params = {**defaults, **chosen}
        key = json.dumps(params, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        partial = functools.partial(function, **chosen)
        call = jax.jit(partial)
        try:
            start = time.perf_counter()
            output = jax.block_until_ready(call(*arrays))
            first = time.perf_counter() - start
        except Exception as error:  # a variant that fails to compile or run is a row to report
            rows.append({"params": params, "error": " ".join(str(error).split())})
            continue
        output = jax.device_get(output)
        difference = None if not rows else output_difference(output, reference)
        if not rows:
            reference = output
        row = {
            "params": params,
            "error": "",
            "first_seconds": first,
            "output_error": difference,
            "output_differs": difference is not None and difference > _tolerance(reference),
            "grid_gaps": pallas_calls.grid_gaps(pallas_calls.traced_calls(partial, arrays)),
        }
        rows.append(row)
        timed.append((row, call, []))
    for _ in range(repeats):
        for row, call, samples in timed:
            if not row["error"]:
                try:
                    samples.append(_sample(call, arrays, calls))
                except Exception as error:  # a later run may still fail, such as out of memory
                    row["error"] = " ".join(str(error).split())
    for row, _, samples in timed:
        if not row["error"]:
            row["median_seconds"] = statistics.median(samples)
            row["min_seconds"] = min(samples)
    return rows


def output_difference(output: Any, reference: Any) -> float | None:
    """Return the largest difference from the reference relative to its largest magnitude.

    Returns None without a reference and infinity when the shapes or the NaNs differ.
    """
    if reference is None:
        return None
    leaves, expected = jax.tree.leaves(output), jax.tree.leaves(reference)
    if [np.shape(a) for a in leaves] != [np.shape(b) for b in expected]:
        return float("inf")
    worst = 0.0
    for got, want in zip(leaves, expected, strict=True):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        if not np.array_equal(np.isnan(got), np.isnan(want)):
            return float("inf")
        known = ~np.isnan(want)
        if not known.any():
            continue
        scale = max(float(np.abs(want[known]).max()), np.finfo(np.float64).tiny)
        worst = max(worst, float(np.abs(got[known] - want[known]).max()) / scale)
    return worst


def _tolerance(reference: Any) -> float:
    # Another block size sums in another order, which moves a result by a few roundings.
    floating = [
        np.finfo(leaf.dtype).eps
        for leaf in jax.tree.leaves(reference)
        if jnp.issubdtype(leaf.dtype, jnp.floating)
    ]
    return float(max(floating)) ** 0.5 if floating else 0.0


def _sample(call: Any, arrays: list[Any], calls: int) -> float:
    # The calls go out back to back, which hides the dispatch of each behind the run before.
    start = time.perf_counter()
    outputs = [call(*arrays) for _ in range(calls)]
    jax.block_until_ready(outputs)
    return (time.perf_counter() - start) / calls


def _array(item: Any, seed: int) -> Any:
    if not isinstance(item, jax.ShapeDtypeStruct) and hasattr(item, "__array__"):
        return jnp.asarray(item)
    key = jax.random.key(seed)
    dtype = jnp.dtype(item.dtype)
    if jnp.issubdtype(dtype, jnp.floating):
        return jax.random.normal(key, item.shape, dtype)
    if jnp.issubdtype(dtype, jnp.integer):
        return jax.random.randint(key, item.shape, 0, 64, dtype)
    return jax.random.bernoulli(key, 0.5, item.shape).astype(dtype)


if __name__ == "__main__":
    request = json.loads(pathlib.Path(sys.argv[1]).read_text())
    pathlib.Path(request["result"]).write_text(json.dumps(time_on_device(request)))
