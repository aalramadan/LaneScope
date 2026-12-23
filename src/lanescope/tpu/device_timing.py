import functools
import json
import pathlib
import statistics
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp

from lanescope.tpu import targets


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
    """Time each distinct set of keyword values of the function on the default device."""
    arrays = [_array(item, seed) for seed, item in enumerate(inputs)]
    defaults = targets.keyword_defaults(function)
    rows = []
    seen = set()
    for chosen in variants:
        params = {**defaults, **chosen}
        key = json.dumps(params, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        call = jax.jit(functools.partial(function, **chosen))
        try:
            start = time.perf_counter()
            jax.block_until_ready(call(*arrays))
            first = time.perf_counter() - start
            samples = [_sample(call, arrays, calls) for _ in range(repeats)]
        except Exception as error:  # a variant that fails to compile or run is a row to report
            rows.append({"params": params, "error": " ".join(str(error).split())})
            continue
        rows.append(
            {
                "params": params,
                "error": "",
                "first_seconds": first,
                "median_seconds": statistics.median(samples),
                "min_seconds": min(samples),
            }
        )
    return rows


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
