import functools
import json
import pathlib
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import jax
import numpy as np
from jax._src import cloud_tpu_init
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from lanescope.tpu import chips, targets


def compile_for_chip(spec: dict[str, Any]) -> dict[str, Any]:
    """Compile the target of spec with its keyword values for its chip, without the chip."""
    # Off a TPU VM, jax lowers Pallas for the newest libtpu; this lowers it for the installed one.
    cloud_tpu_init.running_in_cloud_tpu_vm = True
    target = targets.Target(pathlib.Path(spec["path"]), spec["function"], spec["inputs"])
    try:
        function, inputs = targets.load(target)
    except Exception as error:  # the target is the user's code, which may fail in any way
        return {"load_error": f"{type(error).__name__}: {error}"}
    chip = chips.CHIPS[spec["chip"]]
    topology = topologies.get_topology_desc(
        topology_name=chip.topology,
        platform="tpu",
        chip_config_name="default",
        chips_per_host_bounds=(1, 1, 1),
        num_slices=1,
        wrap=(False, False, False),
    )
    # Kernels such as ragged paged attention ask JAX for the device, which is the CPU host here.
    jax.devices = lambda backend=None: topology.devices
    jax.config.update("jax_default_device", topology.devices[0])
    sharding = NamedSharding(Mesh(np.array(topology.devices[:1]), ("chip",)), PartitionSpec())
    shapes = [jax.ShapeDtypeStruct(item.shape, item.dtype) for item in inputs]
    arguments = [jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=sharding) for s in shapes]
    call = functools.partial(function, **spec["params"])
    result: dict[str, Any] = {
        "defaults": targets.keyword_defaults(function),
        "keywords": targets.keyword_names(function),
        "vmem_limits": vmem_limits(call, shapes),
        "error": "",
    }
    start = time.perf_counter()
    try:
        jax.jit(call).lower(*arguments).compile()
    except Exception as error:  # a compile error, such as a VMEM overflow, is a result to report
        result["error"] = " ".join(f"{type(error).__name__}: {error}".split())
    result["seconds"] = time.perf_counter() - start
    return result


def vmem_limits(call: Callable[..., Any], shapes: list[Any]) -> list[int | None]:
    """Return the VMEM limit that each Pallas call of the traced function sets, None for none."""
    try:
        traced = jax.make_jaxpr(call)(*shapes)
    except Exception:  # the compile that follows reports the same error in full
        return []
    limits = []
    pending = [traced.jaxpr]
    while pending:
        for equation in pending.pop().eqns:
            if equation.primitive.name == "pallas_call":
                limits.append(_limit(equation.params.get("compiler_params")))
            else:
                pending.extend(_inner_jaxprs(equation.params.values()))
    return limits


def _limit(params: object) -> int | None:
    if isinstance(params, dict):
        if params.get("vmem_limit_bytes"):
            return params["vmem_limit_bytes"]
        return next(filter(None, map(_limit, params.values())), None)
    return getattr(params, "vmem_limit_bytes", None)


def _inner_jaxprs(values: Iterable[object]) -> Iterator[Any]:
    for value in values:
        if isinstance(value, list | tuple):
            yield from _inner_jaxprs(value)
        elif hasattr(getattr(value, "jaxpr", value), "eqns"):
            yield getattr(value, "jaxpr", value)


if __name__ == "__main__":
    request = json.loads(pathlib.Path(sys.argv[1]).read_text())
    pathlib.Path(request["result"]).write_text(json.dumps(compile_for_chip(request)))
