import functools
import json
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from jax._src import cloud_tpu_init
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from lanescope.tpu import chips, loaded_decisions, pallas_calls, targets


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
    calls = pallas_calls.traced_calls(call, shapes)
    result: dict[str, Any] = {
        "defaults": targets.keyword_defaults(function),
        "keywords": targets.keyword_names(function),
        "vmem_limits": pallas_calls.vmem_limits(calls),
        "grid_gaps": pallas_calls.grid_gaps(calls),
        "loaded_decisions": loaded_decisions.loaded_decisions(calls),
        "error": "",
    }
    start = time.perf_counter()
    try:
        jax.jit(call).lower(*arguments).compile()
    except Exception as error:  # a compile error, such as a VMEM overflow, is a result to report
        result["error"] = " ".join(f"{type(error).__name__}: {error}".split())
    result["seconds"] = time.perf_counter() - start
    return result


if __name__ == "__main__":
    request = json.loads(pathlib.Path(sys.argv[1]).read_text())
    pathlib.Path(request["result"]).write_text(json.dumps(compile_for_chip(request)))
