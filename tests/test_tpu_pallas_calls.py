import functools
import importlib.util
import pathlib

import pytest

pallas_calls = pytest.importorskip("lanescope.tpu.pallas_calls")
jax = pytest.importorskip("jax")

EXAMPLE = pathlib.Path(__file__).parents[1] / "examples" / "tpu_matmul.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("tpu_matmul_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gaps(example, **params):
    calls = pallas_calls.traced_calls(functools.partial(example.kernel, **params), example.inputs)
    return pallas_calls.grid_gaps(calls)


def test_a_grid_that_divides_the_arrays_leaves_no_gap(example):
    assert _gaps(example, bm=512, bk=1024, bn=256) == []


def test_a_grid_that_rounds_the_block_count_down_names_each_missed_part(example):
    assert _gaps(example, bm=384, bk=1536) == [
        "the grid reaches 1,920 of 2,048 along dimension 0 of args[0]",
        "the grid reaches 1,536 of 2,048 along dimension 1 of args[0]",
        "the grid reaches 1,536 of 2,048 along dimension 0 of args[1]",
        "the grid reaches 1,920 of 2,048 along dimension 0 of outputs",
    ]


def test_a_block_larger_than_its_array_leaves_the_kernel_without_a_run(example):
    assert _gaps(example, bk=4096) == [
        "dimension 2 of its grid has no steps and the kernel never runs"
    ]


def test_the_vmem_limit_of_each_pallas_call_is_none_unless_it_sets_one(example):
    calls = pallas_calls.traced_calls(example.kernel, example.inputs)

    assert pallas_calls.vmem_limits(calls) == [None]


def test_a_function_that_fails_to_trace_has_no_pallas_call():
    def broken(x):
        raise ValueError("no trace")

    assert pallas_calls.traced_calls(broken, [jax.ShapeDtypeStruct((8,), "float32")]) == []
