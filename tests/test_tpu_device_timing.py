import types

import numpy as np
import pytest

device_timing = pytest.importorskip("lanescope.tpu.device_timing")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def scaled(x, scale=2, fail=False):
    if fail:
        raise ValueError("this block size does not fit")
    return x * scale


INPUTS = [jax.ShapeDtypeStruct((8, 128), jnp.float32)]


def test_each_distinct_setting_runs_once_with_its_defaults_in_its_row():
    variants = [{}, {"scale": 3}, {"scale": 2}]

    rows = device_timing.time_variants(scaled, INPUTS, variants, repeats=3, calls=2)

    assert [row["params"] for row in rows] == [
        {"scale": 2, "fail": False},
        {"scale": 3, "fail": False},
    ]
    for row in rows:
        assert row["error"] == ""
        assert 0 < row["min_seconds"] <= row["median_seconds"]
        assert row["first_seconds"] > 0


def test_a_setting_that_fails_is_a_row_with_its_error():
    rows = device_timing.time_variants(scaled, INPUTS, [{"fail": True}], repeats=1, calls=1)

    assert rows == [{"params": {"scale": 2, "fail": True}, "error": "this block size does not fit"}]


def test_inputs_of_each_dtype_become_arrays_of_their_shape():
    shapes = [
        jax.ShapeDtypeStruct((4, 8), jnp.bfloat16),
        jax.ShapeDtypeStruct((16,), jnp.int32),
        jax.ShapeDtypeStruct((2, 2), jnp.bool_),
    ]

    arrays = [device_timing._array(item, seed) for seed, item in enumerate(shapes)]

    assert [(a.shape, a.dtype) for a in arrays] == [(s.shape, s.dtype) for s in shapes]
    assert 0 <= int(arrays[1].min()) and int(arrays[1].max()) < 64


def test_a_concrete_input_is_used_as_given():
    given = np.arange(6, dtype=np.float32).reshape(2, 3)

    array = device_timing._array(given, 0)

    assert np.array_equal(np.asarray(array), given)


def test_a_machine_without_a_tpu_gets_a_load_error(monkeypatch):
    monkeypatch.setattr(
        device_timing.jax, "devices", lambda: [types.SimpleNamespace(platform="cpu")]
    )

    result = device_timing.time_on_device({})

    assert result == {"load_error": "this machine has no TPU, and JAX finds only cpu"}
