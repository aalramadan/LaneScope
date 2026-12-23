import types

import numpy as np
import pytest

device_timing = pytest.importorskip("lanescope.tpu.device_timing")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pl = pytest.importorskip("jax.experimental.pallas")


def scaled(x, scale=2, fail=False):
    if fail:
        raise ValueError("this block size does not fit")
    return x * scale


def perturbed(x, noise=0.0):
    return x * (1 + noise)


def copied_in_blocks(x, rows=8):
    return pl.pallas_call(
        lambda x_ref, out_ref: out_ref.__setitem__(..., x_ref[...]),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // rows,),
        in_specs=[pl.BlockSpec((rows, 128), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((rows, 128), lambda i: (i, 0)),
        interpret=True,
    )(x)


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


def test_each_output_is_compared_with_the_output_of_the_first_setting():
    rows = device_timing.time_variants(scaled, INPUTS, [{}, {"scale": 3}], repeats=1, calls=1)

    assert [(row["output_error"], row["output_differs"]) for row in rows] == [
        (None, False),
        (pytest.approx(0.5), True),
    ]


@pytest.mark.parametrize(("noise", "differs"), [(1e-5, False), (1e-2, True)])
def test_a_difference_within_the_rounding_of_the_dtype_counts_as_the_same(noise, differs):
    variants = [{}, {"noise": noise}]

    rows = device_timing.time_variants(perturbed, INPUTS, variants, repeats=1, calls=1)

    assert rows[1]["output_differs"] is differs


def test_a_grid_that_misses_rows_shows_as_a_gap_and_a_different_output():
    inputs = [jax.ShapeDtypeStruct((32, 128), jnp.float32)]
    variants = [{}, {"rows": 12}]

    rows = device_timing.time_variants(copied_in_blocks, inputs, variants, repeats=1, calls=1)

    assert rows[0]["grid_gaps"] == []
    assert rows[1]["grid_gaps"][0] == "the grid reaches 24 of 32 along dimension 0 of args[0]"
    assert rows[1]["output_differs"]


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


def test_the_samples_alternate_between_the_settings_in_rounds(monkeypatch):
    order = []

    def sample(call, arrays, calls):
        order.append(call)
        return 1e-4

    monkeypatch.setattr(device_timing, "_sample", sample)
    variants = [{}, {"scale": 3}, {"scale": 4}]

    rows = device_timing.time_variants(scaled, INPUTS, variants, repeats=3, calls=1)

    first = list(dict.fromkeys(order))
    assert [first.index(call) for call in order] == [0, 1, 2] * 3
    assert all(row["median_seconds"] == 1e-4 for row in rows)
