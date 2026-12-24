import inspect

import pytest

jax = pytest.importorskip("jax")
loaded_decisions = pytest.importorskip("lanescope.tpu.loaded_decisions")
pallas_calls = pytest.importorskip("lanescope.tpu.pallas_calls")
jnp = pytest.importorskip("jax.numpy")
pl = pytest.importorskip("jax.experimental.pallas")

ROWS = jax.ShapeDtypeStruct((8, 128), jnp.float32)


def _call(body, x):
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(4,),
        in_specs=[pl.BlockSpec((2, 128), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((2, 128), lambda i: (i, 0)),
    )(x)


def _decisions(body):
    calls = pallas_calls.traced_calls(lambda x: _call(body, x), [ROWS])
    return loaded_decisions.loaded_decisions(calls)


def _named(body, kind, text):
    """Return the one decision expected of a body, at the line of its source that holds text."""
    lines, first = inspect.getsourcelines(body)
    line = first + next(index for index, row in enumerate(lines) if text in row)
    return [{"kind": kind, "path": __file__, "line": line}]


def test_a_branch_on_a_loaded_value_is_named_with_its_line():
    def body(x_ref, o_ref):
        o_ref[...] = jax.lax.cond(x_ref[0, 0] > 0, jnp.tanh, jnp.abs, x_ref[...])

    assert _decisions(body) == _named(body, "branch", "jax.lax.cond")


def test_a_branch_on_the_grid_step_is_known_to_the_estimate():
    def body(x_ref, o_ref):
        @pl.when(pl.program_id(0) == pl.num_programs(0) - 1)
        def _():
            o_ref[...] = jnp.tanh(x_ref[...])

    assert _decisions(body) == []


def test_a_when_on_a_loaded_value_is_named():
    def body(x_ref, o_ref):
        @pl.when(x_ref[0, 0] > 0)
        def _():
            o_ref[...] = jnp.tanh(x_ref[...])

    assert _decisions(body) == _named(body, "branch", "@pl.when")


def test_a_loop_with_a_loaded_trip_count_is_named():
    def body(x_ref, o_ref):
        steps = x_ref[0, 0].astype(jnp.int32)
        o_ref[...] = jax.lax.fori_loop(0, steps, lambda _, v: jnp.tanh(v), x_ref[...])

    assert _decisions(body) == _named(body, "loop", "fori_loop")


def test_a_loop_with_a_fixed_trip_count_may_carry_loaded_values():
    def body(x_ref, o_ref):
        o_ref[...] = jax.lax.fori_loop(0, 4, lambda _, v: jnp.tanh(v), x_ref[...])

    assert _decisions(body) == []


def test_a_branch_on_the_counter_of_a_fixed_loop_is_known_to_the_estimate():
    def body(x_ref, o_ref):
        def step(i, value):
            return jax.lax.cond(i % 2 == 0, jnp.tanh, jnp.abs, value)

        o_ref[...] = jax.lax.fori_loop(0, 4, step, x_ref[...])

    assert _decisions(body) == []


def test_a_branch_on_a_value_that_an_earlier_step_of_a_loop_loaded_is_named():
    def body(x_ref, o_ref):
        def step(_, carried):
            seen, value = carried
            value = jax.lax.cond(seen > 0, jnp.tanh, jnp.abs, value)
            return x_ref[0, 0], value

        o_ref[...] = jax.lax.fori_loop(0, 4, step, (jnp.float32(0), jnp.ones((2, 128))))[1]

    assert _decisions(body) == _named(body, "branch", "jax.lax.cond")


def test_a_loop_that_ends_on_a_loaded_value_is_named():
    def body(x_ref, o_ref):
        def unfinished(carried):
            return carried[0] < 4

        def step(carried):
            return carried[0] + x_ref[0, 0], jnp.tanh(carried[1])

        o_ref[...] = jax.lax.while_loop(unfinished, step, (jnp.float32(0), x_ref[...]))[1]

    assert _decisions(body) == _named(body, "loop", "while_loop")


def test_a_branch_inside_a_compiled_function_of_the_kernel_is_named():
    @jax.jit
    def pick(flag, value):
        return jax.lax.cond(flag > 0, jnp.tanh, jnp.abs, value)

    def body(x_ref, o_ref):
        o_ref[...] = pick(x_ref[0, 0], x_ref[...])

    assert _decisions(body) == _named(pick, "branch", "jax.lax.cond")


def test_a_kernel_that_runs_twice_names_its_branch_once():
    def body(x_ref, o_ref):
        o_ref[...] = jax.lax.cond(x_ref[0, 0] > 0, jnp.tanh, jnp.abs, x_ref[...])

    def twice(x):
        return _call(body, _call(body, x))

    calls = pallas_calls.traced_calls(twice, [ROWS])
    assert len(calls) == 2
    assert loaded_decisions.loaded_decisions(calls) == _named(body, "branch", "jax.lax.cond")
