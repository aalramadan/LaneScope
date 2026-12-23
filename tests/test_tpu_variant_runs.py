import pathlib

import pytest

from lanescope.tpu import chips, variant_runs
from lanescope.tpu.targets import Target

TARGET = Target(pathlib.Path("kernel.py"))
SCOPED_OVERFLOW = (
    "JaxRuntimeError: RESOURCE_EXHAUSTED: E1001: CompileTimeScopedVmemOom: Ran out of memory in"
    " memory space vmem while allocating on stack for %kernel.1. Scoped allocation with size"
    " 20.00M and limit 16.00M exceeded scoped vmem limit by 4.00M."
)
PHYSICAL_OVERFLOW = (
    "JaxRuntimeError: RESOURCE_EXHAUSTED: Allocation (size=209715200) would exceed memory"
    " (size=134217728) :: #allocation3 [shape = 'f32[409600,128]{1,0:T(8,128)}', space=vmem,"
    " size = 0xc800000, scoped, tag = 'scratch operand'] :: kernel.1"
)
HBM_OVERFLOW = (
    "JaxRuntimeError: RESOURCE_EXHAUSTED: Allocation (size=99999999999) would exceed memory"
    " (size=17179869184) :: #allocation0 [shape = 'f32[8,128]', space=hbm]"
)


def _compile_with_error(monkeypatch, error, limits=(None,)):
    result = {
        "defaults": {},
        "keywords": [[], False],
        "vmem_limits": list(limits),
        "error": error,
        "seconds": 1.0,
    }
    monkeypatch.setattr(variant_runs, "_run_child", lambda *args: result)
    variant, _ = variant_runs._compile(TARGET, chips.CHIPS["v5e"], {})
    return variant


def test_a_scoped_overflow_takes_the_limit_and_the_need_that_it_states(monkeypatch):
    variant = _compile_with_error(monkeypatch, SCOPED_OVERFLOW)

    assert variant.overflows_vmem
    assert (variant.vmem_limit, variant.vmem_needed) == (16 * chips.MIB, 20 * chips.MIB)


def test_an_overflow_of_the_physical_vmem_is_an_overflow_with_the_physical_size(monkeypatch):
    variant = _compile_with_error(monkeypatch, PHYSICAL_OVERFLOW)

    assert variant.overflows_vmem
    assert (variant.vmem_limit, variant.vmem_needed) == (128 * chips.MIB, 200 * chips.MIB)


def test_an_overflow_of_another_memory_is_no_vmem_overflow(monkeypatch):
    variant = _compile_with_error(monkeypatch, HBM_OVERFLOW)

    assert not variant.overflows_vmem
    assert variant.vmem_limit == 16 * chips.MIB


@pytest.mark.parametrize(
    ("limits", "expected"), [([None], 16), ([32 * chips.MIB], 32), ([None, 32 * chips.MIB], 16)]
)
def test_a_compile_takes_the_limit_of_its_pallas_calls_when_they_agree(
    monkeypatch, limits, expected
):
    variant = _compile_with_error(monkeypatch, "", limits)

    assert variant.vmem_limit == expected * chips.MIB
