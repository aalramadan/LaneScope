import json
import pathlib

import pytest

from lanescope.model import global_memory, shared_memory
from lanescope.nsight import calibration

# Achieved and ideal counts that Nsight Compute 2026.3.1 measured on an RTX 4060
# Laptop GPU (sm_89): the calibration cases, six runs of 300 random lane
# patterns, patterns aimed at the rules that merge the groups of wide loads, and
# probes of 8-byte and 16-byte loads with idle lanes, repeated rows, and bank conflicts.
MEASURED = json.loads((pathlib.Path(__file__).parent / "data" / "rtx4060_counts.json").read_text())

# Achieved and ideal counts that Nsight Compute 2026.4.0.10 measured on an RTX 5070 Laptop
# GPU (sm_120): the calibration cases, three runs of 300 random lane patterns, and probes of
# 16-byte loads with lane 31 active, among them every such load of the RTX 4060 data.
RTX_5070_LANES = json.loads(
    (pathlib.Path(__file__).parent / "data" / "rtx5070_counts.json").read_text()
)

# 16-byte shared loads whose counts the model does not yet reproduce. Each has lane 31
# active and idle lanes in its first half-warp.
KNOWN_MISSES = {
    "random-seed-1/random-105-shared-load-16",
    "probe-confirm/hunt-lane-31-d3-singles-with-d8-partners",
    "probe-confirm/hunt-lane-31-wide-31-5-second-half-clean-first",
    "probe-confirm/hunt-lane-31-seed1-105-first-half-with-31",
    "probe-confirm/random-2-with-31-63",
}


def cases(data, known_misses=frozenset()):
    for group, name, space, kind, width, units, achieved, ideal in data["cases"]:
        case_id = f"{group}/{name}"
        marks = [pytest.mark.xfail(strict=True)] if case_id in known_misses else []
        yield pytest.param(space, kind, width, units, (achieved, ideal), id=case_id, marks=marks)


def model_counts(
    space: str, kind: str, width: int, units: list[int | None], arch: str
) -> tuple[int, int]:
    addresses = [None if unit is None else unit * width for unit in units]
    if space == "shared":
        store = kind == "store"
        result = shared_memory.analyze(addresses, width, store=store, arch=arch)
        return result.wavefronts, result.ideal
    sectors = global_memory.analyze(addresses, width)
    return sectors.sectors, sectors.ideal


@pytest.mark.parametrize(
    ("data", "seeds"), [(MEASURED, (1, 2, 3, 4, 5, 6)), (RTX_5070_LANES, (8, 11, 12))]
)
def test_measured_random_patterns_come_from_the_calibration_run(data, seeds):
    for seed in seeds:
        measured = [case for case in data["cases"] if case[0] == f"random-seed-{seed}"]
        generated = calibration.random_cases(len(measured), seed)
        assert len(measured) == 300
        for (_, name, _, _, width, units, *_), case in zip(measured, generated, strict=True):
            lanes = case.addresses()
            assert name == case.name
            assert units == [None if offset is None else offset // width for offset in lanes]


@pytest.mark.parametrize("data", [MEASURED, RTX_5070_LANES])
def test_measurements_cover_every_calibration_case(data):
    measured = {name for group, name, *_ in data["cases"] if group == "calibration"}
    assert measured == {case.name for case in calibration.fixed_calibration_cases()}


@pytest.mark.parametrize(
    ("space", "kind", "width", "units", "measured"), list(cases(MEASURED, frozenset(KNOWN_MISSES)))
)
def test_model_matches_nsight_compute_on_an_rtx_4060(space, kind, width, units, measured):
    assert model_counts(space, kind, width, units, MEASURED["arch"]) == measured


@pytest.mark.parametrize(
    ("space", "kind", "width", "units", "measured"), list(cases(RTX_5070_LANES))
)
def test_model_matches_nsight_compute_on_the_lane_patterns_of_an_rtx_5070(
    space, kind, width, units, measured
):
    assert model_counts(space, kind, width, units, RTX_5070_LANES["arch"]) == measured


# Nsight Compute 2026.3.1 counts of ldmatrix, cp.async, and atomics on the same GPU: the
# calibration cases, the random patterns of seeds 3 to 6, the random atomics of seeds 5 and 6, the
# random patterns of an earlier probe, 16-byte copies that write two distinct rows, a probe of
# 16-byte copies with chosen rows, global addresses, and active lanes, a probe of copies whose
# lanes fill zeros with replays of the copies of a cuDNN convolution, a probe of shared and
# global atomics, and the 16-byte probe again through L1. A copy without global addresses
# reads consecutive rows of its width, lane by lane, and a None among its addresses marks a
# lane that fills zeros.
INSTRUCTIONS = json.loads(
    (pathlib.Path(__file__).parent / "data" / "rtx4060_instruction_counts.json").read_text()
)


# Nsight Compute 2026.4.0.10 counts of stmatrix and of the 64-bit shared exchange and
# compare-and-swap on an RTX 5070 Laptop GPU (sm_120), from fixed and random lane patterns,
# and of probes of 16-byte cp.async through L1 and past it whose lanes fill zeros, with
# None as the source of each such lane as the recorder sees it. The loads of the
# compare-and-swap loops that build the other 64-bit atomics stay out, since the number of
# their turns changes from run to run. Nsight Compute 2026.4.1.3 counted the groups
# line-offsets and line-offsets-ignore-src, 16-byte copies past L1 whose lanes read parts of
# several global lines from every 16-byte offset of a line, triton-prologue, two copies of
# the prologue of examples/triton_matmul.py, and the bench cases of half-line-copies and of
# atomic-increments, the ATOMS.POPC.INC that atomicAdd(&word, 1) compiles to. It also counted
# zero-fill-copies, copies of every width whose source size comes from a register, which
# compile to LDGSTS with .ZFILL, and the bench cases of partial-copies.
RTX_5070 = json.loads(
    (pathlib.Path(__file__).parent / "data" / "rtx5070_instruction_counts.json").read_text()
)


def sources_of(width, sources):
    return sources if sources is not None else [width * lane for lane in range(32)]


def instruction_cases():
    for group, name, opcode, width, offsets, wavefronts, ideal, sources, *_ in INSTRUCTIONS[
        "cases"
    ]:
        if wavefronts is not None:
            yield pytest.param(
                opcode, width, offsets, sources, (wavefronts, ideal), id=f"{group}/{name}"
            )


def copy_sector_cases(data):
    for group, name, opcode, width, offsets, _, _, sources, *measured in data["cases"]:
        if measured[0] is not None:
            yield pytest.param(
                opcode, width, offsets, sources, tuple(measured), id=f"{group}/{name}"
            )


def test_measurements_cover_every_ldmatrix_cp_async_and_atomic_case():
    measured = {name for group, name, *_ in INSTRUCTIONS["cases"] if group == "calibration"}
    cases = calibration.instruction_cases() + calibration.atomic_cases()
    assert measured == {case.name for case in cases}


def test_measured_random_ldmatrix_and_cp_async_patterns_come_from_the_calibration_run():
    for seed in (3, 4, 5, 6):
        measured = [case for case in INSTRUCTIONS["cases"] if case[0] == f"random-seed-{seed}"]
        generated = calibration.random_instruction_cases(len(measured), seed)
        assert len(measured) == 300
        for (_, name, _, width, offsets, *_), case in zip(measured, generated, strict=True):
            assert (name, width, offsets) == (case.name, case.width, list(case.offsets))


def test_measured_random_atomic_patterns_come_from_the_calibration_run():
    for seed in (5, 6):
        group = f"random-atomics-seed-{seed}"
        measured = [case for case in INSTRUCTIONS["cases"] if case[0] == group]
        generated = calibration.random_atomic_cases(len(measured), seed)
        assert len(measured) == 300
        for (_, name, _, width, offsets, *_), case in zip(measured, generated, strict=True):
            assert (name, width, offsets) == (case.name, case.width, list(case.addresses()))


@pytest.mark.parametrize(
    ("opcode", "width", "offsets", "sources", "measured"), list(instruction_cases())
)
def test_model_matches_nsight_compute_on_ldmatrix_and_cp_async(
    opcode, width, offsets, sources, measured
):
    store = opcode.startswith("LDGSTS")
    arch = INSTRUCTIONS["arch"]
    result = shared_memory.analyze(
        offsets, width, store=store, arch=arch, opcode=opcode, sources=sources
    )
    assert (result.wavefronts, result.ideal) == measured


@pytest.mark.parametrize(
    ("opcode", "width", "offsets", "sources", "measured"),
    [*copy_sector_cases(INSTRUCTIONS), *copy_sector_cases(RTX_5070)],
)
def test_model_matches_nsight_compute_on_the_global_sectors_of_cp_async(
    opcode, width, offsets, sources, measured
):
    reads = [
        None if offset is None else address
        for offset, address in zip(offsets, sources_of(width, sources), strict=True)
    ]
    if opcode.startswith(("RED", "ATOMG")):
        result = global_memory.analyze(offsets, width)
    elif "BYPASS" in opcode:
        result = global_memory.copy_sectors(reads, offsets)
    else:
        result = global_memory.analyze(reads, width)
    assert (result.sectors, result.ideal) == measured


# Copies that bypass L1 whose zero lanes read a global address that the recorder never sees,
# since Compute Sanitizer reports none for them. The model places such a lane by the layout
# of the data lanes, while these copies give it an address far away, clamped to the start of
# the buffer, or within a permuted line where no other group of eight shows its place.
RTX_5070_HIDDEN_ADDRESS_MISSES = {
    "probe-1/a-contig-far-lane-0",
    "probe-1/a-contig-far-lanes-0-3",
    "probe-1/a-contig-far-even",
    "probe-1/a-contig-far-lane-7",
    "probe-1/a-contig-far-lanes-8-15",
    "probe-1/a-global-reversed-even",
    "probe-1/a-global-pairs-swapped-even",
    "probe-2/a2-reversed-column-tail",
    "probe-2/a2-reversed-column-head",
    "probe-2/a2-contig-rows-24-31-clamped",
    "probe-2/a2-tile-rows-24-31-clamped",
    "probe-2/a2-contig-column-tail-clamped",
    "probe-2/a2-tile-column-tail-clamped",
    "probe-2/a2-contig-lane-31-clamped",
    "probe-2/a2-tile-lane-31-clamped",
    "probe-2/a2-random-8-reversed",
    "probe-2/a2-random-14-swapped",
    "probe-2/a2-random-16-swapped",
    "probe-2/a2-random-19-swapped",
    "probe-2/a2-random-20-reversed",
    "probe-2/a2-random-24-reversed",
    "probe-2/a2-random-27-swapped",
    "probe-3/c-contig-column-tail-clamped-zeros",
    "probe-3/c-contig-rows-24-31-clamped-zeros",
    "probe-3/c-tile-column-tail-clamped-zeros",
    "probe-3/c-tile-rows-24-31-clamped-zeros",
    "probe-5/copyl2-a-contig-far-even",
    *(
        f"zero-fill-copies/fill-cg-16-source-stride-{stride}-size-0"
        for stride in (0, 32, 48, 64, 96, 128, 256, 512)
    ),
    "zero-fill-copies/fill-cg-16-sizes-one-full-stride-32",
    *(
        f"zero-fill-copies/fill-ca-{width}-sizes-{lanes}-stride-32"
        for width in (8, 4)
        for lanes in ("first-eight-none", "even-none", "one-full")
    ),
}
# Narrow copies through L1 whose groups of four lanes read lines of their own into shared rows
# that cross a line, which take one or two wavefronts more than the model gives, with a zero
# fill or without.
RTX_5070_SCATTERED_SOURCE_MISSES = {
    "zero-fill-copies/fill-ca-8-shared-tile-half-lines",
    "zero-fill-copies/fill-ca-4-shared-tile-half-lines",
}
# Copies that bypass L1 whose eight lanes read the same 16 bytes as lane 0, with data in
# every lane, which take two wavefronts more than the model gives.
RTX_5070_REPEATED_SOURCE_MISSES = {
    "probe-3/c-contig-column-tail-clamped-data",
    "probe-3/c-tile-column-tail-clamped-data",
}
# A copy whose SASS takes its zero-fill predicate in P0 counts in Nsight Compute as if every
# lane filled zeros, though its data arrives. The same copy with the predicate in P1 counts as
# the model gives, and a trace keeps no predicate operand.
RTX_5070_PREDICATE_P0_MISSES = {"triton-prologue/triton-prologue-predicate-p0"}
RTX_5070_KNOWN_MISSES = (
    RTX_5070_HIDDEN_ADDRESS_MISSES
    | RTX_5070_REPEATED_SOURCE_MISSES
    | RTX_5070_SCATTERED_SOURCE_MISSES
    | RTX_5070_PREDICATE_P0_MISSES
)


def test_rtx_5070_measurements_cover_every_half_line_copy_case():
    measured = {name for group, name, *_ in RTX_5070["cases"] if group == "half-line-copies"}
    assert measured == {case.name for case in calibration.half_line_copy_cases()}


def test_rtx_5070_measurements_cover_every_partial_copy_case():
    measured = {name for group, name, *_ in RTX_5070["cases"] if group == "partial-copies"}
    assert measured == {case.name for case in calibration.partial_copy_cases()}


def test_rtx_5070_measurements_cover_every_atomic_increment_case():
    measured = {name for group, name, *_ in RTX_5070["cases"] if group == "atomic-increments"}
    assert measured == {case.name for case in calibration.atomic_increment_cases()}


def rtx_5070_cases():
    for group, name, opcode, width, offsets, wavefronts, ideal, sources, *_ in RTX_5070["cases"]:
        case_id = f"{group}/{name}"
        marks = [pytest.mark.xfail(strict=True)] if case_id in RTX_5070_KNOWN_MISSES else []
        yield pytest.param(
            opcode, width, offsets, sources, (wavefronts, ideal), id=case_id, marks=marks
        )


@pytest.mark.parametrize(
    ("opcode", "width", "offsets", "sources", "measured"), list(rtx_5070_cases())
)
def test_model_matches_nsight_compute_on_stmatrix_cp_async_and_64_bit_atomics_of_an_rtx_5070(
    opcode, width, offsets, sources, measured
):
    result = shared_memory.analyze(
        offsets,
        width,
        store=opcode.startswith("LDGSTS"),
        arch=RTX_5070["arch"],
        opcode=opcode,
        sources=sources,
    )
    assert (result.wavefronts, result.ideal) == measured
