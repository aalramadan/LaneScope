import ctypes
import json
import pathlib
import shutil
import sys

import pytest

from lanescope import trace_reports
from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, DriverError
from lanescope.cuda.toolchain import find_toolchain
from lanescope.model.launch_limits import (
    BlockShared,
    DeviceLimits,
    Outcome,
    SharedLimit,
    block_shared,
    block_threads,
    charged_shared_bytes,
    device_limits,
    driver_blocks,
    layout_verdict,
    resident_blocks,
    shared_limit,
)
from lanescope.recorder import capture
from lanescope.recorder.build import build_recorder
from lanescope.trace import Access, Kind, Space, Trace

# Nsight Compute 2026.4.0.10 launch limits of one small kernel on an RTX 5070 Laptop GPU
# (sm_120), swept over block sizes, static and dynamic shared memory, and the 48 KB limit.
# The two launches past the opt-in limit failed. The driver picks a shared memory carveout
# of 8, 16, 32, 64, or 100 KB per launch that keeps the blocks per SM, and Nsight Compute
# divides that carveout by the charged bytes for its shared memory limit.
MEASURED = json.loads(
    (pathlib.Path(__file__).parent / "data" / "rtx5070_launch_limits.json").read_text()
)
RTX_5070 = {"arch": MEASURED["arch"], "device": MEASURED["device"]}


def rtx_5070_limits() -> DeviceLimits:
    limits = device_limits(RTX_5070)
    assert limits is not None
    return limits


LIMITS = rtx_5070_limits()


# The same tool and GPU on kernels whose register count __maxnreg__ steers from 24 to 255, and
# on one light kernel that the compiler gives 12 registers and the driver 16, at block sizes
# from 32 to 1,024 threads. The launches that failed asked for more registers than an SM has.
MEASURED_REGISTERS = json.loads(
    (pathlib.Path(__file__).parent / "data" / "rtx5070_register_limits.json").read_text()
)


def measured_register_launches():
    for values in MEASURED_REGISTERS["launches"]:
        row = dict(zip(MEASURED_REGISTERS["fields"], values, strict=True))
        sizes = (row["threads"], row["compiled_registers"], row["dynamic_bytes"])
        yield pytest.param(row, id="{}-threads-{}-registers-{}-dynamic".format(*sizes))


@pytest.mark.parametrize("row", list(measured_register_launches()))
def test_model_matches_nsight_compute_register_limits_of_an_rtx_5070(row):
    blocks = resident_blocks(
        row["threads"], row["dynamic_bytes"], LIMITS, row["compiled_registers"]
    )
    assert row["launched"] == (blocks.blocks > 0)
    if row["launched"]:
        allocated = resident_blocks(
            row["threads"], row["dynamic_bytes"], LIMITS, row["registers_per_thread"]
        )
        assert blocks.by_registers == allocated.by_registers == row["limit_registers"]
        assert (blocks.by_threads, blocks.by_device) == (row["limit_warps"], row["limit_blocks"])
        assert blocks.blocks == row["occupancy_api"]


def measured_launches():
    for values in MEASURED["launches"]:
        row = dict(zip(MEASURED["fields"], values, strict=True))
        sizes = (row["threads"], row["static_bytes"], row["dynamic_bytes"])
        yield pytest.param(row, id="{}-threads-{}-static-{}-dynamic".format(*sizes))


@pytest.mark.parametrize("row", list(measured_launches()))
def test_model_matches_nsight_compute_launch_limits_of_an_rtx_5070(row):
    request = row["static_bytes"] + row["dynamic_bytes"]
    blocks = resident_blocks(row["threads"], request, LIMITS)
    launches = shared_limit(request, LIMITS) is not SharedLimit.BEYOND
    assert launches == row["launched"]
    if row["launched"]:
        charged = charged_shared_bytes(request, LIMITS)
        assert row["driver_bytes"] == LIMITS.reserved_shared_bytes_per_block
        assert row["config_bytes"] // charged == row["limit_shared"]
        if row["config_bytes"] == LIMITS.shared_bytes_per_sm:
            assert blocks.by_shared == row["limit_shared"]
        assert (blocks.by_threads, blocks.by_device) == (row["limit_warps"], row["limit_blocks"])
        registers = resident_blocks(row["threads"], request, LIMITS, row["registers_per_thread"])
        assert registers.by_registers == row["limit_registers"]
        limits = ("limit_shared", "limit_warps", "limit_blocks", "limit_registers")
        assert min(row[name] for name in limits) == row["occupancy_api"]
        assert min(blocks.blocks, row["limit_registers"]) == row["occupancy_api"]


@pytest.mark.parametrize(
    ("request_bytes", "blocks"),
    [(6400, 13), (6826, 12), (14628, 6), (17066, 5), (51200, 1), (101376, 1)],
)
def test_shared_memory_allows_the_blocks_measured_earlier_on_an_rtx_5070(request_bytes, blocks):
    assert resident_blocks(32, request_bytes, LIMITS).by_shared == blocks


def test_device_limits_read_the_device_facts_of_a_trace():
    assert LIMITS == DeviceLimits(
        arch="sm_120",
        shared_bytes_per_sm=102400,
        shared_bytes_per_block=49152,
        shared_bytes_per_block_optin=101376,
        reserved_shared_bytes_per_block=1024,
        threads_per_sm=1536,
        blocks_per_sm=24,
        registers_per_sm=65536,
        sm_count=MEASURED["device"]["sm_count"],
    )


def test_device_limits_are_none_for_a_trace_without_device_facts():
    assert device_limits({"arch": "sm_120", "block": [128, 1, 1]}) is None


def test_device_limits_are_none_when_a_shared_memory_limit_is_unknown():
    device = dict(MEASURED["device"])
    del device["shared_bytes_per_block_optin"]
    assert device_limits({"arch": "sm_120", "device": device}) is None


def test_device_limits_are_none_without_a_known_architecture():
    assert device_limits({"device": MEASURED["device"]}) is None
    assert device_limits({"arch": "synthetic", "device": MEASURED["device"]}) is None


def test_device_limits_leave_unknown_register_and_sm_counts_empty():
    unknown = ("sm_count", "registers_per_sm")
    device = {key: value for key, value in MEASURED["device"].items() if key not in unknown}
    limits = device_limits({"arch": "sm_120", "device": device})
    assert limits is not None
    assert (limits.registers_per_sm, limits.sm_count) == (None, None)


def test_block_threads_multiply_the_three_block_sizes():
    assert block_threads({"block": [16, 8, 2]}) == 256
    assert block_threads({}) is None
    assert block_threads({"block": [128, 0, 1]}) is None


def shared_trace(highest_offset, static_bytes=None, block=(128, 1, 1)):
    lanes = tuple(highest_offset - 4 * (31 - lane) for lane in range(32))
    rows = [
        Access(0x40, Space.SHARED, Kind.STORE, 4, lanes),
        Access(0x80, Space.GLOBAL, Kind.LOAD, 4, tuple(1 << 40 for _ in range(32))),
    ]
    metadata = {"arch": "sm_120", "block": list(block), "device": MEASURED["device"]}
    if static_bytes is not None:
        metadata["static_shared_bytes"] = static_bytes
    return Trace.from_accesses(rows, metadata)


def resources(static, dynamic, block=(128, 1, 1)):
    return {
        "block": list(block),
        "static_shared_bytes": static,
        "dynamic_shared_bytes": dynamic,
        "registers": 32,
        "launches": 4,
    }


def test_block_shared_is_exact_with_one_timed_configuration_for_the_block_size():
    trace = shared_trace(1024 + 4096 - 4, static_bytes=4096)
    timed = [resources(4096, 2730), resources(4096, 2730), resources(0, 512, block=(64, 1, 1))]
    assert block_shared(trace, LIMITS, timed) == BlockShared(6826, lower_bound=False)


def test_block_shared_is_a_lower_bound_when_timed_configurations_differ():
    trace = shared_trace(1024 + 6000 - 4, static_bytes=4096)
    timed = [resources(4096, 2730), resources(4096, 4000)]
    assert block_shared(trace, LIMITS, timed) == BlockShared(6000, lower_bound=True)


def test_block_shared_is_a_lower_bound_from_the_highest_shared_byte_past_the_reserved_bytes():
    trace = shared_trace(1024 + 32768 + 2000 - 4, static_bytes=32768)
    assert block_shared(trace, LIMITS) == BlockShared(34768, lower_bound=True)


def test_block_shared_is_at_least_the_static_size_that_the_trace_does_not_touch():
    trace = shared_trace(1024 + 256 - 4, static_bytes=8192)
    assert block_shared(trace, LIMITS) == BlockShared(8192, lower_bound=True)


def test_charged_shared_bytes_add_the_reserved_bytes_and_round_up_to_128_bytes():
    assert charged_shared_bytes(0, LIMITS) == 1024
    assert charged_shared_bytes(6826, LIMITS) == 7936
    assert charged_shared_bytes(6912, LIMITS) == 7936
    assert charged_shared_bytes(6913, LIMITS) == 8064


def test_resident_blocks_round_threads_up_to_whole_warps():
    assert resident_blocks(224, 0, LIMITS).by_threads == 6
    assert resident_blocks(200, 0, LIMITS).by_threads == 6
    assert resident_blocks(33, 0, LIMITS).by_threads == 24


def test_resident_blocks_take_the_smallest_of_the_three_limits():
    blocks = resident_blocks(128, 6826, LIMITS)
    assert (blocks.by_shared, blocks.by_threads, blocks.by_device) == (12, 12, 24)
    assert blocks.blocks == 12
    assert resident_blocks(32, 0, LIMITS).blocks == 24


OLDER_GPU = DeviceLimits(
    arch="sm_75",
    shared_bytes_per_sm=65536,
    shared_bytes_per_block=49152,
    shared_bytes_per_block_optin=65536,
    reserved_shared_bytes_per_block=0,
    threads_per_sm=1024,
    blocks_per_sm=16,
)


def test_architecture_before_8_0_rounds_to_256_bytes_per_nvidia_occupancy_calculator_not_measured():
    assert charged_shared_bytes(4097, OLDER_GPU) == 4352
    assert resident_blocks(32, 4097, OLDER_GPU).by_shared == 15


def test_a_block_without_shared_memory_or_reserved_bytes_is_not_limited_by_shared_memory():
    assert resident_blocks(32, 0, OLDER_GPU).by_shared == 16


def test_shared_limit_tells_the_default_limit_from_the_opt_in_limit():
    assert shared_limit(49152, LIMITS) is SharedLimit.DEFAULT
    assert shared_limit(49153, LIMITS) is SharedLimit.OPTIN
    assert shared_limit(101376, LIMITS) is SharedLimit.OPTIN
    assert shared_limit(101377, LIMITS) is SharedLimit.BEYOND


def exact(size):
    return BlockShared(size, lower_bound=False)


def test_verdict_without_extra_bytes_keeps_the_same_launch():
    verdict = layout_verdict(exact(6826), 0, 128, LIMITS, registers=32)
    assert verdict.outcome is Outcome.SAME_LAUNCH
    assert verdict.sentence == (
        "Shared memory per block stays at 6,826 bytes; the SM still holds 12 blocks."
    )


def test_verdict_fits_when_the_blocks_per_sm_stay_the_same():
    verdict = layout_verdict(exact(6826), 128, 32, LIMITS, registers=32)
    assert (verdict.bytes_before, verdict.bytes_after) == (6826, 6954)
    assert (verdict.blocks_before.blocks, verdict.blocks_after.blocks) == (12, 12)
    assert verdict.outcome is Outcome.FITS
    assert verdict.sentence == (
        "Shared memory per block grows from 6,826 to 6,954 bytes; the SM still holds 12 blocks."
    )


def test_verdict_reports_fewer_blocks_when_the_padding_crosses_an_allocation_step():
    verdict = layout_verdict(exact(6400), 426, 32, LIMITS, registers=32)
    assert verdict.outcome is Outcome.FEWER_BLOCKS
    assert verdict.sentence == (
        "Shared memory per block grows from 6,400 to 6,826 bytes; "
        "the SM holds 12 blocks in place of 13."
    )


def test_verdict_fits_when_the_thread_limit_hides_the_shared_memory_drop():
    verdict = layout_verdict(exact(6400), 426, 128, LIMITS)
    assert verdict.blocks_after.by_shared < verdict.blocks_before.by_shared
    assert verdict.outcome is Outcome.FITS


def test_verdict_is_over_the_limit_past_the_48_kb_a_kernel_stayed_under():
    verdict = layout_verdict(exact(48000), 1664, 256, LIMITS)
    assert (verdict.limit_before, verdict.limit_after) == (SharedLimit.DEFAULT, SharedLimit.OPTIN)
    assert verdict.outcome is Outcome.OVER_LIMIT
    assert verdict.sentence.startswith(
        "Shared memory per block grows from 48,000 to 49,664 bytes, which passes the 48 KB "
        "that a block gets without an opt-in;"
    )


def test_verdict_counts_blocks_for_a_kernel_that_already_opted_in():
    verdict = layout_verdict(exact(51200), 1024, 256, LIMITS)
    assert verdict.limit_before is SharedLimit.OPTIN
    assert verdict.outcome is Outcome.FITS


def test_verdict_is_over_the_limit_past_the_opt_in_limit():
    verdict = layout_verdict(exact(100000), 2048, 256, LIMITS)
    assert verdict.limit_after is SharedLimit.BEYOND
    assert verdict.outcome is Outcome.OVER_LIMIT
    assert verdict.sentence == (
        "Shared memory per block grows from 100,000 to 102,048 bytes, which passes the 99 KB "
        "that a block can get even with an opt-in; the kernel no longer launches."
    )


def test_verdict_of_the_same_launch_on_a_lower_bound_reads_as_one_phrase():
    verdict = layout_verdict(BlockShared(16000, lower_bound=True), 0, 256, LIMITS)
    assert verdict.sentence.startswith(
        "Shared memory per block stays the same, at least 16,000 bytes; the SM still holds at most"
    )


def test_verdict_on_a_lower_bound_says_at_least():
    verdict = layout_verdict(BlockShared(6826, lower_bound=True), 128, 32, LIMITS)
    assert verdict.sentence == (
        "Shared memory per block grows from at least 6,826 to at least 6,954 bytes; "
        "the SM still holds at most 12 blocks."
    )


@pytest.mark.parametrize(
    ("threads", "registers", "blocks"),
    [(256, 128, 2), (256, 56, 4), (256, 12, 16), (1024, 64, 1), (32, 255, 8), (96, 136, 4)],
)
def test_registers_limit_the_blocks_per_sm(threads, registers, blocks):
    found = resident_blocks(threads, 0, LIMITS, registers)
    assert found.by_registers == blocks
    assert found.blocks == min(blocks, found.by_threads)


def test_a_block_whose_registers_pass_the_limit_of_a_block_does_not_launch():
    assert resident_blocks(1024, 0, LIMITS, 72).by_registers == 0


def test_resident_blocks_leave_the_register_limit_out_without_a_register_count():
    assert resident_blocks(256, 0, LIMITS).by_registers is None
    unknown = DeviceLimits(**{**LIMITS.__dict__, "registers_per_sm": None})
    assert resident_blocks(256, 0, unknown, 56).by_registers is None


def test_a_padding_of_a_kernel_that_registers_limit_keeps_its_blocks():
    verdict = layout_verdict(exact(18000), 3968, 256, LIMITS, registers=128)
    assert (verdict.blocks_before.blocks, verdict.blocks_after.blocks) == (2, 2)
    assert verdict.outcome is Outcome.FITS
    forest = layout_verdict(exact(15000), 2048, 256, LIMITS, registers=56)
    assert (forest.blocks_before.blocks, forest.outcome) == (4, Outcome.FITS)


def test_verdict_without_a_register_count_says_at_most():
    verdict = layout_verdict(exact(6826), 128, 32, LIMITS, registers=None)
    assert verdict.sentence.endswith("the SM still holds at most 12 blocks.")


def test_a_dynamic_padding_past_48_kb_fits_when_the_kernel_raised_its_limit():
    verdict = layout_verdict(
        exact(48000),
        2048,
        128,
        LIMITS,
        32,
        static_bytes=0,
        dynamic_limit=101376,
        static_buffer=False,
    )
    assert verdict.outcome is Outcome.FITS
    assert verdict.sentence == (
        "Shared memory per block grows from 48,000 to 50,048 bytes; the SM still holds 2 blocks. "
        "The launch must also ask for 2,048 more bytes of dynamic shared memory."
    )


def test_a_dynamic_padding_past_the_limit_that_the_kernel_set_needs_a_higher_limit():
    verdict = layout_verdict(
        exact(50000),
        2048,
        128,
        LIMITS,
        32,
        static_bytes=0,
        dynamic_limit=51000,
        static_buffer=False,
    )
    assert verdict.outcome is Outcome.OVER_LIMIT
    assert verdict.sentence == (
        "Shared memory per block grows from 50,000 to 52,048 bytes, which passes the 51,000 "
        "bytes of dynamic shared memory that the kernel allows; the kernel must raise that limit "
        "with cudaFuncSetAttribute and cudaFuncAttributeMaxDynamicSharedMemorySize. With the "
        "raised limit, the SM holds 1 block in place of 2. The launch must also ask for 2,048 "
        "more bytes of dynamic shared memory."
    )


def test_a_dynamic_padding_past_a_limit_set_to_the_size_of_the_launch_names_the_call():
    # gsplat sets the limit of its rasterizer to the dynamic shared memory of each launch.
    verdict = layout_verdict(
        exact(39936),
        944,
        256,
        LIMITS,
        32,
        static_bytes=0,
        dynamic_limit=39936,
        static_buffer=False,
    )
    assert verdict.outcome is Outcome.FITS
    assert verdict.sentence == (
        "Shared memory per block grows from 39,936 to 40,880 bytes; the SM still holds 2 blocks. "
        "The program sets the dynamic shared memory limit of the kernel to the 39,936 bytes of "
        "the launch with cudaFuncSetAttribute, and that call must ask for the new size. The "
        "launch must also ask for 944 more bytes of dynamic shared memory."
    )


def test_a_dynamic_padding_past_a_default_limit_that_equals_the_launch_needs_the_attribute():
    verdict = layout_verdict(
        exact(49152),
        2048,
        128,
        LIMITS,
        32,
        static_bytes=0,
        dynamic_limit=49152,
        static_buffer=False,
    )
    assert verdict.outcome is Outcome.OVER_LIMIT


def test_a_dynamic_padding_past_the_default_limit_of_a_kernel_needs_the_attribute():
    verdict = layout_verdict(
        exact(48000),
        2048,
        128,
        LIMITS,
        32,
        static_bytes=8000,
        dynamic_limit=41152,
        static_buffer=False,
    )
    assert verdict.outcome is Outcome.OVER_LIMIT


def test_a_static_array_past_48_kb_must_become_dynamic_shared_memory():
    verdict = layout_verdict(
        exact(48000),
        2048,
        128,
        LIMITS,
        32,
        static_bytes=48000,
        dynamic_limit=1152,
        static_buffer=True,
    )
    assert verdict.outcome is Outcome.OVER_LIMIT
    assert verdict.sentence == (
        "Shared memory per block grows from 48,000 to 50,048 bytes, which passes the 48 KB that "
        "the static arrays of a block can take; the kernel must declare the array as extern "
        "__shared__ and raise its limit with cudaFuncSetAttribute and "
        "cudaFuncAttributeMaxDynamicSharedMemorySize. With the raised limit, the SM still holds "
        "2 blocks."
    )


def test_a_static_padding_that_stays_under_48_kb_fits_beside_raised_dynamic_memory():
    verdict = layout_verdict(
        exact(60000),
        2048,
        128,
        LIMITS,
        32,
        static_bytes=20000,
        dynamic_limit=81376,
        static_buffer=True,
    )
    assert verdict.outcome is Outcome.FITS


def test_a_padding_past_the_dynamic_limit_names_the_blocks_per_sm_left_once_it_is_raised():
    verdict = layout_verdict(
        exact(7000), 1600, 128, LIMITS, 32, static_bytes=0, dynamic_limit=7500, static_buffer=False
    )
    assert verdict.outcome is Outcome.OVER_LIMIT
    assert verdict.sentence.endswith(
        "cudaFuncAttributeMaxDynamicSharedMemorySize. With the raised limit, the SM holds "
        "10 blocks in place of 12. The launch must also ask for 1,600 more bytes of dynamic "
        "shared memory."
    )


def test_a_padding_of_dynamic_shared_memory_names_the_bytes_that_the_launch_must_add():
    # nvForest pads an extern __shared__ workspace of 6,400 bytes by 64 bytes.
    verdict = layout_verdict(
        exact(6400), 64, 256, LIMITS, 56, static_bytes=0, dynamic_limit=49152, static_buffer=False
    )
    assert verdict.sentence.endswith(
        "The launch must also ask for 64 more bytes of dynamic shared memory."
    )


def test_the_driver_limit_counts_only_below_the_blocks_of_the_model():
    assert resident_blocks(256, 4096, LIMITS, 32, driver_blocks=2).blocks == 2
    assert resident_blocks(256, 4096, LIMITS, 32, driver_blocks=2).by_driver == 2
    model = resident_blocks(256, 4096, LIMITS, 32)
    assert resident_blocks(256, 4096, LIMITS, 32, driver_blocks=model.blocks) == model
    assert resident_blocks(256, 4096, LIMITS, 32, driver_blocks=24) == model


def test_a_padding_keeps_the_driver_limit_when_it_stays_below_the_model():
    verdict = layout_verdict(exact(4096), 128, 256, LIMITS, 32, driver_blocks=2)
    assert (verdict.blocks_before.blocks, verdict.blocks_after.blocks) == (2, 2)
    assert verdict.outcome is Outcome.FITS


def test_driver_blocks_come_from_the_recorded_occupancy():
    assert driver_blocks({"max_active_blocks": 3}) == 3
    assert driver_blocks({"max_active_blocks": 0}) is None
    assert driver_blocks({}) is None


def _has_gpu() -> bool:
    try:
        Driver().close()
    except DriverError:
        return False
    return True


TOOLS = find_toolchain()
# A block that waits at barrier 7 holds eight of the barriers that the blocks of an SM share.
BARRIER_KERNELS = """
extern "C" __global__ void one_barrier(float* out) {
    __shared__ float tile[32];
    tile[threadIdx.x] = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = tile[31 - threadIdx.x];
}
extern "C" __global__ void eight_barriers(float* out) {
    __shared__ float tile[32];
    tile[threadIdx.x] = threadIdx.x;
    asm volatile("bar.sync 7, %0;" :: "r"(blockDim.x) : "memory");
    out[threadIdx.x] = tile[31 - threadIdx.x];
}
"""
BARRIER_LAUNCH = """
import ctypes
import pathlib
import sys

from lanescope.cuda.driver import Driver

driver = Driver()
module = driver.load(pathlib.Path(sys.argv[1]).read_bytes())
out = driver.alloc(4 * 32)
for name in ("one_barrier", "eight_barriers"):
    driver.launch(driver.function(module, name), (1, 1, 1), (32, 1, 1), [ctypes.c_uint64(out)])
driver.close()
"""


@pytest.mark.skipif(
    TOOLS.nvrtc is None or shutil.which("g++") is None or not _has_gpu(),
    reason="NVRTC, g++, and a GPU are needed",
)
def test_a_recorded_kernel_of_many_barriers_holds_the_blocks_that_the_driver_allows(tmp_path):
    driver = Driver()
    try:
        arch = driver.arch()
        cubin = nvrtc.compile_cuda(
            BARRIER_KERNELS, "barriers.cu", [f"--gpu-architecture={arch}"], TOOLS.nvrtc
        ).cubin
        module = driver.load(cubin)
        allowed = []
        for name in ("one_barrier", "eight_barriers"):
            blocks = ctypes.c_int()
            driver._call_driver_function(
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                ctypes.byref(blocks),
                driver.function(module, name),
                32,
                ctypes.c_size_t(0),
            )
            allowed.append(blocks.value)
    finally:
        driver.close()
    (tmp_path / "barriers.cubin").write_bytes(cubin)
    script = tmp_path / "launch.py"
    script.write_text(BARRIER_LAUNCH)
    build = build_recorder(tmp_path / "build", arch, TOOLS)
    command = [sys.executable, str(script), str(tmp_path / "barriers.cubin")]
    assert capture.record_command(command, build, tmp_path / "record", ctas=(0, 1)) == 0
    paths = capture.import_recording(tmp_path / "record", TOOLS.disassemblers)
    one, eight = (Trace.load(path) for path in paths)
    assert [trace.metadata["max_active_blocks"] for trace in (one, eight)] == allowed
    launch = trace_reports.recorded_launch(eight)
    assert launch is not None
    assert launch["limited_by"] == ["driver"]
    assert launch["blocks"]["blocks"] == allowed[1] < launch["blocks"]["by_threads"]
    plain = trace_reports.recorded_launch(one)
    assert plain is not None
    assert plain["blocks"]["by_driver"] is None
