import collections
import pathlib
import re
import subprocess

import numpy as np
import pytest

from lanescope.cuda import toolchain
from lanescope.cuda.driver import Driver, DriverError
from lanescope.model import shared_memory
from lanescope.nsight import calibration
from lanescope.trace import Kind, Space

FORUM_WAVEFRONTS = [2, 2, 4, 4, 4, 4, 8, 4, 8]
TOOLS = toolchain.find_toolchain()
MEMORY_OPCODES = {"LD", "ST", "LDG", "STG", "LDS", "STS", "LDL", "STL", "ATOM", "ATOMG", "ATOMS"}
MEMORY_OPCODES |= {"RED", "LDGSTS", "LDSM"}
OPCODE_OF = {
    (Space.SHARED, Kind.LOAD): "LDS",
    (Space.SHARED, Kind.STORE): "STS",
    (Space.GLOBAL, Kind.LOAD): "LDG",
    (Space.GLOBAL, Kind.STORE): "STG",
}
WIDTH_MODIFIERS = {1: {"U8"}, 2: {"U16"}, 4: set(), 8: {"64"}, 16: {"128"}}
# The opcodes whose wavefronts were measured on the RTX 4060 for the rules of the model.
INSTRUCTION_OPCODES = {
    "ldmatrix_x1": "LDSM.16.M88",
    "ldmatrix_x2": "LDSM.16.M88.2",
    "ldmatrix_x4": "LDSM.16.M88.4",
    "ldmatrix_x4_trans": "LDSM.16.MT88.4",
    "cp_async_4": "LDGSTS.E",
    "cp_async_8": "LDGSTS.E.64",
    "cp_async_16": "LDGSTS.E.BYPASS.128",
    "cp_async_16_zeros": "LDGSTS.E.BYPASS.128",
}
ATOMIC_OPCODES = {
    "shared_atomic_add": "ATOMS.ADD",
    "shared_atomic_cas": "ATOMS.CAS",
    "global_atomic_add": "RED.E.ADD.STRONG.GPU",
}


def _sass_opcodes(cubin: pathlib.Path) -> dict[str, list[str]]:
    text = subprocess.run(
        [str(TOOLS.nvdisasm), "-c", str(cubin)], capture_output=True, text=True, check=True
    ).stdout
    functions: dict[str, list[str]] = {}
    current: list[str] = []
    for line in text.splitlines():
        if header := re.match(r"\.text\.(\w+):", line):
            current = functions.setdefault(header.group(1), [])
        elif instruction := re.match(r"\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][\w.]*)", line):
            current.append(instruction.group(1))
    return functions


def test_case_names_are_unique():
    names = [case.name for case in calibration.launch_order_cases(300, 5)]
    assert len(names) == len(set(names))


def test_kernel_source_defines_exactly_the_kernels_that_run():
    kernel = r"__global__ void (?:__launch_bounds__\(\d+\)\s+)?(\w+)\("
    defined = set(re.findall(kernel, calibration.kernel_source()))
    launched = {case.kernel for case in calibration.launch_order_cases()}
    fixed = set(calibration.TRANSPOSE_KERNELS) | set(calibration.MATMUL_KERNELS)
    assert defined == launched | fixed


def test_forum_cases_keep_the_wavefronts_measured_on_h100():
    forum = [
        case
        for case in calibration.fixed_calibration_cases()
        if "forum" in case.name and case.kind.name == "LOAD"
    ]
    found = [
        shared_memory.analyze(case.addresses(), case.width, arch="sm_90").wavefronts
        for case in forum
    ]
    assert found == FORUM_WAVEFRONTS


def test_masked_lanes_have_no_address():
    case = next(
        case
        for case in calibration.fixed_calibration_cases()
        if case.name == "shared-load-4-half-warp"
    )
    assert case.addresses()[15] == 128 * 15
    assert case.addresses()[16] is None


def test_shared_cases_fit_the_shared_buffer():
    for case in calibration.launch_order_cases():
        if case.space == Space.SHARED:
            assert max(case.offsets) + case.width <= calibration.SHARED_BYTES


@pytest.mark.skipif(TOOLS.nvrtc is None, reason="NVRTC is needed")
def test_every_kernel_compiles_for_sm_89():
    cubin = calibration.compile_kernels("sm_89", TOOLS)
    names = {name.decode() for name in re.findall(rb"\.text\.([A-Za-z0-9_]+)", cubin)}
    expected = {case.kernel for case in calibration.launch_order_cases()} | set(
        calibration.TRANSPOSE_KERNELS
    )
    assert expected | set(calibration.MATMUL_KERNELS) <= names


def test_kernel_source_uses_one_vector_load_for_16_bytes():
    source = calibration.kernel_source()
    body = source.split("void shared_load_16(")[1].split("extern")[0]
    assert body.count("ld.volatile.shared.v4.u32") == 1


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_each_case_kernel_keeps_one_weak_memory_instruction_of_its_shape(tmp_path):
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_89", TOOLS))
    functions = _sass_opcodes(cubin)
    for case in calibration.fixed_calibration_cases():
        memory = [op for op in functions[case.kernel] if op.split(".")[0] in MEMORY_OPCODES]
        assert [op.split(".")[0] for op in memory] == [OPCODE_OF[case.space, case.kind]], case.name
        modifiers = set(memory[0].split(".")[1:])
        assert modifiers & {"U8", "S8", "U16", "S16", "64", "128"} == WIDTH_MODIFIERS[case.width]
        assert "STRONG" not in modifiers, case.name


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_each_instruction_kernel_keeps_one_instruction_with_a_measured_opcode(tmp_path):
    assert {case.kernel for case in calibration.instruction_cases()} == set(INSTRUCTION_OPCODES)
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_89", TOOLS))
    functions = _sass_opcodes(cubin)
    for kernel, opcode in INSTRUCTION_OPCODES.items():
        memory = [op for op in functions[kernel] if op.split(".")[0] in MEMORY_OPCODES]
        assert memory == [opcode], kernel


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_kernels_built_from_a_source_file_name_that_file_in_their_line_information(tmp_path):
    source = tmp_path / "bench.cu"
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_89", TOOLS, source))
    assert source.read_text() == calibration.kernel_source()
    listing = subprocess.run(
        [str(TOOLS.nvdisasm), "--print-line-info", str(cubin)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f'File "{source}"' in listing


def test_random_cases_repeat_for_one_seed_and_change_with_another():
    assert calibration.random_cases(20, 1) == calibration.random_cases(20, 1)
    assert calibration.random_cases(20, 1) != calibration.random_cases(20, 2)


def test_random_cases_fit_the_calibration_kernels():
    kernels = {case.kernel for case in calibration.fixed_calibration_cases()}
    for case in calibration.random_cases(300, 5):
        limit = calibration.SHARED_BYTES if case.space == Space.SHARED else calibration.GLOBAL_BYTES
        assert case.kernel in kernels
        assert case.mask
        assert all(offset % case.width == 0 and offset < limit for offset in case.offsets)


def test_random_instruction_cases_repeat_for_one_seed_and_change_with_another():
    first = calibration.random_instruction_cases(20, 1)
    assert first == calibration.random_instruction_cases(20, 1)
    assert first != calibration.random_instruction_cases(20, 2)


def test_instruction_cases_run_every_lane_with_aligned_offsets_in_their_own_kernels():
    shapes = {case.kernel: (case.kind, case.width) for case in calibration.instruction_cases()}
    for case in calibration.instruction_cases() + calibration.random_instruction_cases(300, 5):
        assert (case.kind, case.width) == shapes[case.kernel], case.name
        assert case.space == Space.SHARED and case.mask == calibration.ALL, case.name
        assert all(offset % case.width == 0 for offset in case.offsets), case.name


def test_launches_put_the_random_cases_after_the_fixed_ones():
    fixed = (
        calibration.fixed_calibration_cases()
        + calibration.instruction_cases()
        + calibration.atomic_cases()
        + calibration.half_line_copy_cases()
        + calibration.atomic_increment_cases()
        + calibration.spin_atomic_cases()
        + calibration.partial_copy_cases()
    )
    random = (
        calibration.random_cases(3, 4)
        + calibration.random_instruction_cases(3, 4)
        + calibration.random_atomic_cases(3, 4)
    )
    assert calibration.launch_order_cases(3, 4) == fixed + random
    groups = calibration.launch_groups(3, 4)
    assert [case for _, group in groups for case in group] == fixed + random
    assert [len(group) for _, group in groups] == [
        len(calibration.fixed_calibration_cases()),
        len(calibration.instruction_cases()),
        len(calibration.atomic_cases()),
        len(calibration.half_line_copy_cases()),
        len(calibration.atomic_increment_cases()),
        len(calibration.spin_atomic_cases()),
        len(calibration.partial_copy_cases()),
        3,
        3,
        3,
    ]


def _has_gpu() -> bool:
    try:
        Driver().close()
    except DriverError:
        return False
    return True


def test_transpose_bandwidth_counts_one_read_and_one_write_per_element():
    time = calibration.TransposeTime("transpose_tile", milliseconds=1.0, size=1024)
    assert time.gigabytes_per_second == pytest.approx(2 * 4 * 1024 * 1024 / 1e-3 / 1e9)


def test_timing_rejects_a_matrix_size_that_is_not_a_multiple_of_32(tmp_path):
    with pytest.raises(ValueError, match="multiple of 32"):
        calibration.time_transposes(tmp_path / "bench.cubin", size=100, repeats=1)


@pytest.mark.skipif(TOOLS.nvrtc is None or not _has_gpu(), reason="NVRTC and a GPU are needed")
def test_each_transpose_gets_a_positive_time_on_the_local_gpu(tmp_path):
    driver = Driver()
    arch = driver.arch()
    driver.close()
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels(arch, TOOLS))
    times = calibration.time_transposes(cubin, size=64, repeats=2)
    assert [time.kernel for time in times] == list(calibration.TRANSPOSE_KERNELS)
    assert all(time.milliseconds > 0 for time in times)


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_matmul_kernels_feed_tensor_cores_from_cp_async_and_ldmatrix(tmp_path):
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_89", TOOLS))
    functions = _sass_opcodes(cubin)
    for kernel in calibration.MATMUL_KERNELS:
        found = collections.Counter(functions[kernel])
        assert found["LDGSTS.E.BYPASS.128"] == 8, kernel
        assert found["LDSM.16.M88.4"] == 16, kernel
        assert found["HMMA.16816.F32"] == 32, kernel
        assert not [op for op in found if op.split(".")[0] in ("LDL", "STL")], kernel


def test_matmul_throughput_counts_two_operations_per_multiply_and_add():
    time = calibration.MatmulTime("matmul_plain", milliseconds=1.0, size=1024)
    assert time.teraflops == pytest.approx(2 * 1024**3 / 1e-3 / 1e12)


def test_matmul_timing_rejects_a_size_that_is_not_a_multiple_of_64(tmp_path):
    with pytest.raises(ValueError, match="multiple of 64"):
        calibration.time_matmuls(tmp_path / "bench.cubin", size=96, repeats=1)


@pytest.mark.skipif(TOOLS.nvrtc is None or not _has_gpu(), reason="NVRTC and a GPU are needed")
def test_each_matmul_computes_the_product_of_its_inputs_on_the_local_gpu(tmp_path):
    driver = Driver()
    arch = driver.arch()
    driver.close()
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels(arch, TOOLS))
    rng = np.random.default_rng(0)
    a, b = (rng.uniform(-1, 1, (128, 128)).astype(np.float16) for _ in range(2))
    expected = a.astype(np.float32) @ b.astype(np.float32).T
    for kernel in calibration.MATMUL_KERNELS:
        assert np.allclose(calibration.multiply_on_gpu(cubin, kernel, a, b), expected, atol=1e-3)


@pytest.mark.skipif(TOOLS.nvrtc is None or not _has_gpu(), reason="NVRTC and a GPU are needed")
def test_each_matmul_gets_a_positive_time_on_the_local_gpu(tmp_path):
    driver = Driver()
    arch = driver.arch()
    driver.close()
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels(arch, TOOLS))
    times = calibration.time_matmuls(cubin, size=128, repeats=2)
    assert [time.kernel for time in times] == list(calibration.MATMUL_KERNELS)
    assert all(time.milliseconds > 0 for time in times)


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_each_atomic_kernel_keeps_one_atomic_with_a_measured_opcode(tmp_path):
    assert {case.kernel for case in calibration.atomic_cases()} == set(ATOMIC_OPCODES)
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_89", TOOLS))
    functions = _sass_opcodes(cubin)
    for kernel, opcode in ATOMIC_OPCODES.items():
        memory = [op for op in functions[kernel] if op.split(".")[0] in MEMORY_OPCODES]
        assert memory == [opcode], kernel


def test_atomic_cases_use_aligned_words_inside_their_buffers():
    for case in calibration.atomic_cases() + calibration.random_atomic_cases(300, 5):
        limit = calibration.SHARED_BYTES if case.space == Space.SHARED else calibration.GLOBAL_BYTES
        assert case.kind == Kind.ATOMIC and case.width == 4, case.name
        assert case.mask, case.name
        assert all(offset % 4 == 0 and offset + 4 <= limit for offset in case.offsets), case.name


def test_random_atomic_cases_repeat_for_one_seed_and_change_with_another():
    first = calibration.random_atomic_cases(20, 1)
    assert first == calibration.random_atomic_cases(20, 1)
    assert first != calibration.random_atomic_cases(20, 2)


def test_zero_lanes_reach_only_the_kernel_of_copies_that_fill_zeros():
    zeros = [case for case in calibration.instruction_cases() if case.zeros]
    assert zeros and {case.kernel for case in zeros} == {"cp_async_16_zeros"}


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_half_line_copy_kernel_keeps_one_copy_past_l1_without_a_predicate(tmp_path):
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_89", TOOLS))
    functions = _sass_opcodes(cubin)
    kernel = calibration.HALF_LINE_COPY_KERNEL
    memory = [op for op in functions[kernel] if op.split(".")[0] in MEMORY_OPCODES]
    assert memory == ["LDGSTS.E.BYPASS.128"]


def test_half_line_copies_cover_each_offset_with_every_lane_on_distinct_rows():
    cases = calibration.half_line_copy_cases()
    assert {case.kernel for case in cases} == {calibration.HALF_LINE_COPY_KERNEL}
    assert sorted({case.line_offset for case in cases}) == list(calibration.HALF_LINE_OFFSETS)
    for case in cases:
        assert case.mask == calibration.ALL and not case.zeros, case.name
        assert sorted(case.offsets) == [16 * row for row in range(32)], case.name


def test_only_half_line_and_partial_copies_take_a_line_offset():
    others = [case for case in calibration.launch_order_cases(300, 5) if case.line_offset]
    kernels = {calibration.HALF_LINE_COPY_KERNEL, calibration.PARTIAL_COPY_KERNEL}
    assert {case.kernel for case in others} == kernels


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_partial_copy_kernel_keeps_one_zero_filling_copy_past_l1(tmp_path):
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_89", TOOLS))
    opcodes = _sass_opcodes(cubin)[calibration.PARTIAL_COPY_KERNEL]
    memory = [op for op in opcodes if op.split(".")[0] in MEMORY_OPCODES]
    assert memory == ["LDGSTS.E.BYPASS.128.ZFILL"]


def test_partial_copies_alone_fill_the_end_of_each_row_and_read_a_whole_line_offset():
    cases = [case for case in calibration.launch_order_cases(300, 5) if case.row_fill]
    assert cases == calibration.partial_copy_cases()
    for case in cases:
        assert case.kernel == calibration.PARTIAL_COPY_KERNEL, case.name
        assert case.row_fill in (4, 8, 12) and case.line_offset % 16 == 0, case.name
        assert len(set(case.offsets)) == 32 and case.mask == calibration.ALL, case.name


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_atomic_increment_kernel_keeps_one_shared_increment(tmp_path):
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_89", TOOLS))
    functions = _sass_opcodes(cubin)
    kernel = calibration.ATOMIC_INCREMENT_KERNEL
    memory = [op for op in functions[kernel] if op.split(".")[0] in MEMORY_OPCODES]
    assert memory == ["ATOMS.POPC.INC.32"]


def test_atomic_increment_cases_spread_aligned_words_over_bins():
    cases = calibration.atomic_increment_cases()
    assert {case.kernel for case in cases} == {calibration.ATOMIC_INCREMENT_KERNEL}
    for case in cases:
        assert case.space == Space.SHARED and case.kind == Kind.ATOMIC and case.width == 4
        assert all(o % 4 == 0 and o + 4 <= calibration.SHARED_BYTES for o in case.offsets)
    shared_words = [len(set(case.offsets)) for case in cases if case.mask == calibration.ALL]
    assert min(shared_words) == 1 and max(shared_words) > 16


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_spin_atomic_kernels_keep_one_load_and_its_compare_and_swap(tmp_path):
    cubin = tmp_path / "bench.cubin"
    cubin.write_bytes(calibration.compile_kernels("sm_120", TOOLS))
    functions = _sass_opcodes(cubin)
    for kernel, width in calibration.SPIN_ATOMIC_KERNELS.items():
        memory = [op for op in functions[kernel] if op.split(".")[0] in MEMORY_OPCODES]
        suffix = ".64" if width == 8 else ""
        assert memory == [f"LDS{suffix}", f"ATOMS.CAST.SPIN{suffix}"], kernel


def test_spin_atomic_cases_use_words_of_their_width_inside_shared_memory():
    cases = calibration.spin_atomic_cases()
    assert {(case.kernel, case.width) for case in cases} == set(
        calibration.SPIN_ATOMIC_KERNELS.items()
    )
    for case in cases:
        assert case.space == Space.SHARED and case.kind == Kind.ATOMIC, case.name
        assert all(
            o % case.width == 0 and o + case.width <= calibration.SHARED_BYTES for o in case.offsets
        ), case.name
