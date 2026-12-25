import pathlib
import re
import shutil

from lanescope.tpu import compiler_dumps
from lanescope.tpu.compiler_dumps import VmemBuffer

DUMP = pathlib.Path(__file__).parent / "data" / "tpu_dump"


def test_a_dump_yields_the_kernels_of_the_static_estimate_and_not_the_top_level_program():
    kernels = compiler_dumps.read_dump(DUMP)

    assert [kernel.name for kernel in kernels] == ["kernel.1"]
    assert kernels[0].cycles == 320_297


def test_files_named_with_the_stage_before_the_kernel_read_the_same(tmp_path):
    shutil.copytree(DUMP / "static", tmp_path / "static")
    (tmp_path / "jf").mkdir()
    for path in (DUMP / "jf").iterdir():
        identifier, name, stage, kind = re.fullmatch(r"(\d+)-(.+?)-(\d+)-(.+)", path.name).groups()
        shutil.copy(path, tmp_path / "jf" / f"{identifier}-{stage}-{name}-{kind}")

    assert compiler_dumps.read_dump(tmp_path) == compiler_dumps.read_dump(DUMP)


def test_the_unit_use_sums_each_column_over_the_bundles():
    [kernel] = compiler_dumps.read_dump(DUMP)

    assert kernel.bundles == 6
    assert kernel.units["MATMUL"] == (18, 24)
    assert kernel.units["VALU"] == (7, 24)
    assert kernel.spill_stores == 3
    assert kernel.fills == 0


def test_the_register_pressure_of_the_kernel_is_its_peak_of_vector_registers():
    [kernel] = compiler_dumps.read_dump(DUMP)

    assert kernel.vector_registers == 70


def test_each_vmem_buffer_keeps_its_role_its_block_shape_and_its_size():
    [kernel] = compiler_dumps.read_dump(DUMP)

    assert [(b.role, b.shape, b.size, b.copies) for b in kernel.vmem] == [
        ("internal scratch", "", 0x9000, None),
        ("scratch", "f32[256,256]", 0x40000, 1),
        ("input 0", "bf16[256,512]", 0x80000, 2),
        ("input 1", "bf16[512,256]", 0x80000, 2),
        ("output 0", "bf16[256,256]", 0x40000, 2),
    ]
    assert kernel.vmem_bytes == 1_609_728


def test_the_instructions_of_a_source_line_count_once_per_bundle_for_its_share():
    [kernel] = compiler_dumps.read_dump(DUMP)

    [line] = kernel.lines
    assert (line.path, line.line) == ("examples/tpu_matmul.py", 14)
    assert (line.instructions, line.bundles) == (11, 3)
    assert line.opcodes == {"vld": 9, "vor": 2}
    assert kernel.unplaced_instructions == 2


def test_source_lines_rank_by_bundles_then_by_instructions():
    listing = "\n".join(
        [
            '  0x1 : { %1 = vadd %a /* loc("a.py":3) */ ;; %2 = vadd %b /* loc("a.py":3) */ }',
            '  0x2 : { %3 = vmul %a /* loc("a.py":5) */ }',
            '  0x3 : { %4 = vmul %a /* loc("a.py":5) */ ;; %5 = vld [x] /* loc("a.py":3) */ }',
            "not a bundle",
        ]
    )

    lines, unplaced = compiler_dumps.source_lines(listing)

    assert [(line.line, line.bundles, line.instructions) for line in lines] == [
        (3, 2, 3),
        (5, 2, 2),
    ]
    assert unplaced == 0


def test_a_short_unit_file_yields_no_bundles():
    assert compiler_dumps.unit_use("== CAPACTIY:\n") == (0, {})


def test_an_allocation_with_another_tag_keeps_the_tag_as_its_role():
    line = (
        "#allocation9 [shape = 's32[16]{0}', space=vmem, size = 0x40, scoped, tag = 'semaphores']"
    )

    assert compiler_dumps.vmem_buffers(line) == [VmemBuffer("semaphores", "s32[16]", 64)]


def test_a_buffer_of_an_unknown_element_type_has_no_count_of_blocks():
    assert VmemBuffer("input 0", "c64[8,128]", 8192).copies is None
    assert VmemBuffer("input 0", "f32[8,128]", 8192 + 4).copies is None


def test_a_folder_without_compiler_files_yields_no_kernel(tmp_path):
    assert compiler_dumps.read_dump(tmp_path) == []


def test_each_source_line_keeps_its_text_where_its_file_can_be_read(tmp_path):
    source = tmp_path / "kernel.py"
    source.write_text("def kernel(x):\n    return x + 1\n")
    lines = [
        compiler_dumps.SourceLine(str(source), 2),
        compiler_dumps.SourceLine(str(source), 3),
        compiler_dumps.SourceLine(str(tmp_path / "missing.py"), 1),
    ]

    compiler_dumps.add_source_text([compiler_dumps.KernelDump("kernel.1", lines=lines)])

    assert [line.text for line in lines] == ["return x + 1", "", ""]
