import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from lanescope import trace_reports
from lanescope.cuda.driver import Driver, DriverError
from lanescope.cuda.toolchain import find_toolchain
from lanescope.fixes import codegen
from lanescope.fixes.layouts import Buffer, ColumnMajor, LineXor, Padding, XorSwizzle
from lanescope.model.counters import count_instructions
from lanescope.recorder import capture
from lanescope.recorder.build import build_recorder
from lanescope.trace import Space, Trace

TILE = Buffer(0, 4096)


def _codes(found):
    return {form["label"]: form["code"] for form in found}


def test_padding_of_a_float_tile_gives_one_extra_column():
    codes = _codes(codegen.layout_change_code(TILE, Padding(128, 4), 4))
    assert codes["Byte offset o inside the buffer"] == "o + (o / 128) * 4"
    assert codes["Index i of 4-byte elements"] == "i + (i / 32) * 1"
    assert "__shared__ T tile[32][32 + 1];" in codes["Declaration"]


@pytest.mark.parametrize(
    ("size", "named"),
    [(8, "an 8-byte type, such as double"), (16, "a 16-byte type, such as float4")],
)
def test_the_element_type_of_a_declaration_takes_the_right_article(size, named):
    for change in (Padding(256, size), ColumnMajor(256, size, 16), XorSwizzle(3, 4, 5)):
        codes = _codes(codegen.layout_change_code(TILE, change, size))
        declared = [code for code in codes.values() if "// T is" in code]
        assert declared and all(named in code for code in declared), change.describe()


def test_padding_that_splits_elements_keeps_only_the_byte_form():
    found = codegen.layout_change_code(TILE, Padding(128, 4), 8)
    assert [form["label"] for form in found] == ["Byte offset o inside the buffer"]


def test_swizzle_of_a_float_tile_matches_the_textbook_column_xor():
    codes = _codes(codegen.layout_change_code(TILE, XorSwizzle(5, 2, 5), 4))
    assert codes["Byte offset o inside the buffer"] == "o ^ ((o >> 5) & 0x7c)"
    assert codes["Index i of 4-byte elements"] == "i ^ ((i >> 5) & 0x1f)"
    assert codes["CuTe"] == "Swizzle<5, 0, 5>"
    assert codes["Rows of 32 elements"].endswith("tile[r][c ^ (r & 0x1f)]")


def test_element_and_byte_forms_of_a_swizzle_move_every_offset_alike():
    change = XorSwizzle(3, 4, 7)
    for element in (1, 2, 4, 8, 16):
        codes = _codes(codegen.layout_change_code(Buffer(0, 1 << 12), change, element))
        byte_shift, byte_mask = _shift_and_mask(codes["Byte offset o inside the buffer"])
        index_shift, index_mask = _shift_and_mask(codes[f"Index i of {element}-byte elements"])
        for index in range(0, (1 << 12) // element, 7):
            offset = index * element
            moved = index ^ ((index >> index_shift) & index_mask)
            assert moved * element == offset ^ ((offset >> byte_shift) & byte_mask)


def _shift_and_mask(code):
    found = re.search(r">> (\d+)\) & (0x[0-9a-f]+)\)", code)
    assert found, code
    return int(found.group(1)), int(found.group(2), 16)


def test_swizzle_below_the_element_size_has_no_element_form():
    found = codegen.layout_change_code(TILE, XorSwizzle(2, 2, 6), 16)
    assert [form["label"] for form in found] == ["Byte offset o inside the buffer"]


def test_forms_reject_an_unknown_element_size_and_a_change_that_does_not_fit():
    with pytest.raises(ValueError, match="elements must have"):
        codegen.layout_change_code(TILE, Padding(128, 4), 3)
    with pytest.raises(ValueError, match="no whole number"):
        codegen.layout_change_code(TILE, Padding(100, 4), 4)


def evaluate(code, name, value):
    """Evaluate a C++ index expression on unsigned integers in Python."""
    return eval(code.replace(" / ", " // "), {}, {name: value})


@pytest.mark.parametrize(("row_bytes", "element", "rows"), [(96, 4, 6), (24, 8, 5), (48, 16, 3)])
def test_column_index_expression_gives_the_move_of_every_element(row_bytes, element, rows):
    change = ColumnMajor(row_bytes, element, rows)
    buffer = Buffer(0, row_bytes * rows)
    codes = _codes(codegen.layout_change_code(buffer, change, element))
    index = codes[f"Index i of {element}-byte elements"]
    offsets = np.arange(buffer.size, dtype=np.uint64)
    moved = change.move(offsets).tolist()
    for i in range(buffer.size // element):
        assert evaluate(index, "i", i) * element == moved[i * element]
    byte = codes["Byte offset o inside the buffer"]
    assert [evaluate(byte, "o", o) for o in range(buffer.size)] == moved


PACKINGS = [
    (Buffer(0, 1148), LineXor(36, 4, 32, 8, True, (2, 4, 16))),
    (Buffer(0, 1152), LineXor(36, 4, 32, 8, False, (3, 12, 0, 17, 9))),
    (Buffer(0, 1148), LineXor(36, 4, 32, 8, True, ())),
    (Buffer(0, 640), LineXor(40, 8, 16, 4, True, (5, 10))),
    (Buffer(0, 4096), LineXor(128, 4, 32, 32, False, (1, 2, 4, 8, 16))),
    (Buffer(0, 3072), LineXor(96, 4, 32, 24, True, (1, 6, 20))),
    (Buffer(0, 4608), LineXor(144, 16, 32, 8, True, (1, 2, 4, 3))),
]


@pytest.mark.parametrize(("buffer", "change"), PACKINGS)
def test_packed_index_expressions_give_the_move_of_every_used_element(buffer, change):
    size, row = change.element_bytes, change.row_elements
    codes = _codes(codegen.layout_change_code(buffer, change, size))
    used = [i for i in range(buffer.size // size) if i % row < change.columns]
    moved = change.move(np.arange(buffer.size, dtype=np.uint64)).tolist()
    index, byte = (
        codes[f"Index i of {size}-byte elements"],
        codes["Byte offset o inside the buffer"],
    )
    placed = [evaluate(index, "i", i) for i in used]
    assert [place * size for place in placed] == [moved[i * size] for i in used]
    assert sorted(placed) == list(range(change.rows * change.columns))
    offsets = [i * size + inner for i in used for inner in range(size)]
    assert [evaluate(byte, "o", o) for o in offsets] == [moved[o] for o in offsets]


def test_packed_rows_of_other_elements_keep_only_the_byte_form():
    found = codegen.layout_change_code(*PACKINGS[0], 2)
    assert [form["label"] for form in found] == ["Byte offset o inside the buffer"]


def test_packed_declaration_drops_the_unused_column():
    code = _codes(codegen.layout_change_code(*PACKINGS[0], 4))["Declaration"].splitlines()
    assert code[1].startswith("__shared__ T tile[8][32];  // 32 rows cover this 1148-byte buffer")
    assert code[2] == (
        "tile[c][r ^ ((c & 0x3) << 1) ^ ((c & 0x4) << 2)]  // in place of tile[r][c]"
    )


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host C++ compiler")
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(("buffer", "change"), PACKINGS)
def test_printed_packing_compiles_and_gives_every_used_element_its_own_place(
    tmp_path, buffer, change, dynamic
):
    size = change.element_bytes
    code = _codes(codegen.layout_change_code(buffer, change, size, dynamic=dynamic))
    declaration, access = code["Declaration"].splitlines()[1:]
    program = f"""
#include <cstdio>
struct alignas({size}) T {{ char bytes[{size}]; }};
alignas(16) static T storage[{change.rows * change.columns}];
T *base = storage;
static {declaration.removeprefix("__shared__ ")}
int main() {{
    std::printf("%zu\\n", {"sizeof(storage)" if dynamic else "sizeof(tile)"});
    for (unsigned r = 0; r < {change.rows}; ++r)
        for (unsigned c = 0; c < {change.columns}; ++c)
            std::printf("%td\\n", (char *) &{access.split("  //")[0]} - (char *) tile);
}}
"""
    binary = tmp_path / "placement"
    subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Werror", "-x", "c++", "-", "-o", str(binary)],
        input=program,
        text=True,
        check=True,
    )
    output = subprocess.run([binary], capture_output=True, text=True, check=True).stdout.split()
    held, *placed = map(int, output)
    offsets = np.arange(buffer.size // size, dtype=np.uint64)
    used = offsets[offsets % np.uint64(change.row_elements) < change.columns] * np.uint64(size)
    assert placed == change.move(used).tolist()
    assert sorted(placed) == list(range(0, held, size))


def test_column_declaration_swaps_the_sizes_and_the_indices():
    codes = _codes(codegen.layout_change_code(Buffer(0, 3072), ColumnMajor(96, 4, 32), 4))
    assert codes["Index i of 4-byte elements"] == "i % 24 * 32 + i / 24"
    declaration = codes["Declaration"].splitlines()
    assert declaration[1].startswith("__shared__ T tile[24][32];  // 32 rows")
    assert declaration[2] == "tile[c][r]  // in place of tile[r][c]"


def test_column_layout_of_other_elements_keeps_only_the_byte_form():
    found = codegen.layout_change_code(Buffer(0, 3072), ColumnMajor(96, 4, 32), 2)
    assert [form["label"] for form in found] == ["Byte offset o inside the buffer"]


@pytest.mark.parametrize(
    ("change", "label"),
    [
        (Padding(128, 4), "Declaration"),
        (ColumnMajor(128, 4, 32), "Declaration"),
        (XorSwizzle(5, 2, 5), "Rows of 32 elements"),
    ],
)
def test_declaration_says_that_its_rows_cover_only_the_buffer(change, label):
    declaration = _codes(codegen.layout_change_code(TILE, change, 4))[label]
    line = next(line for line in declaration.splitlines() if line.startswith("__shared__"))
    assert line.endswith("// 32 rows cover this 4096-byte buffer; a larger array keeps its rows")


@pytest.mark.parametrize(
    ("change", "label", "rows"),
    [
        (Padding(128, 4), "Declaration", "[32 + 1]"),
        (ColumnMajor(128, 4, 32), "Declaration", "[32]"),
        (XorSwizzle(5, 2, 5), "Rows of 32 elements", "[32]"),
    ],
)
def test_declaration_of_dynamic_shared_memory_casts_its_pointer_to_rows(change, label, rows):
    declaration = _codes(codegen.layout_change_code(TILE, change, 4, dynamic=True))[label]
    assert "__shared__" not in declaration
    line = next(line for line in declaration.splitlines() if line.startswith("T (*tile)"))
    assert line.startswith(f"T (*tile){rows} = reinterpret_cast<T (*){rows}>(base);  // 32 rows")


# Each change with the access of tile that takes the place of tile[r][c] in its declaration.
COMPILED_CASES = [
    (Buffer(0, 4096), Padding(128, 4), "Declaration", "tile[r][c]"),
    (Buffer(0, 2048), Padding(128, 32), "Declaration", "tile[r][c]"),
    (Buffer(0, 3072), ColumnMajor(96, 4, 32), "Declaration", "tile[c][r]"),
    (Buffer(0, 4096), XorSwizzle(5, 2, 5), "Rows of 32 elements", "tile[r][c ^ (r & 0x1f)]"),
    (Buffer(0, 4096), XorSwizzle(3, 4, 5), "Rows of 32 elements", "tile[r][c ^ (r & 0x1c)]"),
]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host C++ compiler")
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(("buffer", "change", "label", "access"), COMPILED_CASES)
def test_printed_declaration_and_index_compile_and_place_every_float_where_the_change_moves_it(
    tmp_path, buffer, change, label, access, dynamic
):
    codes = _codes(codegen.layout_change_code(buffer, change, 4, dynamic=dynamic))
    declaration = codes[label].splitlines()[1]
    assert access in codes[label] or access == "tile[r][c]"
    columns = change.row_bytes // 4 if not isinstance(change, XorSwizzle) else 1 << change.shift
    size = buffer.size + change.extra_bytes(buffer)
    program = f"""
#include <cstdio>
using T = float;
alignas(16) static T storage[{size // 4}];
T *base = storage;
static {declaration.removeprefix("__shared__ ")}
int main() {{
    std::printf("%zu\\n", {"sizeof(storage)" if dynamic else "sizeof(tile)"});
    for (unsigned i = 0; i < {buffer.size // 4}; ++i) {{
        unsigned r = i / {columns}, c = i % {columns};
        std::printf("%td %u\\n", (char *) &{access} - (char *) &tile[0][0],
                    ({codes["Index i of 4-byte elements"]}) * 4u);
    }}
}}
"""
    binary = tmp_path / "placement"
    subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Werror", "-x", "c++", "-", "-o", str(binary)],
        input=program,
        text=True,
        check=True,
    )
    lines = subprocess.run([binary], capture_output=True, text=True, check=True).stdout.split("\n")
    moved = change.move(np.arange(0, buffer.size, 4, dtype=np.uint64)).tolist()
    placed = [tuple(map(int, line.split())) for line in lines[1:] if line]
    assert placed == [(offset, offset) for offset in moved]
    assert int(lines[0]) >= max(moved) + 4


def _has_gpu() -> bool:
    try:
        Driver().close()
    except DriverError:
        return False
    return True


TOOLS = find_toolchain()
EXAMPLE = pathlib.Path(__file__).parent.parent / "examples" / "conflict_kinds.py"


def record_transpose(folder, source):
    """Record the first transpose of the conflict kinds example, built from the given source."""
    folder.mkdir()
    script = folder / EXAMPLE.name
    shutil.copy(EXAMPLE, script)
    script.with_suffix(".cu").write_text(source)
    driver = Driver()
    arch = driver.arch()
    driver.close()
    build = build_recorder(folder.parent / "build", arch, TOOLS)
    status = capture.record_command(
        [sys.executable, str(script)],
        build,
        folder / "record",
        ctas=(0, 1 << 30),
        kernel="transpose",
        launches=1,
    )
    assert status == 0
    (path,) = capture.import_recording(folder / "record", TOOLS.disassemblers)
    return Trace.load(path)


@pytest.mark.skipif(
    TOOLS.nvrtc is None or shutil.which("g++") is None or not _has_gpu(),
    reason="NVRTC, g++, and a GPU are needed",
)
def test_the_first_printed_fix_of_the_example_lowers_its_recorded_counts_as_predicted(tmp_path):
    source = EXAMPLE.with_suffix(".cu").read_text()
    found = trace_reports.suggest(record_transpose(tmp_path / "before", source), limit=1)
    (change,) = found["changes"]
    assert change["split_accesses"] is None
    _, declaration, access = _codes(change["forms"])["Rows of 32 elements"].splitlines()

    def index(row, column):
        return re.sub(r"\b[rc]\b", lambda name: {"r": row, "c": column}[name[0]], access)

    fixed = source
    for old, new in (
        ("__shared__ float tile[32][32 + TILE_PAD];", f"using T = float;\n    {declaration}"),
        ("tile[threadIdx.y][threadIdx.x]", index("threadIdx.y", "threadIdx.x")),
        ("tile[threadIdx.x][threadIdx.y]", index("threadIdx.x", "threadIdx.y")),
    ):
        assert fixed.count(old) == 1
        fixed = fixed.replace(old, new)
    after = [
        counter
        for counter in count_instructions(record_transpose(tmp_path / "after", fixed))
        if counter.space == Space.SHARED
    ]
    assert sum(counter.excessive for counter in after) == change["excessive_after"]
    assert sum(counter.achieved for counter in after) == change["wavefronts_after"]
    assert change["excessive_after"] < change["excessive_before"]
