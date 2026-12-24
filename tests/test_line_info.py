import json
import pathlib
import re
import struct
import subprocess
import warnings

import numpy as np
import pytest

from lanescope.cuda import line_info, nvrtc, toolchain
from lanescope.recorder import capture
from lanescope.trace import WARP_SIZE, Kind, Space, Trace

TOOLS = toolchain.find_toolchain()
LISTING = """
//--------------------- .text.first               --------------------------
	.section	.text.first,"ax",@progbits
first:
.text.first:
	//## File "/src/kernel.cu", line 5
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
	//## File "/src/kernel.cu", line 7
        /*0010*/                   S2R R11, SR_TID.X ;
        /*0020*/                   LDG.E R6, [R6.64] ;
	//## File "/src/helper.cuh", line 3
        /*0030*/                   LDS R0, [R0] ;
.L_x_0:
        /*0040*/                   BRA `(.L_x_0);
//--------------------- .text.second              --------------------------
.text.second:
        /*0000*/                   EXIT ;
"""
KERNEL = """extern "C" __global__ void probe(const float* in, float* out) {
  __shared__ float tile[32][32];
  tile[threadIdx.y][threadIdx.x] = in[threadIdx.x];
  __syncthreads();
  out[threadIdx.x] = tile[threadIdx.x][threadIdx.y];
}
"""


HELPER = """__device__ __forceinline__ void put(float* tile, int i, float v) {
  tile[i] = v;
}
"""
INLINED = """#include "helper.cuh"
extern "C" __global__ void inlined(const float* in, float* out) {
  __shared__ float tile[32 * 32];
  put(tile, threadIdx.x * 32, in[threadIdx.x]);
  __syncthreads();
  out[threadIdx.x] = tile[threadIdx.x];
}
"""


MATRIX_LISTING = """
.text.tile:
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   LDSM.16.M88.4 R4, [R0] ;
        /*0020*/              @!P0 LDGSTS.E.BYPASS.128 [R5], desc[UR4][R2.64] ;
        /*0030*/                   STSM.16.M88.2 [R0], R4 ;
        /*0040*/                   LDS R1, [R0] ;
"""


def test_opcodes_keep_the_instructions_that_need_their_own_counting_rule():
    assert line_info.opcodes(MATRIX_LISTING) == {
        "tile": {0x10: "LDSM.16.M88.4", 0x20: "LDGSTS.E.BYPASS.128", 0x30: "STSM.16.M88.2"}
    }


def test_parse_maps_each_offset_to_the_last_location_before_it():
    functions = line_info.parse_line_listing(LISTING)
    assert functions["first"] == {
        0x00: ("/src/kernel.cu", 5),
        0x10: ("/src/kernel.cu", 7),
        0x20: ("/src/kernel.cu", 7),
        0x30: ("/src/helper.cuh", 3),
        0x40: ("/src/helper.cuh", 3),
    }
    assert functions["second"] == {}


def test_metadata_keeps_the_lines_of_the_main_file_with_its_text(tmp_path):
    source = tmp_path / "kernel.cu"
    source.write_text("a\nb\nc\n")
    lines = {0x0: (str(source), 2), 0x10: (str(source), 3), 0x20: ("/other.cuh", 9)}
    data = line_info.metadata(lines)
    assert data == {
        "source_file": str(source),
        "lines": {"0x0": 2, "0x10": 3},
        "source": ["a", "b", "c"],
    }


def test_metadata_without_a_readable_file_keeps_only_the_lines():
    data = line_info.metadata({0x0: ("/missing/kernel.cu", 4)})
    assert data == {"source_file": "/missing/kernel.cu", "lines": {"0x0": 4}}
    assert line_info.metadata({}) == {}


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_import_maps_a_recorded_shared_load_to_its_source_line(tmp_path):
    source = tmp_path / "probe.cu"
    source.write_text(KERNEL)
    assert TOOLS.nvrtc is not None and TOOLS.nvdisasm is not None
    program = nvrtc.compile_cuda(
        KERNEL, str(source), ["--gpu-architecture=sm_89", "-lineinfo"], TOOLS.nvrtc
    )
    assert program.cubin is not None
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "module-0.cubin").write_bytes(program.cubin)
    listing = line_info.module_listing(TOOLS.disassemblers, folder / "module-0.cubin")
    table = line_info.parse_line_listing(listing)["probe"]
    offset = max(offset for offset, (_, line) in table.items() if line == 5)
    base = 0x7F00_0000_0000
    records = np.zeros(1, dtype=capture.RECORD_DTYPE)
    records[0]["pc"] = base + offset
    records[0]["addr"] = [128 * lane for lane in range(WARP_SIZE)]
    records[0]["mask"] = 0xFFFFFFFF
    records[0]["width"] = 4
    records[0]["space"] = int(Space.SHARED)
    records[0]["kind"] = int(Kind.LOAD)
    (folder / "launch-0.bin").write_bytes(records.tobytes())
    info = {
        "format": 1,
        "kernel": "probe",
        "launch": 0,
        "module": 0,
        "function_pc": base,
        "function_size": 4096,
        "record_bytes": 280,
    }
    (folder / "launch-0.json").write_text(json.dumps(info))
    (path,) = capture.import_recording(folder, TOOLS.disassemblers)
    trace = Trace.load(path)
    assert trace.source_line(offset) == (5, "out[threadIdx.x] = tile[threadIdx.x][threadIdx.y];")
    assert trace.metadata["source_file"] == str(source)


def write_unreadable_module(folder, **info):
    records = np.zeros(1, dtype=capture.RECORD_DTYPE)
    records[0]["pc"] = 0x1010
    records[0]["mask"] = 1
    records[0]["width"] = 4
    (folder / "launch-0.bin").write_bytes(records.tobytes())
    base = {"format": 1, "kernel": "k", "module": 0, "function_pc": 0x1000, "record_bytes": 280}
    (folder / "launch-0.json").write_text(json.dumps(base | info))
    (folder / "module-0.cubin").write_bytes(b"not a cubin")


def test_import_without_nvdisasm_leaves_the_lines_out(tmp_path):
    write_unreadable_module(tmp_path)
    (path,) = capture.import_recording(tmp_path)
    assert "lines" not in Trace.load(path).metadata


@pytest.mark.skipif(TOOLS.nvdisasm is None, reason="nvdisasm is needed")
def test_import_keeps_a_trace_whose_module_nvdisasm_cannot_read(tmp_path):
    write_unreadable_module(tmp_path)
    with pytest.warns(UserWarning) as found:
        (path,) = capture.import_recording(tmp_path, TOOLS.disassemblers)
    assert "lines" not in Trace.load(path).metadata
    (warning,) = found
    assert str(warning.message).startswith(f"nvdisasm cannot read {tmp_path / 'module-0.cubin'}")
    assert str(warning.message).endswith(
        "Its traces carry no source lines, and their shared memory counts take the plain rules "
        "of loads and stores, marked ~ in a summary. An nvdisasm of the CUDA version that built "
        "the module may read it: with the bin folder of that CUDA toolkit on PATH, lanescope "
        f"import {tmp_path} reads the module again."
    )


@pytest.mark.skipif(TOOLS.nvdisasm is None, reason="nvdisasm is needed")
def test_import_names_an_unreadable_module_only_for_a_trace_that_would_take_its_lines(tmp_path):
    # The record lies past the end of the kernel, so its PCs stay absolute and take no lines.
    write_unreadable_module(tmp_path, function_size=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (path,) = capture.import_recording(tmp_path, TOOLS.disassemblers)
    assert Trace.load(path).metadata["pc_base"] == 0


def test_metadata_reads_only_absolute_paths_of_source_files(tmp_path, monkeypatch):
    notes = tmp_path / "notes.txt"
    notes.write_text("key = 1")
    assert "source" not in line_info.metadata({0x0: (str(notes), 1)})
    (tmp_path / "kernel.cu").write_text("x")
    monkeypatch.chdir(tmp_path)
    assert "source" not in line_info.metadata({0x0: ("kernel.cu", 1)})


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_a_store_inlined_from_a_header_takes_the_line_of_its_call(tmp_path):
    listing, store = inlined_store_listing(tmp_path)
    assert line_info.parse_line_listing(listing)["inlined"][store] == (
        str(tmp_path / "inlined.cu"),
        4,
    )


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_a_store_inlined_from_a_header_comes_from_its_line_in_the_header(tmp_path):
    listing, store = inlined_store_listing(tmp_path)
    assert line_info.origins(listing)["inlined"][store] == (str(tmp_path / "helper.cuh"), 2)


def inlined_store_listing(folder):
    """Compile the kernel that inlines a header and return its listing and the offset of its STS."""
    assert TOOLS.nvrtc is not None and TOOLS.nvdisasm is not None
    (folder / "helper.cuh").write_text(HELPER)
    source = folder / "inlined.cu"
    source.write_text(INLINED)
    options = ["--gpu-architecture=sm_89", "-lineinfo", f"-I{folder}"]
    program = nvrtc.compile_cuda(INLINED, str(source), options, TOOLS.nvrtc)
    assert program.cubin is not None
    cubin = folder / "inlined.cubin"
    cubin.write_bytes(program.cubin)
    code = subprocess.run(
        [str(TOOLS.nvdisasm), "--print-code", str(cubin)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found = re.search(r"/\*([0-9a-f]{4})\*/\s+STS\b", code)
    assert found is not None
    return line_info.module_listing(TOOLS.disassemblers, cubin), int(found.group(1), 16)


def test_module_listing_turns_to_the_next_nvdisasm_when_one_fails(tmp_path):
    failing = tmp_path / "old-nvdisasm"
    failing.write_text("#!/bin/sh\necho 'CUDA architecture is deprecated' >&2\nexit 1\n")
    failing.chmod(0o755)
    working = tmp_path / "nvdisasm"
    listing = '.text.k:\\n//## File "/src/k.cu", line 3\\n /*0000*/ EXIT ;\\n'
    working.write_text(f"#!/bin/sh\nprintf '{listing}'\n")
    working.chmod(0o755)
    cubin = tmp_path / "module.cubin"
    cubin.write_bytes(b"")
    listing = line_info.module_listing([failing, working], cubin)
    assert line_info.parse_line_listing(listing) == {"k": {0: ("/src/k.cu", 3)}}
    with pytest.raises(ValueError, match="CUDA architecture is deprecated"):
        line_info.module_listing([failing], cubin)


def test_module_listing_passes_over_an_nvdisasm_that_cannot_start(tmp_path):
    broken = tmp_path / "nvdisasm"
    broken.write_text("not a program")
    cubin = tmp_path / "module.cubin"
    cubin.write_bytes(b"")
    with pytest.raises(ValueError, match="cannot start"):
        line_info.module_listing([broken], cubin)


TWO_KERNELS = """extern "C" __global__ void first(float* out) { out[threadIdx.x] = 1.0f; }
extern "C" __global__ void second(float* out) { out[threadIdx.x] = 2.0f; }
"""


def two_kernel_cubin(folder):
    assert TOOLS.nvrtc is not None
    program = nvrtc.compile_cuda(
        TWO_KERNELS, "two.cu", ["--gpu-architecture=sm_89", "-lineinfo"], TOOLS.nvrtc
    )
    assert program.cubin is not None
    cubin = folder / "module.cubin"
    cubin.write_bytes(program.cubin)
    return cubin


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_module_listing_of_named_kernels_holds_these_kernels_alone(tmp_path):
    cubin = two_kernel_cubin(tmp_path)
    whole = line_info.parse_line_listing(line_info.module_listing(TOOLS.disassemblers, cubin))
    only = line_info.parse_line_listing(
        line_info.module_listing(TOOLS.disassemblers, cubin, {"second"})
    )
    assert set(whole) == {"first", "second"}
    assert only == {"second": whole["second"]}


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_module_listing_lists_every_kernel_when_a_named_kernel_is_missing(tmp_path):
    cubin = two_kernel_cubin(tmp_path)
    listing = line_info.module_listing(TOOLS.disassemblers, cubin, {"second", "absent"})
    assert set(line_info.parse_line_listing(listing)) == {"first", "second"}


@pytest.mark.skipif(TOOLS.nvrtc is None, reason="NVRTC is needed")
def test_function_symbols_name_each_kernel_of_a_cubin(tmp_path):
    data = two_kernel_cubin(tmp_path).read_bytes()
    symbols = line_info.function_symbols(data)
    assert {"first", "second"} <= set(symbols)
    assert symbols["first"] != symbols["second"]
    assert line_info.function_symbols(data[: len(data) // 2]) == {}


# An ELF header whose section table starts beyond any offset that Python can index.
FAR_SECTIONS = (
    b"\x7fELF\x02\x01\x01"
    + bytes(9)
    + struct.pack("<HHIQQQIHHHHHH", 1, 190, 1, 0, 0, 1 << 63, 0, 64, 0, 0, 64, 1, 0)
)


@pytest.mark.parametrize("data", [b"", b"\x7fELF\x02" + bytes(64), b"no cubin" * 16, FAR_SECTIONS])
def test_function_symbols_of_a_file_that_is_no_cubin_are_empty(data):
    assert line_info.function_symbols(data) == {}


INLINED_LISTING = """.text.k:
	//## File "/src/k.cu", line 9 inlined at "/src/k.cu", line 20
	//## File "/src/k.cu", line 20
        /*0000*/                   LDS R0, [R1] ;
	//## File "/src/h.cuh", line 2 inlined at "/src/k.cu", line 21
	//## File "/src/k.cu", line 21
        /*0010*/                   STS [R1], R0 ;
        /*0020*/                   EXIT ;
"""


def test_an_inlined_instruction_keeps_its_own_line_inside_the_file_of_its_call():
    assert line_info.parse_line_listing(INLINED_LISTING) == {
        "k": {0x0: ("/src/k.cu", 9), 0x10: ("/src/k.cu", 21), 0x20: ("/src/k.cu", 21)}
    }


def test_opcodes_keep_shared_atomics_for_their_counting_rule():
    listing = ".text.k:\n        /*0040*/                   ATOMS.CAS RZ, [R2], R4, R5 ;\n"
    assert line_info.opcodes(listing) == {"k": {0x40: "ATOMS.CAS"}}


def test_load_widths_name_the_bytes_that_each_load_moves():
    listing = (
        ".text.k:\n"
        "        /*0010*/                   LDS.128 R4, [R1] ;\n"
        "        /*0020*/                   LDS.S8 R4, [R1] ;\n"
        "        /*0030*/              @!P0 LDG.E.64.CONSTANT R2, desc[UR4][R2.64] ;\n"
        "        /*0040*/                   LD.E.U16 R0, desc[UR4][R4.64] ;\n"
        "        /*0050*/                   LDG.E R0, desc[UR4][R4.64] ;\n"
        "        /*0060*/                   STS.128 [R1], R4 ;\n"
        "        /*0070*/                   LDC.64 R2, c[0x0][0x210] ;\n"
        "        /*0080*/                   LDSM.16.M88.4 R4, [R0] ;\n"
        ".text.none:\n"
    )
    assert line_info.load_widths(listing) == {
        "k": {0x10: 16, 0x20: 1, 0x30: 8, 0x40: 2, 0x50: 4},
        "none": {},
    }


# The loops of shared atomicAdd on a float and a double for sm_120, as NVRTC 13.1 compiles
# them. The first loads through another register than it swaps through.
SPIN_LISTING = """
.text.k:
        /*0120*/                   IADD R4, R0, UR4 ;
.L_x_2:
        /*0130*/                   LDS R2, [R0+UR4] ;
        /*0140*/                   FADD R3, R2, 1 ;
        /*0150*/                   ATOMS.CAST.SPIN P0, [R4], R2, R3 ;
        /*0160*/              @!P0 BRA `(.L_x_2) ;
        /*0170*/                   LDS.64 R4, [R3+0x10] ;
        /*0180*/                   DADD R6, R4, 1 ;
        /*0190*/                   ATOMS.CAST.SPIN.64 P0, [R3+0x10], R4, R6 ;
        /*01a0*/              @!P0 BRA `(.L_x_2) ;
"""


def test_spin_loads_pair_each_compare_and_swap_loop_with_the_load_of_its_word():
    assert line_info.spin_loads(SPIN_LISTING) == {"k": {0x150: 0x130, 0x190: 0x170}}


@pytest.mark.parametrize(
    "between",
    [
        ".L_x_3:\n",
        "        /*0144*/              @P1 BRA `(.L_x_2) ;\n",
        "        /*0144*/                   FADD R2, R2, 1 ;\n",
        "        /*0144*/                   LDS R6, [R5] ;\n",
    ],
)
def test_spin_loads_leave_out_a_loop_whose_load_may_differ_in_lanes_or_value(between):
    listing = SPIN_LISTING.replace("        /*0150*/", between + "        /*0150*/")
    assert line_info.spin_loads(listing) == {"k": {0x190: 0x170}}


def test_spin_loads_leave_out_a_guarded_compare_and_swap_and_a_load_of_another_width():
    listing = SPIN_LISTING.replace("   ATOMS.CAST.SPIN P0", "@P2 ATOMS.CAST.SPIN P0").replace(
        "LDS.64 R4", "LDS R4"
    )
    assert line_info.spin_loads(listing) == {"k": {}}


# The loop of a shared atomicAdd on a double for sm_120, as nvcc 13.2 compiles it with -O0.
UNOPTIMIZED_SPIN_LISTING = """
.text.k:
.L_x_2:
        /*0a40*/                   LDS.64 R4, [R21];
        /*0a50*/                   MOV.64 R4, R4;
        /*0a60*/                   DADD R6, R4, R22;
        /*0a70*/                   MOV.64 R6, R6;
        /*0a80*/                   ATOMS.CAST.SPIN.64 P0, [R21], R4, R6;
        /*0a90*/              @!P0 BRA `(.L_x_2);
"""


def test_spin_loads_pair_the_loop_of_an_unoptimized_kernel_that_moves_its_word_onto_itself():
    assert line_info.spin_loads(UNOPTIMIZED_SPIN_LISTING) == {"k": {0xA80: 0xA40}}


# Cut from the CUB merge sort of CCCL 3.7.0 for sm_120, with /opt/cccl for its folder.
MERGE_SORT_LISTING = (pathlib.Path(__file__).parent / "data" / "merge_sort_listing.txt").read_text()
MERGE_SORT_KERNEL = "/opt/cccl/cub/cub/device/dispatch/kernels/kernel_merge_sort.cuh"
BLOCK_MERGE_SORT = "/opt/cccl/cub/cub/block/block_merge_sort.cuh"


def test_parse_keeps_the_call_line_in_the_kernel_file_for_each_inlined_cub_store():
    (table,) = line_info.parse_line_listing(MERGE_SORT_LISTING).values()
    assert table[0x0] == (MERGE_SORT_KERNEL, 149)
    assert {table[offset] for offset in (0x11A0, 0x11B0, 0x11D0, 0x11F0)} == {
        (MERGE_SORT_KERNEL, 194)
    }


def test_origins_give_the_innermost_cub_line_of_each_inlined_instruction():
    (table,) = line_info.origins(MERGE_SORT_LISTING).values()
    assert table == {
        0x11A0: (BLOCK_MERGE_SORT, 43),
        0x11B0: (BLOCK_MERGE_SORT, 839),
        0x11C0: (BLOCK_MERGE_SORT, 46),
        0x11D0: (BLOCK_MERGE_SORT, 839),
        0x11E0: (BLOCK_MERGE_SORT, 839),
        0x11F0: (BLOCK_MERGE_SORT, 839),
    }


def test_origins_leave_out_an_instruction_whose_kept_line_is_its_innermost_one():
    origin = ("/src/h.cuh", 2)
    assert line_info.origins(INLINED_LISTING) == {"k": {0x10: origin, 0x20: origin}}
    assert line_info.origins(LISTING) == {"first": {}, "second": {}}


def test_metadata_carries_each_origin_with_its_file_and_the_text_of_its_line(tmp_path):
    kernel = tmp_path / "kernel.cu"
    kernel.write_text("a\nb\n")
    header = tmp_path / "block.cuh"
    header.write_text("x\n  y = 1;\nz\n")
    lines = {0x0: (str(kernel), 1), 0x10: (str(kernel), 2), 0x20: (str(kernel), 2)}
    inlined = {0x10: (str(header), 2), 0x20: ("/missing/warp.cuh", 7)}
    data = line_info.metadata(lines, inlined)
    assert data["origin_files"] == ["/missing/warp.cuh", str(header)]
    assert data["origins"] == {"0x10": [1, 2], "0x20": [0, 7]}
    assert data["origin_text"] == [{}, {"2": "  y = 1;"}]
    trace = Trace.from_accesses([], data)
    assert trace.origin(0x10) == (str(header), 2, "y = 1;")
    assert "origins" not in line_info.metadata(lines)


def test_metadata_reads_origin_text_only_from_absolute_paths_of_source_files(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("key = 1")
    data = line_info.metadata({0x0: ("/src/k.cu", 1)}, {0x0: (str(notes), 1)})
    assert data["origin_files"] == [str(notes)]
    assert data["origin_text"] == [{}]


# The .nv.compat section of the cutlass module that PyTorch ships for sm_120, built by a
# pre-release ptxas 12.9. It lacks attribute 9, without which nvdisasm 13 rejects a cubin.
TORCH_COMPAT = bytes.fromhex("020202000205050002030000040b08005000000000000000030e4004")
SHARED_ATOMIC = """extern "C" __global__ void count(const int* in, int* out) {
  __shared__ int bins[64];
  atomicAdd(&bins[in[threadIdx.x] & 63], 1);
  __syncthreads();
  out[threadIdx.x] = bins[threadIdx.x & 63];
}
"""


def with_section(cubin, name, data):
    """Return an ELF cubin with `data` in its section `name`, or None where the sizes differ."""
    (table,) = struct.unpack_from("<Q", cubin, 0x28)
    entry, count, names = struct.unpack_from("<HHH", cubin, 0x3A)
    headers = [struct.unpack_from("<IIQQQQIIQQ", cubin, table + i * entry) for i in range(count)]
    strings = headers[names][4]
    for header in headers:
        start = strings + header[0]
        if cubin[start : cubin.index(b"\0", start)].decode() == name:
            if header[5] != len(data):
                return None
            return cubin[: header[4]] + data + cubin[header[4] + len(data) :]
    raise AssertionError(f"no section {name}")


@pytest.mark.skipif(
    TOOLS.nvrtc is None or TOOLS.nvdisasm is None, reason="NVRTC and nvdisasm are needed"
)
def test_module_listing_reads_the_code_of_each_kernel_of_a_cubin_that_nvdisasm_rejects(tmp_path):
    assert TOOLS.nvrtc is not None and TOOLS.nvdisasm is not None
    program = nvrtc.compile_cuda(
        SHARED_ATOMIC, "count.cu", ["--gpu-architecture=sm_120"], TOOLS.nvrtc
    )
    assert program.cubin is not None
    readable = tmp_path / "readable.cubin"
    readable.write_bytes(program.cubin)
    changed = with_section(program.cubin, ".nv.compat", TORCH_COMPAT)
    if changed is None:
        pytest.skip("the .nv.compat section of this NVRTC has another size")
    rejected = tmp_path / "rejected.cubin"
    rejected.write_bytes(changed)
    refused = subprocess.run(
        [str(TOOLS.nvdisasm), str(rejected)], capture_output=True, text=True, check=False
    )
    if "invalid compatibility section" not in refused.stderr:
        pytest.skip("this nvdisasm reads the module")
    expected = line_info.opcodes(line_info.module_listing(TOOLS.disassemblers, readable))
    assert "ATOMS" in next(iter(expected["count"].values()))
    for kernels in ((), {"count"}):
        listing = line_info.module_listing(TOOLS.disassemblers, rejected, kernels)
        assert line_info.opcodes(listing) == expected
        assert line_info.parse_line_listing(listing) == {"count": {}}
