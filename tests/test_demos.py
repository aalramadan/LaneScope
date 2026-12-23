import numpy as np
import pytest

from lanescope import demos, trace_reports
from lanescope.fixes import layouts
from lanescope.model.counters import count_instructions
from lanescope.trace import Kind, Space


def test_transpose_trace_has_four_instructions_of_128_accesses():
    trace = demos.transpose_trace(tiles_per_side=2)
    pcs, counts = np.unique(trace.pc, return_counts=True)
    assert pcs.tolist() == sorted(demos.TRANSPOSE_LINES)
    assert counts.tolist() == [128] * 4


def test_shared_accesses_stay_inside_the_tile():
    trace = demos.transpose_trace()
    shared = trace.addr[trace.space == Space.SHARED]
    assert shared.max() < demos.TILE * demos.TILE * demos.FLOAT_BYTES


def test_each_pc_maps_to_its_source_line():
    trace = demos.transpose_trace()
    source = trace.source_line(demos.PC_LOAD_TILE)
    assert source is not None
    line, text = source
    assert line == 10
    assert text.startswith("out[(y + j) * n + x] = tile[threadIdx.x]")


def test_warp_access_reads_one_address_per_lane():
    access = demos.warp_access(0x10, Space.SHARED, demos.Kind.LOAD, 4, lambda lane: 4 * lane)
    assert access.addresses[:3] == (0, 4, 8)
    assert len(access.addresses) == 32


def test_row_sums_reads_put_each_quarter_warp_into_four_banks():
    trace = demos.row_sums_trace(blocks=1)
    row = next(
        index
        for index in range(len(trace))
        if trace.space[index] == Space.SHARED and trace.kind[index] == Kind.LOAD
    )
    data = trace_reports.access(trace, row)
    assert [phase["wavefronts"] for phase in data["phases"]] == [8, 8, 8, 8]
    assert (data["achieved"], data["ideal"]) == (32, 4)


def test_row_sums_tile_needs_one_vector_of_padding_per_row():
    trace = demos.row_sums_trace(blocks=1)
    buffer = layouts.Buffer(0, 32 * demos.ROW_BYTES)
    data = trace_reports.whatif(trace, buffer, layouts.Padding(demos.ROW_BYTES, demos.VECTOR_BYTES))
    assert all(item["after"]["excessive"] == 0 for item in data["instructions"])


def test_column_sums_reads_take_one_sector_per_lane():
    trace = demos.column_sums_trace(blocks=1)
    data = trace_reports.access(trace, 0)
    assert (data["achieved"], data["lines"], data["ideal"]) == (32, 32, 4)


def test_demo_traces_name_their_files_and_kernels():
    traces = demos.demo_traces()
    assert {name: trace.metadata["kernel"] for name, trace in traces.items()} == {
        "1_transpose.npz": "transpose",
        "2_row_sums.npz": "row_sums",
        "3_column_sums.npz": "column_sums",
        "4_matmul_tile.npz": "matmul_tile",
        "5_histogram.npz": "histogram",
    }


def test_matmul_tile_ldmatrix_puts_the_eight_rows_of_each_matrix_on_one_bank():
    trace = demos.matmul_tile_trace()
    (read,) = [counter for counter in count_instructions(trace) if counter.pc == demos.PC_READ_TILE]
    assert (read.achieved, read.ideal) == (32 * read.requests, 4 * read.requests)


def test_matmul_tile_needs_the_swizzle_that_cute_uses_for_128_byte_rows():
    best = trace_reports.suggest(demos.matmul_tile_trace())["changes"][0]
    assert best["change"] == "XOR swizzle Swizzle<3,4,3> on byte offsets"
    assert best["excessive_after"] == 0


def test_matmul_tile_maps_the_copy_and_the_ldmatrix_to_their_source_lines():
    trace = demos.matmul_tile_trace()
    copy, read = (trace.source_line(pc) for pc in (demos.PC_COPY_TILE, demos.PC_READ_TILE))
    assert copy is not None and copy[1].startswith("cp_async_16(&tile")
    assert read is not None and read[1].startswith("ldmatrix_x4(fragment[k]")


def test_the_llama_cpp_recordings_show_the_conflicts_that_the_fix_removes():
    traces = demos.recorded_traces()
    before = trace_reports.overview(traces["6_llama_cpp_indexer.npz"])["totals"]["wavefronts"]
    after = trace_reports.overview(traces["7_llama_cpp_indexer_fixed.npz"])["totals"]["wavefronts"]
    assert (before["achieved"], before["ideal"], before["excessive"]) == (2584, 1848, 736)
    assert (after["achieved"], after["ideal"], after["excessive"]) == (1752, 1752, 0)


def test_the_llama_cpp_recordings_name_the_kernel_and_the_file_of_llama_cpp():
    traces = demos.recorded_traces()
    for name in ("6_llama_cpp_indexer.npz", "7_llama_cpp_indexer_fixed.npz"):
        trace = traces[name]
        assert (
            trace.metadata["kernel"]
            == "lightning_indexer_kernel_mma<4, 32, 128, 64, GGML_TYPE_F16>"
        )
        assert trace.metadata["source_file"] == "ggml/src/ggml-cuda/lightning-indexer.cu"
        assert trace.metadata["arch"] == "sm_120"


def test_the_qk_chunk_store_of_the_llama_cpp_recording_takes_four_times_its_ideal():
    trace = demos.recorded_traces()["6_llama_cpp_indexer.npz"]
    stores = [
        counter
        for counter in count_instructions(trace)
        if counter.space == Space.SHARED and (trace.source_line(counter.pc) or (0, ""))[0] == 147
    ]
    assert stores and all(counter.achieved == 4 * counter.ideal for counter in stores)


# The text of each line with excess wavefronts at the upstream commit of each recording:
# llama.cpp 4b77dee and 5d7d4ae, which merged the fix, and nvForest 3011188 and 0d4ad9e.
# The fixed indexer has no such line and pins the lines of the stores that the fix changed.
EVALUATE_TREE = (
    "evaluate_tree<has_vector_leaves, has_categorical_nodes, has_nonlocal_categories, false>("
)
UPSTREAM_LINES = {
    "6_llama_cpp_indexer.npz": {
        109: "q_shared[0][i_head][i_embd4*4 + 1] = (half) q.y;",
        111: "q_shared[0][i_head][i_embd4*4 + 3] = (half) q.w;",
        147: "qk_chunk[head_local][kv_local] = Dqk.x[l];",
        158: "q_shared[nbuf][i_head][i_embd4*4 + 0] = (half) q_next[j].x;",
        159: "q_shared[nbuf][i_head][i_embd4*4 + 1] = (half) q_next[j].y;",
        161: "q_shared[nbuf][i_head][i_embd4*4 + 3] = (half) q_next[j].w;",
    },
    "7_llama_cpp_indexer_fixed.npz": {
        110: "ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);",
        146: "qk_chunk[head_local][kv_local] = Dqk.x[l];",
        158: "ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);",
    },
    "8_nvforest_infer.npz": {
        145: EVALUATE_TREE,
        163: "output_workspace[output_offset + output_index * num_grove] +=",
    },
    "9_nvforest_infer_fixed.npz": {152: EVALUATE_TREE},
}


@pytest.mark.parametrize("name", sorted(UPSTREAM_LINES))
def test_each_recording_shows_the_upstream_text_of_its_conflict_lines(name):
    trace = demos.recorded_traces()[name]
    pinned = UPSTREAM_LINES[name]
    conflicts = {
        trace.source_line(counter.pc)[0]
        for counter in count_instructions(trace)
        if counter.space == Space.SHARED and counter.excessive
    }
    assert conflicts <= set(pinned)
    texts = {
        line: trace.source_line(int(pc, 16))[1]
        for pc, line in trace.metadata["lines"].items()
        if line in pinned
    }
    assert texts == pinned


def test_the_nvforest_recordings_show_the_conflicts_that_the_fix_removes():
    traces = demos.recorded_traces()
    before = trace_reports.overview(traces["8_nvforest_infer.npz"])["totals"]["wavefronts"]
    after = trace_reports.overview(traces["9_nvforest_infer_fixed.npz"])["totals"]["wavefronts"]
    assert (before["achieved"], before["ideal"], before["excessive"]) == (18795, 1599, 17196)
    assert (after["achieved"], after["ideal"], after["excessive"]) == (12796, 1600, 11196)


def test_the_nvforest_recordings_name_the_kernel_and_the_files_of_nvforest_without_local_paths():
    traces = demos.recorded_traces()
    for name in ("8_nvforest_infer.npz", "9_nvforest_infer_fixed.npz"):
        metadata = traces[name].metadata
        assert metadata["kernel"].startswith("void nvforest::detail::infer_kernel<false, 32u, ")
        assert metadata["source_file"] == "cpp/include/nvforest/detail/infer_kernel/gpu.cuh"
        assert metadata["arch"] == "sm_120"
        assert "pid" not in metadata
        assert not any(path.startswith("/") for path in metadata["origin_files"])


def test_the_workspace_accesses_of_the_nvforest_recording_lose_their_conflicts_with_the_fix():
    traces = demos.recorded_traces()

    def workspace_excess(trace):
        return sum(
            counter.excessive
            for counter in count_instructions(trace)
            if counter.space == Space.SHARED and trace.origin(counter.pc) is None
        )

    assert workspace_excess(traces["8_nvforest_infer.npz"]) == 6000
    assert workspace_excess(traces["9_nvforest_infer_fixed.npz"]) == 0


def test_the_gallery_lists_the_demo_traces_before_the_recordings():
    assert list(demos.gallery_traces()) == [*demos.demo_traces(), *demos.RECORDINGS]


def test_the_histogram_demo_takes_extra_passes_that_follow_its_values():
    trace = demos.histogram_trace()
    (atomic,) = [counter for counter in count_instructions(trace) if counter.pc == demos.PC_ADD_BIN]
    assert atomic.excessive > 0
    assert atomic.levels >= 3
    same = demos.histogram_trace()
    assert np.array_equal(trace.addr, same.addr)


def test_the_histogram_demo_maps_its_bins_to_the_line_of_the_atomic():
    line = demos.histogram_trace().source_line(demos.PC_ADD_BIN)
    assert line is not None and line[1] == "atomicAdd(&bins[values[i] % 1024], 1u);"
