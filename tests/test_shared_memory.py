import pytest

from lanescope.model import shared_memory
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace

# LDS.128 lane patterns with the wavefronts that Nsight Compute reported on H100 and
# RTX 5090, from NVIDIA forum topic 374947. Each entry is an int4 index per lane.
FORUM_LDS128_CASES = [
    ([0] * 8 + [1] * 8 + [2] * 8 + [3] * 8, 2),
    (
        [
            0,
            1,
            0,
            1,
            2,
            3,
            2,
            3,
            4,
            5,
            4,
            5,
            6,
            7,
            6,
            7,
            8,
            9,
            8,
            9,
            10,
            11,
            10,
            11,
            12,
            13,
            12,
            13,
            14,
            15,
            14,
            15,
        ],
        2,
    ),
    (
        [
            0,
            1,
            0,
            1,
            2,
            3,
            2,
            2,
            4,
            5,
            4,
            5,
            6,
            7,
            6,
            7,
            0,
            1,
            0,
            1,
            2,
            3,
            2,
            3,
            4,
            5,
            4,
            5,
            6,
            7,
            6,
            7,
        ],
        4,
    ),
    ([0, 1, 2, 3] * 8, 4),
    (list(range(8)) * 4, 4),
    ([0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15] * 2, 4),
    ([0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] * 2, 8),
    (
        [
            0,
            2,
            0,
            2,
            4,
            6,
            4,
            6,
            8,
            10,
            8,
            10,
            12,
            14,
            12,
            14,
            16,
            18,
            16,
            18,
            20,
            22,
            20,
            22,
            24,
            26,
            24,
            26,
            28,
            30,
            28,
            30,
        ],
        4,
    ),
    ([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30] * 2, 8),
]


def lanes(offset_of):
    return [offset_of(lane) for lane in range(WARP_SIZE)]


def test_consecutive_words_take_one_wavefront():
    result = shared_memory.analyze(lanes(lambda lane: 4 * lane), 4)
    assert (result.wavefronts, result.ideal, result.conflicts, result.excessive) == (1, 1, 0, 0)


def test_stride_of_128_bytes_takes_32_wavefronts():
    result = shared_memory.analyze(lanes(lambda lane: 128 * lane), 4)
    assert (result.wavefronts, result.conflicts, result.excessive) == (32, 31, 31)
    assert result.phases[0].worst_bank == 0


def test_stride_of_8_bytes_is_a_two_way_conflict():
    result = shared_memory.analyze(lanes(lambda lane: 8 * lane), 4)
    assert (result.wavefronts, result.conflicts) == (2, 1)


def test_broadcast_of_one_word_takes_one_wavefront():
    result = shared_memory.analyze([256] * WARP_SIZE, 4)
    assert (result.wavefronts, result.conflicts) == (1, 0)


def test_multicast_with_distinct_banks_takes_one_wavefront():
    result = shared_memory.analyze(lanes(lambda lane: 4 * (lane // 4)), 4)
    assert result.wavefronts == 1


def test_lanes_in_one_word_share_it_for_two_byte_accesses():
    result = shared_memory.analyze(lanes(lambda lane: 2 * lane), 2)
    assert (result.wavefronts, result.ideal) == (1, 1)


def test_consecutive_64_bit_accesses_take_two_wavefronts():
    result = shared_memory.analyze(lanes(lambda lane: 8 * lane), 8)
    assert [phase.lanes for phase in result.phases] == [tuple(range(16)), tuple(range(16, 32))]
    assert (result.wavefronts, result.ideal, result.excessive) == (2, 2, 0)


def test_consecutive_128_bit_accesses_take_four_wavefronts():
    result = shared_memory.analyze(lanes(lambda lane: 16 * lane), 16)
    assert len(result.phases) == 4
    assert (result.wavefronts, result.ideal, result.excessive) == (4, 4, 0)


def test_64_bit_conflict_matches_the_nvidia_staff_example():
    result = shared_memory.analyze(lanes(lambda lane: 128 * lane), 8)
    assert (result.wavefronts, result.conflicts, result.ideal, result.excessive) == (32, 30, 2, 30)


def test_128_bit_conflict_matches_the_nvidia_staff_example():
    result = shared_memory.analyze(lanes(lambda lane: 128 * lane), 16)
    assert (result.wavefronts, result.conflicts, result.ideal) == (32, 28, 4)


@pytest.mark.parametrize(("indices", "measured"), FORUM_LDS128_CASES)
def test_128_bit_patterns_match_the_forum_measurements_on_h100(indices, measured):
    result = shared_memory.analyze([16 * index for index in indices], 16, arch="sm_90")
    assert result.wavefronts == measured


def test_rtx_4060_merges_the_paired_half_warp_of_a_128_bit_load_on_its_own():
    indices = [0, 1, 0, 1, 2, 3, 2, 2, 4, 5, 4, 5, 6, 7, 6, 7]
    indices += [0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7]
    result = shared_memory.analyze([16 * index for index in indices], 16, arch="sm_89")
    assert [len(phase.lanes) for phase in result.phases] == [8, 8, 16]
    assert (result.wavefronts, result.ideal) == (3, 3)


def test_merge_that_would_cost_a_bank_conflict_keeps_the_quarters():
    indices = [0, 2, 0, 2, 4, 6, 4, 6, 8, 10, 8, 10, 12, 14, 12, 14]
    result = shared_memory.analyze([16 * index for index in indices * 2], 16)
    assert not result.paired
    assert (len(result.phases), result.wavefronts, result.ideal) == (4, 4, 4)


def test_paired_store_keeps_its_quarters():
    addresses = [16 * (lane // 8) for lane in range(WARP_SIZE)]
    load = shared_memory.analyze(addresses, 16)
    store = shared_memory.analyze(addresses, 16, store=True)
    assert (load.wavefronts, store.wavefronts) == (2, 4)


def test_pairs_of_identical_64_bit_addresses_run_as_one_group():
    result = shared_memory.analyze(lanes(lambda lane: 8 * (lane // 2)), 8)
    assert result.paired
    assert len(result.phases) == 1
    assert (result.wavefronts, result.ideal, result.excessive) == (1, 1, 0)


def test_inactive_lanes_are_left_out():
    addresses = lanes(lambda lane: 128 * lane)
    for lane in range(1, WARP_SIZE, 2):
        addresses[lane] = None
    result = shared_memory.analyze(addresses, 4)
    assert (result.active, result.wavefronts, result.ideal) == (16, 16, 1)


def test_group_without_active_lanes_is_skipped():
    addresses = [16 * lane if lane < 8 else None for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(addresses, 16)
    assert [phase.lanes for phase in result.phases] == [tuple(range(8))]
    assert (result.wavefronts, result.ideal) == (1, 1)


def test_bank_words_list_the_distinct_words_of_each_bank():
    result = shared_memory.analyze(lanes(lambda lane: 128 * (lane % 2)), 4)
    assert result.phases[0].bank_words[0] == (0, 32)
    assert all(words == () for words in result.phases[0].bank_words[1:])


def test_wrong_lane_count_is_rejected():
    with pytest.raises(ValueError, match="32 lane addresses"):
        shared_memory.analyze([0] * 16, 4)


def test_access_without_active_lanes_is_rejected():
    with pytest.raises(ValueError, match="active lane"):
        shared_memory.analyze([None] * WARP_SIZE, 4)


def test_pairing_needs_a_full_warp_on_h100():
    addresses = [16 * (lane // 8) if lane % 8 < 2 else None for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(addresses, 16, arch="sm_90")
    assert not result.paired
    assert (len(result.phases), result.wavefronts) == (4, 4)


@pytest.mark.parametrize(
    ("arch", "paired"),
    [
        ("sm_90", False),
        ("sm_90a", False),
        ("sm_100", False),
        ("sm_103", False),
        ("sm_120", True),
        ("sm_121a", True),
        ("sm_80", True),
        ("sm_89", True),
        ("synthetic", True),
        ("", True),
    ],
)
def test_hopper_and_data_center_blackwell_pair_only_full_warps(arch, paired):
    addresses = [16 * (lane // 8) if lane % 8 < 2 else None for lane in range(WARP_SIZE)]
    assert shared_memory.analyze(addresses, 16, arch=arch).paired == paired


def test_pairing_on_the_rtx_4060_allows_inactive_lanes():
    addresses = [16 * (lane // 8) if lane % 8 < 2 else None for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(addresses, 16, arch="sm_89")
    assert result.paired
    assert (len(result.phases), result.wavefronts, result.ideal) == (2, 2, 1)


def test_one_lane_per_quarter_merges_each_half_warp():
    addresses = [16 * (lane // 8) if lane % 8 == 0 else None for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(addresses, 16)
    assert (result.wavefronts, result.ideal, result.excessive, result.conflicts) == (2, 1, 1, 0)


def test_lone_lanes_in_one_bank_keep_their_quarters():
    addresses = [128 * (lane // 8) if lane % 8 == 0 else None for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(addresses, 16)
    assert (result.wavefronts, result.ideal, result.excessive, result.conflicts) == (4, 1, 3, 0)


def test_bytes_with_a_stride_of_128_take_32_wavefronts_in_one_phase():
    result = shared_memory.analyze(lanes(lambda lane: 128 * lane), 1)
    assert (len(result.phases), result.wavefronts, result.ideal) == (1, 32, 1)


def _rows(stride: int) -> list[int]:
    return [stride * lane for lane in range(WARP_SIZE)]


@pytest.mark.parametrize(
    ("opcode", "stride", "wavefronts", "ideal"),
    [
        ("LDSM.16.M88.4", 16, 4, 4),
        ("LDSM.16.M88.4", 128, 32, 4),
        ("LDSM.16.M88.2", 64, 8, 2),
        ("LDSM.16.M88", 128, 8, 1),
    ],
)
def test_ldmatrix_counts_the_distinct_rows_on_one_bank_in_each_matrix(
    opcode, stride, wavefronts, ideal
):
    result = shared_memory.analyze(_rows(stride), 16, opcode=opcode)
    assert (result.wavefronts, result.ideal) == (wavefronts, ideal)


def test_ldmatrix_of_one_matrix_reads_only_the_rows_of_the_first_eight_lanes():
    rows = [16 * lane if lane < 8 else 128 * lane for lane in range(WARP_SIZE)]
    assert shared_memory.analyze(rows, 16, opcode="LDSM.16.M88").wavefronts == 1


def test_cp_async_writes_to_one_address_take_one_wavefront_each():
    result = shared_memory.analyze([0] * WARP_SIZE, 4, store=True, opcode="LDGSTS.E")
    assert (result.wavefronts, result.ideal) == (32, 1)


@pytest.mark.parametrize(
    ("rows", "wavefronts"),
    [
        (list(range(WARP_SIZE)), 4),
        ([lane // 8 * 8 + (lane % 8 ^ lane // 8) for lane in range(WARP_SIZE)], 4),
        ([lane + 1 for lane in range(WARP_SIZE)], 12),
        ([2 * lane for lane in range(WARP_SIZE)], 32),
        ([0] * WARP_SIZE, 1),
    ],
)
def test_16_byte_cp_async_gives_the_wavefronts_measured_on_the_rtx_4060(rows, wavefronts):
    destinations = [16 * row for row in rows]
    result = shared_memory.analyze(destinations, 16, store=True, opcode="LDGSTS.E.BYPASS.128")
    assert (result.wavefronts, result.ideal) == (wavefronts, -(-len(set(rows)) // 8))


def test_16_byte_cp_async_counts_from_the_global_addresses_of_its_lanes():
    destinations = _rows(16)
    apart = [32 * lane for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(
        destinations, 16, store=True, opcode="LDGSTS.E.BYPASS.128", sources=apart
    )
    assert result.wavefronts == 32


def test_analyze_row_reads_the_global_addresses_of_the_same_cp_async():
    pc, opcode = 0x40, "LDGSTS.E.BYPASS.128"
    apart = Access(pc, Space.GLOBAL, Kind.LOAD, 16, tuple(32 * lane for lane in range(WARP_SIZE)))
    write = Access(pc, Space.SHARED, Kind.STORE, 16, tuple(_rows(16)))
    trace = Trace.from_accesses([apart, write], metadata={"opcodes": {f"{pc:#x}": opcode}})
    assert shared_memory.analyze_row(trace, 1).wavefronts == 32


def test_analyze_row_takes_the_rule_from_the_opcode_in_the_trace():
    access = Access(0x10, Space.SHARED, Kind.LOAD, 16, tuple(_rows(128)))
    trace = Trace.from_accesses([access], metadata={"opcodes": {"0x10": "LDSM.16.M88"}})
    assert shared_memory.analyze_row(trace, 0).wavefronts == 8


def _group(rows):
    return [16 * row for row in rows] + [None] * (WARP_SIZE - len(rows))


@pytest.mark.parametrize(
    ("rows", "zeros", "wavefronts", "ideal"),
    [
        (list(range(8)), [0], 3, 2),
        (list(range(8)), [0, 1], 2, 2),
        (list(range(8)), list(range(8)), 1, 1),
        ([0] * 8, list(range(8)), 8, 1),
        ([2 * lane for lane in range(8)], list(range(8)), 2, 1),
        ([0] * 8, [0], 8, 1),
        ([0] * 8, [5], 9, 2),
    ],
)
def test_a_copy_with_zero_lanes_writes_every_lane_in_a_zero_pass_before_its_data(
    rows, zeros, wavefronts, ideal
):
    sources = [None if lane in zeros else 16 * lane for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(
        _group(rows), 16, store=True, opcode="LDGSTS.E.BYPASS.128", sources=sources
    )
    assert (result.wavefronts, result.ideal) == (wavefronts, ideal)


@pytest.mark.parametrize(
    "zeros",
    [[0], list(range(4)), list(range(8)), list(range(0, WARP_SIZE, 2))],
)
def test_a_copy_on_the_rtx_5070_writes_its_zero_lanes_with_its_data(zeros):
    # Nsight Compute counts 4 wavefronts for each of these copies on the RTX 5070.
    sources = [None if lane in zeros else 16 * lane for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(
        [16 * lane for lane in range(WARP_SIZE)],
        16,
        store=True,
        arch="sm_120",
        opcode="LDGSTS.E.BYPASS.128",
        sources=sources,
    )
    assert (result.wavefronts, result.ideal) == (4, 4)


# Global layouts of a copy in 16-byte units: contiguous, reversed within each line, lane
# pairs swapped, one line per lane, and four lines 4096 bytes apart.
COPY_LAYOUTS = {
    "contiguous": list(range(WARP_SIZE)),
    "reversed": [8 * (lane // 8) + 7 - lane % 8 for lane in range(WARP_SIZE)],
    "pairs-swapped": [lane ^ 1 for lane in range(WARP_SIZE)],
    "stride-128": [8 * lane for lane in range(WARP_SIZE)],
    "tile": [256 * (lane // 8) + lane % 8 for lane in range(WARP_SIZE)],
}


@pytest.mark.parametrize(
    ("layout", "zeros", "wavefronts"),
    [
        ("contiguous", [0], 4),
        ("contiguous", list(range(0, WARP_SIZE, 2)), 4),
        ("reversed", [0, 1, 2, 3], 4),
        ("reversed", list(range(24, 32)), 4),
        ("pairs-swapped", [0], 4),
        ("stride-128", list(range(0, WARP_SIZE, 2)), 32),
        ("tile", [lane for lane in range(WARP_SIZE) if lane % 8 >= 6], 4),
    ],
)
def test_a_copy_on_the_rtx_5070_writes_a_zero_lane_where_the_layout_of_its_data_lanes_puts_it(
    layout, zeros, wavefronts
):
    # Nsight Compute counts these wavefronts when each zero lane gets the address of the layout.
    sources = [
        None if lane in zeros else (1 << 40) + 16 * unit
        for lane, unit in enumerate(COPY_LAYOUTS[layout])
    ]
    result = shared_memory.analyze(
        [16 * lane for lane in range(WARP_SIZE)],
        16,
        store=True,
        arch="sm_120",
        opcode="LDGSTS.E.BYPASS.128",
        sources=sources,
    )
    assert (result.wavefronts, result.ideal) == (wavefronts, 4)


def test_only_the_rtx_5070_places_the_zero_lanes_of_a_bypassing_copy_by_its_data_lanes():
    sources = [None if lane == 0 else (1 << 40) + 16 * lane for lane in range(WARP_SIZE)]
    copy = {"store": True, "opcode": "LDGSTS.E.BYPASS.128", "sources": sources}
    rows = [16 * lane for lane in range(WARP_SIZE)]
    # The RTX 4060 writes every lane in a pass of zeros before the data lanes.
    assert shared_memory.analyze(rows, 16, arch="sm_89", **copy).wavefronts == 9
    assert shared_memory.analyze(rows, 16, arch="sm_120", **copy).wavefronts == 4


# The shared rows of the copies of a cuDNN convolution, in 16-byte units.
CONVOLUTION_ROWS = [0, 1, 2, 3, 4, 5, 6, 7, 81, 80, 83, 82, 85, 84, 87, 86]
CONVOLUTION_ROWS += [162, 163, 160, 161, 166, 167, 164, 165, 243, 242, 241, 240, 247, 246, 245, 244]
CONVOLUTION_LAYOUT = [8 * (lane // 4) + lane % 4 for lane in range(WARP_SIZE)]


@pytest.mark.parametrize(
    ("rows", "layout", "zeros", "wavefronts"),
    [
        (CONVOLUTION_ROWS, CONVOLUTION_LAYOUT, [], 8),
        (CONVOLUTION_ROWS, CONVOLUTION_LAYOUT, [0, 1, 2, 3], 7),
        (CONVOLUTION_ROWS, CONVOLUTION_LAYOUT, [12, 13, 14, 15], 7),
        (list(range(WARP_SIZE)), list(range(WARP_SIZE)), list(range(0, WARP_SIZE, 2)), 4),
        (list(range(WARP_SIZE)), list(range(WARP_SIZE)), list(range(8, 16)), 4),
        (
            list(range(WARP_SIZE)),
            [8 * lane for lane in range(WARP_SIZE)],
            list(range(0, WARP_SIZE, 2)),
            16,
        ),
    ],
)
def test_a_copy_through_l1_on_the_rtx_5070_writes_a_zero_lane_with_its_nearest_data_lane(
    rows, layout, zeros, wavefronts
):
    # Nsight Compute counts these wavefronts whatever global address the zero lanes get.
    sources = [None if lane in zeros else (1 << 40) + 16 * unit for lane, unit in enumerate(layout)]
    result = shared_memory.analyze(
        [16 * row for row in rows],
        16,
        store=True,
        arch="sm_120",
        opcode="LDGSTS.E.LTC128B.128",
        sources=sources,
    )
    assert (result.wavefronts, result.ideal) == (wavefronts, 4)


def test_only_the_rtx_5070_joins_the_zero_lanes_of_a_copy_through_l1_to_its_data_lanes():
    sources = [None if lane == 0 else (1 << 40) + 16 * (lane ^ 1) for lane in range(WARP_SIZE)]
    copy = {"store": True, "opcode": "LDGSTS.E.LTC128B.128", "sources": sources}
    rows = [16 * lane for lane in range(WARP_SIZE)]
    assert shared_memory.analyze(rows, 16, arch="sm_89", **copy).wavefronts == 5
    assert shared_memory.analyze(rows, 16, arch="sm_120", **copy).wavefronts == 4


def _rows_of(assignment):
    return [None if lane not in assignment else 16 * assignment[lane] for lane in range(WARP_SIZE)]


@pytest.mark.parametrize(
    ("assignment", "rtx_5070", "rtx_4060"),
    [
        ({3: 0, 7: 0, 11: 0, 15: 0, 19: 3, 23: 3, 27: 3, 31: 3}, 3, None),
        ({0: 0, 8: 0, 31: 2}, 3, 2),
        ({7: 0, 15: 0, 31: 1}, 3, 2),
        ({2: 0, 3: 0, 6: 0, 7: 0, 10: 0, 11: 0, 14: 0, 15: 0, 31: 3}, 2, None),
        (
            {4: 0, 5: 0, 8: 0, 10: 0, 12: 0, 14: 0, 24: 0, 25: 0, 27: 1, 28: 0, 30: 0, 31: 0},
            3,
            None,
        ),
        ({3: 0, 7: 0, 11: 0, 15: 0, 19: 3, 23: 3, 27: 3, 30: 3}, 2, None),
    ],
)
def test_with_lane_31_active_the_rtx_5070_merges_the_first_half_warp_only_under_one_pairing(
    assignment, rtx_5070, rtx_4060
):
    # Nsight Compute counts on the RTX 5070, and on the RTX 4060 where it was measured there.
    # Lane 31 is idle in the last pattern.
    addresses = _rows_of(assignment)
    assert shared_memory.analyze(addresses, 16, arch="sm_120").wavefronts == rtx_5070
    if rtx_4060 is not None:
        assert shared_memory.analyze(addresses, 16, arch="sm_89").wavefronts == rtx_4060


# Counts that Nsight Compute 2026.4.1.3 gives on an RTX 5070.
@pytest.mark.parametrize(
    ("active", "wavefronts"),
    [
        (range(0, WARP_SIZE, 3), 1),
        ([lane for lane in range(WARP_SIZE) if lane % 4 in (1, 2)], 1),
        ([lane for lane in range(WARP_SIZE) if lane % 3], 2),
        ([lane for lane in range(WARP_SIZE) if lane % 4], 2),
        ([lane for lane in range(WARP_SIZE) if lane != 13], 2),
        (range(WARP_SIZE), 2),
    ],
)
def test_a_16_byte_load_of_one_address_takes_a_wavefront_for_each_sixteen_lanes(active, wavefronts):
    addresses = _rows_of(dict.fromkeys(active, 1))
    assert shared_memory.analyze(addresses, 16, arch="sm_120").wavefronts == wavefronts


@pytest.mark.parametrize(
    ("addresses", "opcode", "wavefronts", "ideal"),
    [
        ([4 * lane for lane in range(WARP_SIZE)], "ATOMS.ADD", 1, 1),
        ([8 * lane for lane in range(WARP_SIZE)], "ATOMS.ADD", 2, 1),
        ([0] * WARP_SIZE, "ATOMS.ADD", 32, 1),
        ([4 * (lane // 4) for lane in range(WARP_SIZE)], "ATOMS.EXCH", 4, 1),
        ([0] * WARP_SIZE, "ATOMS.CAS", 64, 2),
        ([4 * lane for lane in range(WARP_SIZE)], "ATOMS.CAS", 2, 2),
    ],
)
def test_shared_atomics_take_a_wavefront_for_every_lane_on_one_bank(
    addresses, opcode, wavefronts, ideal
):
    result = shared_memory.analyze(addresses, 4, atomic=True, opcode=opcode)
    assert (result.wavefronts, result.ideal) == (wavefronts, ideal)


# Counts that Nsight Compute 2026.4.1.3 gives on an RTX 5070 for 128-bit atomics of one warp.
@pytest.mark.parametrize(
    ("lanes", "opcode", "wavefronts", "ideal"),
    [
        (dict.fromkeys(range(WARP_SIZE), 0), "ATOMS.EXCH.128", 32, 4),
        ({lane: lane // 4 for lane in range(WARP_SIZE)}, "ATOMS.EXCH.128", 16, 4),
        (
            {0: 0, 4: 4, 10: 10, 11: 11, 15: 15, 17: 17, 18: 18, 23: 23, 24: 24, 29: 29},
            "ATOMS.EXCH.128",
            4,
            2,
        ),
        ({0: 394, 13: 407, 15: 409, 22: 416, 31: 425}, "ATOMS.CAS.128", 8, 2),
        ({lane: lane // 4 for lane in range(WARP_SIZE)}, "ATOMS.CAS.128", 32, 8),
    ],
)
def test_128_bit_shared_atomics_serve_each_quarter_of_the_warp_apart(
    lanes, opcode, wavefronts, ideal
):
    addresses = [16 * lanes[lane] if lane in lanes else None for lane in range(WARP_SIZE)]
    result = shared_memory.analyze(addresses, 16, atomic=True, opcode=opcode)
    assert (result.wavefronts, result.ideal) == (wavefronts, ideal)


# Counts that Nsight Compute 2026.4.1.3 gives on an RTX 5070 for atomicAdd(&word, 1).
@pytest.mark.parametrize(
    ("addresses", "wavefronts"),
    [
        ([0] * WARP_SIZE, 1),
        ([4 * (lane // 4) for lane in range(WARP_SIZE)], 1),
        ([128 * (lane % 4) for lane in range(WARP_SIZE)], 4),
        ([128 * (lane // 2) for lane in range(WARP_SIZE)], 16),
        ([128 * lane for lane in range(WARP_SIZE)], 32),
    ],
)
def test_shared_increments_serve_lanes_on_one_word_together(addresses, wavefronts):
    result = shared_memory.analyze(addresses, 4, atomic=True, opcode="ATOMS.POPC.INC.32")
    assert (result.wavefronts, result.ideal) == (wavefronts, 1)


# Words of one row of the spreading loop of cuFINUFFT 2.4 for float32, replayed alone.
CUFINUFFT_SPIN_WORDS = [2790, 1910, 980, 2338, 2480, 1986, 1476, 2578, 1914, 1934, 824, 1578]
CUFINUFFT_SPIN_WORDS += [760, 1928, 2070, 1394, 2608, 2618, 1868, 810, 1190, 1752, 1970, 1674]
CUFINUFFT_SPIN_WORDS += [1018, 2336, 2756, 2102, 1458, 2716, 2702, 1718]


# Counts that Nsight Compute 2026.4.1.3 gives on an RTX 5070 for one turn of the loop of a
# shared atomicAdd on floats and doubles, in which one lane of each word succeeds per turn.
@pytest.mark.parametrize(
    ("addresses", "width", "wavefronts", "ideal"),
    [
        ([4 * lane for lane in range(WARP_SIZE)], 4, 2, 2),
        ([0] * WARP_SIZE, 4, 2, 2),
        ([0] * 3 + [None] * 29, 4, 2, 2),
        ([4 * (lane // 4) for lane in range(WARP_SIZE)], 4, 2, 2),
        ([128 * (lane % 4) for lane in range(WARP_SIZE)], 4, 8, 2),
        ([4 * word for word in CUFINUFFT_SPIN_WORDS], 4, 52, 2),
        ([8 * lane for lane in range(WARP_SIZE)], 8, 4, 4),
        ([0] * WARP_SIZE, 8, 4, 4),
        ([None] * 16 + [0] * 16, 8, 2, 2),
        ([8 * (lane // 4) if lane % 4 else None for lane in range(WARP_SIZE)], 8, 4, 4),
        ([8 * (lane // 4) if lane % 4 > 1 else None for lane in range(WARP_SIZE)], 8, 4, 2),
    ],
)
def test_spin_compare_and_swaps_take_two_passes_over_each_line_of_their_words(
    addresses, width, wavefronts, ideal
):
    opcode = "ATOMS.CAST.SPIN.64" if width == 8 else "ATOMS.CAST.SPIN"
    result = shared_memory.analyze(addresses, width, atomic=True, opcode=opcode)
    assert (result.wavefronts, result.ideal) == (wavefronts, ideal)


@pytest.mark.parametrize(
    ("rows", "sources", "wavefronts"),
    [
        ([lane + 1 for lane in range(8)], [16 * lane for lane in range(8)], 1),
        ([0] * 8, [16 * lane for lane in range(8)], 8),
        ([lane % 2 for lane in range(8)], [16 * lane for lane in range(8)], 4),
        (list(range(8)), [32 * lane for lane in range(8)], 2),
        (list(range(8)), [0] * 8, 8),
    ],
)
def test_a_16_byte_copy_through_l1_takes_a_turn_per_lane_on_a_bank_or_a_source(
    rows, sources, wavefronts
):
    destinations = _group(rows)
    reads = sources + [None] * (WARP_SIZE - len(sources))
    result = shared_memory.analyze(
        destinations, 16, store=True, opcode="LDGSTS.E.128", sources=reads
    )
    assert result.wavefronts == wavefronts


# Counts that Nsight Compute 2026.4.1.3 gives on an RTX 5070 for copies of one warp. Each lane
# copies from the first unit of its width to the second.
@pytest.mark.parametrize(
    ("width", "copies", "wavefronts"),
    [
        # A copy may take words of several global lines in one wavefront.
        (16, {0: (1, 0), 4: (9, 4), 5: (13, 5), 7: (21, 7)}, 2),
        (8, {0: (23, 4), 5: (11, 28), 6: (13, 36), 7: (15, 44)}, 2),
        (16, {7: (5, 7), 13: (13, 15), 15: (21, 23), 21: (29, 31), 25: (37, 39), 30: (41, 43)}, 5),
        # A lane that waits for its source holds back a later lane that writes to its bank.
        (4, {0: (22, 17), 1: (22, 19), 5: (24, 19)}, 3),
        (8, {1: (8, 13), 2: (8, 12), 6: (10, 12)}, 3),
        (4, {0: (19, 5), 4: (19, 5), 5: (18, 5), 8: (18, 6), 10: (18, 6), 14: (18, 6)}, 6),
    ],
)
def test_a_copy_through_l1_takes_each_lane_after_the_earlier_lanes_of_its_places(
    width, copies, wavefronts
):
    sources, rows = (
        [width * copies[lane][side] if lane in copies else None for lane in range(WARP_SIZE)]
        for side in (0, 1)
    )
    opcode = {4: "LDGSTS.E", 8: "LDGSTS.E.64", 16: "LDGSTS.E.128"}[width]
    result = shared_memory.analyze(
        rows, width, store=True, arch="sm_120", opcode=opcode, sources=sources
    )
    assert result.wavefronts == wavefronts


def test_an_inactive_lane_never_sets_the_line_of_a_lane_that_fills_zeros():
    rows = [0, 16, 32, 48] + [None] * 28
    sources = [0, 16, 32, None, 4096] + [None] * 27
    alone = sources[:4] + [None] * 28
    copy = {"store": True, "opcode": "LDGSTS.E.BYPASS.128"}
    first = shared_memory.analyze(rows, 16, **copy, sources=sources)
    second = shared_memory.analyze(rows, 16, **copy, sources=alone)
    assert first == second


def units_of(width, assignment):
    """Return the addresses of 32 lanes from a mapping of lane to unit of the width."""
    return [
        None if assignment.get(lane) is None else width * assignment[lane] for lane in range(32)
    ]


def counts_on_the_rtx_4060(width, assignment):
    result = shared_memory.analyze(units_of(width, assignment), width, arch="sm_89")
    return result.wavefronts, result.ideal


# Patterns below come from the measurements in tests/data/rtx4060_counts.json.
def test_first_half_of_a_16_byte_load_merges_past_the_slots_while_lane_31_is_idle():
    seed_3_random_36 = {0: 4, 1: 0, 2: 7, 4: 5, 8: 0, 9: 2, 10: 2, 13: 0, 15: 3}
    seed_3_random_36 |= {16: 7, 17: 5, 19: 0, 21: 2, 22: 3, 23: 0, 25: 6, 26: 7, 28: 1, 30: 4}
    assert counts_on_the_rtx_4060(16, seed_3_random_36) == (3, 3)


@pytest.mark.parametrize(
    ("first_half", "measured"),
    [({7: 0, 15: 1}, (3, 1)), ({7: 0, 15: 0}, (2, 1)), ({0: 0, 2: 0, 8: 1, 10: 1}, (2, 1))],
)
def test_lane_31_splits_a_first_half_whose_lone_lanes_read_two_rows(first_half, measured):
    assert counts_on_the_rtx_4060(16, first_half | {31: 2}) == measured


@pytest.mark.parametrize(
    ("second_half", "measured"),
    [({16: 0, 17: 1, 20: 2, 22: 3, 24: 4}, (2, 1)), ({16: 0, 18: 1, 20: 2, 22: 3, 24: 4}, (1, 1))],
)
def test_second_half_of_a_16_byte_load_merges_only_under_one_pairing(second_half, measured):
    assert counts_on_the_rtx_4060(16, second_half) == measured


def test_8_byte_load_merges_the_warp_only_under_one_pairing():
    seed_2_random_86 = {0: 3, 1: 3, 4: 1, 7: 1, 8: 1, 9: 3, 10: 1, 13: 0, 14: 1, 16: 0}
    seed_2_random_86 |= {19: 2, 20: 0, 22: 2, 25: 3, 31: 0}
    assert counts_on_the_rtx_4060(8, seed_2_random_86) == (2, 1)


def test_ideal_counts_the_bytes_up_to_the_wavefronts_of_a_load_with_a_bank_conflict():
    seed_5_random_36 = [2, 3, 2, 3, 9, 13, 9, 13, 10, 2, 10, 2, 13, 1, 13, 1]
    seed_5_random_36 += [7, 13, 7, 13, 7, 8, 7, 8, 2, 4, 2, 4, 8, 3, 8, 3]
    assert counts_on_the_rtx_4060(16, dict(enumerate(seed_5_random_36))) == (4, 4)
