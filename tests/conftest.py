import contextlib
import dataclasses
import json
import pathlib
import re
import threading
import time
import types

import numpy as np
import pytest

from lanescope import demos
from lanescope.cuda.driver import Driver, DriverError
from lanescope.fixes import layouts
from lanescope.gui import server as gui
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace

RTX_5070_DEVICE = json.loads(
    (pathlib.Path(__file__).parent / "data" / "rtx5070_launch_limits.json").read_text()
)["device"]
# A block of 256 threads with this much static shared memory fills an RTX 5070 with 6 blocks
# per SM, and a pad of 128 bytes leaves room for 5.
CROWDED_STATIC_BYTES = 16_000


def has_gpu() -> bool:
    """Return whether the driver of a GPU answers."""
    try:
        Driver().close()
    except DriverError:
        return False
    return True


class StandInMetric:
    """An instanced metric of an Nsight Compute report, with its value per correlation ID."""

    def __init__(self, instances):
        self.ids, self.values = list(instances), list(instances.values())

    def has_correlation_ids(self):
        return True

    def correlation_ids(self):
        return types.SimpleNamespace(as_uint64=lambda index: self.ids[index])

    def num_instances(self):
        return len(self.ids)

    def as_double(self, index):
        return float(self.values[index])

    def as_uint64(self, index):
        return int(self.values[index])


@contextlib.contextmanager
def served(paths, host="127.0.0.1", allowed_hosts=()):
    """Run a GUI server for the given paths on a free port until the block ends."""
    server = gui.GuiServer((host, 0), gui.Library(list(paths)), allowed_hosts)
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def vector_filled_transpose():
    """Return a tile that 16-byte stores fill by rows and 4-byte loads read by columns."""
    accesses = []
    for warp in range(8):
        lanes = tuple(4 * ((4 * warp + lane // 8) * 32 + lane % 8 * 4) for lane in range(32))
        accesses.append(Access(0x10, Space.SHARED, Kind.STORE, 16, lanes, 0, warp))
    for column in range(32):
        lanes = tuple(4 * (lane * 32 + column) for lane in range(32))
        accesses.append(Access(0x20, Space.SHARED, Kind.LOAD, 4, lanes, 0, column))
    opcodes = {"0x10": "STS.128", "0x20": "LDS"}
    return Trace.from_accesses(accesses, {"arch": "sm_89", "opcodes": opcodes})


def padded_transpose():
    """Return the transpose with each row of its tile padded by one float, free of conflicts."""
    trace = demos.transpose_trace()
    return layouts.apply_layout_change(trace, layouts.infer_buffer(trace), layouts.Padding(128, 4))


def lane_exchange(gate_qubits, qubit_mask):
    """Return one warp of ApplyGateL_Kernel of qsim that exchanges amplitudes between lanes.

    The array is float rs0[32][gsize + 1]. The tables qis and tis spread the entry of the gate
    and the lane over the bits of an index that the mask of the gate qubits divides, as
    GetIndicesL does. Lane m fills row m, and the entries go back and forth as rs0[m][n].
    """
    size = 1 << gate_qubits

    def spread(value, mask):
        found = 0
        for bit in range(5 + gate_qubits):
            if mask >> bit & 1:
                found |= (value & 1) << bit
                value >>= 1
        return found

    def access(pc, kind, places):
        lanes = tuple(0x600 + 4 * (place % 32 * (size + 1) + place // 32) for place in places)
        return Access(pc, Space.SHARED, kind, 4, lanes)

    tis = [spread(lane, 32 * size - 1 - qubit_mask) for lane in range(32)]
    own = [[32 * k + lane for lane in range(32)] for k in range(size)]
    exchanged = [[place | spread(k, qubit_mask) for place in tis] for k in range(size)]
    return Trace.from_accesses(
        [
            *(access(0x10, Kind.STORE, places) for places in own),
            *(access(0x20, Kind.LOAD, places) for places in exchanged),
            *(access(0x30, Kind.STORE, places) for places in exchanged),
            *(access(0x40, Kind.LOAD, places) for places in own),
        ],
        {"arch": "sm_120", "opcodes": {}, "listing": True},
    )


@pytest.fixture
def coarse_bin_mask():
    """Return the bin mask of the RasterizeCoarse kernel of PyTorch3D in two blocks.

    Two loops of bitmask.cuh:29 clear its 4,096 words in storage order, one once and one before
    each of four chunks, and each lane reads the 16 words of one of its 256 bins.
    """
    start, words = 0x400, 16
    accesses = []
    for block in range(2):
        for pc in (0x930, *[0x1110] * 4):
            for first in range(0, 256 * words, 32):
                lanes = tuple(start + 4 * (first + lane) for lane in range(32))
                warp = first // 32 % 16
                accesses.append(Access(pc, Space.SHARED, Kind.STORE, 4, lanes, block, warp))
        for warp in range(8):
            for word in range(words):
                lanes = tuple(start + 4 * ((32 * warp + lane) * words + word) for lane in range(32))
                accesses.append(Access(0x5920, Space.SHARED, Kind.LOAD, 4, lanes, block, warp))
    metadata = {
        "arch": "sm_120",
        "listing": True,
        "lines": {"0x930": 110, "0x1110": 121, "0x5920": 208},
        "origins": {"0x930": [0, 29], "0x1110": [0, 29], "0x5920": [0, 62]},
        "origin_files": ["/src/rasterize_coarse/bitmask.cuh"],
        "origin_text": [{"29": "      data[i] = 0;", "62": "int bit_idx = _get_bit_idx(d);"}],
    }
    return Trace.from_accesses(accesses, metadata)


@pytest.fixture
def vector_row_sums():
    """Return rows of 64 floats that 4-byte stores fill and that 16-byte loads read in turn.

    Each lane reads one row, which a swizzle of 16-byte chunks and a padding both free of
    conflicts.
    """
    accesses = []
    for warp in range(64):
        lanes = tuple(4 * (32 * warp + lane) for lane in range(32))
        accesses.append(Access(0x10, Space.SHARED, Kind.STORE, 4, lanes, 0, warp))
    for chunk in range(16):
        lanes = tuple(256 * lane + 16 * chunk for lane in range(32))
        accesses.append(Access(0x20, Space.SHARED, Kind.LOAD, 16, lanes, 0, chunk))
    opcodes = {"0x10": "STS", "0x20": "LDS.128"}
    return Trace.from_accesses(accesses, {"arch": "sm_120", "opcodes": opcodes})


def copy_above_a_tile(rows=36, tile=1024):
    """Return a tile of floats read by columns, with a 16-byte cp.async into the array above."""
    accesses = []
    for warp in range(rows):
        lanes = tuple(tile + 128 * warp + 4 * lane for lane in range(WARP_SIZE))
        accesses.append(Access(0x100, Space.SHARED, Kind.STORE, 4, lanes, warp=warp))
    for warp in range(WARP_SIZE):
        lanes = tuple(tile + 4 * warp + 128 * lane for lane in range(WARP_SIZE))
        accesses.append(Access(0x110, Space.SHARED, Kind.LOAD, 4, lanes, warp=warp))
    above = tile + rows * 128
    for warp in range(4):
        sources = tuple(0x7F0000000000 + 512 * warp + 16 * lane for lane in range(WARP_SIZE))
        targets = tuple(above + 512 * warp + 16 * lane for lane in range(WARP_SIZE))
        accesses.append(Access(0x200, Space.GLOBAL, Kind.LOAD, 16, sources, warp=warp))
        accesses.append(Access(0x200, Space.SHARED, Kind.STORE, 16, targets, warp=warp))
    metadata = {"arch": "sm_120", "opcodes": {"0x200": "LDGSTS.E.BYPASS.128"}}
    return Trace.from_accesses(accesses, metadata)


@pytest.fixture
def tile_with_a_copy_above():
    """Return the function that builds a tile read by columns with a copy into the array above."""
    return copy_above_a_tile


@pytest.fixture
def byte_transpose():
    """Return a tile of 32 rows of 33 bytes at 0x400 that byte stores fill and byte loads read.

    The stores fill the rows and the loads read the columns, as a transpose of int8 values
    does, and no access touches the pad byte at the end of the tile.
    """
    accesses = []
    for row in range(32):
        lanes = tuple(0x400 + 33 * row + lane for lane in range(32))
        accesses.append(Access(0x10, Space.SHARED, Kind.STORE, 1, lanes, 0, row % 8))
    for column in range(32):
        lanes = tuple(0x400 + 33 * lane + column for lane in range(32))
        accesses.append(Access(0x20, Space.SHARED, Kind.LOAD, 1, lanes, 0, column % 8))
    return Trace.from_accesses(accesses, {"arch": "sm_89"})


@pytest.fixture
def inlined_transpose():
    """Return the transpose with its conflicted load inlined from line 3 of a header."""
    trace = demos.transpose_trace()
    origins = {
        "origin_files": ["/src/include/tile_copy.cuh"],
        "origins": {"0x120": [0, 3]},
        "origin_text": [{"3": "    return tile[c][r];"}],
    }
    return dataclasses.replace(trace, metadata=trace.metadata | origins)


@pytest.fixture(scope="session")
def serve():
    """Return the context manager that runs a GUI server for a list of paths."""
    return served


@pytest.fixture(scope="session")
def cleared_transpose():
    """Return the transpose after one loop that clears its tile and 100 floats after it.

    The fix search keeps the tile apart from the array, since the grown range removes less.
    """
    cleared = [
        Access(
            0x60,
            Space.SHARED,
            Kind.STORE,
            4,
            tuple(
                4 * (32 * step + lane) if 32 * step + lane < 1124 else None for lane in range(32)
            ),
        )
        for step in range(36)
    ]
    transpose = demos.transpose_trace()
    accesses = [*cleared, *(transpose.access(row) for row in range(len(transpose)))]
    return Trace.from_accesses(accesses, transpose.metadata)


@pytest.fixture(scope="session")
def gui_folder(tmp_path_factory, cleared_transpose):
    """Return a folder of traces for the page: the transpose, wide and byte loads, and more."""
    folder = tmp_path_factory.mktemp("browser")
    demos.transpose_trace().save(folder / "transpose.npz")
    cleared_transpose.save(folder / "cleared.npz")
    columns = [
        Access(0x30, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane + column for lane in range(32)))
        for column in range(0, 128, 4)
    ]
    Trace.from_accesses(columns, {"kernel": "column_sums"}).save(folder / "columns.npz")
    wide = Access(0x40, Space.SHARED, Kind.LOAD, 16, tuple(64 * lane for lane in range(32)))
    Trace.from_accesses([wide], {"kernel": "wide"}).save(folder / "wide.npz")
    byte = Access(0x40, Space.SHARED, Kind.LOAD, 1, tuple(0x40 + lane for lane in range(32)))
    Trace.from_accesses([byte], {"kernel": "bytes"}).save(folder / "bytes.npz")
    record = folder / "check" / "record"
    record.mkdir(parents=True)
    demos.transpose_trace(tiles_per_side=1).save(record / "trace-0.npz")
    rows = [
        {"launch": 0, "offset": 0x120, "quantity": "shared_wavefronts", "nsight": 1024.0},
        {"launch": 0, "offset": 0xA0, "quantity": "global_sectors", "nsight": 100.0},
        {"launch": 0, "offset": 0xB0, "quantity": "shared_wavefronts", "nsight": None},
    ]
    for row in rows:
        row |= {"kernel": "transpose", "sass": "?"}
    (folder / "check" / "validation.json").write_text(json.dumps({"rows": rows}))
    Trace.from_accesses([], {"kernel": "atomics_only"}).save(folder / "empty.npz")
    column = Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(32)))
    strided = Access(
        0x20, Space.GLOBAL, Kind.LOAD, 4, tuple(4096 + 128 * lane for lane in range(32))
    )
    source = {"source": ["x = tile[i][j] + in[k];"], "lines": {"0x10": 1, "0x20": 1}}
    Trace.from_accesses([column, strided], {"kernel": "mixed"} | source).save(folder / "mixed.npz")
    (folder / "broken.npz").write_bytes(b"not a trace")
    return folder


@pytest.fixture(scope="session")
def page_modules():
    """Return the names of the script modules that the page loads, app.js and its imports."""
    found = []
    pending = ["app.js"]
    while pending:
        name = pending.pop()
        if name not in found:
            found.append(name)
            text = (gui.STATIC / name).read_text()
            pending.extend(re.findall(r'^import [^;]*? from "\./([\w-]+\.js)";', text, re.M))
    return sorted(found)


@pytest.fixture(scope="session")
def url(gui_folder):
    """Return the address of a GUI server for the folder of the page tests."""
    with served([gui_folder]) as server:
        yield f"http://localhost:{server.server_address[1]}/"


@pytest.fixture(scope="module")
def browser():
    """Return a headless Chromium, or skip when Playwright or its browser is missing.

    Playwright keeps an event loop running while it is open, which would break the
    asyncio tests of later modules, so each module of page tests opens its own.
    """
    driver = pytest.importorskip("playwright.sync_api")
    with driver.sync_playwright() as playwright:
        try:
            instance = playwright.chromium.launch()
        except driver.Error as error:
            pytest.skip(f"no browser for Playwright ({error.message.splitlines()[0]})")
        yield instance
        instance.close()


@pytest.fixture
def page(browser, url):
    """Return the page on the transpose, and fail the test on any error of its scripts."""
    context = browser.new_context(viewport={"width": 1600, "height": 1000})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    # The browser logs each answer of 400 or more, which some tests ask for on purpose.
    page.on(
        "console",
        lambda message: (
            message.type == "error"
            and not message.text.startswith("Failed to load resource")
            and errors.append(message.text)
        ),
    )
    page.goto(f"{url}#trace=0/transpose.npz")
    page.wait_for_selector("figure.grid svg")
    yield page
    context.close()
    assert errors == []


@pytest.fixture
def held():
    """Return a function that makes a server function wait until the test calls its release."""
    releases = []

    def wrap(function):
        released = threading.Event()
        releases.append(released.set)

        def call(*args, **kwargs):
            released.wait(30)
            return function(*args, **kwargs)

        call.release = released.set
        return call

    yield wrap
    for release in releases:
        release()


@pytest.fixture
def slow():
    """Return a function that wraps a server function to answer only after a delay."""

    def wrap(function, seconds):
        def call(*args, **kwargs):
            time.sleep(seconds)
            return function(*args, **kwargs)

        return call

    return wrap


def on_rtx_5070(trace, static_shared_bytes, block=(32, 8, 1)):
    """Return the trace with the block size, the shared memory, and the limits of an RTX 5070."""
    launch = {
        "arch": "sm_120",
        "block": list(block),
        "static_shared_bytes": static_shared_bytes,
        "max_dynamic_shared_bytes": 0,
        "compiled_registers": 32,
        "device": RTX_5070_DEVICE,
    }
    return dataclasses.replace(trace, metadata=trace.metadata | launch)


@pytest.fixture(scope="session")
def rtx_5070_launch():
    """Return the function that gives a trace the launch facts of a recording on an RTX 5070."""
    return on_rtx_5070


@pytest.fixture(scope="session")
def crowded_transpose():
    """Return the transpose with the launch facts of an RTX 5070 and 16,000 bytes per block.

    Its padding lowers the blocks per SM from 6 to 5, and its swizzle keeps them.
    """
    return on_rtx_5070(demos.transpose_trace(), CROWDED_STATIC_BYTES)


@pytest.fixture(scope="session")
def zero_fill_copy():
    """Return a 16-byte cp.async on an RTX 5070 whose lane 0 fills zeros, with conflicts.

    Its count rests on the address that LaneScope infers for the zero lane.
    """
    lanes = range(32)
    reads = (None, *(4096 + 16 * lane for lane in lanes if lane))
    accesses = [
        Access(0x40, Space.GLOBAL, Kind.LOAD, 16, reads),
        Access(0x40, Space.SHARED, Kind.STORE, 16, tuple(256 * lane for lane in lanes)),
    ]
    metadata = {"kernel": "copy", "arch": "sm_120", "opcodes": {"0x40": "LDGSTS.E.BYPASS.128"}}
    return Trace.from_accesses(accesses, metadata)


@pytest.fixture(scope="session")
def unlisted_transpose():
    """Return the transpose as a recorder that could not read its instruction listing saves it."""
    trace = demos.transpose_trace()
    return dataclasses.replace(trace, metadata=trace.metadata | {"listing": False})


def write_kernel_times(folder, kernel, block=(32, 8, 1), static=CROWDED_STATIC_BYTES, dynamic=0):
    """Write kernel-times.json for one kernel of one round with one launch configuration."""
    resources = {
        "block": list(block),
        "static_shared_bytes": static,
        "dynamic_shared_bytes": dynamic,
        "registers": 32,
        "launches": 1,
    }
    times = {
        "launches": [1],
        "nanoseconds": [1_000],
        "shortest": 1_000,
        "longest": 1_000,
        "launch_resources": [resources],
    }
    written = {"format": 1, "rounds": 1, "kernels": {kernel: times}}
    (folder / "kernel-times.json").write_text(json.dumps(written))


@pytest.fixture(scope="session")
def timed():
    """Return the function that writes the kernel times of one kernel into a folder."""
    return write_kernel_times


def value_driven_reads(seed=1, stride_a=256, stride_b=64, spread=16):
    """Return a fixed column read and a load whose lanes add an input value to a row stride.

    pc 0x100 reads a column of rows of `stride_a` bytes. pc 0x110 reads rows of `stride_b`
    bytes, each lane a few words into its row by a random value.
    """
    rng = np.random.default_rng(seed)
    start = 1024
    column = [
        Access(0x100, Space.SHARED, Kind.LOAD, 4, tuple(start + 4 * warp + stride_a * lane
               for lane in range(32)), warp=warp)
        for warp in range(32)
    ]  # fmt: skip
    gather = [
        Access(0x110, Space.SHARED, Kind.LOAD, 4, tuple(start + stride_b * lane
               + 4 * int(rng.integers(0, spread)) for lane in range(32)), warp // 8, warp % 8)
        for warp in range(64)
    ]  # fmt: skip
    return Trace.from_accesses(column + gather, {"arch": "sm_120"})


@pytest.fixture(scope="session")
def value_driven():
    """Return the function that builds a fixed read and a read that follows input values."""
    return value_driven_reads


@pytest.fixture(scope="session")
def tree_reads():
    """Return the reads of a tree walk: each lane reads one feature of its own 128-byte row.

    At the first three levels every lane of every block reads the same feature, which puts
    all 32 lanes in one bank. At the five levels below, each lane reads a random feature.
    16 blocks store their rows at pc 0x60 and walk the tree at pc 0x100.
    """
    rng = np.random.default_rng(3)
    rows = []
    for cta in range(16):
        rows += [
            Access(0x60, Space.SHARED, Kind.STORE, 4,
                   tuple(128 * row + 4 * lane for lane in range(32)), cta)
            for row in range(32)
        ]  # fmt: skip
        for level in range(8):
            features = [(5, 9, 17)[level]] * 32 if level < 3 else rng.integers(0, 32, 32)
            lanes = tuple(128 * lane + 4 * int(feature) for lane, feature in enumerate(features))
            rows.append(Access(0x100, Space.SHARED, Kind.LOAD, 4, lanes, cta))
    return Trace.from_accesses(rows, {"kernel": "walk_trees", "arch": "sm_120"})
