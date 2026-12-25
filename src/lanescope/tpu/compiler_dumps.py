import dataclasses
import pathlib
import re

BUNDLE = re.compile(r"^\s*0x[0-9a-f]+\s*:")
LOCATION = re.compile(r'loc\("([^"]+)":(\d+)')
OPCODE = re.compile(r"=\s*([a-z][a-z0-9_]*)")
STATIC_ESTIMATE = re.compile(r'hlo_op_name: "([^"]+)"\s+estimated_cycles: (\d+)')
VMEM_ALLOCATION = re.compile(
    r"\[shape = '([^']+)', space=vmem, size = (0x[0-9a-f]+)[^\]]*?tag = '([^']*)'"
)
WINDOW = re.compile(
    r"(input|output) window allocation for operator (?:input|output) (\d+)\."
    r" The window shape is ([a-z0-9]+\[[0-9,]*\])"
)
VECTOR_REGISTERS = re.compile(r"Register pressure for vregs is (\d+)")
KINDS = (
    "original",
    "register-pressure",
    "final_hlo-static-per-bundle-utilization",
    "final_bundles",
)
# libtpu 0.0.55 names a file <id>-<stage>-<kernel>-<kind>.txt,
# and 0.0.53 <id>-<kernel>-<stage>-<kind>.txt.
DUMP_FILES = (
    re.compile(rf"^\d+-(?P<stage>\d+)-(?P<name>.+)-(?P<kind>{'|'.join(KINDS)})\.txt$"),
    re.compile(r"^\d+-(?P<name>.+?)-(?P<stage>\d+)-(?P<kind>.+)\.txt$"),
)
ELEMENT_BYTES = {
    "pred": 1, "s8": 1, "u8": 1, "f8e4m3fn": 1, "f8e5m2": 1, "bf16": 2, "f16": 2, "s16": 2,
    "u16": 2, "f32": 4, "s32": 4, "u32": 4, "f64": 8, "s64": 8, "u64": 8,
}  # fmt: skip


@dataclasses.dataclass
class VmemBuffer:
    """One buffer that the TPU compiler places in VMEM for a kernel."""

    role: str
    shape: str
    size: int

    @property
    def copies(self) -> int | None:
        """Return how many blocks of its shape the buffer holds, such as 2 for double buffering."""
        found = re.fullmatch(r"([a-z0-9]+)\[([0-9,]*)\]", self.shape)
        if not found or found.group(1) not in ELEMENT_BYTES:
            return None
        block = ELEMENT_BYTES[found.group(1)]
        for extent in filter(None, found.group(2).split(",")):
            block *= int(extent)
        return self.size // block if block and self.size % block == 0 else None


@dataclasses.dataclass
class SourceLine:
    """The instructions of a compiled kernel that come from one line of its Python source."""

    path: str
    line: int
    instructions: int = 0
    bundles: int = 0
    opcodes: dict[str, int] = dataclasses.field(default_factory=dict)
    text: str = ""


@dataclasses.dataclass
class KernelDump:
    """What the TPU compiler reports for one kernel of a compiled program."""

    name: str
    cycles: int | None = None
    bundles: int = 0
    units: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    spill_stores: int = 0
    fills: int = 0
    vector_registers: int | None = None
    vmem: list[VmemBuffer] = dataclasses.field(default_factory=list)
    lines: list[SourceLine] = dataclasses.field(default_factory=list)
    unplaced_instructions: int = 0

    @property
    def vmem_bytes(self) -> int:
        """Return the bytes of every VMEM buffer of the kernel."""
        return sum(buffer.size for buffer in self.vmem)


def read_dump(folder: pathlib.Path) -> list[KernelDump]:
    """Read the kernels of the static estimate of a dump folder, with their compiler files."""
    cycles: dict[str, int] = {}
    for path in sorted((folder / "static").glob("*.textproto")):
        for name, count in STATIC_ESTIMATE.findall(path.read_text(errors="replace")):
            cycles[name] = cycles.get(name, 0) + int(count)
    files = _kernel_files(folder / "jf")
    kernels = []
    for name, count in cycles.items():
        kernel = KernelDump(name, count)
        found = files.get(name, {})
        if "final_hlo-static-per-bundle-utilization" in found:
            text = found["final_hlo-static-per-bundle-utilization"].read_text(errors="replace")
            kernel.bundles, kernel.units = unit_use(text)
            kernel.fills = kernel.units.get("VLOAD:FILL", (0, 0))[0]
            kernel.spill_stores = kernel.units.get("VSTORE:SPILL", (0, 0))[0]
        if "register-pressure" in found:
            text = found["register-pressure"].read_text(errors="replace")
            kernel.vector_registers = vector_registers(text)
        if "original" in found:
            kernel.vmem = vmem_buffers(found["original"].read_text(errors="replace"))
        if "final_bundles" in found:
            text = found["final_bundles"].read_text(errors="replace")
            kernel.lines, kernel.unplaced_instructions = source_lines(text)
        kernels.append(kernel)
    return kernels


def unit_use(text: str) -> tuple[int, dict[str, tuple[int, int]]]:
    """Return the bundles and, for each unit, the slots in use and the slots of all bundles."""
    lines = text.splitlines()
    if len(lines) < 4:
        return 0, {}
    names = [name.strip() for name in lines[1].split(",")]
    capacities = [int(value) for value in lines[2].split()]
    rows = [[int(value) for value in line.split()] for line in lines[4:] if line.strip()]
    units = {
        name: (sum(row[column] for row in rows), capacity * len(rows))
        for column, (name, capacity) in enumerate(zip(names, capacities, strict=True))
    }
    return len(rows), units


def vector_registers(text: str) -> int | None:
    """Return the peak count of live vector registers of a register pressure file."""
    found = VECTOR_REGISTERS.search(text)
    return int(found.group(1)) if found else None


def vmem_buffers(text: str) -> list[VmemBuffer]:
    """Return the VMEM buffers that the allocation lines of an LLO listing declare."""
    buffers = []
    for shape, size, tag in VMEM_ALLOCATION.findall(text):
        window = WINDOW.search(tag)
        if window:
            role, shape = f"{window.group(1)} {window.group(2)}", window.group(3)
        elif tag == "scratch operand":
            role = "scratch"
        elif tag == "internal scratch":
            role, shape = "internal scratch", ""
        else:
            role = tag
        buffers.append(VmemBuffer(role, re.sub(r"\{.*", "", shape), int(size, 16)))
    return buffers


def source_lines(text: str) -> tuple[list[SourceLine], int]:
    """Count the instructions and bundles of each source line in a listing of final bundles.

    Returns the lines, busiest first, and the count of instructions without a source line.
    """
    lines: dict[tuple[str, int], SourceLine] = {}
    unplaced = 0
    for row in text.splitlines():
        if not BUNDLE.match(row):
            continue
        seen = set()
        for instruction in row.split(";;"):
            place = LOCATION.search(instruction)
            if not place:
                unplaced += bool(OPCODE.search(instruction))
                continue
            key = (place.group(1), int(place.group(2)))
            line = lines.setdefault(key, SourceLine(*key))
            line.instructions += 1
            opcode = OPCODE.search(instruction)
            if opcode:
                line.opcodes[opcode.group(1)] = line.opcodes.get(opcode.group(1), 0) + 1
            if key not in seen:
                seen.add(key)
                line.bundles += 1
    ranked = sorted(lines.values(), key=lambda s: (-s.bundles, -s.instructions, s.path, s.line))
    return ranked, unplaced


def add_source_text(kernels: list[KernelDump]) -> None:
    """Fill in the text of each source line, which stays empty where its file cannot be read."""
    files: dict[str, list[str]] = {}
    for line in (line for kernel in kernels for line in kernel.lines):
        if line.path not in files:
            try:
                files[line.path] = pathlib.Path(line.path).read_text(errors="replace").splitlines()
            except OSError:
                files[line.path] = []
        if 0 < line.line <= len(files[line.path]):
            line.text = files[line.path][line.line - 1].strip()


def _kernel_files(folder: pathlib.Path) -> dict[str, dict[str, pathlib.Path]]:
    files: dict[str, dict[str, tuple[int, pathlib.Path]]] = {}
    for path in sorted(folder.glob("*.txt")) if folder.is_dir() else []:
        found = next(filter(None, (pattern.match(path.name) for pattern in DUMP_FILES)), None)
        if not found:
            continue
        name, stage, kind = found["name"], int(found["stage"]), found["kind"]
        known = files.setdefault(name, {})
        if kind not in known or stage > known[kind][0]:
            known[kind] = (stage, path)
    return {
        name: {kind: path for kind, (_, path) in kinds.items()} for name, kinds in files.items()
    }
