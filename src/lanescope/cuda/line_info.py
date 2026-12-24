import collections
import pathlib
import re
import struct
import subprocess
import tempfile
import typing
from collections.abc import Collection, Sequence

SECTION = re.compile(r"^\.text\.(?P<name>\S+):\s*$")
LOCATION = re.compile(r'^\s*//## File "(?P<file>[^"]+)", line (?P<line>\d+)')
INSTRUCTION = re.compile(r"^\s*/\*(?P<offset>[0-9a-f]{4,})\*/")
OPCODE = re.compile(
    r"^\s*/\*(?P<offset>[0-9a-f]{4,})\*/\s+(?:@!?U?P\w+\s+)?(?P<opcode>[A-Z][\w.]*)"
)
# Instructions whose wavefronts follow rules of their own, beyond those of their width.
RULE_OPCODES = ("LDSM", "STSM", "LDGSTS", "ATOMS")
# The loads of shared memory, of a generic address, and of global memory.
LOAD_OPCODES = ("LDS", "LD", "LDG")
LOAD_BYTES = {"U8": 1, "S8": 1, "U16": 2, "S16": 2, "32": 4, "64": 8, "128": 16}
CODE = re.compile(
    r"^\s*/\*(?P<offset>[0-9a-f]{4,})\*/\s+(?P<guard>@!?U?P\w+\s+)?"
    r"(?P<opcode>[A-Z][\w.]*)\s*(?P<operands>[^;]*);"
)
LABEL = re.compile(r"^\.L\w*:")
# The compare-and-swap of the loop of a shared atomic that the GPU lacks, such as atomicAdd on
# floats, which the Compute Sanitizer reports to no patch.
SPIN_OPCODE = "ATOMS.CAST.SPIN"
# Instructions that end the run of lanes from a load to the compare-and-swap of its loop.
CONTROL_OPCODES = frozenset(
    {"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "BSSY", "BSYNC"}
    | {"WARPSYNC", "BREAK", "KILL", "BPT", "BAR"}
)
# Sources larger than this are no kernel files worth carrying in a trace.
MAX_SOURCE_BYTES = 1 << 20
# Line tables name any file the compiler read. Only absolute paths of source files
# are read, so an import never copies another file of the machine into a trace.
SOURCE_SUFFIXES = frozenset({".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".cxx", ".c"})
# The parts of a 64-bit little-endian ELF file that name the functions of a cubin.
ELF64_MAGIC = b"\x7fELF\x02"
ELF_SECTION = struct.Struct("<IIQQQQIIQQ")
ELF_SYMBOL = struct.Struct("<IBBHQQ")
SYMBOL_TABLE = 2
FUNCTION_SYMBOL = 2
# From ELF ABI version 8 on, a cubin keeps its SM number in the second byte of its flags.
SM_IN_SECOND_BYTE = 8

FunctionLines = dict[int, tuple[str, int]]


def parse_line_listing(listing: str) -> dict[str, FunctionLines]:
    """Return the file and line of each instruction offset, for each function of a listing.

    An inlined instruction comes with its own line, then the lines of the calls that
    inlined it, ending with the call in the kernel. It keeps the innermost line that lies
    in the file of that last call.
    """
    return {
        name: {offset: _kept_line(chain) for offset, chain in chains.items()}
        for name, chains in _inline_chains(listing).items()
    }


def origins(listing: str) -> dict[str, FunctionLines]:
    """Return the innermost location of each inlined instruction, for each function of a listing.

    An instruction appears only where that location differs from the line that `parse_line_listing`
    keeps for it.
    """
    return {
        name: {
            offset: chain[0] for offset, chain in chains.items() if chain[0] != _kept_line(chain)
        }
        for name, chains in _inline_chains(listing).items()
    }


def _inline_chains(listing: str) -> dict[str, dict[int, tuple[tuple[str, int], ...]]]:
    functions: dict[str, dict[int, tuple[tuple[str, int], ...]]] = {}
    current: dict[int, tuple[tuple[str, int], ...]] | None = None
    chain: tuple[tuple[str, int], ...] = ()
    calls: list[tuple[str, int]] = []
    for text in listing.splitlines():
        if section := SECTION.match(text):
            current = functions.setdefault(section["name"], {})
            chain, calls = (), []
        elif found := LOCATION.match(text):
            calls.append((found["file"], int(found["line"])))
        elif current is not None and (code := INSTRUCTION.match(text)):
            if calls:
                chain, calls = tuple(calls), []
            if chain:
                current[int(code["offset"], 16)] = chain
    return functions


def _kept_line(chain: tuple[tuple[str, int], ...]) -> tuple[str, int]:
    return next(call for call in chain if call[0] == chain[-1][0])


def opcodes(listing: str) -> dict[str, dict[int, str]]:
    """Return the opcode of each instruction with a counting rule of its own, for each function."""
    functions: dict[str, dict[int, str]] = {}
    current: dict[int, str] | None = None
    for text in listing.splitlines():
        if section := SECTION.match(text):
            current = functions.setdefault(section["name"], {})
        elif current is not None and (code := OPCODE.match(text)):
            if code["opcode"].split(".")[0] in RULE_OPCODES:
                current[int(code["offset"], 16)] = code["opcode"]
    return functions


def load_widths(listing: str) -> dict[str, dict[int, int]]:
    """Return the bytes that each load moves for a lane, for each function."""
    functions: dict[str, dict[int, int]] = {}
    current: dict[int, int] | None = None
    for text in listing.splitlines():
        if section := SECTION.match(text):
            current = functions.setdefault(section["name"], {})
        elif current is not None and (code := OPCODE.match(text)):
            if code["opcode"].split(".")[0] in LOAD_OPCODES:
                current[int(code["offset"], 16)] = LOAD_BYTES[_size(code["opcode"])]
    return functions


def spin_loads(listing: str) -> dict[str, dict[int, int]]:
    """Return the offset of the load that each ATOMS.CAST.SPIN swaps against, for each function.

    ptxas writes such a loop for one atomic on one address, with the loaded value as the
    expected one. The pair holds only where every lane that runs the load runs the
    compare-and-swap next: no label, branch, guard, or write of the loaded value lies between.
    """
    functions: dict[str, dict[int, int]] = {}
    current: dict[int, int] | None = None
    load: _Load | None = None
    for text in listing.splitlines():
        if section := SECTION.match(text):
            current, load = functions.setdefault(section["name"], {}), None
        elif LABEL.match(text):
            load = None
        elif current is not None and (code := CODE.match(text)):
            opcode, guard = code["opcode"], code["guard"]
            operands = [part.strip() for part in code["operands"].split(",")]
            if opcode.startswith(SPIN_OPCODE):
                if (
                    load
                    and not guard
                    and operands[2:3] == [load.value]
                    and _size(opcode) == load.size
                ):
                    current[int(code["offset"], 16)] = load.offset
                load = None
            elif opcode.split(".")[0] == "LDS" and len(operands) == 2 and not guard:
                size = _size(opcode)
                load = _Load(
                    int(code["offset"], 16), operands[0], size, _registers(operands[0], size)
                )
            elif opcode.split(".")[0] in CONTROL_OPCODES or opcode.startswith("LDS"):
                load = None
            elif (
                load
                and _registers(operands[0], _size(opcode)) & load.registers
                # A build with -O0 moves the loaded value onto its own register.
                and not (opcode.startswith("MOV") and operands[1:] == operands[:1])
            ):
                load = None
    return functions


class _Load(typing.NamedTuple):
    offset: int
    value: str
    size: str
    registers: set[str]


def _size(opcode: str) -> str:
    sizes = re.findall(r"\.(U8|S8|U16|S16|64|128)\b", opcode)
    if sizes:
        return sizes[-1]
    # Double-precision instructions and wide multiplies write a register pair.
    return "64" if opcode.startswith("D") or ".WIDE" in opcode else "32"


def _registers(operand: str, size: str) -> set[str]:
    """Return the registers that an operand names, with the whole span of a wide destination."""
    words = {"64": 2, "128": 4}.get(size, 1)
    return {
        f"{kind}{int(number) + word}"
        for kind, number in re.findall(r"\b(U?R)(\d+)\b", operand)
        for word in range(words)
    }


def function_symbols(cubin: bytes) -> dict[str, int]:
    """Return the symbol index of each function of an ELF cubin, by name.

    A cubin that is no readable 64-bit ELF file gives no functions.
    """
    try:
        sections = _elf_sections(cubin)
        found = {}
        for _, kind, _, _, offset, size, link, _, _, symbol_size in sections:
            if kind != SYMBOL_TABLE or symbol_size != ELF_SYMBOL.size:
                continue
            names = sections[link][4]
            for index in range(size // symbol_size):
                name, info, *_ = ELF_SYMBOL.unpack_from(cubin, offset + index * symbol_size)
                if info & 0xF == FUNCTION_SYMBOL:
                    start = names + name
                    found[cubin[start : cubin.index(b"\0", start)].decode()] = index
        return found
    except (struct.error, IndexError, ValueError, OverflowError):
        return {}


def function_code(cubin: bytes) -> dict[str, bytes]:
    """Return the machine code of each function of an ELF cubin, by name, from its .text section.

    A cubin that is no readable 64-bit ELF file gives no functions.
    """
    try:
        sections = _elf_sections(cubin)
        (names_index,) = struct.unpack_from("<H", cubin, 0x3E)
        names = sections[names_index][4]
        found = {}
        for name, _, _, _, offset, size, *_ in sections:
            start = names + name
            title = cubin[start : cubin.index(b"\0", start)].decode()
            if title.startswith(".text."):
                found[title.removeprefix(".text.")] = cubin[offset : offset + size]
        return found
    except (struct.error, IndexError, ValueError, OverflowError):
        return {}


def _elf_sections(cubin: bytes) -> list[tuple]:
    """Return the section headers of a 64-bit ELF file, or raise ValueError for another file."""
    (table_offset,) = struct.unpack_from("<Q", cubin, 0x28)
    entry_size, count = struct.unpack_from("<HH", cubin, 0x3A)
    if cubin[:5] != ELF64_MAGIC or entry_size != ELF_SECTION.size:
        raise ValueError("no 64-bit ELF file")
    return [
        ELF_SECTION.unpack_from(cubin, table_offset + index * entry_size) for index in range(count)
    ]


def _sm_number(cubin: bytes) -> int:
    """Return the SM number that a cubin is built for, such as 120, or 0 for none."""
    try:
        (flags,) = struct.unpack_from("<I", cubin, 0x30)
    except struct.error:
        return 0
    return (flags >> 8) & 0xFF if cubin[8] >= SM_IN_SECOND_BYTE else flags & 0xFF


def module_listing(
    disassemblers: Sequence[pathlib.Path], cubin: pathlib.Path, kernels: Collection[str] = ()
) -> str:
    """Return the listing of a cubin, with line information, from the first nvdisasm that reads it.

    With the names of kernels, the listing holds these kernels alone, and nvdisasm reads a
    large module in a fraction of the time. A name that the cubin lacks brings back the
    whole listing. A newer nvdisasm drops older GPUs, therefore the next copy gets its turn
    when one fails. A cubin that no nvdisasm reads whole, such as one of an ELF layout that
    it rejects, gets the code of each function without line information. Raises ValueError
    when none reads that either.
    """
    data = cubin.read_bytes()
    symbols = function_symbols(data) if kernels else {}
    only = []
    if kernels and all(name in symbols for name in kernels):
        only = ["--cuda-function-index", ",".join(str(symbols[name]) for name in sorted(kernels))]
    errors = []
    for nvdisasm in disassemblers:
        try:
            result = subprocess.run(
                [str(nvdisasm), "--print-line-info-inline", "--print-code", *only, str(cubin)],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as error:
            errors.append(f"{nvdisasm} cannot start ({error.strerror})")
            continue
        if result.returncode == 0:
            return result.stdout
        errors.append(result.stderr.strip() or f"{nvdisasm} failed")
    listing = _code_listing(disassemblers, data, kernels)
    if listing is not None:
        return listing
    raise ValueError(f"nvdisasm cannot read {cubin}: {'; '.join(errors) or 'no nvdisasm'}")


def _code_listing(
    disassemblers: Sequence[pathlib.Path], cubin: bytes, kernels: Collection[str]
) -> str | None:
    """Return a listing of the machine code of the functions of a cubin, or None.

    nvdisasm reads the code of each function as raw instructions of the SM of the cubin,
    without the ELF sections around it, and the listing names each function as a whole
    listing does. The kernels alone are listed when the cubin holds all of them.
    """
    code = function_code(cubin)
    sm = _sm_number(cubin)
    if kernels and all(name in code for name in kernels):
        code = {name: code[name] for name in kernels}
    if not code or not sm:
        return None
    with tempfile.TemporaryDirectory() as folder:
        paths = {}
        for index, (name, instructions) in enumerate(code.items()):
            paths[name] = pathlib.Path(folder) / f"function-{index}.bin"
            paths[name].write_bytes(instructions)
        for nvdisasm in disassemblers:
            listing = _raw_listings(nvdisasm, sm, paths)
            if listing is not None:
                return listing
    return None


def _raw_listings(nvdisasm: pathlib.Path, sm: int, paths: dict[str, pathlib.Path]) -> str | None:
    """Return the listing of the raw code of each function from one nvdisasm, or None."""
    parts = []
    for name, path in paths.items():
        try:
            result = subprocess.run(
                [str(nvdisasm), "--binary", f"SM{sm}", str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return None
        if result.returncode != 0:
            return None
        parts.append(f".text.{name}:\n{result.stdout}")
    return "".join(parts)


def metadata(
    lines: FunctionLines, inlined: FunctionLines | None = None, recorded: float | None = None
) -> dict:
    """Return the trace metadata of one function: its main source file, its text, and its lines.

    The main file is the one with the most instructions. An instruction inlined from
    another file carries the line of its call, so only an instruction that the line
    table places in another file keeps no line. The innermost locations of inlined
    instructions, from `origins`, come with their files and the text of their lines. The
    files that changed after `recorded`, the time of the recording, are listed, since their
    text may differ from the one that the compiler read.
    """
    if not lines:
        return {}
    files = collections.Counter(file for file, _ in lines.values())
    main = files.most_common(1)[0][0]
    data: dict = {
        "source_file": main,
        "lines": {f"{offset:#x}": line for offset, (file, line) in lines.items() if file == main},
    }
    if (source := _read_source(main)) is not None:
        data["source"] = source
    if inlined:
        data |= _origin_metadata(inlined)
    read = {main} | {file for file, _ in (inlined or {}).values()}
    if recorded is not None and (changed := sorted(f for f in read if _newer(f, recorded))):
        data["changed_sources"] = changed
    return data


def _newer(file: str, recorded: float) -> bool:
    path = pathlib.Path(file)
    try:
        return _source_path(path) and path.stat().st_mtime > recorded
    except OSError:
        return False


def _source_path(path: pathlib.Path) -> bool:
    return path.is_absolute() and path.suffix in SOURCE_SUFFIXES


def _origin_metadata(inlined: FunctionLines) -> dict:
    names = sorted({file for file, _ in inlined.values()})
    index = {file: number for number, file in enumerate(names)}
    texts: list[dict[str, str]] = []
    for file in names:
        source = _read_source(file) or []
        wanted = {line for name, line in inlined.values() if name == file}
        texts.append({str(line): source[line - 1] for line in wanted if 0 < line <= len(source)})
    return {
        "origin_files": names,
        "origins": {
            f"{offset:#x}": [index[file], line] for offset, (file, line) in inlined.items()
        },
        "origin_text": texts,
    }


def _read_source(file: str) -> list[str] | None:
    path = pathlib.Path(file)
    if not _source_path(path):
        return None
    try:
        if path.is_file() and path.stat().st_size <= MAX_SOURCE_BYTES:
            return path.read_text(errors="replace").splitlines()
    except OSError:
        pass
    return None
