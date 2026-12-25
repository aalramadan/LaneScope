import argparse
import math
import pathlib

from lanescope.fixes import codegen, layouts
from lanescope.nsight import calibration

# The recorder keeps from 1 to 2**26 records per launch and ignores any other capacity.
MAX_CAPACITY = 1 << 26
# The transposes of the bench move tiles of 32 by 32 floats.
TRANSPOSE_TILE = 32


# argparse names the parser function in its message for a ValueError and drops the
# reason, so each parser raises ArgumentTypeError with the reason instead.
def prefixed_integer(text: str) -> int:
    """Parse an integer in decimal or with a prefix such as 0x."""
    try:
        return int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number such as 0x120, got {text!r}") from None


def cuda_version(text: str) -> tuple[int, int]:
    """Parse a CUDA version such as 12.9 into its major and minor parts."""
    parts = text.split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError("expected a CUDA version such as 12.9")
    return int(parts[0]), int(parts[1])


def port(text: str) -> int:
    """Parse a TCP port from 0 to 65535."""
    return _bounded_integer(text, 0, 65535, "expected a port from 0 to 65535")


def nonnegative_count(text: str) -> int:
    """Parse a count of zero or more."""
    return _bounded_integer(text, 0, math.inf, "expected a count of zero or more")


def positive_count(text: str) -> int:
    """Parse a count of one or more."""
    return _bounded_integer(text, 1, math.inf, "expected a count of one or more")


def transpose_size(text: str) -> int:
    """Parse a positive multiple of the transpose tile."""
    value = _bounded_integer(text, 1, math.inf, "expected a positive multiple of 32")
    if value % TRANSPOSE_TILE:
        raise argparse.ArgumentTypeError("expected a positive multiple of 32")
    return value


def matmul_size(text: str) -> int:
    """Parse a positive multiple of the matmul tile."""
    value = _bounded_integer(text, 1, math.inf, "expected a positive multiple of 64")
    if value % calibration.MATMUL_TILE:
        raise argparse.ArgumentTypeError("expected a positive multiple of 64")
    return value


def capacity(text: str) -> int:
    """Parse the number of records that the recorder keeps per launch."""
    return _bounded_integer(
        text, 1, MAX_CAPACITY, f"expected a count from 1 to {MAX_CAPACITY} (2^26)"
    )


def buffer(text: str) -> layouts.Buffer:
    """Parse START:SIZE, or START+SIZE as suggest prints it, into a shared buffer."""
    separator = ":" if ":" in text else "+"
    if text.count(separator) != 1:
        raise argparse.ArgumentTypeError("expected START:SIZE or START+SIZE, such as 0x0+4096")
    start, length = _integer_pair(text, separator)
    try:
        return layouts.Buffer(start, length)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def ctas(text: str) -> tuple[int, int]:
    """Parse FIRST:COUNT into the CTAs to record."""
    first, amount = _integer_pair(text, ":")
    if first < 0 or amount <= 0:
        raise argparse.ArgumentTypeError("expected FIRST:COUNT with a positive count")
    return first, amount


def padding(text: str) -> layouts.Padding:
    """Parse ROW_BYTES:PAD_BYTES into a padding."""
    row_bytes, pad_bytes = _integer_pair(text, ":")
    if row_bytes <= 0 or pad_bytes <= 0:
        raise argparse.ArgumentTypeError("expected ROW_BYTES:PAD_BYTES with positive sizes")
    return layouts.Padding(row_bytes, pad_bytes)


def trace_file(text: str) -> pathlib.Path:
    """Parse the name of a trace file to write, which every command reads by its suffix."""
    path = pathlib.Path(text)
    if path.suffix != ".npz":
        raise argparse.ArgumentTypeError(f"expected a file name that ends in .npz, got {text!r}")
    return path


def line_xor(text: str) -> tuple[int, int, int, bool, tuple[int, ...]]:
    """Parse ROW_BYTES:ELEMENT_BYTES:COLUMNS:ORDER:MASKS, such as 36:4:8:columns:0,0,0x1."""
    parts = text.split(":")
    wrong = argparse.ArgumentTypeError(
        "expected ROW_BYTES:ELEMENT_BYTES:COLUMNS:ORDER:MASKS, such as "
        f"36:4:8:columns:0,0,0x1, with the order rows or columns, got {text!r}"
    )
    try:
        row_bytes, element_bytes, columns = (int(part, 0) for part in parts[:3])
        order, masks = parts[3:]
        found = tuple(int(mask, 0) for mask in masks.split(",") if mask)
    except ValueError:
        raise wrong from None
    if order not in ("rows", "columns"):
        raise wrong
    return row_bytes, element_bytes, columns, order == "columns", found


def swizzle(text: str) -> layouts.XorSwizzle:
    """Parse BITS,BASE,SHIFT into an XOR swizzle."""
    parts = text.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("a swizzle needs BITS,BASE,SHIFT")
    bits, base, shift = (prefixed_integer(part) for part in parts)
    return layouts.XorSwizzle(bits, base, shift)


def columns(text: str) -> tuple[int, int]:
    """Parse ROW_BYTES:ELEMENT_BYTES into the row and element sizes of a column layout."""
    row_bytes, element_bytes = _integer_pair(text, ":")
    if row_bytes <= 0 or element_bytes <= 0:
        raise argparse.ArgumentTypeError("expected ROW_BYTES:ELEMENT_BYTES with positive sizes")
    return row_bytes, element_bytes


def element_size(text: str) -> int:
    """Parse the size in bytes of the elements that the code of a change indexes."""
    sizes = tuple(codegen.ELEMENT_TYPES)
    reason = f"expected an element size of {', '.join(map(str, sizes[:-1]))}, or {sizes[-1]} bytes"
    value = _bounded_integer(text, 1, max(sizes), reason)
    if value not in sizes:
        raise argparse.ArgumentTypeError(reason)
    return value


def _bounded_integer(text: str, low: int, high: float, reason: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(reason) from None
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(reason)
    return value


def _integer_pair(text: str, separator: str) -> tuple[int, int]:
    parts = text.split(separator)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected two numbers separated by {separator!r}")
    return prefixed_integer(parts[0]), prefixed_integer(parts[1])
