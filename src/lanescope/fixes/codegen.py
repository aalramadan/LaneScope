from lanescope.fixes.layouts import (
    Buffer,
    Change,
    ColumnMajor,
    LineXor,
    Padding,
    XorSwizzle,
    line_xor_code,
)

# Example types of each element size, named in the comments of the code.
ELEMENT_TYPES = {1: "unsigned char", 2: "__half", 4: "float", 8: "double", 16: "float4"}


def layout_change_code(
    buffer: Buffer, change: Change, element_bytes: int, dynamic: bool = False
) -> list[dict]:
    """Return the labeled C++ forms of a change for a buffer of elements of a given size.

    The declaration of a `dynamic` buffer casts a pointer to its start in place of declaring
    an array, since dynamic shared memory has no size of its own.
    """
    if element_bytes not in ELEMENT_TYPES:
        raise ValueError(f"elements must have one of {tuple(ELEMENT_TYPES)} bytes")
    change.check(buffer)
    if isinstance(change, Padding):
        return _padding_forms(buffer, change, element_bytes, dynamic)
    if isinstance(change, ColumnMajor):
        return _column_forms(buffer, change, element_bytes, dynamic)
    if isinstance(change, LineXor):
        return _line_xor_forms(buffer, change, element_bytes, dynamic)
    return _swizzle_forms(buffer, change, element_bytes, dynamic)


def _padding_forms(
    buffer: Buffer, change: Padding, element_bytes: int, dynamic: bool
) -> list[dict]:
    row, pad = change.row_bytes, change.pad_bytes
    found = [_form("Byte offset o inside the buffer", f"o + (o / {row}) * {pad}")]
    if row % element_bytes or pad % element_bytes:
        return found
    columns, extra = row // element_bytes, pad // element_bytes
    found.append(
        _form(f"Index i of {element_bytes}-byte elements", f"i + (i / {columns}) * {extra}")
    )
    rows = buffer.size // row
    found.append(
        _form(
            "Declaration",
            _element_comment(element_bytes)
            + _declaration(rows, f"{columns} + {extra}", rows, buffer, dynamic),
        )
    )
    return found


def _column_forms(
    buffer: Buffer, change: ColumnMajor, element_bytes: int, dynamic: bool
) -> list[dict]:
    row, size, rows = change.row_bytes, change.element_bytes, change.rows
    found = [
        _form(
            "Byte offset o inside the buffer",
            f"o % {size} + (o % {row}) / {size} * {rows * size} + o / {row} * {size}",
        )
    ]
    if element_bytes != size:
        return found
    columns = row // size
    index = f"i % {columns} * {rows} + i / {columns}"
    found.append(_form(f"Index i of {size}-byte elements", index))
    found.append(
        _form(
            "Declaration",
            _element_comment(size) + f"{_declaration(columns, str(rows), rows, buffer, dynamic)}\n"
            "tile[c][r]  // in place of tile[r][c]",
        )
    )
    return found


def _line_xor_forms(
    buffer: Buffer, change: LineXor, element_bytes: int, dynamic: bool
) -> list[dict]:
    row, size = change.row_elements, change.element_bytes
    offset = _packed_index(change, f"o / {change.row_bytes}", f"o % {change.row_bytes} / {size}")
    found = [_form("Byte offset o inside the buffer", f"({offset}) * {size} + o % {size}")]
    if element_bytes != size:
        return found
    index = _packed_index(change, f"i / {row}", f"i % {row}")
    found.append(_form(f"Index i of {size}-byte elements", index))
    first, second, line, place = change.columns, change.rows, "c", "r"
    if not change.by_columns:
        first, second, line, place = second, first, place, line
    if second == change.line_elements:
        xor = line_xor_code(change.masks, line)
        declared = _declaration(first, str(second), change.rows, buffer, dynamic)
        access = f"tile[{line}][{place}{f' ^ {xor}' if xor else ''}]"
    else:
        declared = _flat_declaration(first * second, change.rows, buffer, dynamic)
        access = f"tile[{_packed_index(change, 'r', 'c')}]"
    code = f"{declared}\n{access}  // in place of tile[r][c]"
    found.append(_form("Declaration", _element_comment(size) + code))
    return found


def _packed_index(change: LineXor, row: str, column: str) -> str:
    """Return the new index of the element at a row and a used column, given as C++ code."""
    if change.by_columns:
        packed, whole_lines, line = f"{column} * {change.rows} + {row}", change.rows, column
    else:
        packed, whole_lines, line = f"{row} * {change.columns} + {column}", change.columns, row
    if whole_lines != change.line_elements:
        line = f"({packed}) / {change.line_elements}"
    xor = line_xor_code(change.masks, line)
    return f"({packed}) ^ {xor}" if xor else packed


def _swizzle_forms(
    buffer: Buffer, change: XorSwizzle, element_bytes: int, dynamic: bool
) -> list[dict]:
    mask = ((1 << change.bits) - 1) << change.base
    found = [
        _form(
            "Byte offset o inside the buffer",
            f"o ^ ((o >> {change.shift}) & {mask:#x})",
        )
    ]
    # Elements of 2**e bytes see the same swizzle with a base lower by e. A lower
    # base than e would move part of an element, which no element form can express.
    exponent = element_bytes.bit_length() - 1
    base = change.base - exponent
    if base < 0:
        return found
    element_mask = ((1 << change.bits) - 1) << base
    found.append(
        _form(
            f"Index i of {element_bytes}-byte elements",
            f"i ^ ((i >> {change.shift}) & {element_mask:#x})",
        )
    )
    found.append(_form("CuTe", f"Swizzle<{change.bits}, {base}, {change.shift}>"))
    # With rows of 2**shift elements, the shifted index is the row index r, and the
    # XOR stays inside the column bits when base + bits fits in the shift.
    columns = 1 << change.shift
    row_bytes = columns * element_bytes
    if base + change.bits <= change.shift and buffer.size % row_bytes == 0:
        rows = buffer.size // row_bytes
        found.append(
            _form(
                f"Rows of {columns} elements",
                _element_comment(element_bytes)
                + f"{_declaration(rows, str(columns), rows, buffer, dynamic)}\n"
                f"tile[r][c ^ (r & {element_mask:#x})]",
            )
        )
    return found


def _element_comment(size: int) -> str:
    """Return the comment line that names the type of the elements of a declaration."""
    article = "an" if size == 8 else "a"
    return f"// T is {article} {size}-byte type, such as {ELEMENT_TYPES[size]}.\n"


def _declaration(first: int, second: str, rows: int, buffer: Buffer, dynamic: bool) -> str:
    """Return the declaration of tile[first][second], whose rows come from the buffer alone."""
    if dynamic:
        return (
            f"T (*tile)[{second}] = reinterpret_cast<T (*)[{second}]>(base);  // {rows} rows; "
            f"base points to this {buffer.size}-byte buffer in dynamic shared memory"
        )
    return (
        f"__shared__ T tile[{first}][{second}];  // {rows} rows cover this {buffer.size}-byte "
        "buffer; a larger array keeps its rows"
    )


def _flat_declaration(elements: int, rows: int, buffer: Buffer, dynamic: bool) -> str:
    """Return the declaration of a tile of one dimension for the used elements of the rows."""
    if dynamic:
        return (
            f"T *tile = reinterpret_cast<T *>(base);  // {rows} rows; base points to this "
            f"{buffer.size}-byte buffer in dynamic shared memory"
        )
    return f"__shared__ T tile[{elements}];  // {rows} rows cover this {buffer.size}-byte buffer"


def _form(label: str, code: str) -> dict:
    return {"label": label, "code": code}
