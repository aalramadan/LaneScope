import collections
import os
import pathlib
import re
import shutil
import subprocess
from collections.abc import Iterable, Sequence

from lanescope.cuda.toolchain import Toolchain, find_toolchain

# Names this long fit one row of a table beside their counts.
SHORT_LENGTH = 64
ELLIPSIS = "…"
# Template arguments such as 128, true, or GGML_TYPE_F16 stay in a short name.
_PLAIN_ARGUMENT = re.compile(r"[\w.+-]{1,24}")
_OPENING = "<({["
_CLOSING = ">)}]"
# Generic kernels of CUTLASS run the operator of their template argument. Each of their
# instances is then a kernel of its own, such as one cuBLAS GEMM.
_GENERIC_KERNELS = frozenset({"cutlass::Kernel", "cutlass::Kernel2", "cutlass::device_kernel"})
# The symbols of operators such as operator< or operator(), and the arrow, hold brackets
# that pair with nothing. A bracket scan reads them, and a space before a template
# argument list of an operator, as plain characters.
_UNPAIRED = re.compile(
    r"\boperator\s*(?:\(\)|\[\]|<=>|<<=|>>=|->\*|->|<<|>>|<=|>=|<|>|(?:new|delete)\s*\[\])"
    r"(?:\s+(?=<))?|->\*?"
)
# c++filt comes with binutils, cu++filt with the CUDA toolkit, and llvm-cxxfilt with LLVM.
DEMANGLERS = ("c++filt", "cu++filt", "llvm-cxxfilt")
NO_RECURSION_LIMIT = "--no-recursion-limit"
_readable: dict[str, str] = {}


def readable(names: Iterable[str]) -> dict[str, str]:
    """Return the C++ name of each mangled kernel name, and each other name unchanged."""
    names = list(dict.fromkeys(names))
    # A line break inside a name would shift every later line of the demangler's answer.
    missing = [
        name
        for name in names
        if name.startswith("_Z") and name not in _readable and len(name.splitlines()) == 1
    ]
    tool = demangler() if missing else None
    if tool:
        # c++filt gives up on names nested deeper than its default limit, such as a template of
        # a few hundred arguments, unless the limit is off. cu++filt knows no such option.
        lines = _demangled(tool, missing, [NO_RECURSION_LIMIT]) or _demangled(tool, missing, [])
        if len(lines) == len(missing):
            _readable.update(zip(missing, lines, strict=True))
    return {name: _readable.get(name, name) for name in names}


def _demangled(tool: pathlib.Path, names: list[str], options: list[str]) -> list[str]:
    """Return the lines of a demangler for the names, or none when it fails."""
    try:
        done = subprocess.run(
            [str(tool), *options],
            input="\n".join(names),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return done.stdout.splitlines() if done.returncode == 0 else []


def demangler(tools: Toolchain | None = None) -> pathlib.Path | None:
    """Return the first C++ demangler on the PATH, or else beside the CUDA tools."""
    for name in DEMANGLERS:
        if found := shutil.which(name):
            return pathlib.Path(found)
    tools = tools or find_toolchain()
    folders = dict.fromkeys(
        tool.parent for tool in (tools.nvcc, tools.ptxas, tools.nvdisasm) if tool is not None
    )
    for folder in folders:
        for name in DEMANGLERS:
            candidate = folder / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    return None


def template_name(full: str) -> str:
    """Return the template of a kernel: its qualified name without types, parameters, or arguments.

    A name that c++filt could not demangle stays as it is. An instance of a generic kernel of
    CUTLASS keeps its arguments, which name the operator it runs.
    """
    name = full.strip()
    if name.startswith("_Z"):
        return full
    text = _without_return_type(_without_parameters(name))
    kept = []
    depth = 0
    arguments = False
    for index, current in enumerate(_plain(text)):
        if current == "<" and depth == 0:
            arguments = True
        if not arguments:
            kept.append(text[index])
        if current in _OPENING:
            depth += 1
        elif current in _CLOSING:
            depth = max(depth - 1, 0)
            arguments &= depth > 0
    template = "".join(kept).strip()
    return text.strip() if template in _GENERIC_KERNELS else template


def short_name(name: str, length: int = SHORT_LENGTH, parts: int = 1) -> str:
    """Return a kernel name without its namespaces, return type, and parameters.

    Template arguments that are no plain number or word become an ellipsis once the
    name passes the length, and so does the end of a name that still passes it. With
    `parts`, the name keeps that many of the last parts of its qualified name.
    """
    text = _last_parts(_without_return_type(_without_parameters(name.strip())), parts)
    if len(text) <= length:
        return text
    opening = _depth_zero(text, "<")
    if opening and text.endswith(">"):
        start = opening[-1]
        arguments: list[str] = []
        for argument in _split(text[start + 1 : -1], ","):
            kept = argument if _PLAIN_ARGUMENT.fullmatch(argument) else ELLIPSIS
            # A run of cut arguments shows as one ellipsis.
            if kept != ELLIPSIS or arguments[-1:] != [ELLIPSIS]:
                arguments.append(kept)
        text = f"{text[:start]}<{', '.join(arguments)}>"
        if len(text) > length:
            text = f"{text[:start]}<{ELLIPSIS}>"
    return text if len(text) <= length else text[: length - 1] + ELLIPSIS


def distinct_short_names(names: Iterable[str]) -> dict[str, str]:
    """Return the short name of each name, with the namespaces that tell equal ones apart."""
    names = list(dict.fromkeys(names))
    shown = {name: short_name(name) for name in names}
    parts = 1
    while True:
        counts = collections.Counter(shown.values())
        clashing = [name for name in names if counts[shown[name]] > 1]
        parts += 1
        longer = {name: short_name(name, parts=parts) for name in clashing}
        if all(longer[name] == shown[name] for name in clashing):
            return shown
        shown |= longer


def filter_text(names: Sequence[str], others: Iterable[str] = ()) -> str:
    """Return a short text for record --kernel that every one of the full names holds.

    `names` are the instances of one kernel. A text that none of the `others` holds comes
    first, such as sort< where another kernel is sort_pairs.
    """
    others = [name for name in others if name not in names]
    template = template_name(names[0])
    whole = _without_return_type(_without_parameters(names[0].strip()))
    held = [
        text
        for base in (_last_parts(template), template, _last_parts(whole), whole, names[0])
        for text in (base, f"{base}<", f"{base}(")
        if all(text in name for name in names)
    ]
    alone = (text for text in held if not any(text in name for name in others))
    return next(alone, held[0] if held else names[0])


def _without_parameters(text: str) -> str:
    """Return a demangled name without the parameter list at its end."""
    plain = _plain(text)
    if not plain.endswith(")"):
        return text
    depth = 0
    for index in range(len(plain) - 1, -1, -1):
        if plain[index] == ")":
            depth += 1
        elif plain[index] == "(":
            depth -= 1
            if depth == 0:
                return text[:index] if index else text
    return text


def _without_return_type(text: str) -> str:
    """Return a demangled name without the return type that templates put before it."""
    spaces = _depth_zero(text, " ")
    return text[spaces[-1] + 1 :] if spaces else text


def _last_parts(text: str, count: int = 1) -> str:
    """Return the last parts of a qualified name, after its other namespaces and classes."""
    colons = [index for index in _depth_zero(text, ":") if text[index : index + 2] == "::"]
    return text[colons[-count] + 2 :] if len(colons) >= count else text


def _split(text: str, separator: str) -> list[str]:
    """Return the parts of a list of template arguments, split at its own separators."""
    cuts = _depth_zero(text, separator)
    starts = [0, *(cut + 1 for cut in cuts)]
    ends = [*cuts, len(text)]
    return [text[start:end].strip() for start, end in zip(starts, ends, strict=True)]


def _depth_zero(text: str, character: str) -> list[int]:
    """Return the indices of a character outside every pair of brackets of a name."""
    found = []
    depth = 0
    for index, current in enumerate(_plain(text)):
        if current == character and depth == 0:
            found.append(index)
        if current in _OPENING:
            depth += 1
        elif current in _CLOSING:
            depth = max(depth - 1, 0)
    return found


def _plain(text: str) -> str:
    """Return a name of the same length with the unpaired brackets of its operators blanked."""
    return _UNPAIRED.sub(lambda found: "#" * len(found[0]), text)
