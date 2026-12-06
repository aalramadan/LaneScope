import argparse
import json
import pathlib

from lanescope import summary, text_view, trace_reports
from lanescope.commands import argument_types, trace_views
from lanescope.fixes import codegen, layouts
from lanescope.trace import Space, Trace


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare whatif and suggest."""
    change = commands.add_parser(
        "whatif", help="counters after a layout change of one shared buffer"
    )
    change.add_argument("trace", type=pathlib.Path)
    change.add_argument(
        "--buffer",
        type=argument_types.buffer,
        required=True,
        help="START:SIZE or START+SIZE in bytes, such as 0x0+4096",
    )
    kinds = change.add_mutually_exclusive_group(required=True)
    kinds.add_argument("--pad", type=argument_types.padding, help="ROW_BYTES:PAD_BYTES")
    kinds.add_argument(
        "--swizzle", type=argument_types.swizzle, help="BITS,BASE,SHIFT on byte offsets"
    )
    kinds.add_argument(
        "--columns",
        type=argument_types.columns,
        help="ROW_BYTES:ELEMENT_BYTES, the rows of the buffer stored by columns",
    )
    change.add_argument("--json", action="store_true", help="print JSON for tools and agents")
    change.set_defaults(run=_whatif)

    search = commands.add_parser(
        "suggest", help="padding, swizzle, and column layouts ranked by predicted excess"
    )
    search.add_argument(
        "trace",
        type=pathlib.Path,
        help="a trace file, or a recording folder to search the worst line that a layout fixes",
    )
    search.add_argument(
        "--pc",
        type=argument_types.prefixed_integer,
        help="instruction whose buffer to search, the worst by default",
    )
    search.add_argument(
        "--buffer",
        type=argument_types.buffer,
        help="START:SIZE or START+SIZE in bytes, inferred by default",
    )
    search.add_argument(
        "--limit", type=argument_types.nonnegative_count, default=5, help="most changes to list"
    )
    search.add_argument(
        "--element",
        type=argument_types.element_size,
        help="element size in bytes of the printed code, the width most accesses use by default",
    )
    search.add_argument("--json", action="store_true", help="print JSON for tools and agents")
    search.set_defaults(run=_suggest)


def print_layout_comparison(buffer: layouts.Buffer, data: dict) -> None:
    """Print the counters before and after a layout change, as whatif does."""
    print(
        f"{data['change']}, buffer {buffer.start:#x}+{buffer.size} "
        f"grows by {data['extra_bytes']} bytes"
    )
    if data["later_shift"]:
        print(f"shared addresses above the buffer move up by {data['later_shift']} bytes")
    if data["split_pcs"]:
        print(_split_note(data["split_pcs"]))
    print(
        f"{'pc':8}{'line':>5}  {'space':7}{'kind':7}{'unit':11}{'before':>8}{'after':>8}"
        f"{'ideal':>7}{'excessive before':>18}{'after':>7}"
    )
    for item in data["instructions"]:
        old, new = item["before"], item["after"]
        print(
            f"{int(old['pc'], 16):#06x}  {old['line'] or '-':>5}  {old['space']:7}{old['kind']:7}"
            f"{old['unit']:11}{old['achieved']:8d}{new['achieved']:8d}{old['ideal']:7d}"
            f"{old['excessive']:18d}{new['excessive']:7d}"
        )


def _split_note(pcs: list[str]) -> str:
    """Return the line that names the instructions with lanes on each side of the buffer."""
    verb = "has" if len(pcs) == 1 else "have"
    return (
        f"{_pc_names(pcs)} {verb} lanes inside and outside the buffer. A change moves only "
        "the lanes inside, a layout that no index expression gives."
    )


def _whatif(args: argparse.Namespace) -> int:
    change = args.pad or args.swizzle or layouts.ColumnMajor.of_buffer(args.buffer, *args.columns)
    data = trace_reports.whatif(Trace.load(args.trace), args.buffer, change)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print_layout_comparison(args.buffer, data)
    return 0


def _suggest(args: argparse.Namespace) -> int:
    picked = None
    pc = args.pc
    if args.trace.is_dir():
        if args.pc is not None or args.buffer is not None:
            raise ValueError("a recording folder takes no --pc or --buffer; give one of its traces")
        picked = _worst_fixable_line(args.trace)
        trace = Trace.load(picked["trace"])
        pc = int(picked["pc"], 16)
    else:
        trace = Trace.load(args.trace)
        if pc is not None:
            trace_views.require_pc(trace, pc, Space.SHARED)
    data = trace_reports.suggest(trace, args.buffer, pc, args.limit, args.element)
    if picked is not None:
        data = {"picked": picked} | data
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    if picked is not None:
        print(
            f"picked pc {picked['pc']} of {text_view.printable(picked['trace'])} in "
            f"{text_view.printable(picked['kernel'])}, the line with the most excess wavefronts "
            "that a layout can remove"
        )
    _print_suggestions(data)
    return 0


def _worst_fixable_line(root: pathlib.Path) -> dict:
    """Return the trace and PC of the worst line of a recording that a layout change fixes.

    A layout removes the bank conflicts of a shared line whose conflicts do not follow the
    input values.
    """
    paths = summary.trace_files(root, summary.MAX_TRACES)
    if not paths:
        raise ValueError(f"found no trace files in {root}")
    data = summary.summarize_files(paths, summary.read_many(paths, processes=True))
    lines = [
        line
        for line in data["lines"]
        if line["unit"] == "wavefronts" and not line["data_dependent"]
    ]
    if not lines:
        raise ValueError(f"no line of {root} has bank conflicts that a layout can remove")
    worst = lines[0]
    return {
        "trace": worst["worst"]["id"],
        "pc": worst["worst"]["pc"],
        "kernel": worst["name"],
        "excessive": worst["excessive"],
    }


def _print_suggestions(data: dict) -> None:
    for line in _buffer_lines(data):
        print(line)
    if data["split_pcs"]:
        print(_split_note(data["split_pcs"]))
    _print_dependence(data)
    if data["found"] == 0:
        print(data["note"])
        if data["data_dependent"]:
            print(text_view.DATA_DEPENDENT)
    elif data["changes"]:
        element = data["element_bytes"]
        print(
            f"code for {element}-byte elements, T such as {codegen.ELEMENT_TYPES[element]}; "
            "--element picks another size"
        )
    for item in data["changes"]:
        before, after = item["excessive_sectors_before"], item["excessive_sectors_after"]
        sectors = f", excessive global sectors {before} -> {after}" if before != after else ""
        print(
            f"{item['change']}: excessive wavefronts {item['excessive_before']} -> "
            f"{item['excessive_after']}{sectors}, {item['extra_bytes']} extra bytes"
        )
        for line in _code_lines(item["forms"]):
            print(f"    {line}")


def _buffer_lines(data: dict) -> list[str]:
    """Return the buffer and where an inferred one comes from, then each buffer it won over."""
    buffer = data["buffer"]
    found = f"buffer {buffer['start']:#x}+{buffer['size']}"
    origin = data["inferred"]
    if origin is None:
        return [found]
    pc = origin["pc"]
    found += f", the accesses of pc {pc}"
    if origin["grown"]:
        found += " and of the instructions that overlap them"
    if origin["line"] is not None:
        found += f", line {origin['line']}: {text_view.printable(origin['source'])}"
    lines = [found]
    for other in data["passed_over"]:
        what = (
            f"of the instructions that overlap pc {pc}" if other["grown"] else f"of pc {pc} alone"
        )
        lines.append(
            f"buffer {other['start']:#x}+{other['size']} {what} removes {other['removed']} "
            f"excess wavefronts, against {data['removed']} in this buffer"
        )
    return lines


def _print_dependence(data: dict) -> None:
    dependent = data["dependent_instructions"]
    if not dependent:
        return
    if data["ranks_dependent"]:
        if data["found"]:
            print(text_view.DATA_DEPENDENT_FIX)
        return
    pcs = [item["pc"] for item in dependent]
    before = sum(item["excessive_before"] for item in dependent)
    after = sum(item["excessive_after"] for item in dependent)
    counts = f"{before} excess wavefronts" + (
        f", {after} under the first change" if data["found"] else ""
    )
    print(
        f"the ranking leaves out {_pc_names(pcs)}, whose conflicts follow the input values: "
        f"{counts}"
    )


def _code_lines(forms: list[dict]) -> list[str]:
    """Return the index expression of a change and its declaration, without comment lines."""
    labels = {form["label"]: form["code"] for form in forms}
    index = next((label for label in labels if label.startswith("Index i")), None)
    label = index or "Byte offset o inside the buffer"
    found = [f"{label[0].lower()}{label[1:]}: {labels[label]}"]
    for name, code in labels.items():
        if name == "Declaration" or name.startswith("Rows of"):
            found += [line for line in code.splitlines() if not line.startswith("//")]
    return found


def _pc_names(pcs: list[str]) -> str:
    if len(pcs) == 1:
        return f"pc {pcs[0]}"
    if len(pcs) == 2:
        return f"pcs {pcs[0]} and {pcs[1]}"
    return f"pcs {', '.join(pcs[:-1])}, and {pcs[-1]}"
