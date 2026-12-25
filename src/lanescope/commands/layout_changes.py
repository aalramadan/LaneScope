import argparse
import json
import pathlib

from lanescope import kernel_times, summary, summary_text, text_view, trace_reports
from lanescope.commands import argument_types, trace_views
from lanescope.fixes import codegen, layouts, ranking
from lanescope.trace import Space, Trace

NO_LAUNCH_FACTS = (
    "A recording made with this version of LaneScope also shows what each fix costs at "
    "launch, such as fewer blocks per SM."
)


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare whatif and suggest."""
    change = commands.add_parser(
        "whatif", help="counters after a layout change of one shared buffer"
    )
    change.add_argument(
        "trace",
        type=pathlib.Path,
        help="a trace file, or a recording folder for the worst line that a layout fixes",
    )
    change.add_argument(
        "--pc",
        type=argument_types.prefixed_integer,
        help="instruction whose buffer to change when no --buffer is given, the worst by default",
    )
    change.add_argument(
        "--buffer",
        type=argument_types.buffer,
        help="START:SIZE or START+SIZE in bytes, such as 0x0+4096, inferred by default",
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
    kinds.add_argument(
        "--line-xor",
        type=argument_types.line_xor,
        help="ROW_BYTES:ELEMENT_BYTES:COLUMNS:ORDER:MASKS, the first COLUMNS elements of each "
        "row packed by rows or columns, with the place in each 128-byte line XORed with the "
        "masks of the set bits of the line number",
    )
    change.add_argument(
        "--keep-order",
        type=argument_types.prefixed_integer,
        nargs="+",
        default=[],
        metavar="PC",
        help="stores that clear the buffer with one value and keep their storage order",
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
        "--limit",
        type=argument_types.nonnegative_count,
        default=5,
        help="most changes to list, %(default)s by default",
    )
    search.add_argument(
        "--element",
        type=argument_types.element_size,
        help="element size in bytes of the printed code, the width most accesses use by default",
    )
    search.add_argument(
        "--same-launch",
        action="store_true",
        help="list only the fixes that keep the blocks per SM and the shared memory limit",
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
    if split := data["split_accesses"]:
        print(text_view.split_accesses_note(split["pcs"], split["into_bytes"]))
    if kept := data["storage_order"]:
        print(kept["sentence"])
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
    if data["launch"] is not None:
        print(f"launch: {data['launch']['sentence']}")


def _split_note(pcs: list[str]) -> str:
    """Return the line that names the instructions whose lanes a change moves in part."""
    verb = "has" if len(pcs) == 1 else "have"
    return (
        f"{text_view.pc_names(pcs)} {verb} lanes inside and outside the buffer, or below and "
        "above it. "
        "A change moves the lanes inside and a padding those above, and leaves the others, a "
        "layout that no index expression gives."
    )


def _whatif(args: argparse.Namespace) -> int:
    path, trace, pc, picked = _trace_and_pc(args)
    buffer = args.buffer
    if buffer is None:
        buffer = layouts.infer_buffer(
            trace, trace_reports.worst_shared_pc(trace) if pc is None else pc
        )
    change = args.pad or args.swizzle
    if args.columns:
        change = layouts.ColumnMajor.of_buffer(buffer, *args.columns)
    elif args.line_xor:
        change = layouts.LineXor.of_buffer(buffer, *args.line_xor)
    for kept in args.keep_order:
        trace_views.require_pc(trace, kept, Space.SHARED)
    data = trace_reports.whatif(
        trace, buffer, change, _launch_resources(path, trace), args.keep_order
    )
    if picked is not None:
        data = {"picked": picked} | data
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    if picked is not None:
        print(_picked_line(picked))
    print_layout_comparison(buffer, data)
    return 0


def _trace_and_pc(args: argparse.Namespace) -> tuple[pathlib.Path, Trace, int | None, dict | None]:
    """Return the trace file, the trace, the PC, and the line that a recording folder picked."""
    if not args.trace.exists():
        raise ValueError(summary_text.missing_path(args.trace))
    if not args.trace.is_dir():
        trace = Trace.load(args.trace)
        if args.pc is not None:
            trace_views.require_pc(trace, args.pc, Space.SHARED)
        return args.trace, trace, args.pc, None
    if args.pc is not None or args.buffer is not None:
        raise ValueError("a recording folder takes no --pc or --buffer; give one of its traces")
    picked = worst_fixable_line(args.trace)
    path = pathlib.Path(picked["trace"])
    return path, Trace.load(path), int(picked["pc"], 16), picked


def _picked_line(picked: dict) -> str:
    """Return the line that names the trace and PC that a recording folder picked."""
    return (
        f"picked pc {picked['pc']} of {text_view.printable(picked['trace'])} in "
        f"{text_view.printable(picked['kernel'])}, the line with the most excess wavefronts "
        "that a layout can remove"
    )


def _suggest(args: argparse.Namespace) -> int:
    path, trace, pc, picked = _trace_and_pc(args)
    if picked is None and pc is None and args.buffer is None and not args.json:
        if line := _no_conflicts_line(trace):
            print(line)
            return 0
    data = trace_reports.suggest(
        trace,
        args.buffer,
        pc,
        args.limit,
        args.element,
        same_launch=args.same_launch,
        launch_resources=_launch_resources(path, trace),
    )
    if picked is not None:
        data = {"picked": picked} | data
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    if picked is not None:
        print(_picked_line(picked))
    _print_suggestions(data, _timing_note(data, path, trace))
    return 0


def _no_conflicts_line(trace: Trace) -> str | None:
    """Return the line that a trace with shared accesses has no bank conflicts, or None."""
    data = trace_reports.overview(trace)
    passes = data["totals"].get("wavefronts")
    if passes is None or passes["excessive"]:
        return None
    kernel = text_view.printable(data["name"]) if data["name"] else "The kernel"
    return (
        f"{kernel} has no bank conflicts: its {passes['achieved']:,} shared-memory passes are "
        "the fewest its accesses need, and no layout change lowers them"
    )


def _launch_resources(path: pathlib.Path, trace: Trace) -> list[dict]:
    """Return the launch configurations that lanescope time measured for the kernel of a trace."""
    return kernel_times.trace_launch_resources(path, trace.metadata)


def _timing_note(data: dict, path: pathlib.Path, trace: Trace) -> str | None:
    """Return the note that lanescope time makes the launch lines of a search exact, or None.

    The shared memory of a block is then a lower bound, since the trace shows no dynamic
    shared memory that the kernel asks for and leaves unused.
    """
    launch = data["launch"]
    if not data["changes"] or launch is None or not launch["lower_bound"]:
        return None
    if not trace.metadata.get("max_dynamic_shared_bytes"):
        return None
    folder = path.parent
    command = f"lanescope time {summary_text.quoted(folder)}"
    if not (folder / kernel_times.RUN_FILE).is_file():
        command += " -- ./my_app"
    return (
        "The shared memory per block in the launch lines is a lower bound, since a kernel can "
        f"have dynamic shared memory that its trace does not show. {command} measures it and "
        "makes these lines exact."
    )


def worst_fixable_line(root: pathlib.Path) -> dict:
    """Return the trace and PC of the worst line of a recording that a layout change fixes.

    A layout removes the bank conflicts of a shared line whose conflicts do not follow the
    input values.
    """
    paths = summary.trace_files(root, summary.MAX_TRACES)
    if not paths:
        raise ValueError(summary_text.no_trace_files(root))
    data = summary.summarize_files(paths, summary.read_many(paths, processes=True))
    if not data["traces"]:
        raise ValueError(summary_text.no_readable_trace(data))
    conflicts = [line for line in data["lines"] if line["unit"] == "wavefronts"]
    if not conflicts:
        raise ValueError(f"no kernel of {root} has bank conflicts")
    lines = [line for line in conflicts if not line["data_dependent"]]
    if not lines:
        place = conflicts[0]["worst"]
        raise ValueError(
            f"no line of {root} has bank conflicts that a layout can remove. Its conflicts "
            f"follow the values that the kernels read. lanescope suggest "
            f"{summary_text.quoted(place['id'])} --pc {place['pc']} ranks the changes on the "
            "recorded values."
        )
    worst = lines[0]
    return {
        "trace": worst["worst"]["id"],
        "pc": worst["worst"]["pc"],
        "kernel": worst["name"],
        "excessive": worst["excessive"],
    }


def _print_suggestions(data: dict, timing_note: str | None = None) -> None:
    """Print the header of a search, its numbered fixes, and the notes after them."""
    if note := _dependent_share(data):
        print(note)
    for line in _header_lines(data):
        print(line)
    for number, item in enumerate(data["changes"], start=1):
        print()
        for line in _fix_lines(number, item, data["element_bytes"]):
            print(line)
    notes = [*_passed_dependent_lines(data), *_passed_over_lines(data)]
    if tail := data["untouched_tail"]:
        start, size = data["buffer"]["start"], data["buffer"]["size"] + tail
        notes.append(
            f"No access touches the {tail} bytes between this buffer and the next shared access; "
            f"if the array takes them, suggest --buffer {start:#x}+{size} searches it whole."
        )
    if data["split_pcs"]:
        notes.append(_split_note(data["split_pcs"]))
    if data["counts_above"]:
        notes.append(
            "These counts take in the accesses of the shared arrays above the buffer, since a "
            "padding moves them."
        )
    if wide := data["wide_accesses"]:
        notes.append(text_view.wide_accesses_note(wide["pcs"], wide["bytes"]))
    notes += _dependence_lines(data)
    if screened := data["screened"]:
        notes.append(
            f"With {screened['distinct']:,} distinct accesses in the buffer, the search estimated "
            f"each of the {data['tried']} changes on a sample of {screened['sample']:,} accesses "
            f"and counted the best {screened['counted']} in full."
        )
    if data["found"] == 0:
        notes.append(data["note"])
        if data["data_dependent"] and _no_layout_helps(data):
            notes.append(text_view.DATA_DEPENDENT)
    if left := data["launch_left_out"]:
        fixes = "fix" if left == 1 else "fixes"
        notes.append(
            f"--same-launch left out {left} {fixes} that lower the blocks per SM or pass the "
            "shared memory limit of a block."
        )
    if data["changes"] and data["launch"] is None:
        notes.append(NO_LAUNCH_FACTS)
    elif data["changes"] and (registers := data["launch"]["registers"]):
        notes.append(
            f"The launch lines assume the {registers} registers per thread of the recorded "
            "kernel; a fix can change that count, which a recording of the fixed kernel shows."
        )
    if timing_note:
        notes.append(timing_note)
    if notes:
        print()
        for line in notes:
            print(line)


def _no_layout_helps(data: dict) -> bool:
    """Return whether no change tried helps the conflicts that follow the input values.

    A change helps when it removes a tenth of their excess in more warps than luck does.
    The conflicts are those of the instructions of the search, or of every such
    instruction of a given buffer.
    """
    fewest = data["dependent_fewest"]
    return fewest is not None and fewest["excessive_before"] > 0 and not fewest["layout_helps"]


def _dependent_share(data: dict) -> str | None:
    """Return the line that says no layout removes conflicts that follow the input values.

    It appears when no change tried removes a tenth of the excess of the instructions of the
    search, or of every such instruction of a given buffer.
    """
    if not data["found"] or not _no_layout_helps(data):
        return None
    fewest = data["dependent_fewest"]
    before = fewest["excessive_before"]
    removed = before - fewest["fewest_excessive"]
    picked = [item for item in data["dependent_instructions"] if item["pc"] in fewest["pcs"]]
    first = before - sum(item["excessive_after"] for item in picked)
    part = summary_text.percent(removed, before)
    if removed <= 0:
        share = f"none of the {data['tried']} changes tried lowers their excess wavefronts"
    elif removed * ranking.MEANINGFUL_SHARE >= before:
        share = (
            f"the change that lowers them most, of the {data['tried']} tried, removes {part} "
            "of their excess wavefronts on the recorded input, but in too few warps to tell "
            "from luck"
        )
    elif first == removed:
        share = f"the best fix below removes {part} of their excess wavefronts"
    else:
        share = (
            f"the change that lowers them most, of the {data['tried']} tried, removes {part} "
            "of their excess wavefronts"
        )
    return (
        "No layout change removes these conflicts, since they follow the values that the "
        f"kernel reads: {share}."
    )


def _header_lines(data: dict) -> list[str]:
    """Return the instruction, the kernel, and the line of a search, its buffer, and its code."""
    kernel = text_view.printable(data["name"] or "the kernel")
    buffer = data["buffer"]
    found = f"buffer {buffer['start']:#x}+{buffer['size']}"
    origin = data["inferred"]
    if origin is None:
        lines = [f"fixes for {found} of {kernel}", found]
    else:
        pc = origin["pc"]
        where = f", line {origin['line']}" if origin["line"] is not None else ""
        instruction = text_view.printable(origin["instruction"])
        if instruction.startswith("shared "):
            instruction = f"the {instruction}"
        lines = [f"fixes for {instruction} at pc {pc} of {kernel}{where}"]
        if origin["source"]:
            lines.append(f"    {text_view.printable(origin['source'])}")
        found += f", the accesses of pc {pc}"
        if origin["grown"]:
            found += " and of the instructions that overlap them"
        lines.append(found)
    if data["changes"]:
        element = data["element_bytes"]
        lines.append(
            f"code for {element}-byte elements, T such as {codegen.ELEMENT_TYPES[element]}; "
            "--element picks another size"
        )
    return lines


def _fix_lines(number: int, item: dict, element: int) -> list[str]:
    """Return one numbered fix: its change, its counts, its code, and its launch line.

    The code names its element type when it differs from the `element` of the header.
    """
    indent = " " * (len(str(number)) + 2)
    before, after = item["excessive_sectors_before"], item["excessive_sectors_after"]
    sectors = f", excessive global sectors {before} -> {after}" if before != after else ""
    recorded = ""
    if item["warps_with_excess"] is not None:
        warps = item["warps_with_excess"]
        recorded = (
            f" on the recorded input, lower in {item['warps_lowered']} of {warps} "
            f"warp{'' if warps == 1 else 's'}"
        )
    lines = [
        f"{number}. {item['change']}",
        f"{indent}excessive wavefronts {item['excessive_before']} -> {item['excessive_after']}"
        f"{recorded}{sectors}, {item['extra_bytes']} extra bytes",
    ]
    if split := item["split_accesses"]:
        lines.append(f"{indent}{text_view.split_accesses_note(split['pcs'], split['into_bytes'])}")
    if kept := item["storage_order"]:
        lines.append(f"{indent}{kept['sentence']}")
    code = _code_lines(item["forms"], item["element_bytes"] != element)
    lines += [f"{indent}{line}" for line in code]
    if item["launch"] is not None:
        lines.append(f"{indent}launch: {item['launch']['sentence']}")
    return lines


def _passed_dependent_lines(data: dict) -> list[str]:
    """Return a line on the worse instruction whose conflicts follow the input, if passed over."""
    passed = data["inferred"]["passed_dependent"] if data["inferred"] else None
    if passed is None:
        return []
    where = f" at line {passed['line']}" if passed["line"] is not None else ""
    return [
        f"pc {passed['pc']}{where} has more excess wavefronts, {passed['excessive']:,}, which "
        f"follow the input values; suggest --pc {passed['pc']} ranks the changes on its "
        "recorded values."
    ]


def _passed_over_lines(data: dict) -> list[str]:
    """Return a line for each buffer that the inferred buffer won over."""
    origin = data["inferred"]
    if origin is None:
        return []
    pc = origin["pc"]
    lines = []
    for other in data["passed_over"]:
        what = (
            f"of the instructions that overlap pc {pc}" if other["grown"] else f"of pc {pc} alone"
        )
        lines.append(
            f"buffer {other['start']:#x}+{other['size']} {what} removes {other['removed']} "
            f"excess wavefronts, against {data['removed']} in this buffer"
        )
    return lines


def _dependence_lines(data: dict) -> list[str]:
    """Return the notes on the instructions of the buffer whose conflicts follow the input."""
    dependent = data["dependent_instructions"]
    if not dependent:
        return []
    if data["ranks_dependent"]:
        return [text_view.DATA_DEPENDENT_FIX] if data["found"] else []
    lines = []
    for item in dependent:
        before, after = item["excessive_before"], item["excessive_after"]
        counts = f"{before} excess wavefronts"
        if data["found"] and after != before:
            verb = "raises" if after > before else "lowers"
            counts += f", which the first fix {verb} to {after}"
        elif data["found"]:
            counts += ", which the first fix leaves as they are"
        lines.append(
            f"the ranking leaves out pc {item['pc']}, whose conflicts follow the input "
            f"values: {counts}"
        )
        if item["layout_helps"]:
            removed = before - item["fewest_excessive"]
            lines.append(
                f"On its recorded values, {item['fewest_change']} removes "
                f"{summary_text.percent(removed, before)} of the excess of pc {item['pc']}, "
                f"lower in {item['fewest_warps_lowered']} of "
                f"{item['fewest_warps_with_excess']} warps, and suggest --pc {item['pc']} "
                "ranks the changes by them."
            )
    return lines


def _code_lines(forms: list[dict], with_type: bool = False) -> list[str]:
    """Return the index expression of a change and its declaration, without comment lines.

    `with_type` keeps the comment line that names the element type of the declaration.
    """
    labels = {form["label"]: form["code"] for form in forms}
    index = next((label for label in labels if label.startswith("Index i")), None)
    label = index or "Byte offset o inside the buffer"
    found = [f"{label[0].lower()}{label[1:]}: {labels[label]}"]
    for name, code in labels.items():
        if name == "Declaration" or name.startswith("Rows of"):
            found += [
                line
                for line in code.splitlines()
                if not line.startswith("//") or (with_type and line.startswith("// T is"))
            ]
    return found
