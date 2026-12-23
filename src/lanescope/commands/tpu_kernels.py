import argparse
import dataclasses
import json
import pathlib
from typing import Any

from lanescope.commands import argument_types
from lanescope.tpu import chips, reports, targets, variant_runs

TARGET_HELP = "a Python file with the function to compile, kernel unless :FUNCTION names another"


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare tpu with its actions check, suggest, and time."""
    tpu = commands.add_parser(
        "tpu",
        help="check the Pallas kernels of a JAX function for a TPU, on a machine without one",
        description="Compile the Pallas kernels of a JAX function for a TPU, on a machine without"
        " one, and read what the TPU compiler reports.",
    )
    actions = tpu.add_subparsers(metavar="action")
    check = actions.add_parser(
        "check",
        help="show the estimated cycles, spills, VMEM buffers, and busiest source lines",
    )
    suggest = actions.add_parser(
        "suggest",
        help="compile each combination of --try values and rank them by the estimated cycles",
    )
    timing = actions.add_parser(
        "time",
        help="run each combination of --try values on this TPU and rank them by time",
    )
    for parser in (check, suggest, timing):
        parser.add_argument("target", metavar="FILE[:FUNCTION]", help=TARGET_HELP)
        parser.add_argument(
            "--inputs",
            default="inputs",
            metavar="NAME",
            help="the shapes and dtypes of the arguments, or a function that returns them",
        )
        parser.add_argument(
            "--set",
            dest="fixed",
            action="append",
            default=[],
            type=_assignment,
            metavar="NAME=VALUE",
            help="a keyword value for the function",
        )
        parser.add_argument("--json", type=pathlib.Path, metavar="FILE", help="write the result")
    for parser in (check, suggest):
        parser.add_argument(
            "--chip", choices=sorted(chips.CHIPS), default=chips.DEFAULT_CHIP, help="TPU generation"
        )
        parser.add_argument(
            "--timeout",
            type=argument_types.positive_count,
            default=600,
            metavar="SECONDS",
            help="stop the compile of a setting after this time",
        )
    for parser in (suggest, timing):
        parser.add_argument(
            "--try",
            dest="choices",
            action="append",
            default=[],
            type=_choices,
            metavar="NAME=V1,V2",
            help="values of a keyword to try, where several --try give every combination",
        )
    check.add_argument(
        "--lines", type=argument_types.positive_count, default=8, metavar="N", help="source lines"
    )
    suggest.add_argument(
        "--top", type=argument_types.positive_count, default=10, metavar="N", help="settings shown"
    )
    suggest.add_argument(
        "--jobs",
        type=argument_types.positive_count,
        default=variant_runs.default_jobs(),
        metavar="N",
        help="compiles at a time, by default as many as the processors and the free memory allow",
    )
    timing.add_argument(
        "--repeats", type=argument_types.positive_count, default=10, metavar="N", help="samples"
    )
    timing.add_argument(
        "--calls",
        type=argument_types.positive_count,
        default=10,
        metavar="N",
        help="calls per sample",
    )
    check.set_defaults(run=_check)
    suggest.set_defaults(run=_suggest)
    timing.set_defaults(run=_time)
    tpu.set_defaults(run=lambda _: tpu.print_help() or 0)


def _check(args: argparse.Namespace) -> int:
    target = targets.parse_target(args.target, args.inputs)
    chip = chips.CHIPS[args.chip]
    compiled = variant_runs.compile_target(
        target, chip, dict(args.fixed), [], jobs=1, timeout=args.timeout
    )
    print(reports.check_report(compiled, args.lines), end="")
    _write_json(args.json, compiled)
    return 0 if not compiled.current.error else 1


def _suggest(args: argparse.Namespace) -> int:
    if not args.choices:
        raise ValueError("lanescope tpu suggest needs at least one --try NAME=V1,V2")
    target = targets.parse_target(args.target, args.inputs)
    fixed = dict(args.fixed)
    _check_overlap(fixed, args.choices)
    chip = chips.CHIPS[args.chip]
    compiled = variant_runs.compile_target(
        target, chip, fixed, args.choices, args.jobs, args.timeout
    )
    names = [name for name, _ in args.choices]
    print(reports.suggest_report(compiled, names, args.top), end="")
    _write_json(args.json, compiled)
    settings = [compiled.current, *compiled.others]
    return 0 if any(variant.cycles is not None for variant in settings) else 1


def _time(args: argparse.Namespace) -> int:
    target = targets.parse_target(args.target, args.inputs)
    fixed = dict(args.fixed)
    _check_overlap(fixed, args.choices)
    settings = [fixed, *targets.variants(args.choices, fixed)] if args.choices else [fixed]
    device, timed = variant_runs.time_target(target, settings, args.repeats, args.calls)
    names = [name for name, _ in args.choices]
    samples = f"the median of {args.repeats} samples of {args.calls} calls, taken in rounds"
    print(reports.time_report(target, device, timed, names, samples), end="")
    _write_json(args.json, {"target": target, "device": device, "settings": timed})
    return 0


def _check_overlap(fixed: dict[str, Any], choices: list[tuple[str, list[Any]]]) -> None:
    both = sorted(set(fixed) & {name for name, _ in choices})
    if both:
        raise ValueError(f"{', '.join(both)} takes --set or --try, not both")


def _write_json(path: pathlib.Path | None, result: object) -> None:
    if path is not None:
        fields = _plain(result) if dataclasses.is_dataclass(result) else result
        payload = {**fields, "versions": variant_runs.installed_versions()}
        path.write_text(json.dumps(payload, indent=1, default=_plain) + "\n")


def _plain(value: object) -> object:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return str(value)


def _assignment(text: str) -> tuple[str, targets.Value]:
    try:
        return targets.parse_assignment(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _choices(text: str) -> tuple[str, list[targets.Value]]:
    try:
        return targets.parse_choices(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
