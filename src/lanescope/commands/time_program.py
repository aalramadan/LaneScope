import argparse
import pathlib
import sys
import tempfile

from lanescope import kernel_names, kernel_times
from lanescope.commands import argument_types
from lanescope.cuda.toolchain import cache_folder
from lanescope.recorder import capture
from lanescope.recorder.build import build_kernel_timer
from lanescope.summary_text import (
    MODULES_MARK,
    MODULES_NOTE,
    duration,
    duration_range,
    percent,
    quoted,
)
from lanescope.text_view import plural, printable

USAGE = "lanescope time [-h] [--rounds N] FOLDER [FOLDER ...] [-- command ...]"
TABLE_HEADER = "{:>12}  {:>7}  {:>8}  {:>18}  kernel"


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare time."""
    timing = commands.add_parser(
        "time",
        usage=USAGE,
        help="time every kernel of the stored command of each folder, without the recorder",
    )
    _add_rounds(timing)
    # A list of folders before -- would take the command too, so the folders and the
    # command arrive as one list that _time splits.
    timing.add_argument(
        "arguments",
        nargs=argparse.REMAINDER,
        metavar="FOLDER",
        help="recording folders, or one folder and the program to time after --",
    )
    timing.set_defaults(run=_time)


def _add_rounds(parser: argparse.ArgumentParser, default: int = 5) -> None:
    parser.add_argument(
        "--rounds",
        type=argument_types.positive_count,
        metavar="N",
        default=default,
        help="runs of each folder, %(default)s by default, taken in turns over the folders",
    )


def _time(args: argparse.Namespace) -> int:
    split = args.arguments.index("--") if "--" in args.arguments else len(args.arguments)
    folders_parser = argparse.ArgumentParser(prog="lanescope time", usage=USAGE)
    folders_parser.add_argument("folders", nargs="+", type=pathlib.Path)
    _add_rounds(folders_parser, args.rounds)
    parsed = folders_parser.parse_intermixed_args(args.arguments[:split])
    command = args.arguments[split + 1 :]
    folders: list[pathlib.Path] = parsed.folders
    if command and len(folders) != 1:
        raise ValueError("a program after -- takes exactly one folder, which stores it")
    for folder in folders:
        _check_folder(folder, bool(command))
    if not command:
        for folder in folders:
            kernel_times.read_stored_command(folder)

    def report(round_index: int, folder: pathlib.Path, seconds: float) -> None:
        print(
            f"round {round_index + 1} of {parsed.rounds}: {folder} ran in {seconds:.2f} s",
            flush=True,
        )

    # The timer builds outside the folders, which a failed timing leaves as they were.
    with tempfile.TemporaryDirectory(prefix="lanescope-timer-") as build:
        timer = build_kernel_timer(pathlib.Path(build), cache=cache_folder())
        results = kernel_times.time_folders(
            folders, timer, parsed.rounds, report, [command] if command else None
        )
    for folder, result in zip(folders, results, strict=True):
        print()
        _print_kernel_times(folder, result)
        print(f"wrote {folder / kernel_times.TIMES_FILE}")
    return 0


def _check_folder(folder: pathlib.Path, with_command: bool) -> None:
    """Raise ValueError for a folder that a timing cannot use, before any round runs."""
    if folder.exists() and not folder.is_dir():
        if folder.suffix == ".npz":
            raise ValueError(
                f"{folder} is a trace file. lanescope time takes its recording folder, such as "
                f"lanescope time {quoted(folder.parent)}"
            )
        raise ValueError(f"{folder} is a file. lanescope time takes a recording folder")
    if not folder.exists() and not with_command:
        raise ValueError(
            f"no such folder: {folder}. lanescope record --out {quoted(folder)} -- ./my_app "
            "records a program and keeps its command for lanescope time."
        )


def _print_kernel_times(folder: pathlib.Path, result: dict) -> None:
    kernels = kernel_times.ranked(result)
    names = kernel_names.readable(kernel.name for kernel in kernels)
    total = kernel_times.median_total(result)
    rounds = result["rounds"]
    print(
        f"{printable(folder)}: {plural(len(kernels), 'kernel')}, "
        f"{duration(total)} of kernel time, median of {plural(rounds, 'round')}"
    )
    print(TABLE_HEADER.format("median", "of time", "launches", "range over rounds"))
    for kernel in kernels:
        shared = f" {MODULES_MARK}" if kernel.modules > 1 else ""
        print(
            f"{duration(kernel.median_ns) + shared:>12}  "
            f"{percent(round(kernel.median_ns), round(total)):>7}  "
            f"{kernel.launches:>8,}  "
            f"{_rounds_range(kernel):>18}  "
            f"{printable(kernel_names.short_name(names[kernel.name]))}"
        )
        if not kernel.even_launches:
            launches = ", ".join(str(n) for n in result["kernels"][kernel.name]["launches"])
            print(
                "lanescope: the launches of "
                f"{printable(kernel_names.short_name(names[kernel.name]))} "
                f"in {printable(folder)} "
                f"differ between rounds ({launches}). Its median compares rounds of unequal work.",
                file=sys.stderr,
            )
    if any(kernel.modules > 1 for kernel in kernels):
        print(MODULES_NOTE)
    if untimed := sum(result.get("untimed_launches", [])):
        print(
            f"lanescope: CUPTI gave no time for {plural(untimed, 'launch')} in "
            f"{printable(folder)}, "
            "which its times leave out.",
            file=sys.stderr,
        )
    _warn_of_recorded_kernels_without_time(folder, result)
    if unfinished := sum(result.get("unfinished_processes", [])):
        print(
            f"lanescope: {plural(unfinished, 'process')} in the "
            f"{plural(rounds, 'round')} of {printable(folder)} ended through "
            "_exit or a signal, without the exit handler of the timer. Their kernel times stop "
            f"at the last flush of the timer, which runs every {kernel_times.FLUSH_SECONDS:g} s.",
            file=sys.stderr,
        )


def _warn_of_recorded_kernels_without_time(folder: pathlib.Path, result: dict) -> None:
    """Warn of the kernels of the recording in a folder that ran in no round of its timing.

    A program that the timing runs in another environment, such as one without the build of
    a library, may launch other kernels than those that the recorder saw.
    """
    seen = capture.seen_kernels(folder)
    missing = [name for name in seen if name not in result["kernels"]]
    if not missing:
        return
    manifest = printable(folder / capture.MANIFEST)
    first = printable(kernel_names.short_name(kernel_names.readable(missing[:1])[missing[0]]))
    if len(seen) == 1:
        lead = f"the kernel {first} that {manifest} names ran in no round of the timing."
    else:
        lead = (
            f"{len(missing)} of the {len(seen)} kernels that {manifest} names ran in no round "
            f"of the timing, such as {first}."
        )
    print(
        f"lanescope: {lead} The timing runs the stored command in the current environment, "
        "which may differ from that of the recording.",
        file=sys.stderr,
    )


def _rounds_range(kernel: kernel_times.KernelTime) -> str:
    """Return the fastest and the slowest round of a kernel in the unit of its median."""
    return duration_range(kernel.fastest_round_ns, kernel.slowest_round_ns, kernel.median_ns)
