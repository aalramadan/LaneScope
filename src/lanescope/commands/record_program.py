import argparse
import contextlib
import math
import pathlib
import re
import shlex
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Iterator

from lanescope import kernel_names, kernel_times
from lanescope.commands import argument_types
from lanescope.cuda.driver import Driver
from lanescope.cuda.toolchain import cache_folder, find_toolchain
from lanescope.recorder import capture
from lanescope.recorder.build import build_recorder
from lanescope.summary_text import quoted
from lanescope.text_view import plural, recorded_elsewhere_note

# A recording with more traces than this prints their count in place of their paths.
LISTED_TRACES = 10
# The seconds between two lines on the launches that a running program has saved so far.
PROGRESS_SECONDS = 5.0
# What record writes into its folder before the program saves a launch. A folder that
# record made and that holds nothing else goes when the program saves none.
OWN_ENTRY = re.compile(r"build|run\.json|\.?recording\.json(\.part)?|process-\d+")
EARLIER_TRACE = re.compile(r"trace-\d+\.npz")
UNREADABLE_MODULE = "nvdisasm cannot read"
# __cxa_demangle, which the recorder reads the C++ form of a kernel name with, gives up on longer
# mangled names, as GCC 16 does. The recorder then runs c++filt or another demangler.
DEMANGLED_LENGTH = 1_024


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare build, record, and import."""
    recorder = commands.add_parser("build", help="build the recorder for a GPU architecture")
    recorder.add_argument("--out", type=pathlib.Path, required=True, help="folder for the build")
    recorder.add_argument("--arch", help="such as sm_89, the local GPU by default")
    recorder.set_defaults(run=_build_recorder_files)

    run = commands.add_parser("record", help="run a CUDA program under the recorder")
    run.add_argument(
        "--out", type=pathlib.Path, required=True, help="folder for launches and traces"
    )
    run.add_argument("--arch", help="such as sm_89, the local GPU by default")
    run.add_argument(
        "--ctas",
        type=argument_types.ctas,
        default=(0, 64),
        help="FIRST:COUNT of the CTAs to record, 0:64 by default",
    )
    run.add_argument(
        "--kernel",
        default="",
        help="record only kernels whose name holds this text, in its C++ or its mangled form. "
        f"The C++ form of a mangled name longer than {DEMANGLED_LENGTH:,} characters needs "
        f"{', '.join(kernel_names.DEMANGLERS[:-1])}, or {kernel_names.DEMANGLERS[-1]} on PATH",
    )
    run.add_argument(
        "--capacity",
        type=argument_types.capacity,
        default=1 << 18,
        help="records kept per launch, 262144 by default, up to 2^26. Once a launch fills them, "
        "the next launches of its kernel on the same grid and block get room for all its "
        "accesses where the memory and the disk allow it",
    )
    run.add_argument(
        "--launches",
        type=argument_types.positive_count,
        metavar="N",
        help="record only the first N launches of each kernel of each module",
    )
    run.add_argument(
        "--progress",
        action="store_true",
        help="print the launches saved so far every few seconds also when stderr is no terminal",
    )
    run.add_argument("command", nargs=argparse.REMAINDER, help="-- program and its arguments")
    run.set_defaults(run=_record)

    imports = commands.add_parser("import", help="turn the launch files of a recording into traces")
    imports.add_argument("folder", type=pathlib.Path, help="folder of a recording")
    imports.add_argument(
        "--prune",
        action="store_true",
        help="remove the launch files that became traces, after which import cannot run again",
    )
    imports.set_defaults(run=_import_launch_files)


def _build_recorder_files(args: argparse.Namespace) -> int:
    built = build_recorder(args.out, args.arch or _local_arch())
    print(f"library {built.library}")
    print(f"patches {built.patches}")
    return 0


def _record(args: argparse.Namespace) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("give the program to record after --")
    made = not args.out.exists()
    built = build_recorder(args.out / "build", args.arch or _local_arch(), cache=cache_folder())
    settings = {
        "kernel": args.kernel,
        "ctas": list(args.ctas),
        "capacity": args.capacity,
        "launches": args.launches or 0,
    }
    replaced = _earlier_traces(args.out)
    kernel_times.write_stored_command(args.out, command, settings=settings)
    print(
        f"lanescope: recording the memory accesses of the kernels that {shlex.join(command)} "
        "launches. The program runs slower under the recorder than on its own.",
        file=sys.stderr,
        flush=True,
    )
    if replaced:
        print(
            f"lanescope: this recording replaces the {plural(replaced, 'trace')} of the earlier "
            f"one in {args.out}.",
            file=sys.stderr,
            flush=True,
        )
    try:
        with _progress_lines(args.out, args.progress):
            status = capture.record_command(
                command,
                built,
                args.out,
                capacity=args.capacity,
                ctas=args.ctas,
                kernel=args.kernel,
                launches=args.launches or 0,
            )
    except OSError as error:
        reason = error.strerror or str(error)
        raise ValueError(
            f"could not start {command[0]}: {reason}.{_left_folder(args.out, made)}"
        ) from error
    except KeyboardInterrupt:
        if left := capture.launch_files(args.out):
            print(
                f"lanescope: lanescope import {quoted(args.out)} turns the "
                f"{plural(len(left), 'launch file')} that the program left into traces.",
                file=sys.stderr,
            )
        else:
            _left_folder(args.out, made)
        raise
    launches = capture.launch_files(args.out)
    manifest = capture.recording_manifest(args.out)
    if status:
        # subprocess reports a program that a signal kills by the negative signal number.
        ending = f"was killed by signal {-status}" if status < 0 else f"exited with status {status}"
        # A failing program may exit before the recorder saves its last launches, so its
        # launch files wait for an import by hand.
        found = (
            f"lanescope import {quoted(args.out)} turns the launch files it left into traces."
            if launches
            else f"{_no_launch_reason(manifest, args.kernel)}.{_left_folder(args.out, made)}"
        )
        raise ValueError(f"the program {ending}. {found}")
    if not launches:
        raise ValueError(
            f"the recording holds no launch. {_no_launch_reason(manifest, args.kernel)}."
            f"{_left_folder(args.out, made)}"
        )
    imported, disassembled, unread = _import_traces(args.out)
    left_out = int(manifest.get("beyond_limit", 0)) if manifest else 0
    _report_traces(
        args.out,
        imported,
        disassembled,
        unread,
        (args.capacity, tuple(args.ctas)),
        (left_out, args.launches or 0),
    )
    unended = sum(not process["ended"] for process in manifest["processes"]) if manifest else 0
    if unended:
        print(
            f"lanescope: {plural(unended, 'process')} of the program ended "
            "through _exit or a signal, without the exit handler of the recorder. Their launches "
            "after their last synchronization have no launch files.",
            file=sys.stderr,
        )
    return 0


def _earlier_traces(folder: pathlib.Path) -> int:
    """Return the traces of an earlier recording in a folder, which a new recording replaces."""
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.iterdir() if EARLIER_TRACE.fullmatch(path.name))


@contextlib.contextmanager
def _progress_lines(folder: pathlib.Path, asked: bool) -> Iterator[None]:
    """Print the launches saved so far every few seconds while the block runs.

    A terminal gets one line that each count overwrites, and other output a line per count,
    only on request.
    """
    terminal = sys.stderr.isatty()
    if not (terminal or asked):
        yield
        return
    stop = threading.Event()
    start = time.monotonic()
    shown = threading.Event()

    def report() -> None:
        while not stop.wait(PROGRESS_SECONDS):
            saved = len(capture.launch_files(folder))
            text = (
                f"lanescope: {plural(saved, 'launch')} saved after {time.monotonic() - start:.0f} s"
            )
            print(f"\r{text}\033[K" if terminal else text, end="" if terminal else "\n",
                  file=sys.stderr, flush=True)  # fmt: skip
            shown.set()

    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        if terminal and shown.is_set():
            print("\r\033[K", end="", file=sys.stderr, flush=True)


def _left_folder(folder: pathlib.Path, made: bool) -> str:
    """Remove a folder that record made and filled with its own files alone, or say why it stays.

    Return the sentence that the message of a recording without launches ends with.
    """
    if not folder.is_dir():
        return ""
    others = [path.name for path in folder.iterdir() if not OWN_ENTRY.fullmatch(path.name)]
    if made and not others:
        shutil.rmtree(folder, ignore_errors=True)
        return ""
    why = "it held files before this recording" if not made else "it holds other files"
    return f" The folder {folder} stays, since {why}."


def _long_names_hint(kernels: list[str]) -> str:
    """Return the sentence on kernel names whose C++ form no demangler of the PATH gives, or ""."""
    long_name = any(name.startswith("_Z") and len(name) > DEMANGLED_LENGTH for name in kernels)
    if not long_name or any(shutil.which(name) for name in kernel_names.DEMANGLERS):
        return ""
    return (
        f". The C++ form of a mangled name longer than {DEMANGLED_LENGTH:,} characters needs "
        "c++filt, which the package binutils holds. Without it, such a name matches --kernel "
        "only by a part of its mangled form, such as the kernel name without its template "
        "arguments"
    )


def _no_launch_reason(manifest: dict | None, kernel: str) -> str:
    """Return why a recording holds no launch files, from the manifest of its processes."""
    if not manifest or not manifest.get("seen"):
        return "The program launched no kernel that the recorder saw"
    if manifest.get("filtered") == manifest["seen"]:
        names = kernel_names.readable(manifest.get("kernels", []))
        listed = ", ".join(kernel_names.short_name(names[name]) for name in manifest["kernels"][:5])
        return (
            f"No kernel name holds {kernel!r}. The program made {manifest['seen']:,} launches "
            f"of kernels such as {listed}. --kernel matches any part of the C++ name of a "
            "kernel with the same capitals, such as gemm in void gemm<128>(float*)"
            f"{_long_names_hint(manifest['kernels'])}"
        )
    if manifest.get("outside_ctas") == manifest["seen"] - manifest.get("filtered", 0):
        first = (manifest.get("ctas") or [0])[0]
        return (
            f"Every launch has fewer CTAs than the first one of --ctas, {first}. "
            "Record again with a smaller first CTA, such as --ctas 0:64"
        )
    return "The recorder gave no launch a buffer, for the reasons in its messages above"


def _import_traces(folder: pathlib.Path) -> tuple[list[capture.ImportedTrace], bool, bool]:
    """Import a recording and return its traces, whether nvdisasm was found, and whether it
    failed on a module."""
    disassemblers = find_toolchain().disassemblers
    if not disassemblers:
        print(f"lanescope: {capture.missing_disassembler_note()}", file=sys.stderr)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        imported = capture.import_traces(folder, disassemblers)
    found = [str(item.message) for item in caught]
    for message in _import_messages(found):
        print(f"lanescope: {message}", file=sys.stderr)
    return imported, bool(disassemblers), any(item.startswith(UNREADABLE_MODULE) for item in found)


def _import_messages(found: list[str]) -> list[str]:
    """Return the messages of an import, with the modules that nvdisasm cannot read in one."""
    unread = [message for message in found if message.startswith(UNREADABLE_MODULE)]
    messages = [message for message in found if not message.startswith(UNREADABLE_MODULE)]
    if len(unread) > 1:
        more = len(unread) - 1
        unread = [f"{unread[0]} nvdisasm cannot read {plural(more, 'more module')} either."]
    return unread + messages


def _import_launch_files(args: argparse.Namespace) -> int:
    if not args.folder.is_dir():
        raise ValueError(f"no such folder: {args.folder}. import takes the folder of a recording")
    imported, disassembled, unread = _import_traces(args.folder)
    if not imported:
        raise ValueError(f"{args.folder} holds no launch files")
    manifest = capture.recording_manifest(args.folder) or {}
    ctas = manifest.get("ctas") or (0, 64)
    _report_traces(
        args.folder, imported, disassembled, unread, (int(manifest.get("capacity", 0)), tuple(ctas))
    )
    if args.prune:
        removed = capture.prune_launch_files(imported)
        print(f"removed {plural(removed, 'launch file')} that became traces")
    return 0


def _report_traces(
    folder: pathlib.Path,
    imported: list[capture.ImportedTrace],
    disassembled: bool,
    unread_modules: bool = False,
    settings: tuple[int, tuple[int, int]] = (0, (0, 64)),
    left_out: tuple[int, int] = (0, 0),
) -> None:
    """Print the traces of a recording, what limits their counts, and the next command.

    `settings` holds the --capacity and the --ctas of the recording, `left_out` holds the
    launches that --launches left without a trace and its value, and `unread_modules` says
    that nvdisasm could not read some modules, whose traces then lack their instruction
    listing.
    """
    paths = [trace.trace for trace in imported]
    facts = [trace.facts for trace in imported]
    if len(paths) <= LISTED_TRACES:
        for path in paths:
            print(f"wrote {path}")
    else:
        print(f"wrote {plural(len(paths), 'trace')} to {folder}")
    if left_out[0]:
        first = "the first launch" if left_out[1] == 1 else f"the first {left_out[1]}"
        print(
            f"left out {plural(left_out[0], 'later launch')}, since --launches {left_out[1]} "
            "records "
            f"{first} of each kernel"
        )
    launches = plural(len(paths), "launch")
    unlisted = sum(unread_modules and not item.listing and not item.lines for item in facts)
    without = sum(not item.lines for item in facts) - unlisted
    if disassembled and unlisted:
        print(
            f"lanescope: no source lines in {unlisted} of {launches}, since nvdisasm could not "
            "read their modules, as with kernels that a library such as PyTorch ships. A build "
            "with -lineinfo does not change that, and their counts stay.",
            file=sys.stderr,
        )
    if disassembled and without:
        print(
            f"lanescope: no source lines in {without} of {launches}, since their kernels were "
            "built without line tables. For kernels that you build, -lineinfo, such as "
            "nvcc -lineinfo, gives the line of each instruction.",
            file=sys.stderr,
        )
    lost = [item.dropped for item in facts if item.dropped]
    if lost:
        elsewhere = capture.recorded_elsewhere([(item.shape, item.dropped) for item in facts])
        # The recorder itself names the launches that lost their room to the rest of a graph.
        wanting = [
            item
            for item, whole in zip(facts, elsewhere, strict=True)
            if item.dropped and not whole and not item.crowded_out
        ]
        advice = f" {_overflow_advice(wanting, *settings)}" if wanting else ""
        print(
            f"lanescope: the record buffer filled up in {len(lost)} of {launches} and left out "
            f"{plural(sum(lost), 'access')}, therefore their counts are low."
            f"{recorded_elsewhere_note(sum(elsewhere), len(lost))}{advice}",
            file=sys.stderr,
        )
    shown = quoted(folder)
    timing = (
        f"lanescope time {shown} times its kernels without the recorder, "
        if (folder / kernel_times.RUN_FILE).is_file()
        else ""
    )
    if len(paths) > 1:
        print(
            f"Next, lanescope summary {shown} ranks the conflicts of all {len(paths)} launches, "
            f"{timing}and lanescope gui {shown} opens them in the browser."
        )
    elif paths:
        print(
            f"Next, lanescope explain {quoted(paths[0])} lists its memory instructions, worst "
            f"first, {timing}and lanescope gui {shown} opens it in the browser."
        )


def _overflow_advice(facts: list[capture.TraceFacts], capacity: int, ctas: tuple[int, int]) -> str:
    """Return the capacity that the largest launch needs, or the CTAs that fit, to record anew."""
    # A launch needs one record for every access it made, kept or left out.
    worst = max(facts, key=lambda item: item.records + item.dropped)
    needed = worst.records + worst.dropped
    first, count = ctas
    if worst.grid:
        count = min(count, max(1, math.prod(worst.grid) - first))
    largest = min(argument_types.MAX_CAPACITY, capture.largest_capacity())
    fits = min(needed, largest)
    fewer = max(1, count * (capacity if capacity and needed <= largest else fits) // needed)
    ctas_advice = f"fewer CTAs, such as --ctas {first}:{fewer}" if fewer < count else ""
    if needed <= largest:
        return f"Record again with --capacity {needed}" + (
            f", or with {ctas_advice}." if ctas_advice else "."
        )
    # The CTAs that are left may still need more records than the last recording kept.
    scaled = math.ceil(needed * fewer / count)
    with_capacity = f"--capacity {scaled} and " if capacity and scaled > capacity else ""
    return (
        f"The largest launch needs --capacity {needed}, more than the {largest} that fit in "
        "half the memory of this machine. Record again with "
        + (
            f"{with_capacity}{ctas_advice}, or with --kernel."
            if ctas_advice
            else "--kernel or a smaller input."
        )
    )


def _local_arch() -> str:
    driver = Driver()
    arch = driver.arch()
    driver.close()
    return arch
