import argparse
import os
import signal
import sys
from collections.abc import Sequence

from lanescope import __version__
from lanescope.commands import (
    calibration_bench,
    compare_recordings,
    environment_check,
    layout_changes,
    nsight_check,
    record_program,
    servers,
    time_program,
    tpu_kernels,
    trace_views,
    transpose_demo,
    write_html_report,
)
from lanescope.cuda.driver import DriverError
from lanescope.cuda.nvrtc import CompileError
from lanescope.cuda.toolchain import ToolchainError
from lanescope.nsight.validate import ValidationError
from lanescope.recorder.build import BuildError

ERRORS = (
    ValueError, OSError, ImportError, BuildError, CompileError, DriverError, ToolchainError,
    ValidationError,
)  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit status, or print the help without a command."""
    parser = _parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "run"):
        parser.print_help()
        return 0
    try:
        status = args.run(args)
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader, such as head, has stopped, and the output left at the exit goes nowhere.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 128 + signal.SIGPIPE
    except ERRORS as error:
        print(f"lanescope: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("lanescope: stopped by Ctrl+C", file=sys.stderr)
        return 128 + signal.SIGINT
    return status


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lanescope",
        description="Explain the shared and global memory counters of a CUDA kernel trace.",
    )
    parser.add_argument("--version", action="version", version=f"lanescope {__version__}")
    commands = parser.add_subparsers(metavar="command")
    # The order of these calls is the order of the commands in --help.
    trace_views.add_parsers(commands)
    layout_changes.add_parsers(commands)
    write_html_report.add_parsers(commands)
    transpose_demo.add_parsers(commands)
    record_program.add_parsers(commands)
    time_program.add_parsers(commands)
    compare_recordings.add_parsers(commands)
    tpu_kernels.add_parsers(commands)
    calibration_bench.add_parsers(commands)
    nsight_check.add_parsers(commands)
    environment_check.add_parsers(commands)
    servers.add_parsers(commands)
    return parser
