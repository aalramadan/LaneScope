import argparse
import json
import pathlib
import sys

from lanescope.commands import argument_types, calibration_bench
from lanescope.cuda import nvrtc
from lanescope.cuda.driver import Driver, version_text
from lanescope.cuda.toolchain import cache_folder, find_toolchain
from lanescope.nsight import installer
from lanescope.nsight.example_checks import validate_examples
from lanescope.nsight.validate import (
    DEFAULT_CAPACITY,
    EVERY_CTA,
    SUMMARY,
    matched_counts,
    validate_against_nsight,
    validate_program,
)

# What validate says on stderr as each stage of the check starts.
STAGES = {
    "recording": "recording every access of the run under Compute Sanitizer (stage 1 of 3)",
    "nsight": "measuring the same run with Nsight Compute (stage 2 of 3)",
    "comparing": "comparing the counts of LaneScope with those of Nsight Compute (stage 3 of 3)",
}


def add_parsers(commands: argparse._SubParsersAction) -> None:
    """Declare validate, gpu-info, and get-ncu."""
    check = commands.add_parser(
        "validate", help="compare LaneScope with Nsight Compute on the local GPU"
    )
    check.add_argument("--out", type=pathlib.Path, required=True, help="folder for every result")
    check.add_argument("--arch", help="such as sm_89, the local GPU by default")
    calibration_bench.add_random_options(check)
    check.add_argument(
        "--kernel",
        default="",
        help="with a program, compare only kernels whose name holds this text",
    )
    check.add_argument(
        "--capacity",
        type=argument_types.capacity,
        help=f"with a program, records kept per launch, {DEFAULT_CAPACITY} by default",
    )
    check.add_argument(
        "--ctas",
        type=argument_types.ctas,
        help="with a program, FIRST:COUNT of the CTAs to record, every CTA by default, as "
        "Nsight Compute counts them. Only the launches whose CTAs it keeps whole are compared",
    )
    check.add_argument(
        "--launches",
        type=argument_types.positive_count,
        metavar="N",
        help="with a program, record and profile only the first N launches of each kernel",
    )
    check.add_argument(
        "--examples",
        type=pathlib.Path,
        metavar="FOLDER",
        help="check the example programs of a LaneScope checkout in FOLDER, such as examples, "
        "each in a folder of its own",
    )
    check.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="-- program and its arguments, the bench by default",
    )
    check.set_defaults(run=_validate)

    info = commands.add_parser(
        "gpu-info", help="print the GPU, its driver, and the CUDA tools found"
    )
    info.add_argument(
        "--cuda-version", action="store_true", help="print only the driver CUDA version"
    )
    info.set_defaults(run=_gpu_info)

    fetch = commands.add_parser(
        "get-ncu",
        help="download Nsight Compute for the local driver into ~/.cache/lanescope, "
        "or LANESCOPE_CACHE, without root",
    )
    fetch.add_argument(
        "--cuda-version",
        type=argument_types.cuda_version,
        help="such as 12.9, the driver's version by default; a download even when ncu is found",
    )
    fetch.add_argument(
        "--force", action="store_true", help="download again, even when ncu is found"
    )
    fetch.set_defaults(run=_get_ncu)


def _validate(args: argparse.Namespace) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.examples and (command or args.random):
        raise ValueError("--examples runs the example programs, without a program after --")
    if command and args.random:
        raise ValueError("random lane patterns apply only to the bench, not to a program")
    given = [name for name in ("capacity", "ctas", "launches") if getattr(args, name) is not None]
    if given and not command:
        raise ValueError(f"--{given[0]} applies only to a program, given after --")
    if args.examples:
        summary = validate_examples(args.examples, args.out, args.arch, progress=_say_stage)
        print(summary.read_text().rstrip())
        print(f"wrote {summary}")
        return 0
    if command:
        summary = validate_program(
            args.out,
            command,
            args.kernel,
            args.arch,
            progress=_say_stage,
            capacity=args.capacity or DEFAULT_CAPACITY,
            ctas=args.ctas or EVERY_CTA,
            launches=args.launches or 0,
        )
    else:
        summary = validate_against_nsight(
            args.out, args.arch, random_count=args.random, seed=args.seed, progress=_say_stage
        )
    print(summary.read_text())
    print(_verdict(summary.parent / SUMMARY))
    print(f"wrote {summary}")
    return 0


def _say_stage(stage: str) -> None:
    print(f"lanescope: {STAGES[stage]}", file=sys.stderr, flush=True)


def _verdict(rows_file: pathlib.Path) -> str:
    """Return the one line that sums up a check from the rows it wrote."""
    matched, total = matched_counts(json.loads(rows_file.read_text())["rows"])
    if not total:
        return "LaneScope compared no instruction counts with Nsight Compute. The report says why."
    return f"LaneScope matches Nsight Compute in {matched:,} of {total:,} instruction counts."


def _gpu_info(args: argparse.Namespace) -> int:
    driver = Driver()
    version = driver.version()
    if args.cuda_version:
        print(version_text(version))
        return 0
    print(f"GPU {driver.name()}, {driver.arch()}, driver CUDA version {version_text(version)}")
    tools = find_toolchain()
    names = (
        "compiler",
        "nvcc",
        "nvrtc",
        "ptxas",
        "sanitizer_lib",
        "cuda_include",
        "cupti_lib",
        "ncu",
        "nvdisasm",
    )
    for name in names:
        print(f"{name:14} {getattr(tools, name) or 'not found'}")
    if tools.nvrtc is not None:
        major, minor = nvrtc.version(tools.nvrtc)
        print(f"CUDA tools     version {major}.{minor}")
    return 0


def _get_ncu(args: argparse.Namespace) -> int:
    found = find_toolchain().ncu
    cuda = args.cuda_version
    if found is not None and not args.force and cuda is None:
        cuda = _driver_cuda()
        if _keeps_found_ncu(found, cuda):
            print(f"Nsight Compute is at {found}")
            return 0
    folder = cache_folder()
    if folder is None:
        raise ValueError("set HOME or LANESCOPE_CACHE to a folder for the download")
    cuda = cuda or _driver_cuda()
    print(f"downloading Nsight Compute for CUDA {cuda[0]}.{cuda[1]} from NVIDIA", flush=True)
    found = installer.install(cuda, folder, replace=args.force)
    print(f"Nsight Compute is at {found}")
    return 0


def _driver_cuda() -> tuple[int, int]:
    """Return the CUDA version that the driver supports, such as (12, 9)."""
    driver = Driver()
    version = driver.version()
    driver.close()
    return version // 1000, version % 1000 // 10


def _keeps_found_ncu(found: pathlib.Path, cuda: tuple[int, int]) -> bool:
    """Return whether a found ncu is as new as the Nsight Compute of the CUDA release of the
    driver, or stays since that release cannot be looked up, and say which with both versions."""
    have = installer.ncu_version(found)
    named = f"Nsight Compute {have}" if have else "Nsight Compute"
    release = f"the release of CUDA {cuda[0]}.{cuda[1]}"
    try:
        wanted = installer.release_version(cuda)
    except (OSError, ValueError) as error:
        print(f"{named} at {found} stays, since {release} could not be looked up ({error}).")
        return True
    if have is None:
        print(f"{named} at {found} names no version, while {release} has {wanted}.")
        return False
    if installer.is_older(have, wanted):
        print(f"{named} at {found} is older than {wanted}, {release}.")
        return False
    print(f"{named} at {found} is as new as {wanted}, {release}.")
    return True
