import argparse
import json
import pathlib
import statistics
import subprocess
import sys
from typing import Any

REPOSITORY = "https://github.com/aalramadan/LaneScope"
EXAMPLE = "examples/tpu_matmul.py"
KEYWORDS = ("bm", "bk", "bn")
BLOCK_SIZES = "256,512,1024"
TOP = 3

Setting = tuple[Any, ...]


def main(argv: list[str] | None = None) -> int:
    """Install LaneScope at a ref, rank the matmul settings by estimate and by time, compare."""
    parser = argparse.ArgumentParser(
        description="Time the block sizes of the TPU matmul example on this TPU and compare the"
        " ranking of lanescope tpu time with the ranking of lanescope tpu suggest."
    )
    parser.add_argument("ref", help="the branch, tag, or commit of LaneScope to install")
    parser.add_argument("--repository", default=REPOSITORY, help="the Git address of LaneScope")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("lanescope-timing"))
    parser.add_argument("--repeats", type=int, default=10, help="samples per setting")
    parser.add_argument("--calls", type=int, default=10, help="calls per sample")
    parser.add_argument("--skip-install", action="store_true", help="keep the installed copy")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    clone = args.out / "LaneScope"
    if not args.skip_install:
        install(args.repository, args.ref, clone)
    commit = _output(["git", "-C", str(clone), "rev-parse", "HEAD"]).strip()
    tries = [part for name in KEYWORDS for part in ("--try", f"{name}={BLOCK_SIZES}")]
    lanescope = [sys.executable, "-m", "lanescope", "tpu"]
    target = str(clone / EXAMPLE)
    suggest_path, time_path = args.out / "suggest.json", args.out / "time.json"
    _run(
        [*lanescope, "suggest", target, "--chip", "v5e", *tries, "--top", "27"]
        + ["--json", str(suggest_path)],
        args.out / "suggest.txt",
    )
    _run(
        [*lanescope, "time", target, *tries, "--repeats", str(args.repeats)]
        + ["--calls", str(args.calls), "--json", str(time_path)],
        args.out / "time.txt",
    )
    suggest = json.loads(suggest_path.read_text())
    timed = json.loads(time_path.read_text())
    comparison = compare_rankings(suggest, timed)
    print(comparison_table(comparison))
    result = {
        "ref": args.ref,
        "commit": commit,
        "device": timed["device"],
        "chip": suggest["chip"]["name"],
        "versions": {"suggest": suggest.get("versions"), "time": timed.get("versions")},
        **comparison,
    }
    path = args.out / "ranking-comparison.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {path}")
    return 0


def install(repository: str, ref: str, clone: pathlib.Path) -> None:
    """Fetch LaneScope at the ref into the clone folder and install it with its TPU extra."""
    if not (clone / ".git").is_dir():
        _output(["git", "init", "--quiet", str(clone)])
    _output(["git", "-C", str(clone), "fetch", "--quiet", "--depth", "1", repository, ref])
    _output(["git", "-C", str(clone), "checkout", "--quiet", "--force", "FETCH_HEAD"])
    _output([sys.executable, "-m", "pip", "install", "--quiet", f"{clone.resolve()}[tpu]"])


def estimated_cycles(suggest: dict[str, Any]) -> dict[Setting, int]:
    """Return the estimated cycles of each setting that compiled, from the JSON of suggest."""
    cycles = {}
    for variant in [suggest["current"], *suggest["others"]]:
        if not variant["error"] and variant["kernels"]:
            total = sum(kernel["cycles"] or 0 for kernel in variant["kernels"])
            cycles[setting_of(variant["params"])] = total
    return cycles


def median_times(timed: dict[str, Any]) -> dict[Setting, float]:
    """Return the median seconds of each setting that ran, from the JSON of time."""
    return {
        setting_of(row["params"]): row["median_seconds"]
        for row in timed["settings"]
        if not row["error"] and row.get("median_seconds") is not None
    }


def setting_of(params: dict[str, Any]) -> Setting:
    """Return the values of the block sizes of a setting, in the order of KEYWORDS."""
    return tuple(params.get(name) for name in KEYWORDS)


def ranks(values: list[float]) -> list[float]:
    """Return the rank of each value, from 1 for the smallest, with ties at their mean rank."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            result[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return result


def spearman(first: list[float], second: list[float]) -> float | None:
    """Return the Spearman rank correlation of two lists, or None when it is undefined."""
    if len(first) < 2:
        return None
    try:
        return statistics.correlation(ranks(first), ranks(second))
    except statistics.StatisticsError:
        return None


def compare_rankings(suggest: dict[str, Any], timed: dict[str, Any]) -> dict[str, Any]:
    """Compare the ranking by estimated cycles with the ranking by median time."""
    cycles, times = estimated_cycles(suggest), median_times(timed)
    common = sorted(set(cycles) & set(times), key=lambda setting: (cycles[setting], setting))
    by_time = sorted(common, key=lambda setting: (times[setting], setting))
    differs = {setting_of(row["params"]) for row in timed["settings"] if row.get("output_differs")}
    rows = [
        {
            **dict(zip(KEYWORDS, setting, strict=True)),
            "cycles": cycles[setting],
            "cycles_rank": index,
            "median_us": times[setting] * 1e6,
            "time_rank": by_time.index(setting) + 1,
            "output_differs": setting in differs,
        }
        for index, setting in enumerate(common, 1)
    ]
    return {
        "settings": len(common),
        "spearman": spearman([cycles[s] for s in common], [times[s] for s in common]),
        "top_overlap": len(set(common[:TOP]) & set(by_time[:TOP])),
        "top": TOP,
        "only_compiled": [list(s) for s in sorted(set(cycles) - set(times), key=str)],
        "only_timed": [list(s) for s in sorted(set(times) - set(cycles), key=str)],
        "rows": rows,
    }


def comparison_table(comparison: dict[str, Any]) -> str:
    """Write the comparison as a short table, the settings in the order of their cycles."""
    rho = comparison["spearman"]
    lines = [
        f"Spearman rank correlation {'-' if rho is None else f'{rho:.2f}'} over"
        f" {comparison['settings']} settings that compiled and ran;"
        f" {comparison['top_overlap']} of the first {comparison['top']} settings agree",
        "",
        f"{'bm':>5} {'bk':>5} {'bn':>5} {'cycles':>10} {'rank':>5} {'median us':>10} {'rank':>5}",
    ]
    for row in comparison["rows"]:
        mark = "  output differs" if row["output_differs"] else ""
        lines.append(
            f"{row['bm']:>5} {row['bk']:>5} {row['bn']:>5} {row['cycles']:>10,}"
            f" {row['cycles_rank']:>5} {row['median_us']:>10,.1f} {row['time_rank']:>5}{mark}"
        )
    for key, text in (("only_compiled", "compiled, did not run"), ("only_timed", "ran only")):
        if comparison[key]:
            settings = "; ".join(" ".join(map(str, s)) for s in comparison[key])
            lines.append(f"{text}: {settings}")
    return "\n".join(lines)


def _run(command: list[str], log: pathlib.Path) -> None:
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    log.write_text(run.stdout + run.stderr)
    print(run.stdout, end="")
    if run.returncode != 0:
        raise SystemExit(f"{' '.join(command[3:5])} failed with {run.returncode}: {run.stderr}")


def _output(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


if __name__ == "__main__":
    sys.exit(main())
