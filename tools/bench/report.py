"""Write docs/benchmarks.md from the timings of tools/bench/run.sh.

Usage:
    python report.py TIMINGS_DIR OUTPUT_MD
"""

import glob
import json
import os
import platform
import subprocess
import sys

import numpy as np
import sklearn


def read(directory, program):
    """Median over the rounds of each workload, in the order of the first round."""
    times = {}
    for path in sorted(glob.glob(os.path.join(directory, f"{program}.*.jsonl"))):
        with open(path) as handle:
            for row in map(json.loads, handle):
                times.setdefault(row["name"], []).append(row["seconds"])
    rounds = min(len(values) for values in times.values())
    return {name: float(np.median(values)) for name, values in times.items()}, rounds


def run(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cpu():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def blas():
    try:
        from threadpoolctl import threadpool_info

        infos = [f"{i.get('internal_api')} {i.get('version')}" for i in threadpool_info() if i.get("user_api") == "blas"]
        return ", ".join(infos) or "unknown"
    except ImportError:
        return "unknown"


def milliseconds(seconds):
    return f"{seconds * 1000:.1f} ms"


def main():
    directory, output = sys.argv[1], sys.argv[2]
    ferrikit, rounds = read(directory, "ferrikit")
    one, _ = read(directory, "sklearn_1")
    everything, _ = read(directory, "sklearn_all")
    lines = [
        "# Benchmarks",
        "",
        "Time of ferrikit and scikit-learn on the same workloads, measured by",
        "`tools/bench/run.sh`: `crates/ferrikit/examples/benchmark.rs` for ferrikit,",
        "built in release mode, and `tools/bench/sklearn_bench.py` for scikit-learn.",
        "Both generate the same data with the same formulas. Within a round,",
        "each time is the median of at least three runs after a warm-up run;",
        f"the table gives the median of {rounds} rounds, run in turn.",
        "",
        "ferrikit computes on one thread. scikit-learn is timed with BLAS on one",
        "thread, then with its default number of threads. The ratio divides the",
        "time of ferrikit by the time of scikit-learn on one thread: below 1,",
        "ferrikit is faster.",
        "",
        "ferrikit reproduces the computations of scikit-learn to give the same",
        "results. Its optimizations keep every result within the tolerances of",
        "the tests against scikit-learn; most computations are still written",
        "for exactness first. KNeighborsClassifier is searched by brute force in",
        "ferrikit and with a k-d tree in scikit-learn.",
        "",
        "| Workload | ferrikit | scikit-learn, 1 thread | scikit-learn, default threads | Ratio |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, seconds in ferrikit.items():
        ratio = seconds / one[name]
        lines.append(
            f"| {name} | {milliseconds(seconds)} | {milliseconds(one[name])} | "
            f"{milliseconds(everything[name])} | {ratio:.2f} |"
        )
    lines += [
        "",
        "## Machine",
        "",
        f"- CPU: {cpu()}, {os.cpu_count()} logical cores",
        f"- System: {platform.system()} {platform.release()}",
        f"- Rust: {run(['rustc', '--version'])}",
        f"- Python {platform.python_version()}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}",
        f"- BLAS: {blas()}",
        "",
        "This machine is a shared virtual machine: from one run to the next, a",
        "time can move by about 30 percent, so ratios close to 1 are ties.",
        "Timings depend on the machine; run `tools/bench/run.sh` to measure on yours.",
    ]
    with open(output, "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
