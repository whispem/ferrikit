#!/bin/sh
# Runs the benchmarks of ferrikit and scikit-learn on this machine and
# writes docs/benchmarks.md.
#
# Usage: tools/bench/run.sh [PYTHON] [ROUNDS]
# PYTHON defaults to python3 and must have scikit-learn 1.9.1. The three
# programs run in turn, ROUNDS times (3 by default), and the report keeps
# the median of the rounds, to smooth out the noise of the machine.
set -eu
python=${1:-python3}
rounds=${2:-3}
out=$(mktemp -d)
cargo build --release --quiet --example benchmark
round=1
while [ "$round" -le "$rounds" ]; do
    cargo run --release --quiet --example benchmark 2>/dev/null > "$out/ferrikit.$round.jsonl"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        "$python" -I -W ignore tools/bench/sklearn_bench.py > "$out/sklearn_1.$round.jsonl"
    "$python" -I -W ignore tools/bench/sklearn_bench.py > "$out/sklearn_all.$round.jsonl"
    round=$((round + 1))
done
"$python" -I tools/bench/report.py "$out" docs/benchmarks.md
rm -r "$out"
