# Benchmarks

Time of ferrikit and scikit-learn on the same workloads, measured by
`tools/bench/run.sh`: `crates/ferrikit/examples/benchmark.rs` for ferrikit,
built in release mode, and `tools/bench/sklearn_bench.py` for scikit-learn.
Both generate the same data with the same formulas. Within a round,
each time is the median of at least three runs after a warm-up run;
the table gives the median of 3 rounds, run in turn.

ferrikit computes on one thread. scikit-learn is timed with BLAS on one
thread, then with its default number of threads. The ratio divides the
time of ferrikit by the time of scikit-learn on one thread: below 1,
ferrikit is faster.

ferrikit reproduces the computations of scikit-learn to give the same
results. Its optimizations keep every result within the tolerances of
the tests against scikit-learn; most computations are still written
for exactness first. KNeighborsClassifier is searched by brute force in
ferrikit and with a k-d tree in scikit-learn.

| Workload | ferrikit | scikit-learn, 1 thread | scikit-learn, default threads | Ratio |
| --- | ---: | ---: | ---: | ---: |
| StandardScaler fit + transform (200000 x 20) | 46.0 ms | 59.0 ms | 69.1 ms | 0.78 |
| MinMaxScaler fit + transform (200000 x 20) | 34.7 ms | 33.1 ms | 31.8 ms | 1.05 |
| LinearRegression fit (100000 x 20) | 66.1 ms | 48.2 ms | 44.7 ms | 1.37 |
| Ridge fit (100000 x 20) | 21.8 ms | 14.5 ms | 17.3 ms | 1.50 |
| Lasso fit (20000 x 50) | 537.3 ms | 238.8 ms | 250.4 ms | 2.25 |
| ElasticNet fit (20000 x 50) | 778.0 ms | 463.6 ms | 404.7 ms | 1.68 |
| LogisticRegression fit (20000 x 20, 3 classes) | 208.6 ms | 277.7 ms | 251.8 ms | 0.75 |
| Pipeline StandardScaler + LogisticRegression fit (20000 x 20) | 209.7 ms | 284.5 ms | 317.6 ms | 0.74 |
| GaussianNB fit + predict (200000 x 20) | 154.3 ms | 165.6 ms | 200.3 ms | 0.93 |
| MultinomialNB fit + predict (100000 x 50) | 53.5 ms | 42.3 ms | 36.6 ms | 1.26 |
| KNeighborsClassifier fit + predict (5000 x 10, 1000 queries) | 43.0 ms | 13.4 ms | 11.4 ms | 3.22 |

## Machine

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz, 2 logical cores
- System: Linux 6.18.44-fc-v5796
- Rust: rustc 1.97.0 (2d8144b78 2026-07-07)
- Python 3.12.3, NumPy 2.5.5, scikit-learn 1.9.1
- BLAS: openblas 0.3.31.dev, openblas 0.3.34.237.2

This machine is a shared virtual machine: from one run to the next, a
time can move by about 30 percent, so ratios close to 1 are ties.
Timings depend on the machine; run `tools/bench/run.sh` to measure on yours.
