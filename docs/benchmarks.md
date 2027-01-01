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

ferrikit reproduces the computations of scikit-learn in their order, to
give the same results, and has not been optimized yet: the numbers below
are a baseline, not a claim. KNeighborsClassifier is searched by brute
force in ferrikit and with a k-d tree in scikit-learn.

| Workload | ferrikit | scikit-learn, 1 thread | scikit-learn, default threads | Ratio |
| --- | ---: | ---: | ---: | ---: |
| StandardScaler fit + transform (200000 x 20) | 60.3 ms | 53.8 ms | 61.5 ms | 1.12 |
| MinMaxScaler fit + transform (200000 x 20) | 131.7 ms | 33.5 ms | 37.9 ms | 3.93 |
| LinearRegression fit (100000 x 20) | 71.3 ms | 44.1 ms | 52.9 ms | 1.62 |
| Ridge fit (100000 x 20) | 27.1 ms | 14.7 ms | 16.5 ms | 1.85 |
| Lasso fit (20000 x 50) | 495.5 ms | 310.1 ms | 304.2 ms | 1.60 |
| ElasticNet fit (20000 x 50) | 824.3 ms | 566.1 ms | 619.9 ms | 1.46 |
| LogisticRegression fit (20000 x 20, 3 classes) | 220.2 ms | 273.4 ms | 263.2 ms | 0.81 |
| Pipeline StandardScaler + LogisticRegression fit (20000 x 20) | 239.7 ms | 276.1 ms | 281.2 ms | 0.87 |
| GaussianNB fit + predict (200000 x 20) | 170.4 ms | 165.3 ms | 137.8 ms | 1.03 |
| MultinomialNB fit + predict (100000 x 50) | 176.0 ms | 42.4 ms | 30.6 ms | 4.16 |
| KNeighborsClassifier fit + predict (5000 x 10, 1000 queries) | 38.7 ms | 12.7 ms | 11.0 ms | 3.05 |

## Machine

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz, 2 logical cores
- System: Linux 6.18.44-fc-v5796
- Rust: rustc 1.97.0 (2d8144b78 2026-07-07)
- Python 3.12.3, NumPy 2.5.5, scikit-learn 1.9.1
- BLAS: openblas 0.3.34.237.2, openblas 0.3.31.dev

This machine is a shared virtual machine: from one run to the next, a
time can move by about 30 percent, so ratios close to 1 are ties.
Timings depend on the machine; run `tools/bench/run.sh` to measure on yours.
