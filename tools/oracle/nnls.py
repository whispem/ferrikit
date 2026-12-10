"""Write reference outputs of scipy.optimize.nnls.

Arrays are written as objects with their shape, dtype and values in
row-major order.

Usage:
    python nnls.py OUTPUT_JSON
"""

import json
import sys

import numpy as np
import scipy
from scipy.optimize import nnls

REFERENCE_VERSION = "1.18.1"


def encode(value):
    value = np.asarray(value)
    return {"shape": list(value.shape), "dtype": str(value.dtype), "data": value.reshape(-1).tolist()}


def problems():
    rng = np.random.RandomState(0)
    result = []
    for seed, (m, n) in enumerate([(20, 5), (50, 20), (30, 30), (8, 15), (100, 40), (12, 6)]):
        local = np.random.RandomState(seed)
        a = local.standard_normal((m, n))
        b = local.standard_normal(m)
        result.append((f"random_{m}x{n}", a, b, None))
    a = rng.standard_normal((20, 6))
    result += [
        ("feasible", a, a @ np.array([1.0, 2.0, 0.5, 3.0, 0.1, 1.5]), None),
        ("all_negative", a, a @ np.array([-1.0, -2.0, -0.5, -3.0, -0.1, -1.5]), None),
        ("mixed_signs", a, a @ np.array([1.0, -2.0, 0.5, -3.0, 0.1, 1.5]), None),
        ("zero_b", a, np.zeros(20), None),
        ("zero_column", np.column_stack([a, np.zeros(20)]), rng.standard_normal(20), None),
        ("duplicated_column", np.column_stack([a, a[:, 2]]), rng.standard_normal(20), None),
        ("single_column", a[:, :1], rng.standard_normal(20), None),
        ("single_row", a[:1], np.array([2.0]), None),
        ("no_column", np.zeros((3, 0)), np.array([3.0, 4.0, 0.0]), None),
        ("nonnegative_data", np.abs(a), np.abs(rng.standard_normal(20)), None),
        ("scaled_columns", a * np.array([1e-3, 1.0, 1e3, 1.0, 1e2, 1.0]), rng.standard_normal(20), None),
        ("maxiter_reached", result[1][1], result[1][2], 2),
        # random_50x20 runs 8 inner iterations: a limit of 8 is hit, 9 is not.
        ("maxiter_boundary_fail", result[1][1], result[1][2], 8),
        ("maxiter_boundary_ok", result[1][1], result[1][2], 9),
        ("explicit_maxiter", a, rng.standard_normal(20), 100),
        ("mismatch", a, np.ones(5), None),
    ]
    # Exactly duplicated columns: once one copy is in the solution, the pivot
    # of the other is rounding noise and must be rejected as dependent.
    for seed in range(8):
        local = np.random.RandomState(100 + seed)
        column = local.standard_normal((15, 1))
        others = local.standard_normal((15, 2))
        a = np.hstack([column, others, column])
        result.append((f"exact_duplicate_{seed}", a, a[:, 0] * 2.0 + 0.1 * local.standard_normal(15), None))
    return result


def main():
    if scipy.__version__ != REFERENCE_VERSION:
        sys.exit(f"SciPy {REFERENCE_VERSION} is required")
    cases = []
    for name, a, b, maxiter in problems():
        entry = {"name": name, "a": encode(a), "b": encode(b), "maxiter": maxiter}
        # Residual norms of consistent systems are rounding noise around zero,
        # at the scale of b.
        entry["fixture_atol"] = 1e-12 * max(float(np.linalg.norm(b)), 1.0)
        try:
            x, rnorm = nnls(a, b, maxiter=maxiter)
            entry["error"] = None
            entry["x"] = encode(x)
            entry["rnorm"] = float(rnorm)
        except Exception as exc:
            entry["error"] = {"class": type(exc).__name__, "message": str(exc)}
        cases.append(entry)
    output = {"scipy_version": scipy.__version__, "cases": cases}
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
