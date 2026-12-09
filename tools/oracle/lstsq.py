"""Write reference outputs of scipy.linalg.lstsq with the gelsd driver.

Arrays are written as objects with their shape, dtype and values in
row-major order.

Usage:
    python lstsq.py OUTPUT_JSON
"""

import json
import sys

import numpy as np
import scipy
import scipy.linalg

REFERENCE_VERSION = "1.18.1"


def encode(value):
    value = np.asarray(value)
    return {"shape": list(value.shape), "dtype": str(value.dtype), "data": value.reshape(-1).tolist()}


def matrices():
    rng = np.random.RandomState(0)
    tall = rng.standard_normal((40, 5))
    duplicated = np.hstack([tall[:, :3], tall[:, :1] * 2.0])
    hilbert = scipy.linalg.hilbert(6)
    return [
        ("tall", tall, rng.standard_normal((40, 1)), None),
        ("tall_multi_rhs", tall, rng.standard_normal((40, 3)), 1e-6),
        ("square", rng.standard_normal((6, 6)), rng.standard_normal((6, 2)), None),
        ("wide", rng.standard_normal((3, 8)), rng.standard_normal((3, 1)), None),
        ("duplicated_column", duplicated, rng.standard_normal((40, 1)), 1e-6),
        ("duplicated_column_default_cond", duplicated, rng.standard_normal((40, 1)), None),
        ("scaled_columns", tall * np.array([1e-3, 1.0, 1e3, 1e6, 1.0]), rng.standard_normal((40, 1)), 1e-6),
        ("cut_by_cond", hilbert, np.ones((6, 1)), 1e-4),
        ("single_column", tall[:, :1], rng.standard_normal((40, 1)), None),
        ("single_row", tall[:1], rng.standard_normal((1, 1)), None),
        ("zero", np.zeros((4, 3)), np.ones((4, 1)), 1e-6),
        ("integers", np.arange(12.0).reshape(4, 3), np.arange(4.0).reshape(4, 1), 1e-6),
    ]


def main():
    if scipy.__version__ != REFERENCE_VERSION:
        sys.exit(f"SciPy {REFERENCE_VERSION} is required")
    cases = []
    for name, a, b, cond in matrices():
        solution, _, rank, singular = scipy.linalg.lstsq(a, b, cond=cond, lapack_driver="gelsd")
        cases.append(
            {
                "name": name,
                "a": encode(a),
                "b": encode(b),
                "cond": cond,
                "solution": encode(solution),
                "rank": int(rank),
                "singular_values": encode(singular),
            }
        )
    output = {"scipy_version": scipy.__version__, "cases": cases}
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
