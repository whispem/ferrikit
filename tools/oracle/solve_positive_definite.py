"""Write reference outputs of scipy.linalg.solve with assume_a="pos".

Arrays are written as objects with their shape, dtype and values in
row-major order.

Usage:
    python solve_positive_definite.py OUTPUT_JSON
"""

import json
import sys
import warnings

import numpy as np
import scipy
import scipy.linalg

REFERENCE_VERSION = "1.18.1"


def encode(value):
    value = np.asarray(value)
    return {"shape": list(value.shape), "dtype": str(value.dtype), "data": value.reshape(-1).tolist()}


def warning_message(warning):
    message = str(warning.message)
    if warning.category.__name__ == "LinAlgWarning" and "rcond = " in message:
        # The number is the LAPACK estimate of the reciprocal condition
        # number, which varies with the CPU; ferrikit prints the exact value.
        message = message[: message.index("rcond = ") + len("rcond = ")]
    return message


def problems():
    rng = np.random.RandomState(0)
    m = rng.standard_normal((30, 6))
    spd = m.T @ m + 0.5 * np.eye(6)
    return [
        ("spd", spd, rng.standard_normal((6, 1))),
        ("spd_multi_rhs", spd, rng.standard_normal((6, 3))),
        ("diagonal", np.diag([1.0, 4.0, 9.0]), np.array([[1.0], [2.0], [3.0]])),
        ("one_by_one", np.array([[2.0]]), np.array([[3.0]])),
        ("indefinite", np.array([[1.0, 2.0], [2.0, 1.0]]), np.array([[1.0], [1.0]])),
        ("negative_diagonal", spd - 100.0 * np.eye(6), rng.standard_normal((6, 1))),
        ("ill_conditioned", np.diag([1.0, 1e-9, 1e-12]) ** 2, np.ones((3, 1))),
    ]


def main():
    if scipy.__version__ != REFERENCE_VERSION:
        sys.exit(f"SciPy {REFERENCE_VERSION} is required")
    cases = []
    for name, a, b in problems():
        entry = {"name": name, "a": encode(a), "b": encode(b), "solution": None, "error": None}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                entry["solution"] = encode(scipy.linalg.solve(a, b, assume_a="pos"))
            except Exception as exc:
                entry["error"] = {"class": type(exc).__name__, "message": str(exc)}
        entry["warnings"] = [{"category": w.category.__name__, "message": warning_message(w)} for w in caught]
        cases.append(entry)
    output = {"scipy_version": scipy.__version__, "cases": cases}
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
