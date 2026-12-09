"""Write reference outputs of numpy.random.RandomState as used by scikit-learn.

Each scenario seeds one generator and records a sequence of calls, so the
fixture checks both the values and how much of the stream each call consumes.

Usage:
    python random_state.py OUTPUT_JSON
"""

import json
import math
import sys

import numpy as np
import sklearn
from sklearn.utils import check_random_state

REFERENCE_VERSION = "1.9.1"
NUMPY_VERSION = "2.5.5"


def encode(value):
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "data": [encode(v) for v in value.reshape(-1).tolist()],
        }
    if isinstance(value, (np.floating, np.integer)):
        return encode(value.item())
    if isinstance(value, list):
        return {"shape": [len(value)], "data": [encode(v) for v in value]}
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return value


def record(rng, method, **kwargs):
    try:
        if method == "shuffle":
            values = list(range(kwargs["n"]))
            rng.shuffle(values)
            result = values
        else:
            result = getattr(rng, method)(**kwargs)
        return {"method": method, "kwargs": plain(kwargs), "result": encode(result), "error": None}
    except Exception as exc:
        return {
            "method": method,
            "kwargs": plain(kwargs),
            "result": None,
            "error": {"class": type(exc).__name__, "message": str(exc)},
        }


P5 = [0.1, 0.2, 0.3, 0.15, 0.25]
P6 = [0.05, 0.4, 0.0, 0.25, 0.2, 0.1]


def mixed_calls(rng):
    return [
        record(rng, "random_sample"),
        record(rng, "random_sample", size=[2, 3]),
        record(rng, "standard_normal"),
        record(rng, "standard_normal"),
        record(rng, "standard_normal"),
        record(rng, "standard_normal", size=[5]),
        record(rng, "normal", loc=1.5, scale=2.0, size=[4]),
        record(rng, "normal", loc=-1.0, scale=0.5),
        record(rng, "uniform", low=-1.0, high=3.0, size=[3]),
        record(rng, "uniform", low=2.0, high=5.0),
        record(rng, "randint", low=10),
        record(rng, "randint", low=-5, high=5, size=[6]),
        record(rng, "randint", low=0, high=2**33, size=[3]),
        record(rng, "randint", low=0, high=2**32, size=[3]),
        record(rng, "randint", low=-(2**63), high=2**63 - 1, size=[2]),
        record(rng, "randint", low=5, high=6, size=[2]),
        record(rng, "permutation", x=10),
        record(rng, "shuffle", n=8),
        record(rng, "choice", a=5, size=[3]),
        record(rng, "choice", a=10, size=[4], replace=False),
        record(rng, "choice", a=5, size=[6], p=P5),
        record(rng, "choice", a=6, size=[3], replace=False, p=P6),
        record(rng, "choice", a=5),
        record(rng, "choice", a=4, size=[2, 2]),
        record(rng, "random_sample"),
    ]


def scenarios():
    cases = []
    for seed in [0, 42, 2**32 - 1]:
        cases.append({"seed": seed, "calls": mixed_calls(np.random.RandomState(seed))})
    for seed in [[1, 2, 3], [0], list(range(700))]:
        cases.append({"seed": seed, "calls": mixed_calls(np.random.RandomState(seed))})
    return cases


def error_calls():
    rng = np.random.RandomState(7)
    return [
        record(rng, "randint", low=5, high=5),
        record(rng, "randint", low=0),
        record(rng, "randint", low=3, high=1),
        record(rng, "randint", low=0, high=0, size=[0]),
        record(rng, "normal", loc=0.0, scale=-1.0),
        record(rng, "normal", loc=0.0, scale=-0.0),
        record(rng, "uniform", low=-1e308, high=1e308),
        record(rng, "choice", a=0, size=[2]),
        record(rng, "choice", a=0, size=[0]),
        record(rng, "choice", a=3, size=[4], replace=False),
        record(rng, "choice", a=3, p=[0.5, 0.5]),
        record(rng, "choice", a=3, p=[0.5, 0.6, -0.1]),
        record(rng, "choice", a=3, p=[0.5, 0.2, 0.2]),
        record(rng, "choice", a=3, p=[float("nan"), 0.5, 0.5]),
        record(rng, "choice", a=3, size=[3], replace=False, p=[1.0, 0.0, 0.0]),
        record(rng, "random_sample"),
    ]


def seed_errors():
    errors = {}
    for name, seed in [("negative", -1), ("too_large", 2**32), ("empty_array", []), ("array_out_of_range", [1, -1])]:
        try:
            np.random.RandomState(seed)
            errors[name] = None
        except Exception as exc:
            errors[name] = {"class": type(exc).__name__, "message": str(exc)}
    try:
        check_random_state(-1)
        errors["check_random_state_negative"] = None
    except Exception as exc:
        errors["check_random_state_negative"] = {"class": type(exc).__name__, "message": str(exc)}
    return errors


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    if np.__version__ != NUMPY_VERSION:
        sys.exit(f"numpy {NUMPY_VERSION} is required")
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "scenarios": scenarios(),
        "error_calls": error_calls(),
        "seed_errors": seed_errors(),
        "check_random_state_int": encode(check_random_state(3).random_sample(size=4)),
    }
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
