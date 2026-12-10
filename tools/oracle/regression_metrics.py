"""Write reference outputs of the regression error metrics of sklearn.metrics.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the strings
"nan", "inf" and "-inf".

Usage:
    python regression_metrics.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    root_mean_squared_error,
)

REFERENCE_VERSION = "1.9.1"
NAN = float("nan")
INF = float("inf")


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def encode(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype) if value.dtype.kind != "U" else "str",
            "data": [scalar(v) for v in value.reshape(-1).tolist()],
        }
    if isinstance(value, (np.floating, np.integer)):
        return scalar(value.item())
    return scalar(value)


def normalize_message(message):
    # Python sets print in a hash-dependent order; ferrikit sorts.
    if "among {" in message:
        start = message.index("among {") + len("among {")
        end = message.index("}", start)
        options = ", ".join(sorted(message[start:end].split(", ")))
        message = message[:start] + options + message[end:]
    return message


def call(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = function()
            error = None
        except Exception as exc:
            result = None
            error = {"class": type(exc).__name__, "message": normalize_message(str(exc))}
    return {
        "error": error,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
        "result": encode(result),
    }


def float32_tolerance(dtype):
    # NumPy computes float32 input in float32 with vectorized reductions,
    # whose last digits vary with the CPU.
    return {"fixture_rtol": 1e-5} if dtype == "float32" else {}


METRICS = {
    "mean_absolute_error": mean_absolute_error,
    "mean_squared_error": mean_squared_error,
    "root_mean_squared_error": root_mean_squared_error,
    "mean_absolute_percentage_error": mean_absolute_percentage_error,
    "median_absolute_error": median_absolute_error,
    "explained_variance_score": explained_variance_score,
}


def case(metric, name, y_true, y_pred, dtype="float64", sample_weight=None, multioutput="uniform_average", force_finite=True):
    y_true = np.asarray(y_true, dtype=dtype)
    y_pred = np.asarray(y_pred, dtype=dtype)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=dtype)
    kwargs = {"sample_weight": weights, "multioutput": multioutput}
    if metric == "explained_variance_score":
        kwargs["force_finite"] = force_finite
    outcome = call(lambda: METRICS[metric](y_true, y_pred, **kwargs))
    return {
        **float32_tolerance(dtype),
        "metric": metric,
        "name": name,
        "y_true": encode(y_true),
        "y_pred": encode(y_pred),
        "sample_weight": encode(weights),
        "multioutput": [scalar(v) for v in multioutput] if isinstance(multioutput, list) else multioutput,
        "force_finite": force_finite,
        **outcome,
    }


def max_error_case(name, y_true, y_pred, dtype="float64"):
    y_true = np.asarray(y_true, dtype=dtype)
    y_pred = np.asarray(y_pred, dtype=dtype)
    return {
        "metric": "max_error",
        "name": name,
        "y_true": encode(y_true),
        "y_pred": encode(y_pred),
        "sample_weight": None,
        "multioutput": "uniform_average",
        "force_finite": True,
        **call(lambda: max_error(y_true, y_pred)),
        **float32_tolerance(dtype),
    }


def cases():
    y_true = [3.0, -0.5, 2.0, 7.0, 4.25]
    y_pred = [2.5, 0.0, 2.0, 8.0, 3.0]
    weights = [1.0, 2.0, 0.5, 3.0, 0.0]
    multi_true = [[0.5, 1.0], [-1.0, 1.0], [7.0, -6.0], [2.0, 2.5]]
    multi_pred = [[0.0, 2.0], [-1.0, 2.0], [8.0, -5.0], [2.5, 2.0]]
    multi_weights = [1.0, 0.5, 2.0, 1.5]
    result = []
    for metric in METRICS:
        add = lambda *args, **kwargs: result.append(case(metric, *args, **kwargs))
        add("basic", y_true, y_pred)
        add("perfect", y_true, y_true)
        add("weighted", y_true, y_pred, sample_weight=weights)
        add("float32", y_true, y_pred, dtype="float32")
        add("raw_single_output", y_true, y_pred, multioutput="raw_values")
        add("column_vectors", np.asarray(y_true)[:, None], y_pred)
        add("multi_uniform", multi_true, multi_pred)
        add("multi_raw", multi_true, multi_pred, multioutput="raw_values")
        add("multi_custom", multi_true, multi_pred, multioutput=[0.3, 0.7])
        add("multi_weighted_raw", multi_true, multi_pred, sample_weight=multi_weights, multioutput="raw_values")
        add("multi_variance_weighted", multi_true, multi_pred, multioutput="variance_weighted")
        add("one_sample", [1.0], [2.0])
        add("constant_true", [2.0, 2.0, 2.0], [2.0, 1.0, 3.0])
        add("zero_true", [0.0, 1.0, 0.0], [0.5, 1.0, 0.0])
        add("custom_single_output", y_true, y_pred, multioutput=[1.0])
        add("custom_wrong_count", multi_true, multi_pred, multioutput=[1.0, 2.0, 3.0])
        add("custom_zero_sum", multi_true, multi_pred, multioutput=[1.0, -1.0])
        add("weights_zero_sum", y_true[:4], y_pred[:4], sample_weight=[1.0, -1.0, 1.0, -1.0])
        add("weights_all_zero", y_true, y_pred, sample_weight=[0.0] * 5)
        add("weights_length", y_true, y_pred, sample_weight=[1.0, 2.0])
        add("length_mismatch", y_true, y_pred[:3])
        add("outputs_mismatch", multi_true, [1.0, 2.0, 3.0, 4.0])
        add("nan_pred", y_true, [2.5, NAN, 2.0, 8.0, 3.0])
        add("empty", [], [])
        add("cube", np.zeros((2, 1, 1)), np.zeros((2, 1, 1)))
    add = lambda *args, **kwargs: result.append(case(*args, **kwargs))
    # Specific behaviours.
    add("mean_absolute_percentage_error", "near_zero_true", [1e-20, 1.0], [1.0, 1.0])
    add("median_absolute_error", "even_count", [1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 5.0, 4.5])
    add("median_absolute_error", "weighted_exact_rank", [1.0, 2.0, 3.0, 4.0], [2.0, 2.5, 5.0, 8.0], sample_weight=[1.0, 1.0, 1.0, 1.0])
    add("median_absolute_error", "weighted_heavy", [1.0, 2.0, 3.0, 4.0], [2.0, 2.5, 5.0, 8.0], sample_weight=[3.0, 1.0, 1.0, 1.0])
    add("median_absolute_error", "weighted_zero_after_rank", [1.0, 2.0, 3.0, 4.0], [2.0, 2.5, 5.0, 8.0], sample_weight=[1.0, 1.0, 0.0, 2.0])
    add("median_absolute_error", "weighted_trailing_zeros", [1.0, 2.0, 3.0, 4.0], [2.0, 2.5, 5.0, 8.0], sample_weight=[1.0, 1.0, 0.0, 0.0])
    add("median_absolute_error", "weighted_multi", multi_true, multi_pred, sample_weight=multi_weights, multioutput="raw_values")
    add("explained_variance_score", "constant_true_not_finite", [2.0, 2.0, 2.0], [2.0, 1.0, 3.0], force_finite=False)
    add("explained_variance_score", "constant_residual_not_finite", [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], force_finite=False)
    add("explained_variance_score", "constant_variance_weighted", [[1.0, 5.0], [1.0, 5.0]], [[1.0, 4.0], [2.0, 5.0]], multioutput="variance_weighted")
    add("explained_variance_score", "offset_prediction", y_true, [v + 1.0 for v in y_true])
    result += [
        max_error_case("basic", y_true, y_pred),
        max_error_case("perfect", y_true, y_true),
        max_error_case("float32", y_true, y_pred, dtype="float32"),
        max_error_case("column_vectors", np.asarray(y_true)[:, None], y_pred),
        max_error_case("multioutput", multi_true, multi_pred),
        max_error_case("length_mismatch", y_true, y_pred[:3]),
        max_error_case("nan_pred", y_true, [2.5, NAN, 2.0, 8.0, 3.0]),
        max_error_case("empty", [], []),
    ]
    return result


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    output = {"sklearn_version": sklearn.__version__, "cases": cases()}
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
