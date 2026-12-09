"""Write reference outputs of sklearn.metrics.accuracy_score and r2_score.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the strings
"nan", "inf" and "-inf".

Usage:
    python metrics.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, r2_score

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


def call(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = function()
            error = None
        except Exception as exc:
            result = None
            error = {"class": type(exc).__name__, "message": str(exc)}
    return {
        "error": error,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
        "result": encode(result),
    }


def accuracy_case(name, y_true, y_pred, dtype, normalize=True, sample_weight=None):
    y_true = np.asarray(y_true, dtype=dtype)
    y_pred = np.asarray(y_pred, dtype=dtype)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype="float64")
    outcome = call(lambda: accuracy_score(y_true, y_pred, normalize=normalize, sample_weight=weights))
    return {
        "name": name,
        "y_true": encode(y_true),
        "y_pred": encode(y_pred),
        "normalize": normalize,
        "sample_weight": encode(weights),
        **outcome,
    }


def accuracy_cases():
    return [
        accuracy_case("binary", [0, 1, 1, 0], [0, 1, 0, 0], "int64"),
        accuracy_case("multiclass_str", ["a", "b", "c", "a"], ["a", "c", "c", "a"], "str"),
        accuracy_case("float_labels", [0.0, 1.0, 2.0], [0.0, 2.0, 2.0], "float64"),
        accuracy_case("bool", [True, False, True], [True, True, True], "bool"),
        accuracy_case("not_normalized", [1, 2, 3, 4], [1, 2, 0, 4], "int64", normalize=False),
        accuracy_case("weighted", [1, 2, 3, 4], [1, 2, 0, 4], "int64", sample_weight=[1.0, 2.0, 3.0, 0.5]),
        accuracy_case("weighted_not_normalized", [1, 2, 3, 4], [1, 2, 0, 4], "int64", normalize=False, sample_weight=[1.0, 2.0, 3.0, 0.5]),
        accuracy_case("weights_sum_to_zero", [1, 2], [1, 2], "int64", sample_weight=[1.0, -1.0]),
        accuracy_case("weights_all_zero", [1, 2], [1, 2], "int64", sample_weight=[0.0, 0.0]),
        accuracy_case("weights_length", [1, 2, 3], [1, 2, 3], "int64", sample_weight=[1.0, 1.0]),
        accuracy_case("weights_nan", [1, 2], [1, 2], "int64", sample_weight=[1.0, NAN]),
        accuracy_case("multilabel", [[0, 1, 1], [1, 0, 0], [1, 1, 0]], [[0, 1, 1], [1, 0, 1], [1, 1, 0]], "int64"),
        accuracy_case("multilabel_widths", [[0, 1], [1, 0]], [[0, 1, 0], [1, 0, 0]], "int64"),
        accuracy_case("column_vectors", [[1], [2], [3]], [1, 2, 2], "int64"),
        accuracy_case("binary_and_multiclass", [0, 1, 0], [0, 1, 2], "int64"),
        accuracy_case("length_mismatch", [1, 2, 3], [1, 2], "int64"),
        accuracy_case("continuous_mix", [0.5, 1.0, 0.0], [0.0, 1.0, 0.0], "float64"),
        accuracy_case("continuous", [0.5, 1.5], [0.5, 1.5], "float64"),
        accuracy_case("multiclass_multioutput", [[1, 2], [2, 3], [3, 1]], [[1, 2], [2, 3], [3, 1]], "int64"),
        accuracy_case("multilabel_and_multiclass", [[0, 1], [1, 0]], [1, 0], "int64"),
        accuracy_case("empty", [], [], "int64"),
        accuracy_case("nan_true", [NAN, 1.0], [1.0, 1.0], "float64"),
        accuracy_case("nan_pred", [1.0, 1.0], [1.0, NAN], "float64"),
    ]


def r2_case(name, y_true, y_pred, dtype="float64", sample_weight=None, multioutput="uniform_average", force_finite=True):
    y_true = np.asarray(y_true, dtype=dtype)
    y_pred = np.asarray(y_pred, dtype=dtype)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=dtype)
    outcome = call(lambda: r2_score(y_true, y_pred, sample_weight=weights, multioutput=multioutput, force_finite=force_finite))
    return {
        "name": name,
        "y_true": encode(y_true),
        "y_pred": encode(y_pred),
        "sample_weight": encode(weights),
        "multioutput": [scalar(v) for v in multioutput] if isinstance(multioutput, list) else multioutput,
        "force_finite": force_finite,
        **outcome,
    }


def r2_cases():
    y_true = [3.0, -0.5, 2.0, 7.0]
    y_pred = [2.5, 0.0, 2.0, 8.0]
    multi_true = [[0.5, 1.0], [-1.0, 1.0], [7.0, -6.0]]
    multi_pred = [[0.0, 2.0], [-1.0, 2.0], [8.0, -5.0]]
    constant_true = [[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]
    constant_pred = [[1.0, 2.5], [2.0, 3.0], [1.0, 4.5]]
    return [
        r2_case("basic", y_true, y_pred),
        r2_case("perfect", y_true, y_true),
        r2_case("negative", [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]),
        r2_case("weighted", y_true, y_pred, sample_weight=[1.0, 2.0, 0.5, 3.0]),
        r2_case("float32", y_true, y_pred, dtype="float32"),
        r2_case("multi_uniform", multi_true, multi_pred),
        r2_case("multi_raw", multi_true, multi_pred, multioutput="raw_values"),
        r2_case("multi_variance", multi_true, multi_pred, multioutput="variance_weighted"),
        r2_case("multi_custom", multi_true, multi_pred, multioutput=[0.3, 0.7]),
        r2_case("raw_single_output", y_true, y_pred, multioutput="raw_values"),
        r2_case("constant_raw", constant_true, constant_pred, multioutput="raw_values"),
        r2_case("constant_raw_not_finite", constant_true, constant_pred, multioutput="raw_values", force_finite=False),
        r2_case("constant_perfect", [2.0, 2.0, 2.0], [2.0, 2.0, 2.0]),
        r2_case("constant_perfect_not_finite", [2.0, 2.0, 2.0], [2.0, 2.0, 2.0], force_finite=False),
        r2_case("constant_wrong_not_finite", [2.0, 2.0, 2.0], [2.0, 1.0, 2.0], force_finite=False),
        r2_case("constant_variance_weighted", [[1.0, 5.0], [1.0, 5.0]], [[1.0, 4.0], [2.0, 5.0]], multioutput="variance_weighted"),
        r2_case("one_sample", [1.0], [2.0]),
        r2_case("one_sample_raw", [[1.0, 2.0]], [[2.0, 2.0]], multioutput="raw_values"),
        r2_case("empty", [], []),
        r2_case("outputs_mismatch", multi_true, [1.0, 2.0, 3.0]),
        r2_case("custom_single_output", y_true, y_pred, multioutput=[1.0]),
        r2_case("custom_wrong_count", multi_true, multi_pred, multioutput=[1.0, 2.0, 3.0]),
        r2_case("custom_nan", multi_true, multi_pred, multioutput=[NAN, 1.0]),
        r2_case("custom_zero_sum", multi_true, multi_pred, multioutput=[1.0, -1.0]),
        r2_case("weights_zero_sum", y_true, y_pred, sample_weight=[1.0, -1.0, 1.0, -1.0]),
        r2_case("weights_length", y_true, y_pred, sample_weight=[1.0, 2.0]),
        r2_case("length_mismatch", y_true, y_pred[:3]),
        r2_case("nan_pred", y_true, [2.5, NAN, 2.0, 8.0]),
        r2_case("inf_true_float32", [1.0, INF], [1.0, 2.0], dtype="float32"),
        r2_case("cube", np.zeros((2, 1, 1)), np.zeros((2, 1, 1))),
        r2_case("no_outputs", np.zeros((3, 0)), np.zeros((3, 0))),
    ]


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    output = {
        "sklearn_version": sklearn.__version__,
        "accuracy_score": accuracy_cases(),
        "r2_score": r2_cases(),
    }
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
