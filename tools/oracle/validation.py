"""Write reference outputs of sklearn.utils.validation and sklearn.utils.multiclass.

Arrays are written as objects with their shape and their values in row-major
order. Floats that JSON cannot represent are written as the strings "nan",
"inf" and "-inf".

Usage:
    python validation.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.utils import (
    assert_all_finite,
    check_array,
    check_consistent_length,
    check_scalar,
    check_X_y,
)
from sklearn.utils.multiclass import is_multilabel, type_of_target, unique_labels
from sklearn.utils.validation import check_symmetric, column_or_1d

REFERENCE_VERSION = "1.9.1"


def encode(value):
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "data": [encode(v) for v in value.reshape(-1).tolist()],
        }
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


MIX_TYPE_PREFIX = "Mix type of y not allowed, got types "


def normalize_message(message):
    # Python prints a set in an order that depends on string hashing, which
    # changes between processes. The names are sorted to keep the fixture
    # stable; ferrikit sorts them too.
    if message.startswith(MIX_TYPE_PREFIX):
        names = sorted(message[len(MIX_TYPE_PREFIX) :].strip("{}").split(", "))
        return MIX_TYPE_PREFIX + "{" + ", ".join(names) + "}"
    return message


def run(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = function(*args, **kwargs)
            error = None
        except Exception as exc:
            result = None
            error = {"class": type(exc).__name__, "message": normalize_message(str(exc))}
    return {
        "error": error,
        "warnings": [
            {"category": w.category.__name__, "message": str(w.message)} for w in caught
        ],
        "result": result,
    }


NAN = float("nan")
INF = float("inf")


def array_case(name, x, dtype="float64", **kwargs):
    outcome = run(check_array, np.asarray(x, dtype=dtype), **kwargs)
    outcome.pop("result")
    return {
        "name": name,
        "x": encode(np.asarray(x, dtype=dtype)),
        "dtype": dtype,
        "kwargs": kwargs,
        **outcome,
    }


def check_array_cases():
    return [
        array_case("valid", [[1.0, 2.0], [3.0, 4.0]]),
        array_case("nan", [[1.0, NAN]]),
        array_case("nan_named_x", [[1.0, NAN]], input_name="X"),
        array_case("nan_named_x_estimator", [[1.0, NAN]], input_name="X", estimator="Ridge"),
        array_case("nan_estimator_unnamed", [[1.0, NAN]], estimator="Ridge"),
        array_case("nan_allowed", [[1.0, NAN]], ensure_all_finite="allow-nan"),
        array_case("inf_with_nan_allowed", [[1.0, INF]], ensure_all_finite="allow-nan"),
        array_case("inf_not_checked", [[1.0, INF, NAN]], ensure_all_finite=False),
        array_case("inf_float32", [[1.0, INF]], dtype="float32", input_name="X"),
        array_case("no_samples", np.zeros((0, 3))),
        array_case("no_samples_estimator", np.zeros((0, 3)), estimator="Ridge"),
        array_case("no_features", np.zeros((3, 0)), estimator="Ridge"),
        array_case("min_samples", [[1.0], [2.0]], ensure_min_samples=3),
        array_case("min_features", [[1.0], [2.0]], ensure_min_features=2, estimator="PCA"),
        array_case("min_disabled", np.zeros((0, 0)), ensure_min_samples=0, ensure_min_features=0),
        array_case("nan_before_min_samples", np.full((0, 2), NAN)),
        array_case("negative", [[1.0, -2.0]], ensure_non_negative=True),
        array_case("negative_named", [[1.0, -2.0]], ensure_non_negative=True, input_name="X"),
        array_case(
            "negative_named_estimator",
            [[1.0, -2.0]],
            ensure_non_negative=True,
            input_name="X",
            estimator="NMF",
        ),
        array_case(
            "negative_unnamed_estimator", [[1.0, -2.0]], ensure_non_negative=True, estimator="NMF"
        ),
        array_case(
            "negative_next_to_nan",
            [[-1.0, NAN]],
            ensure_non_negative=True,
            ensure_all_finite="allow-nan",
        ),
        array_case("non_negative", [[0.0, 2.0]], ensure_non_negative=True),
    ]


def finite_case(name, x, dtype="float64", **kwargs):
    outcome = run(assert_all_finite, np.asarray(x, dtype=dtype), **kwargs)
    outcome.pop("result")
    return {"name": name, "x": encode(np.asarray(x, dtype=dtype)), "dtype": dtype, "kwargs": kwargs, **outcome}


def assert_all_finite_cases():
    return [
        finite_case("finite", [1.0, 2.0]),
        finite_case("nan_y", [1.0, NAN], input_name="y"),
        finite_case("nan_x_estimator", [[NAN]], input_name="X", estimator_name="SVC"),
        finite_case("nan_y_estimator", [NAN], input_name="y", estimator_name="SVC"),
        finite_case("inf_estimator", [[INF]], input_name="X", estimator_name="SVC"),
        finite_case("nan_allowed", [NAN], allow_nan=True),
        finite_case("neg_inf_float32", [-INF], dtype="float32"),
    ]


def consistent_length_cases():
    cases = []
    for lengths in ([3, 3], [3, 4], [2, 3, 2], [5]):
        arrays = [np.zeros(n) for n in lengths]
        outcome = run(check_consistent_length, *arrays)
        outcome.pop("result")
        cases.append({"lengths": lengths, **outcome})
    return cases


def column_case(name, y, dtype, warn):
    array = np.asarray(y, dtype=dtype)
    outcome = run(column_or_1d, array, warn=warn)
    outcome["result"] = None if outcome["result"] is None else encode(outcome["result"])
    return {"name": name, "y": encode(array), "dtype": dtype, "warn": warn, **outcome}


def column_or_1d_cases():
    return [
        column_case("vector", [1, 2, 3], "int64", True),
        column_case("column_warn", [[1], [2]], "int64", True),
        column_case("column_silent", [[1], [2]], "int64", False),
        column_case("matrix", [[1, 2], [3, 4], [5, 6]], "int64", False),
        column_case("cube", np.zeros((2, 2, 2)), "float64", False),
        column_case("empty_vector", np.zeros(0), "float64", False),
    ]


def xy_case(name, x, y, y_dtype="float64", **kwargs):
    x_array = np.asarray(x, dtype="float64")
    y_array = np.asarray(y, dtype=y_dtype)
    outcome = run(check_X_y, x_array, y_array, **kwargs)
    outcome.pop("result")
    return {
        "name": name,
        "x": encode(x_array),
        "y": encode(y_array),
        "y_dtype": y_dtype,
        "kwargs": kwargs,
        **outcome,
    }


def check_x_y_cases():
    x = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    return [
        xy_case("valid", x, [0, 1, 0], "int64"),
        xy_case("strings", x, ["a", "b", "a"], "str"),
        xy_case("column_y", x, [[0], [1], [0]], "int64"),
        xy_case("matrix_y", x, [[0, 1], [1, 0], [0, 0]], "int64"),
        xy_case("matrix_y_multi_output", x, [[0, 1], [1, 0], [0, 0]], "int64", multi_output=True),
        xy_case("length_mismatch", x, [0, 1], "int64"),
        xy_case("nan_y", x, [0.0, NAN, 1.0], estimator="Ridge"),
        xy_case("inf_y", x, [0.0, INF, 1.0]),
        xy_case("nan_y_multi_output", x, [[0.0, 1.0], [NAN, 0.0], [1.0, 1.0]], multi_output=True, estimator="Ridge"),
        xy_case("nan_x", [[NAN, 1.0], [1.0, 1.0], [2.0, 2.0]], [0, 1, 0], "int64", estimator="Ridge"),
        xy_case("nan_x_allowed", [[NAN, 1.0], [1.0, 1.0], [2.0, 2.0]], [0, 1, 0], "int64", ensure_all_finite="allow-nan"),
        xy_case("empty_x", np.zeros((0, 2)), np.zeros(0), estimator="Ridge"),
        xy_case("cube_y", x, np.zeros((3, 1, 1))),
        xy_case("cube_y_multi_output", x, np.zeros((3, 1, 1)), multi_output=True, estimator="Ridge"),
        xy_case("empty_columns_y_multi_output", x, np.zeros((3, 0)), multi_output=True),
    ]


def scalar_case(name, x, scalar_name, target_type, **kwargs):
    outcome = run(check_scalar, x, scalar_name, target_type, **kwargs)
    outcome.pop("result")
    encoded = {k: v for k, v in kwargs.items()}
    return {
        "name": name,
        "x": x,
        "x_type": type(x).__name__,
        "scalar_name": scalar_name,
        "kwargs": encoded,
        "bound_type": {k: type(v).__name__ for k, v in kwargs.items() if k in ("min_val", "max_val")},
        **outcome,
    }


def check_scalar_cases():
    return [
        scalar_case("in_range", 0.5, "alpha", float, min_val=0.0, max_val=1.0),
        scalar_case("below_min", -1.0, "alpha", float, min_val=0),
        scalar_case("below_min_float", -1.5, "alpha", float, min_val=0.0),
        scalar_case("equal_min_excluded", 0.0, "alpha", float, min_val=0.0, include_boundaries="right", max_val=1.0),
        scalar_case("equal_min_included", 0.0, "alpha", float, min_val=0.0),
        scalar_case("above_max", 11, "n_iter", int, max_val=10),
        scalar_case("equal_max_excluded", 10, "n_iter", int, max_val=10, include_boundaries="left", min_val=1),
        scalar_case("neither_low", 1, "k", int, min_val=1, max_val=5, include_boundaries="neither"),
        scalar_case("neither_high", 5, "k", int, min_val=1, max_val=5, include_boundaries="neither"),
        scalar_case("right_without_max", 1, "k", int, include_boundaries="right"),
        scalar_case("left_without_min", 1, "k", int, include_boundaries="left"),
        scalar_case("small_float", 1e-7, "tol", float, min_val=1e-5),
    ]


def symmetric_case(name, array, **kwargs):
    outcome = run(check_symmetric, np.asarray(array, dtype="float64"), **kwargs)
    outcome["result"] = None if outcome["result"] is None else encode(outcome["result"])
    return {"name": name, "array": encode(np.asarray(array, dtype="float64")), "kwargs": kwargs, **outcome}


def check_symmetric_cases():
    return [
        symmetric_case("symmetric", [[1.0, 2.0], [2.0, 3.0]]),
        symmetric_case("within_tol", [[1.0, 2.0], [2.0 + 1e-12, 3.0]]),
        symmetric_case("asymmetric_warn", [[1.0, 2.0], [4.0, 3.0]]),
        symmetric_case("asymmetric_silent", [[1.0, 2.0], [4.0, 3.0]], raise_warning=False),
        symmetric_case("asymmetric_raise", [[1.0, 2.0], [4.0, 3.0]], raise_exception=True),
        symmetric_case("loose_tol", [[1.0, 2.0], [2.1, 3.0]], tol=0.2),
        symmetric_case("not_square", [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        symmetric_case("nan", [[NAN, 1.0], [1.0, 0.0]]),
        symmetric_case("infinite", [[INF, 1.0], [1.0, 0.0]]),
    ]


def target_case(name, y, dtype, **kwargs):
    array = np.asarray(y, dtype=dtype)
    outcome = run(type_of_target, array, **kwargs)
    multilabel = is_multilabel(array)
    return {
        "name": name,
        "y": encode(array),
        "dtype": dtype,
        "kwargs": kwargs,
        "is_multilabel": multilabel,
        **outcome,
    }


def type_of_target_cases():
    return [
        target_case("empty", [], "int64"),
        target_case("binary_int", [1, 2], "int64"),
        target_case("single_class", [3, 3, 3], "int64"),
        target_case("multiclass_int", [1, 2, 3], "int64"),
        target_case("binary_float", [0.0, 1.0], "float64"),
        target_case("multiclass_float", [0.0, 1.0, 2.0], "float64"),
        target_case("continuous", [0.5, 1.0], "float64"),
        target_case("continuous_float32", [0.5, 1.0], "float32"),
        target_case("huge_float", [1e20, 0.0], "float64"),
        target_case("nan", [NAN, 1.0], "float64"),
        target_case("nan_named", [NAN, 1.0], "float64", input_name="y"),
        target_case("inf", [INF, 1.0], "float64"),
        target_case("binary_bool", [True, False], "bool"),
        target_case("binary_str", ["a", "b"], "str"),
        target_case("multiclass_str", ["a", "b", "c"], "str"),
        target_case("column_multiclass", [[1], [2], [3]], "int64"),
        target_case("column_binary", [[1], [2], [1]], "int64"),
        target_case("indicator", [[0, 1], [1, 0]], "int64"),
        target_case("indicator_quirk", [[1, 2], [2, 1]], "int64"),
        target_case("indicator_float", [[0.0, 1.0], [1.0, 1.0]], "float64"),
        target_case("indicator_bool", [[True, False], [False, True]], "bool"),
        target_case("multiclass_multioutput", [[1, 2], [2, 3], [3, 1]], "int64"),
        target_case("multiclass_multioutput_str", [["a", "b"], ["c", "d"]], "str"),
        target_case("single_value_two_columns", [[5, 5], [5, 5]], "int64"),
        target_case("continuous_multioutput", [[0.5, 1.0], [1.0, 0.0]], "float64"),
        target_case("cube", np.zeros((2, 2, 2)), "int64"),
        target_case("empty_matrix", np.zeros((0, 2)), "int64"),
        target_case("empty_columns", np.zeros((2, 0)), "int64"),
        target_case("cube_raise", np.zeros((2, 2, 2)), "int64", raise_unknown=True),
        target_case("empty_matrix_raise_named", np.zeros((0, 2)), "int64", raise_unknown=True, input_name="y"),
    ]


def labels_case(name, ys, dtype):
    arrays = [np.asarray(y, dtype=dtype) for y in ys]
    outcome = run(unique_labels, *arrays)
    if outcome["result"] is not None:
        outcome["result"] = encode(outcome["result"])
    return {"name": name, "ys": [encode(a) for a in arrays], "dtype": dtype, **outcome}


def unique_labels_cases():
    return [
        labels_case("single", [[3, 1, 2, 1]], "int64"),
        labels_case("union", [[1, 2], [2, 5]], "int64"),
        labels_case("binary_and_multiclass", [[1, 2], [3, 4, 5]], "int64"),
        labels_case("strings", [["b", "a"], ["c"]], "str"),
        labels_case("floats", [[2.0, 1.0, -0.0]], "float64"),
        labels_case("bools", [[True, False, True]], "bool"),
        labels_case("indicator", [[[0, 1, 1], [1, 0, 0]]], "int64"),
        labels_case("indicator_widths", [[[0, 1], [1, 0]], [[0, 1, 0], [1, 0, 0]]], "int64"),
        labels_case("mixed_types", [[[0, 1], [1, 0]], [1, 2, 3]], "int64"),
        labels_case("continuous", [[0.5, 1.5]], "float64"),
        labels_case("multioutput", [[[1, 2], [2, 3], [3, 1]]], "int64"),
        labels_case("nan", [[NAN, 1.0]], "float64"),
        labels_case("none", [], "int64"),
    ]


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    output = {
        "sklearn_version": sklearn.__version__,
        "assert_all_finite": assert_all_finite_cases(),
        "check_array": check_array_cases(),
        "check_consistent_length": consistent_length_cases(),
        "column_or_1d": column_or_1d_cases(),
        "check_x_y": check_x_y_cases(),
        "check_scalar": check_scalar_cases(),
        "check_symmetric": check_symmetric_cases(),
        "type_of_target": type_of_target_cases(),
        "unique_labels": unique_labels_cases(),
    }
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False)
        file.write("\n")


if __name__ == "__main__":
    main()
