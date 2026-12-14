"""Write reference outputs of sklearn.metrics.log_loss.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the strings
"nan", "inf" and "-inf".

Usage:
    python log_loss.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.metrics import log_loss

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


def normalize_set(message):
    # Python prints the undeclared labels as a set, in a hash-dependent
    # order; ferrikit sorts them.
    prefix = "y_true contains values {"
    if message.startswith(prefix):
        end = message.index("}", len(prefix))
        items = message[len(prefix) : end].split(", ")
        values = [eval(item, {"np": np}) for item in items]
        ordered = [item for _, item in sorted(zip(values, items))]
        message = prefix + ", ".join(ordered) + message[end:]
    return message


def case(name, y_true, y_proba, label_dtype, proba_dtype="float64", labels=None, sample_weight=None, normalize=True):
    y_true = np.asarray(y_true, dtype=label_dtype)
    y_proba = np.asarray(y_proba, dtype=proba_dtype)
    arguments = {"normalize": normalize}
    if labels is not None:
        arguments["labels"] = np.asarray(labels, dtype=label_dtype)
    if sample_weight is not None:
        arguments["sample_weight"] = np.asarray(sample_weight, dtype="float64")
    outcome = call(lambda: log_loss(y_true, y_proba, **arguments))
    if outcome["error"] is not None:
        outcome["error"]["message"] = normalize_set(outcome["error"]["message"])
    elif outcome["result"] is not None:
        outcome["result"] = scalar(float(outcome["result"]))
    entry = {
        "name": name,
        "y_true": encode(y_true),
        "y_proba": encode(y_proba),
        "labels": encode(arguments.get("labels")),
        "sample_weight": encode(arguments.get("sample_weight")),
        "normalize": normalize,
        **outcome,
    }
    if proba_dtype == "float32":
        # NumPy computes float32 probabilities in float32.
        entry["fixture_rtol"] = 1e-5
    return entry


def cases():
    binary_true = [0, 1, 1, 0, 1]
    binary_proba = [0.1, 0.8, 0.6, 0.3, 0.95]
    multi_true = [2, 0, 1, 2]
    multi_proba = [[0.1, 0.2, 0.7], [0.8, 0.1, 0.1], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]]
    weights = [1.0, 0.5, 2.0, 0.0, 1.5]
    return [
        case("binary_one_column", binary_true, binary_proba, "int64"),
        case("binary_column_vector", binary_true, np.asarray(binary_proba)[:, None], "int64"),
        case("binary_two_columns", binary_true, [[1 - p, p] for p in binary_proba], "int64"),
        case("binary_weighted", binary_true, binary_proba, "int64", sample_weight=weights),
        case("binary_sum", binary_true, binary_proba, "int64", normalize=False),
        case("binary_weighted_sum", binary_true, binary_proba, "int64", sample_weight=weights, normalize=False),
        case("binary_strings", ["no", "yes", "yes", "no", "yes"], binary_proba, "str"),
        case("binary_bools", [False, True, True, False, True], binary_proba, "bool"),
        case("binary_floats", [0.0, 1.0, 1.0, 0.0, 1.0], binary_proba, "float64"),
        case("multiclass", multi_true, multi_proba, "int64"),
        case("multiclass_weighted", multi_true, multi_proba, "int64", sample_weight=[1.0, 2.0, 0.5, 1.0]),
        case("multiclass_strings", ["c", "a", "b", "c"], multi_proba, "str"),
        case("labels_ordered", multi_true, multi_proba, "int64", labels=[0, 1, 2]),
        case("labels_extra", [0, 1, 0, 1], multi_proba, "int64", labels=[0, 1, 2]),
        case("labels_unordered", multi_true, multi_proba, "int64", labels=[2, 0, 1]),
        case("labels_unordered_strings", ["c", "a", "b", "c"], multi_proba, "str", labels=["c", "b", "a"]),
        case("labels_undeclared", [0, 1, 3, 5], multi_proba, "int64", labels=[0, 1, 2]),
        case("labels_undeclared_strings", ["a", "z", "b", "y"], multi_proba, "str", labels=["a", "b", "c"]),
        case("labels_single", [1, 1, 1, 1], multi_proba, "int64", labels=[1]),
        case("labels_count_mismatch", [0, 1, 0, 1], multi_proba, "int64", labels=[0, 1]),
        case("count_mismatch", [0, 1, 0, 1], multi_proba, "int64"),
        case("single_label", [1, 1, 1], [0.9, 0.8, 0.7], "int64"),
        case("single_label_strings", ["a", "a"], [0.9, 0.8], "str"),
        case("certain_predictions", [0, 1, 1], [0.0, 1.0, 0.0], "int64"),
        case("float32", binary_true, binary_proba, "int64", proba_dtype="float32"),
        case("float32_certain", [0, 1, 1], [0.0, 1.0, 0.0], "int64", proba_dtype="float32"),
        case("not_summing_to_one", multi_true, [[0.2, 0.2, 0.7], [0.8, 0.1, 0.1], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]], "int64"),
        # Rows off by less than sqrt(eps) of the dtype: no warning.
        case("nearly_summing_to_one", multi_true, [[0.1, 0.2, 0.7 + 2e-8], [0.8, 0.1, 0.1], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]], "int64"),
        case("nearly_summing_to_one_float32", multi_true, [[0.1, 0.2, 0.7001], [0.8, 0.1, 0.1], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]], "int64", proba_dtype="float32"),
        case("greater_than_one", binary_true, [0.1, 1.2, 0.6, 0.3, 0.95], "int64"),
        case("greater_than_one_float32", binary_true, [0.1, 1.2, 0.6, 0.3, 0.95], "int64", proba_dtype="float32"),
        case("lower_than_zero", binary_true, [0.1, -0.25, 0.6, 0.3, 0.95], "int64"),
        case("nan", binary_true, [0.1, NAN, 0.6, 0.3, 0.95], "int64"),
        case("length_mismatch", binary_true, binary_proba[:3], "int64"),
        case("weight_length", binary_true, binary_proba, "int64", sample_weight=[1.0, 2.0]),
        case("weights_all_zero", binary_true, binary_proba, "int64", sample_weight=[0.0] * 5),
        case("multilabel_indicator", [[1, 0, 1], [0, 1, 0], [1, 1, 0]], [[0.8, 0.3, 0.6], [0.2, 0.7, 0.1], [0.5, 0.5, 0.2]], "int64"),
        case("multioutput", [[1, 2], [0, 1], [2, 0]], [[0.8, 0.2], [0.2, 0.8], [0.5, 0.5]], "int64"),
        case("cube", binary_true, np.zeros((5, 1, 1)) + 0.5, "int64"),
        case("empty", [], [], "int64"),
    ]


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    output = {"sklearn_version": sklearn.__version__, "cases": cases()}
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
