"""Write reference outputs of precision_recall_fscore_support, precision_score,
recall_score, f1_score and fbeta_score of sklearn.metrics.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the strings
"nan", "inf" and "-inf".

Usage:
    python prf.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.metrics import (
    f1_score,
    fbeta_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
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


FUNCTIONS = {
    "precision_recall_fscore_support": precision_recall_fscore_support,
    "precision_score": precision_score,
    "recall_score": recall_score,
    "f1_score": f1_score,
    "fbeta_score": fbeta_score,
}
# The defaults of scikit-learn: average=None for
# precision_recall_fscore_support, "binary" for the others.
DEFAULT_AVERAGE = {"precision_recall_fscore_support": None}


def encode_result(result):
    if isinstance(result, dict):
        return result
    if isinstance(result, tuple):
        return {"tuple": [encode_result(v) for v in result]}
    if isinstance(result, np.ndarray):
        return encode(result.astype("float64"))
    if result is None:
        return None
    return scalar(float(result))


def case(function, name, y_true, y_pred, dtype, **kwargs):
    y_true = np.asarray(y_true, dtype=dtype)
    y_pred = np.asarray(y_pred, dtype=dtype)
    arguments = dict(kwargs)
    if arguments.get("labels") is not None:
        arguments["labels"] = np.asarray(arguments["labels"], dtype=dtype)
    if arguments.get("sample_weight") is not None:
        arguments["sample_weight"] = np.asarray(arguments["sample_weight"], dtype="float64")
    if function in ("precision_recall_fscore_support", "fbeta_score") and "beta" not in arguments:
        arguments["beta"] = 1.0
    zero_division = arguments.get("zero_division", "warn")
    if zero_division == "nan":
        arguments["zero_division"] = np.nan
    outcome = call(lambda: FUNCTIONS[function](y_true, y_pred, **arguments))
    outcome["result"] = encode_result(outcome["result"]) if outcome["error"] is None else None
    return {
        "function": function,
        "name": name,
        "y_true": encode(y_true),
        "y_pred": encode(y_pred),
        "labels": encode(arguments.get("labels")),
        "sample_weight": encode(arguments.get("sample_weight")),
        "average": arguments.get("average", DEFAULT_AVERAGE.get(function, "binary")),
        "pos_label": arguments.get("pos_label", 1),
        "zero_division": zero_division,
        "beta": scalar(arguments.get("beta", 1.0)),
        **outcome,
    }


def cases():
    binary_true = [0, 1, 1, 0, 1, 1, 0]
    binary_pred = [0, 1, 0, 1, 1, 1, 1]
    multi_true = [2, 0, 2, 2, 0, 1, 1, 3]
    multi_pred = [0, 0, 2, 2, 0, 2, 1, 1]
    weights = [1.0, 0.5, 2.0, 0.0, 1.5, 3.0, 1.0, 0.25]
    strings_true = ["cat", "ant", "cat", "cat", "ant", "bird"]
    strings_pred = ["ant", "ant", "cat", "cat", "ant", "cat"]
    multilabel_true = [[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]]
    multilabel_pred = [[1, 0, 0], [0, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
    multilabel_weights = [1.0, 2.0, 0.5, 1.5, 1.0]
    # Label 3 is never predicted and label 4 never true.
    undefined_true = [0, 1, 2, 3, 0, 1]
    undefined_pred = [0, 1, 2, 4, 0, 2]
    result = []
    for function in FUNCTIONS:
        add = lambda *args, **kwargs: result.append(case(function, *args, **kwargs))
        add("binary", binary_true, binary_pred, "int64", average="binary")
        add("binary_pos_label_zero", binary_true, binary_pred, "int64", average="binary", pos_label=0)
        add("binary_pos_label_float", binary_true, binary_pred, "int64", average="binary", pos_label=1.0)
        add("binary_weighted", binary_true, binary_pred, "int64", average="binary", sample_weight=weights[:7])
        add("binary_labels_ignored", binary_true, binary_pred, "int64", average="binary", labels=[0])
        add("binary_strings", ["b", "a", "b", "a"], ["b", "b", "a", "a"], "str", average="binary", pos_label="b")
        add("binary_strings_invalid_pos_label", ["b", "a", "b", "a"], ["b", "b", "a", "a"], "str", average="binary")
        add("binary_bools", [True, False, True, True], [True, True, False, True], "bool", average="binary")
        add("binary_floats", [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], "float64", average="binary")
        add("binary_invalid_pos_label", binary_true, binary_pred, "int64", average="binary", pos_label=2)
        add("binary_none_pos_label", binary_true, binary_pred, "int64", average="binary", pos_label=None)
        # NumPy right-aligns the labels of the error message.
        add("binary_invalid_pos_label_widths", [1, 10, 10, 1], [10, 10, 1, 1], "int64", average="binary", pos_label=2)
        add("binary_invalid_pos_label_bools", [True, False, True], [True, True, False], "bool", average="binary", pos_label=2)
        add("binary_invalid_pos_label_floats", [0.0, 1.0, 1.0], [1.0, 1.0, 0.0], "float64", average="binary", pos_label=2)
        add("binary_single_class", [0, 0, 0], [0, 0, 0], "int64", average="binary")
        add("binary_absent_pos_label", [0, 0, 0], [0, 0, 0], "int64", average="binary", pos_label=1)
        add("binary_on_multiclass", multi_true, multi_pred, "int64", average="binary")
        add("binary_on_multilabel", multilabel_true, multilabel_pred, "int64", average="binary")
        for average in [None, "micro", "macro", "weighted"]:
            label = average or "none"
            add(f"multi_{label}", multi_true, multi_pred, "int64", average=average)
            add(f"multi_{label}_weighted", multi_true, multi_pred, "int64", average=average, sample_weight=weights)
            add(f"multi_{label}_labels", multi_true, multi_pred, "int64", average=average, labels=[3, 0, 5])
            add(f"strings_{label}", strings_true, strings_pred, "str", average=average)
            add(f"multilabel_{label}", multilabel_true, multilabel_pred, "int64", average=average)
            add(f"multilabel_{label}_labels", multilabel_true, multilabel_pred, "int64", average=average, labels=[2, 0])
            for zero_division in ["warn", 0.0, 1.0, "nan"]:
                add(f"undefined_{label}_{zero_division}", undefined_true, undefined_pred, "int64", average=average, zero_division=zero_division)
        add("samples", multilabel_true, multilabel_pred, "int64", average="samples")
        add("samples_weighted", multilabel_true, multilabel_pred, "int64", average="samples", sample_weight=multilabel_weights)
        for zero_division in ["warn", 0.0, 1.0, "nan"]:
            add(f"samples_undefined_{zero_division}", multilabel_true, multilabel_pred, "int64", average="samples", zero_division=zero_division)
        add("samples_on_multiclass", multi_true, multi_pred, "int64", average="samples")
        add("pos_label_ignored", multi_true, multi_pred, "int64", average="macro", pos_label=2)
        add("pos_label_ignored_string", strings_true, strings_pred, "str", average="micro", pos_label="cat")
        add("pos_label_true_not_ignored", multi_true, multi_pred, "int64", average="macro", pos_label=True)
        add("pos_label_ignored_none_average", multi_true, multi_pred, "int64", average=None, pos_label=0)
        add("pos_label_none_not_warned", multi_true, multi_pred, "int64", average="macro", pos_label=None)
        add("weighted_zero_support", [0, 0, 1], [1, 1, 0], "int64", average="weighted", labels=[2, 3])
        add("all_nan_macro", [0, 0, 1], [1, 1, 0], "int64", average="macro", labels=[2, 3], zero_division="nan")
        add("continuous", [0.5, 1.2], [0.5, 1.0], "float64", average="macro")
        add("length_mismatch", multi_true, multi_pred[:3], "int64", average="macro")
        add("weight_length", multi_true, multi_pred, "int64", average="macro", sample_weight=[1.0, 2.0])
        add("empty", [], [], "int64", average="macro")
    for function in ("precision_recall_fscore_support", "fbeta_score"):
        add = lambda *args, **kwargs: result.append(case(function, *args, **kwargs))
        for beta in [0.0, 0.5, 2.0, INF]:
            add(f"beta_{beta}", multi_true, multi_pred, "int64", average="macro", beta=beta)
            add(f"beta_{beta}_undefined", undefined_true, undefined_pred, "int64", average=None, beta=beta)
        add("beta_negative", multi_true, multi_pred, "int64", average="macro", beta=-1.0)
        add("beta_nan", multi_true, multi_pred, "int64", average="macro", beta=NAN)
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
