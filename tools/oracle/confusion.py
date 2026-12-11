"""Write reference outputs of confusion_matrix, multilabel_confusion_matrix and
balanced_accuracy_score of sklearn.metrics.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the strings
"nan", "inf" and "-inf".

Usage:
    python confusion.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    multilabel_confusion_matrix,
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
    "confusion_matrix": confusion_matrix,
    "multilabel_confusion_matrix": multilabel_confusion_matrix,
    "balanced_accuracy_score": balanced_accuracy_score,
}


def case(function, name, y_true, y_pred, dtype, **kwargs):
    y_true = np.asarray(y_true, dtype=dtype)
    y_pred = np.asarray(y_pred, dtype=dtype)
    arguments = dict(kwargs)
    if arguments.get("labels") is not None:
        arguments["labels"] = np.asarray(arguments["labels"], dtype=dtype)
    if arguments.get("sample_weight") is not None:
        arguments["sample_weight"] = np.asarray(arguments["sample_weight"], dtype="float64")
    outcome = call(lambda: FUNCTIONS[function](y_true, y_pred, **arguments))
    if isinstance(outcome["result"], (float, np.floating)):
        outcome["result"] = scalar(float(outcome["result"]))
    return {
        "function": function,
        "name": name,
        "y_true": encode(y_true),
        "y_pred": encode(y_pred),
        "labels": encode(arguments.get("labels")),
        "sample_weight": encode(arguments.get("sample_weight")),
        "normalize": kwargs.get("normalize"),
        "samplewise": kwargs.get("samplewise", False),
        "adjusted": kwargs.get("adjusted", False),
        **outcome,
    }


def cases():
    ints_true = [2, 0, 2, 2, 0, 1, 1, 3]
    ints_pred = [0, 0, 2, 2, 0, 2, 1, 1]
    strings_true = ["cat", "ant", "cat", "cat", "ant", "bird"]
    strings_pred = ["ant", "ant", "cat", "cat", "ant", "cat"]
    weights = [1.0, 0.5, 2.0, 0.0, 1.5, 3.0, 1.0, 0.25]
    multilabel_true = [[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]]
    multilabel_pred = [[1, 0, 0], [0, 1, 1], [0, 1, 0], [0, 0, 1]]
    multilabel_weights = [1.0, 2.0, 0.5, 1.5]
    result = []
    cm = lambda *args, **kwargs: result.append(case("confusion_matrix", *args, **kwargs))
    cm("ints", ints_true, ints_pred, "int64")
    cm("strings", strings_true, strings_pred, "str")
    cm("floats", [0.0, 1.0, 1.0, 2.0], [1.0, 1.0, 0.0, 2.0], "float64")
    cm("non_integral_floats", [0.5, 1.5, 1.5, 2.5], [1.5, 1.5, 0.5, 2.5], "float64")
    cm("bools", [True, False, True, True], [True, True, False, True], "bool")
    cm("binary", [0, 1, 1, 0, 1], [0, 1, 0, 0, 1], "int64")
    cm("weighted", ints_true, ints_pred, "int64", sample_weight=weights)
    cm("labels_subset", ints_true, ints_pred, "int64", labels=[2, 0])
    cm("labels_extra", ints_true, ints_pred, "int64", labels=[0, 1, 2, 3, 7])
    cm("labels_duplicated", ints_true, ints_pred, "int64", labels=[0, 1, 1, 2])
    cm("labels_strings", strings_true, strings_pred, "str", labels=["cat", "dog", "ant"])
    cm("labels_empty", ints_true, ints_pred, "int64", labels=[])
    cm("labels_absent_from_true", ints_true, ints_pred, "int64", labels=[8, 9])
    cm("labels_only_in_pred", [0, 0, 1], [2, 2, 2], "int64", labels=[0, 2])
    for normalize in ["true", "pred", "all"]:
        cm(f"normalize_{normalize}", ints_true, ints_pred, "int64", normalize=normalize)
        cm(f"normalize_{normalize}_weighted", ints_true, ints_pred, "int64", sample_weight=weights, normalize=normalize)
        cm(f"normalize_{normalize}_empty_rows", ints_true, ints_pred, "int64", labels=[0, 1, 2, 3, 5], normalize=normalize)
    cm("single_label", [1, 1, 1], [1, 1, 1], "int64")
    cm("single_label_with_labels", [1, 1, 1], [1, 1, 1], "int64", labels=[0, 1])
    cm("multilabel", multilabel_true, multilabel_pred, "int64")
    cm("continuous", [0.5, 1.2], [0.5, 1.0], "float64")
    cm("mixed_types", [0, 1, 2], [[0, 1], [1, 0], [1, 1]], "int64")
    cm("length_mismatch", [0, 1, 1], [0, 1], "int64")
    cm("weight_length", [0, 1, 1], [0, 1, 0], "int64", sample_weight=[1.0, 2.0])
    cm("empty", [], [], "int64")
    cm("cube", np.zeros((2, 1, 1)), np.zeros((2, 1, 1)), "int64")
    cm("nan", [0.0, NAN], [0.0, 1.0], "float64")
    mcm = lambda *args, **kwargs: result.append(case("multilabel_confusion_matrix", *args, **kwargs))
    mcm("ints", ints_true, ints_pred, "int64")
    mcm("floats", [0.0, 1.0, 1.0, 2.0], [1.0, 1.0, 0.0, 2.0], "float64")
    mcm("strings", strings_true, strings_pred, "str")
    mcm("binary", [0, 1, 1, 0, 1], [0, 1, 0, 0, 1], "int64")
    mcm("weighted", ints_true, ints_pred, "int64", sample_weight=weights)
    mcm("labels_subset", ints_true, ints_pred, "int64", labels=[3, 0])
    mcm("labels_extra", ints_true, ints_pred, "int64", labels=[0, 7, 2])
    mcm("labels_extra_weighted", ints_true, ints_pred, "int64", labels=[0, 7, 2], sample_weight=weights)
    mcm("multilabel", multilabel_true, multilabel_pred, "int64")
    mcm("multilabel_weighted", multilabel_true, multilabel_pred, "int64", sample_weight=multilabel_weights)
    mcm("multilabel_labels", multilabel_true, multilabel_pred, "int64", labels=[2, 0])
    mcm("multilabel_samplewise", multilabel_true, multilabel_pred, "int64", samplewise=True)
    mcm("multilabel_samplewise_weighted", multilabel_true, multilabel_pred, "int64", samplewise=True, sample_weight=multilabel_weights)
    mcm("multilabel_samplewise_labels", multilabel_true, multilabel_pred, "int64", samplewise=True, labels=[1, 2])
    mcm("multilabel_labels_too_large", multilabel_true, multilabel_pred, "int64", labels=[0, 3])
    mcm("multilabel_labels_negative", multilabel_true, multilabel_pred, "int64", labels=[-1, 1])
    mcm("multilabel_floats", multilabel_true, multilabel_pred, "float64")
    mcm("samplewise_one_dimensional", ints_true, ints_pred, "int64", samplewise=True)
    mcm("continuous", [0.5, 1.2], [0.5, 1.0], "float64")
    mcm("empty", [], [], "int64")
    bal = lambda *args, **kwargs: result.append(case("balanced_accuracy_score", *args, **kwargs))
    bal("ints", ints_true, ints_pred, "int64")
    bal("bools", [True, False, True, True], [True, True, False, True], "bool")
    bal("strings", strings_true, strings_pred, "str")
    bal("weighted", ints_true, ints_pred, "int64", sample_weight=weights)
    bal("adjusted", ints_true, ints_pred, "int64", adjusted=True)
    bal("adjusted_weighted", ints_true, ints_pred, "int64", adjusted=True, sample_weight=weights)
    bal("class_only_in_pred", [0, 0, 1, 1], [0, 2, 1, 1], "int64")
    bal("class_only_in_pred_adjusted", [0, 0, 1, 1], [0, 2, 1, 1], "int64", adjusted=True)
    bal("perfect", ints_true, ints_true, "int64")
    bal("single_class", [1, 1, 1], [1, 1, 1], "int64")
    bal("multilabel", multilabel_true, multilabel_pred, "int64")
    bal("empty", [], [], "int64")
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
