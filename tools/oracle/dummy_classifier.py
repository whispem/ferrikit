"""Write reference outputs of sklearn.dummy.DummyClassifier.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python dummy_classifier.py OUTPUT_JSON
"""

import json
import math
import re
import sys
import warnings

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier

REFERENCE_VERSION = "1.9.1"


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def encode(value):
    if value is None:
        return None
    if isinstance(value, list):
        return {"outputs": [encode(v) for v in value]}
    if isinstance(value, np.ndarray):
        dtype = "str" if value.dtype.kind == "U" else str(value.dtype)
        return {"shape": list(value.shape), "dtype": dtype, "data": [scalar(v) for v in value.reshape(-1).tolist()]}
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return scalar(value.item())
    return scalar(value)


def plain(value):
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, np.random.RandomState):
        return {"random_state": "shared"}
    return scalar(value)


def normalize_message(message):
    match = re.search(r"among \{([^}]*)\}", message)
    if match:
        options = ", ".join(sorted(match.group(1).split(", ")))
        message = message[: match.start(1)] + options + message[match.end(1) :]
    return message


def stable_repr(estimator):
    return re.sub(r" at 0x[0-9A-Fa-f]+", "", repr(estimator))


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


def case(name, params, y, dtype, sample_weight=None, n_test=5, predict_calls=1, shared_seed=None):
    y = np.asarray(y, dtype=dtype)
    x = np.zeros((y.shape[0], 3))
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype="float64")
    params = dict(params)
    if shared_seed is not None:
        params["random_state"] = np.random.RandomState(shared_seed)
    classifier = DummyClassifier(**params)
    entry = {
        "name": name,
        "params": {k: plain(v) for k, v in params.items()},
        "shared_seed": shared_seed,
        "repr": stable_repr(classifier),
        "y": encode(y),
        "sample_weight": encode(weights),
        "n_test": n_test,
    }
    kwargs = {} if weights is None else {"sample_weight": weights}
    fit = call(lambda: classifier.fit(x, y, **kwargs))
    fit["result"] = None
    entry["fit"] = fit
    if fit["error"] is not None:
        return entry
    entry["state"] = {
        "n_features_in": classifier.n_features_in_,
        "n_outputs": classifier.n_outputs_,
        "classes": encode(classifier.classes_ if isinstance(classifier.classes_, list) else [classifier.classes_]),
        "class_prior": encode(classifier.class_prior_ if isinstance(classifier.class_prior_, list) else [classifier.class_prior_]),
    }
    x_test = np.zeros((n_test, 3))
    entry["predict"] = [call(lambda: classifier.predict(x_test)) for _ in range(predict_calls)]
    entry["predict_proba"] = call(lambda: classifier.predict_proba(x_test))
    entry["predict_log_proba"] = call(lambda: classifier.predict_log_proba(x_test))
    entry["score"] = call(lambda: classifier.score(x, y, **kwargs))
    return entry


def cases():
    ints = [1, 2, 2, 3, 3, 3, 1, 2]
    strings = ["b", "a", "c", "a", "a", "b", "c", "a"]
    floats = [0.0, 1.0, 1.0, 2.5, 0.0, 1.0]
    bools = [True, False, True, True]
    multi = [[1, 0], [2, 1], [2, 1], [3, 0], [3, 1], [1, 1]]
    weights = [1.0, 0.5, 2.0, 0.0, 1.0, 3.0, 1.0, 0.5]
    tie = [1, 1, 2, 2, 3]
    result = []
    for strategy in ["most_frequent", "prior", "stratified", "uniform"]:
        params = {"strategy": strategy, "random_state": 0}
        result.append(case(f"{strategy}_int", params, ints, "int64"))
        result.append(case(f"{strategy}_str", params, strings, "str"))
        result.append(case(f"{strategy}_float", params, floats, "float64"))
        result.append(case(f"{strategy}_bool", params, bools, "bool"))
        result.append(case(f"{strategy}_multi", params, multi, "int64"))
        result.append(case(f"{strategy}_weighted", params, ints, "int64", sample_weight=weights))
    result += [
        case("stratified_seed_42", {"strategy": "stratified", "random_state": 42}, ints, "int64", n_test=20),
        case("uniform_seed_42", {"strategy": "uniform", "random_state": 42}, strings, "str", n_test=20),
        case("stratified_shared", {"strategy": "stratified"}, ints, "int64", n_test=6, predict_calls=3, shared_seed=7),
        case("uniform_shared_multi", {"strategy": "uniform"}, multi, "int64", n_test=4, predict_calls=2, shared_seed=11),
        case("most_frequent_tie", {"strategy": "most_frequent"}, tie, "int64"),
        case("constant_int", {"strategy": "constant", "constant": 2}, ints, "int64"),
        case("constant_str", {"strategy": "constant", "constant": "c"}, strings, "str"),
        case("constant_bool", {"strategy": "constant", "constant": False}, bools, "bool"),
        case("constant_multi", {"strategy": "constant", "constant": [3, 0]}, multi, "int64"),
        case("constant_missing", {"strategy": "constant"}, ints, "int64"),
        case("constant_absent_int", {"strategy": "constant", "constant": 5}, ints, "int64"),
        case("constant_absent_str", {"strategy": "constant", "constant": "z"}, strings, "str"),
        case("constant_shape", {"strategy": "constant", "constant": [1, 2, 3]}, multi, "int64"),
        case("constant_float_labels", {"strategy": "constant", "constant": 1.0}, floats, "float64"),
        case("column_target", {"strategy": "prior"}, [[1], [2], [2]], "int64"),
        case("weights_length", {}, ints, "int64", sample_weight=[1.0, 2.0]),
        case("weights_zero", {}, ints, "int64", sample_weight=[0.0] * 8),
    ]
    return result


def other_cases():
    not_fitted = call(lambda: DummyClassifier().predict(np.zeros((2, 1))))
    length = call(lambda: DummyClassifier().fit(np.zeros((3, 1)), [1, 2]))
    length["result"] = None
    errors = {}
    for name, params in [
        ("strategy", {"strategy": "foo"}),
        ("random_state_str", {"random_state": "a"}),
        ("random_state_negative", {"random_state": -1}),
    ]:
        outcome = call(lambda: DummyClassifier(**params).fit(np.zeros((2, 1)), [0, 1]))
        outcome["result"] = None
        errors[name] = {"params": params, **outcome}
    return {
        "not_fitted": not_fitted,
        "x_y_length": length,
        "parameter_errors": errors,
        "default_repr": repr(DummyClassifier()),
        "shared_repr": stable_repr(DummyClassifier(random_state=np.random.RandomState(0))),
    }


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    output = {
        "sklearn_version": sklearn.__version__,
        "cases": cases(),
        "other": other_cases(),
    }
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
