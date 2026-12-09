"""Write reference outputs of sklearn.dummy.DummyRegressor.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python dummy_regressor.py OUTPUT_JSON
"""

import json
import math
import re
import sys
import warnings

import numpy as np
import sklearn
from sklearn.dummy import DummyRegressor

REFERENCE_VERSION = "1.9.1"
NAN = float("nan")
INF = float("inf")


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def plain(value):
    if isinstance(value, list):
        return [plain(v) for v in value]
    return scalar(value)


def encode(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "data": [scalar(v) for v in value.reshape(-1).tolist()],
        }
    if isinstance(value, (np.floating, np.integer)):
        return scalar(value.item())
    return scalar(value)


def normalize_message(message):
    # StrOptions prints a set, whose order depends on string hashing.
    match = re.search(r"among \{([^}]*)\}", message)
    if match:
        options = ", ".join(sorted(match.group(1).split(", ")))
        message = message[: match.start(1)] + options + message[match.end(1) :]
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
        "result": result,
    }


def case(name, params, y, sample_weight=None, dtype="float64", n_features=2, n_test=3):
    y = np.asarray(y, dtype=dtype)
    n_samples = y.shape[0] if y.ndim > 0 else 0
    x = np.zeros((n_samples, n_features))
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype="float64")
    regressor = DummyRegressor()
    regressor.set_params(**params)
    entry = {
        "name": name,
        "params": {k: plain(v) for k, v in params.items()},
        "repr": repr(regressor),
        "x_shape": list(x.shape),
        "y": encode(y),
        "sample_weight": encode(weights),
        "n_test": n_test,
    }
    kwargs = {} if weights is None else {"sample_weight": weights}
    fit = call(lambda: regressor.fit(x, y, **kwargs))
    fit["result"] = None
    entry["fit"] = fit
    if fit["error"] is None:
        entry["state"] = {
            "n_features_in": regressor.n_features_in_,
            "n_outputs": regressor.n_outputs_,
            "constant": encode(np.asarray(regressor.constant_, dtype="float64")),
        }
        x_test = np.zeros((n_test, n_features))
        predict = call(lambda: regressor.predict(x_test, return_std=True))
        if predict["result"] is not None:
            prediction, std = predict["result"]
            predict["result"] = {"prediction": encode(prediction), "std": encode(std)}
        entry["predict"] = predict
        score = call(lambda: regressor.score(x, y, **kwargs))
        score["result"] = encode(score["result"])
        entry["score"] = score
    return entry


def cases():
    y = [3.0, -1.0, 4.0, 1.5, 9.0, 2.0]
    weights = [1.0, 2.0, 0.5, 0.0, 3.0, 1.0]
    multi = [[1.0, 10.0], [2.0, 30.0], [4.0, 20.0], [8.0, 0.0]]
    return [
        case("mean", {}, y),
        case("mean_weighted", {}, y, weights),
        case("mean_float32", {}, y, dtype="float32"),
        case("median_even", {"strategy": "median"}, y),
        case("median_odd", {"strategy": "median"}, y[:5]),
        case("median_weighted", {"strategy": "median"}, y, weights),
        case("median_weighted_ties", {"strategy": "median"}, [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]),
        case("quantile_0", {"strategy": "quantile", "quantile": 0.0}, y),
        case("quantile_25", {"strategy": "quantile", "quantile": 0.25}, y),
        case("quantile_07", {"strategy": "quantile", "quantile": 0.07}, y),
        case("quantile_90", {"strategy": "quantile", "quantile": 0.9}, y),
        case("quantile_1", {"strategy": "quantile", "quantile": 1.0}, y),
        case("quantile_weighted", {"strategy": "quantile", "quantile": 0.3}, y, weights),
        case("quantile_weighted_0", {"strategy": "quantile", "quantile": 0.0}, y, weights),
        case("constant", {"strategy": "constant", "constant": 2.5}, y),
        case("constant_int", {"strategy": "constant", "constant": 3}, y),
        case("multi_mean", {}, multi),
        case("multi_median", {"strategy": "median"}, multi),
        case("multi_quantile_weighted", {"strategy": "quantile", "quantile": 0.6}, multi, [1.0, 0.5, 2.0, 1.0]),
        case("multi_constant", {"strategy": "constant", "constant": [1.0, -2.0]}, multi),
        case("column_target", {}, [[1.0], [2.0], [6.0]]),
        case("single_sample", {}, [4.0], n_test=2),
        case("quantile_missing", {"strategy": "quantile"}, y),
        case("quantile_out_of_range", {"strategy": "quantile", "quantile": 1.5}, y),
        case("constant_missing", {"strategy": "constant"}, y),
        case("constant_infinite", {"strategy": "constant", "constant": INF}, y),
        case("constant_scalar_multi", {"strategy": "constant", "constant": 1.0}, multi),
        case("constant_wrong_length", {"strategy": "constant", "constant": [1.0, 2.0, 3.0]}, multi),
        case("constant_list_single_output", {"strategy": "constant", "constant": [1.0, 2.0]}, y),
        case("constant_list_nan", {"strategy": "constant", "constant": [1.0, NAN]}, multi),
        case("nan_target", {}, [1.0, NAN, 2.0]),
        case("empty_target", {}, np.zeros(0)),
        case("cube_target", {}, np.zeros((2, 1, 1))),
        case("weights_length", {}, y, [1.0, 2.0]),
        case("weights_zero", {}, y, [0.0] * 6),
        case("weights_sum_zero", {}, [1.0, 2.0], [1.0, -1.0]),
        case("weights_nan", {}, y, [1.0, NAN, 1.0, 1.0, 1.0, 1.0]),
    ]


def other_cases():
    regressor = DummyRegressor()
    not_fitted = call(lambda: regressor.predict(np.zeros((2, 1))))
    not_fitted["result"] = None
    bad_strategy = DummyRegressor(strategy="foo")
    strategy_error = call(lambda: bad_strategy.fit(np.zeros((2, 1)), np.zeros(2)))
    strategy_error["result"] = None
    length = call(lambda: DummyRegressor().fit(np.zeros((3, 1)), np.zeros(2)))
    length["result"] = None
    return {
        "not_fitted": not_fitted,
        "unknown_strategy": strategy_error,
        "x_y_length": length,
        "default_repr": repr(DummyRegressor()),
        "get_params": {k: plain(v) for k, v in DummyRegressor(strategy="quantile", quantile=0.3).get_params().items()},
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
