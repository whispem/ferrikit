"""Write reference outputs of sklearn.preprocessing.StandardScaler.

Arrays are written as objects with their shape and their values in row-major
order. Floats that JSON cannot represent are written as the strings "nan",
"inf" and "-inf".

Usage:
    python standard_scaler.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler

REFERENCE_VERSION = "1.9.1"
NAN = float("nan")
INF = float("inf")


def encode(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "data": [encode(v) for v in value.reshape(-1).tolist()],
        }
    if isinstance(value, (np.floating, np.integer)):
        return encode(value.item())
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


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
        "warnings": [
            {"category": w.category.__name__, "message": str(w.message)} for w in caught
        ],
        "result": result,
    }


def fitted_state(scaler):
    # A fit that fails after input validation leaves n_features_in_ without
    # the other attributes. ferrikit leaves the scaler unfitted instead, so
    # only complete states are recorded.
    if not hasattr(scaler, "n_samples_seen_"):
        return None
    return {
        "n_features_in": scaler.n_features_in_,
        "mean": encode(getattr(scaler, "mean_", None)),
        "var": encode(getattr(scaler, "var_", None)),
        "scale": encode(getattr(scaler, "scale_", None)),
        "n_samples_seen": encode(np.asarray(scaler.n_samples_seen_)),
    }


def array(values, dtype="float64"):
    return np.asarray(values, dtype=dtype)


def scenario(name, params, steps):
    """Run steps on one scaler. Each step is (method, X, sample_weight)."""
    scaler = StandardScaler(**params)
    recorded = []
    for method, x, sample_weight in steps:
        kwargs = {} if sample_weight is None else {"sample_weight": sample_weight}
        if method in ("fit", "partial_fit"):
            outcome = call(lambda: getattr(scaler, method)(x, **kwargs))
            outcome["result"] = None
        elif method in ("transform", "inverse_transform", "fit_transform"):
            outcome = call(lambda: getattr(scaler, method)(x, **kwargs))
            outcome["result"] = encode(outcome["result"])
        else:
            raise ValueError(method)
        recorded.append(
            {
                "method": method,
                "x": encode(x),
                "sample_weight": encode(sample_weight),
                **outcome,
                "state": fitted_state(scaler),
            }
        )
    return {"name": name, "params": params, "repr": repr(scaler), "steps": recorded}


def scenarios():
    x = array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0], [7.0, 8.0, 9.5], [0.5, 0.0, 2.0]])
    x_nan = array([[1.0, NAN, 3.0], [4.0, 5.0, NAN], [NAN, 8.0, 9.5], [0.5, 0.0, 2.0]])
    weights = array([1.0, 2.0, 0.5, 0.0])
    constant = array([[2.0, 1.0, 1e10], [2.0, 2.0, 1e10], [2.0, 3.0, 1e10]])
    tiny = array([[1.0, 1.0], [1.0 + 1e-15, 2.0], [1.0, 3.0]])
    batch_a = array([[1.0, 2.0], [3.0, NAN], [5.0, 6.0]])
    batch_b = array([[7.0, 8.0], [NAN, 10.0]])
    all_nan_column = array([[1.0, NAN], [2.0, NAN]])
    return [
        scenario("default", {}, [("fit", x, None), ("transform", x, None), ("inverse_transform", x, None)]),
        scenario("fit_transform", {}, [("fit_transform", x, None)]),
        scenario("no_mean", {"with_mean": False}, [("fit", x, None), ("transform", x, None), ("inverse_transform", x, None)]),
        scenario("no_std", {"with_std": False}, [("fit", x, None), ("transform", x, None), ("inverse_transform", x, None)]),
        scenario("identity", {"with_mean": False, "with_std": False}, [("fit", x_nan, weights), ("transform", x, None), ("inverse_transform", x, None)]),
        scenario("nan", {}, [("fit", x_nan, None), ("transform", x_nan, None)]),
        scenario("weighted", {}, [("fit", x, weights), ("transform", x, None)]),
        scenario("weighted_nan", {}, [("fit", x_nan, weights), ("transform", x_nan, None)]),
        scenario("constant_features", {}, [("fit", constant, None), ("transform", constant, None)]),
        scenario("near_constant", {}, [("fit", tiny, None), ("transform", tiny, None)]),
        scenario("partial", {}, [("partial_fit", batch_a, None), ("partial_fit", batch_b, None), ("transform", batch_a, None)]),
        scenario("partial_weighted", {}, [("partial_fit", batch_a, array([1.0, 2.0, 3.0])), ("partial_fit", batch_b, array([0.5, 1.5])), ("transform", batch_b, None)]),
        scenario("partial_mixed_weights", {}, [("partial_fit", batch_a, None), ("partial_fit", batch_b, array([0.5, 1.5]))]),
        scenario("partial_no_std", {"with_std": False}, [("partial_fit", batch_a, None), ("partial_fit", batch_b, None)]),
        scenario("partial_identity", {"with_mean": False, "with_std": False}, [("partial_fit", batch_a, None), ("partial_fit", batch_b, array([0.5, 1.5]))]),
        scenario("refit_resets", {}, [("partial_fit", batch_a, None), ("fit", batch_b, None)]),
        # A shared count is repeated per feature with the dtype of the new
        # counts: int64 truncates a sum of weights, float32 rounds it.
        scenario("partial_weighted_then_unweighted", {}, [("fit", x, array([0.3, 1.0, 2.5, 0.45])), ("partial_fit", x, None), ("transform", x, None)]),
        scenario("partial_weighted_float32", {}, [("fit", x, array([0.3, 1.0, 2.5, 0.4])), ("partial_fit", x.astype("float32"), array([0.1, 0.2, 0.3, 0.4], "float32")), ("transform", x, None)]),
        scenario("partial_per_feature_counts", {}, [("fit", x_nan, array([0.3, 1.0, 2.5, 0.45])), ("partial_fit", x, None), ("transform", x, None)]),
        scenario("all_nan_column", {}, [("fit", all_nan_column, None), ("transform", all_nan_column, None)]),
        scenario("float32", {}, [("fit", x.astype("float32"), None), ("transform", x.astype("float32"), None), ("inverse_transform", x.astype("float32"), None)]),
        scenario("float32_weighted", {}, [("fit", x.astype("float32"), array([0.1, 0.2, 0.3, 0.4], "float32")), ("transform", x.astype("float32"), None)]),
        scenario("not_fitted_transform", {}, [("transform", x, None)]),
        scenario("not_fitted_inverse", {}, [("inverse_transform", x, None)]),
        scenario("wrong_features", {}, [("fit", x, None), ("transform", x[:, :2], None)]),
        scenario("wrong_features_inverse", {}, [("fit", x, None), ("inverse_transform", x[:, :2], None)]),
        scenario("one_feature_fitted_inverse", {}, [("fit", x[:, :1], None), ("inverse_transform", x, None)]),
        scenario("one_column_inverse", {}, [("fit", x, None), ("inverse_transform", x[:, :1], None)]),
        scenario("wrong_features_inverse_no_std", {"with_std": False}, [("fit", x, None), ("inverse_transform", x[:, :2], None)]),
        scenario("wrong_features_inverse_identity", {"with_mean": False, "with_std": False}, [("fit", x, None), ("inverse_transform", x[:, :2], None)]),
        scenario("all_nan_column_no_std", {"with_std": False}, [("fit", all_nan_column, None)]),
        scenario("all_nan_column_partial", {}, [("partial_fit", array([[1.0, 2.0], [2.0, 3.0]]), None), ("partial_fit", all_nan_column, None)]),
        scenario("zero_weight_column", {}, [("fit", array([[1.0, NAN], [2.0, 3.0]]), array([1.0, 0.0]))]),
        scenario("wrong_features_partial", {}, [("partial_fit", x, None), ("partial_fit", x[:, :2], None)]),
        scenario("refit_other_width", {}, [("fit", x, None), ("fit", x[:, :2], None), ("transform", x[:, :2], None)]),
        scenario("empty", {}, [("fit", np.zeros((0, 3)), None)]),
        scenario("empty_transform", {}, [("fit", x, None), ("transform", np.zeros((0, 3)), None)]),
        scenario("empty_inverse", {}, [("fit", x, None), ("inverse_transform", np.zeros((0, 3)), None)]),
        scenario("no_features", {}, [("fit", np.zeros((3, 0)), None)]),
        scenario("infinite", {}, [("fit", array([[1.0, INF], [2.0, 3.0]]), None)]),
        scenario("infinite_transform", {}, [("fit", x, None), ("transform", array([[1.0, INF, 0.0]]), None)]),
        scenario("weights_shape", {}, [("fit", x, array([1.0, 2.0]))]),
        scenario("weights_zero", {}, [("fit", x, array([0.0, 0.0, 0.0, 0.0]))]),
        scenario("weights_nan", {}, [("fit", x, array([1.0, NAN, 1.0, 1.0]))]),
    ]


def feature_names_cases():
    x = array([[1.0, 2.0], [3.0, 4.0]])
    unfitted = StandardScaler()
    fitted = StandardScaler().fit(x)
    cases = {
        "unfitted": call(lambda: unfitted.get_feature_names_out()),
        "generated": call(lambda: fitted.get_feature_names_out()),
        "given": call(lambda: fitted.get_feature_names_out(["a", "b"])),
        "wrong_length": call(lambda: fitted.get_feature_names_out(["a"])),
    }
    for outcome in cases.values():
        if outcome["result"] is not None:
            outcome["result"] = [str(name) for name in outcome["result"]]
    return cases


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    scaler = StandardScaler(with_mean=False)
    output = {
        "sklearn_version": sklearn.__version__,
        "scenarios": scenarios(),
        "feature_names_out": feature_names_cases(),
        "params": {
            "repr": repr(scaler),
            "get_params": {key: value for key, value in scaler.get_params().items()},
            "type_error": call(lambda: StandardScaler(with_mean="yes").fit(np.eye(2)))["error"],
        },
    }
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False)
        file.write("\n")


if __name__ == "__main__":
    main()
