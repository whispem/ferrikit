"""Write reference outputs of MinMaxScaler, MaxAbsScaler and RobustScaler of
sklearn.preprocessing.

Arrays are written as objects with their shape and their values in row-major
order. Floats that JSON cannot represent are written as the strings "nan",
"inf" and "-inf".

Usage:
    python scalers.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler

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


SCALERS = {"MinMaxScaler": MinMaxScaler, "MaxAbsScaler": MaxAbsScaler, "RobustScaler": RobustScaler}
ATTRIBUTES = {
    "MinMaxScaler": ["n_samples_seen_", "data_min_", "data_max_", "data_range_", "scale_", "min_"],
    "MaxAbsScaler": ["n_samples_seen_", "max_abs_", "scale_"],
    "RobustScaler": ["center_", "scale_"],
}


def fitted_state(scaler):
    # A fit that fails after input validation leaves n_features_in_ without
    # the other attributes. ferrikit leaves the scaler unfitted instead, so
    # only complete states are recorded.
    attributes = ATTRIBUTES[type(scaler).__name__]
    if not all(hasattr(scaler, name) for name in attributes):
        return None
    state = {"n_features_in": scaler.n_features_in_}
    for name in attributes:
        state[name.rstrip("_")] = encode(getattr(scaler, name))
    return state


def encode_params(params):
    return {key: {"tuple": list(value)} if isinstance(value, tuple) else value for key, value in params.items()}


def array(values, dtype="float64"):
    return np.asarray(values, dtype=dtype)


def scenario(kind, name, params, steps):
    """Run steps on one scaler. Each step is (method, X)."""
    scaler = SCALERS[kind](**params)
    recorded = []
    for method, x in steps:
        outcome = call(lambda: getattr(scaler, method)(x))
        outcome["result"] = None if method in ("fit", "partial_fit") else encode(outcome["result"])
        recorded.append({"method": method, "x": encode(x), **outcome, "state": fitted_state(scaler)})
    entry = {"scaler": kind, "name": name, "params": encode_params(params), "repr": repr(scaler), "steps": recorded}
    if any(np.asarray(x).dtype == np.float32 for _, x in steps):
        # scikit-learn computes float32 input in float32, whose last digits
        # vary with the CPU.
        entry["fixture_rtol"] = 1e-5
    return entry


def scenarios():
    rng = np.random.RandomState(0)
    x = rng.standard_normal((9, 3)) * np.array([1.0, 10.0, 0.1]) + np.array([0.0, 5.0, -2.0])
    x[2, 1] = 80.0
    x_test = rng.standard_normal((4, 3)) * 3.0
    batch_a, batch_b = x[:5], x[5:]
    with_nan = x.copy()
    with_nan[[1, 4], 0] = NAN
    with_nan[7, 2] = NAN
    all_nan_column = x.copy()
    all_nan_column[:, 1] = NAN
    constant = np.column_stack([x[:, :2], np.full(9, 3.5)])
    even = x[:8]
    ties = array([[1.0, 2.0], [1.0, 2.0], [1.0, 3.0], [4.0, 2.0], [1.0, 2.0]])
    x32 = x.astype("float32")
    near_constant32 = np.column_stack([x[:, 0], 1.0 + 5e-7 * (np.arange(9) % 2)]).astype("float32")
    common = [
        ("basic", {}, [("fit", x), ("transform", x_test), ("inverse_transform", x_test)]),
        ("fit_transform", {}, [("fit_transform", x)]),
        ("nan_values", {}, [("fit", with_nan), ("transform", with_nan), ("inverse_transform", with_nan)]),
        ("all_nan_column", {}, [("fit", all_nan_column), ("transform", all_nan_column)]),
        ("constant_column", {}, [("fit", constant), ("transform", constant)]),
        ("ties", {}, [("fit", ties), ("transform", ties)]),
        ("one_sample", {}, [("fit", x[:1]), ("transform", x)]),
        ("float32", {}, [("fit", x32), ("transform", x32), ("inverse_transform", x32)]),
        ("refit_resets", {}, [("fit", x), ("fit", batch_b), ("transform", x)]),
        ("refit_other_width", {}, [("fit", x), ("fit", x[:, :2]), ("transform", x[:, :2])]),
        ("not_fitted_transform", {}, [("transform", x)]),
        ("not_fitted_inverse", {}, [("inverse_transform", x)]),
        ("wrong_features", {}, [("fit", x), ("transform", x[:, :2])]),
        ("wrong_features_inverse", {}, [("fit", x), ("inverse_transform", x[:, :2])]),
        ("one_column_inverse", {}, [("fit", x), ("inverse_transform", x[:, :1])]),
        ("empty", {}, [("fit", np.zeros((0, 3)))]),
        ("empty_transform", {}, [("fit", x), ("transform", np.zeros((0, 3)))]),
        ("no_features", {}, [("fit", np.zeros((3, 0)))]),
        ("infinite", {}, [("fit", array([[1.0, INF], [2.0, 3.0]]))]),
        ("infinite_transform", {}, [("fit", x), ("transform", array([[1.0, INF, 0.0]]))]),
    ]
    incremental = [
        ("partial", {}, [("partial_fit", batch_a), ("partial_fit", batch_b), ("transform", x)]),
        ("partial_matches_fit", {}, [("partial_fit", batch_a), ("partial_fit", batch_b), ("transform", x_test)]),
        ("partial_nan_propagates", {}, [("partial_fit", all_nan_column[:4]), ("partial_fit", x[4:]), ("transform", x)]),
        ("partial_wrong_features", {}, [("partial_fit", x), ("partial_fit", x[:, :2])]),
        ("refit_after_partial", {}, [("partial_fit", batch_a), ("partial_fit", batch_b), ("fit", batch_b)]),
        ("clip", {"clip": True}, [("fit", batch_a), ("transform", x_test)]),
    ]
    result = []
    for kind in SCALERS:
        for name, params, steps in common:
            result.append(scenario(kind, name, params, steps))
        if kind != "RobustScaler":
            for name, params, steps in incremental:
                result.append(scenario(kind, name, params, steps))
    min_max = [
        ("feature_range", {"feature_range": (-1.0, 1.0)}, [("fit", x), ("transform", x_test), ("inverse_transform", x_test)]),
        ("feature_range_clip", {"feature_range": (-2.0, 0.5), "clip": True}, [("fit", batch_a), ("transform", x_test)]),
        ("feature_range_constant", {"feature_range": (2.0, 7.0)}, [("fit", constant), ("transform", constant)]),
        ("feature_range_equal", {"feature_range": (1.0, 1.0)}, [("fit", x)]),
        ("feature_range_reversed", {"feature_range": (1.0, 0.0)}, [("fit", x)]),
        ("feature_range_reversed_partial", {"feature_range": (1.0, 0.0)}, [("partial_fit", x)]),
        ("clip_nan", {"clip": True}, [("fit", x), ("transform", with_nan)]),
        # A range of about 5e-7: below ten times the float32 precision, so the
        # column is treated as constant, but far above the float64 threshold.
        ("float32_near_constant", {}, [("fit", near_constant32), ("transform", near_constant32)]),
    ]
    result += [scenario("MinMaxScaler", *case) for case in min_max]
    result.append(scenario("MaxAbsScaler", "clip_nan", {"clip": True}, [("fit", batch_a), ("transform", with_nan)]))
    robust = [
        ("even_count", {}, [("fit", even), ("transform", x_test)]),
        ("quantile_range", {"quantile_range": (10.0, 90.0)}, [("fit", x), ("transform", x_test), ("inverse_transform", x_test)]),
        ("quantile_range_full", {"quantile_range": (0.0, 100.0)}, [("fit", x), ("transform", x_test)]),
        ("quantile_range_point", {"quantile_range": (50.0, 50.0)}, [("fit", x), ("transform", x_test)]),
        ("quantile_range_reversed", {"quantile_range": (80.0, 20.0)}, [("fit", x)]),
        ("quantile_range_negative", {"quantile_range": (-1.0, 50.0)}, [("fit", x)]),
        ("quantile_range_above", {"quantile_range": (50.0, 101.0)}, [("fit", x)]),
        ("unit_variance", {"unit_variance": True}, [("fit", x), ("transform", x_test), ("inverse_transform", x_test)]),
        ("unit_variance_range", {"unit_variance": True, "quantile_range": (5.0, 95.0)}, [("fit", x), ("transform", x_test)]),
        ("unit_variance_narrow", {"unit_variance": True, "quantile_range": (49.0, 51.0)}, [("fit", x), ("transform", x_test)]),
        ("unit_variance_asymmetric", {"unit_variance": True, "quantile_range": (10.0, 60.0)}, [("fit", x), ("transform", x_test)]),
        ("float32_near_constant", {}, [("fit", near_constant32), ("transform", near_constant32)]),
        ("without_centering", {"with_centering": False}, [("fit", x), ("transform", x_test), ("inverse_transform", x_test)]),
        ("without_scaling", {"with_scaling": False}, [("fit", x), ("transform", x_test), ("inverse_transform", x_test)]),
        ("identity", {"with_centering": False, "with_scaling": False}, [("fit", x), ("transform", x_test), ("inverse_transform", x_test)]),
        ("nan_without_centering", {"with_centering": False}, [("fit", all_nan_column), ("transform", x)]),
        ("nan_without_scaling", {"with_scaling": False}, [("fit", all_nan_column), ("transform", x)]),
        ("two_all_nan_columns", {}, [("fit", np.column_stack([all_nan_column, np.full(9, NAN)]))]),
        ("float32_unit_variance", {"unit_variance": True}, [("fit", x32), ("transform", x32)]),
    ]
    result += [scenario("RobustScaler", *case) for case in robust]
    return result


def parameter_cases():
    cases = {}
    for kind, params in [
        ("MinMaxScaler", {"feature_range": [0, 1]}),
        ("MinMaxScaler", {"clip": 1}),
        ("MinMaxScaler", {"copy": None}),
        ("MaxAbsScaler", {"clip": "a"}),
        ("RobustScaler", {"quantile_range": [25.0, 75.0]}),
        ("RobustScaler", {"with_centering": 0}),
        ("RobustScaler", {"unit_variance": "yes"}),
    ]:
        outcome = call(lambda: SCALERS[kind](**params).fit(np.eye(2)))
        outcome["result"] = None
        cases[f"{kind} {next(iter(params))}"] = {"scaler": kind, "params": params, **outcome}
    reprs = {
        "MinMaxScaler": MinMaxScaler(feature_range=(-1.0, 2.0), clip=True, copy=False),
        "MaxAbsScaler": MaxAbsScaler(clip=True),
        "RobustScaler": RobustScaler(quantile_range=(10.0, 90.0), unit_variance=True, with_centering=False),
    }
    return {
        "errors": cases,
        "default_reprs": {kind: repr(cls()) for kind, cls in SCALERS.items()},
        "reprs": {kind: {"repr": repr(scaler), "get_params": encode_params(scaler.get_params())} for kind, scaler in reprs.items()},
    }


def feature_names_cases():
    x = array([[1.0, 2.0], [3.0, 4.0]])
    cases = {}
    for kind, cls in SCALERS.items():
        fitted = cls().fit(x)
        for name, function in [
            ("unfitted", lambda: cls().get_feature_names_out()),
            ("generated", lambda: fitted.get_feature_names_out()),
            ("given", lambda: fitted.get_feature_names_out(["a", "b"])),
            ("wrong_length", lambda: fitted.get_feature_names_out(["a"])),
        ]:
            outcome = call(function)
            if outcome["result"] is not None:
                outcome["result"] = [str(name) for name in outcome["result"]]
            cases[f"{kind} {name}"] = {"scaler": kind, "case": name, **outcome}
    return cases


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    output = {
        "sklearn_version": sklearn.__version__,
        "scenarios": scenarios(),
        "parameters": parameter_cases(),
        "feature_names_out": feature_names_cases(),
    }
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False)
        file.write("\n")


if __name__ == "__main__":
    main()
