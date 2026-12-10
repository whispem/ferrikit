"""Write reference outputs of sklearn.linear_model.LinearRegression.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python linear_regression.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression

REFERENCE_VERSION = "1.9.1"


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def encode(value):
    if value is None:
        return None
    value = np.asarray(value)
    return {"shape": list(value.shape), "dtype": str(value.dtype), "data": [scalar(v) for v in value.reshape(-1).tolist()]}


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
        "result": result,
    }


def case(name, params, x, y, x_test, sample_weight=None, score_weight=None, fixture_rtol=None):
    regressor = LinearRegression(**params)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype="float64")
    entry = {
        "name": name,
        "params": {key: scalar(value) for key, value in params.items()},
        "repr": repr(regressor),
        "x": encode(x),
        "y": encode(y),
        "x_test": encode(x_test),
        "sample_weight": encode(weights),
        "score_weight": encode(score_weight),
    }
    if fixture_rtol is None and np.asarray(x).dtype == np.float32:
        # scikit-learn computes in float32, scalars such as the score
        # included, and their last digits vary with the CPU.
        fixture_rtol = 1e-5
    if fixture_rtol is not None:
        entry["fixture_rtol"] = fixture_rtol
    kwargs = {} if weights is None else {"sample_weight": weights}
    # With copy_X=False, scikit-learn centers X in place. ferrikit never
    # modifies its inputs, so fit receives a copy here.
    fit = call(lambda: regressor.fit(np.array(x, copy=True), y, **kwargs))
    fit["result"] = None
    entry["fit"] = fit
    if fit["error"] is not None:
        return entry
    entry["state"] = {
        "n_features_in": regressor.n_features_in_,
        "coef": encode(regressor.coef_),
        "intercept": encode(regressor.intercept_),
    }
    if params.get("positive", False):
        # Non-negative least squares sets neither rank_ nor singular_.
        entry["state"]["attribute_errors"] = {
            name: call(lambda: getattr(regressor, name))["error"] for name in ["rank_", "singular_"]
        }
    else:
        entry["state"]["rank"] = int(regressor.rank_)
        entry["state"]["singular"] = encode(regressor.singular_)
    predict = call(lambda: regressor.predict(x_test))
    predict["result"] = encode(predict["result"])
    entry["predict"] = predict
    score_kwargs = {} if score_weight is None else {"sample_weight": np.asarray(score_weight)}
    score = call(lambda: regressor.score(x, y, **score_kwargs))
    score["result"] = scalar(None if score["result"] is None else float(score["result"]))
    entry["score"] = score
    return entry


def cases():
    rng = np.random.RandomState(0)
    x = rng.standard_normal((30, 4))
    coef = np.array([1.5, -2.0, 0.0, 3.25])
    y = x @ coef + 0.7 + 0.1 * rng.standard_normal(30)
    x_test = rng.standard_normal((7, 4))
    y_multi = np.column_stack([y, x @ coef[::-1] - 2.0, rng.standard_normal(30)])
    # Drawn after every other array, so that the earlier cases keep their data.
    y_mixed = x @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.1 * np.random.RandomState(5).standard_normal(30)
    weights = rng.uniform(0.0, 3.0, 30)
    weights[[3, 11]] = 0.0
    duplicated = np.column_stack([x, x[:, 0] * 2.0])
    constant = np.column_stack([x, np.full(30, 4.0)])
    wide = rng.standard_normal((5, 10))
    y_wide = rng.standard_normal(5)
    scaled = x * np.array([1e-4, 1.0, 1e4, 1.0])
    near = np.column_stack([x, x[:, 1] + 1e-8 * rng.standard_normal(30)])
    x32 = x.astype(np.float32)
    integers = np.arange(24, dtype=np.float64).reshape(8, 3) % 5
    y_integers = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 4.0, 0.0, 2.0])
    return [
        case("default", {}, x, y, x_test),
        case("no_intercept", {"fit_intercept": False}, x, y, x_test),
        case("multi_output", {}, x, y_multi, x_test),
        case("multi_output_no_intercept", {"fit_intercept": False}, x, y_multi, x_test),
        case("column_target", {}, x, y[:, None], x_test),
        case("sample_weight", {}, x, y, x_test, sample_weight=weights),
        case("sample_weight_multi", {}, x, y_multi, x_test, sample_weight=weights),
        case("sample_weight_no_intercept", {"fit_intercept": False}, x, y, x_test, sample_weight=weights),
        case("score_weight", {}, x, y, x_test, score_weight=weights),
        case("duplicated_column", {}, duplicated, y, np.column_stack([x_test, x_test[:, 0]])),
        case("constant_column", {}, constant, y, np.column_stack([x_test, np.ones(7)])),
        case("constant_column_no_intercept", {"fit_intercept": False}, constant, y, np.column_stack([x_test, np.ones(7)])),
        case("wide", {}, wide, y_wide, wide[:2]),
        case("scaled_columns", {}, scaled, y, x_test),
        case("near_collinear_default_tol", {}, near, y, np.column_stack([x_test, x_test[:, 1]])),
        # The kept singular values span a condition number of about 1e8, which
        # amplifies the CPU-dependent rounding of LAPACK to about 1e-8 relative.
        case(
            "near_collinear_tol_zero",
            {"tol": 0.0},
            near,
            y,
            np.column_stack([x_test, x_test[:, 1]]),
            fixture_rtol=1e-6,
        ),
        case("large_tol", {"tol": 0.5}, x, y, x_test),
        case("integers", {}, integers, y_integers, integers[:3]),
        case("single_sample", {}, x[:1], y[:1], x_test),
        case("float32", {}, x32, y.astype(np.float32), x_test.astype(np.float32)),
        case("ignored_parameters", {"copy_X": False, "n_jobs": 2}, x, y, x_test),
        case("positive", {"positive": True}, x, y_mixed, x_test),
        case("positive_no_intercept", {"positive": True, "fit_intercept": False}, x, y_mixed, x_test),
        case("positive_multi_output", {"positive": True}, x, y_multi, x_test),
        case("positive_column_target", {"positive": True}, x, y_mixed[:, None], x_test),
        case("positive_sample_weight", {"positive": True}, x, y_mixed, x_test, sample_weight=weights),
        case("positive_wide", {"positive": True}, wide, y_wide, wide[:2]),
        case("positive_duplicated_column", {"positive": True}, duplicated, y, np.column_stack([x_test, x_test[:, 0]])),
        case("positive_all_negative", {"positive": True}, x, -y_mixed - 5.0 * x[:, 0], x_test),
        case("positive_float32", {"positive": True}, x32, y_mixed.astype(np.float32), x_test.astype(np.float32)),
        case("positive_single_sample", {"positive": True}, x[:1], y[:1], x_test),
        case("nan_x", {}, np.where(np.arange(120).reshape(30, 4) == 5, np.nan, x), y, x_test),
        case("inf_y", {}, x, np.where(np.arange(30) == 2, np.inf, y), x_test),
        case("three_dimensional_y", {}, x, y.reshape(30, 1, 1), x_test),
        case("negative_weight", {}, x, y, x_test, sample_weight=np.where(np.arange(30) == 4, -1.0, 1.0)),
        case("weight_length", {}, x, y, x_test, sample_weight=np.ones(5)),
        case("zero_weights", {}, x, y, x_test, sample_weight=np.zeros(30)),
        case("length_mismatch", {}, x, y[:20], x_test),
        case("predict_features", {}, x, y, x_test[:, :3]),
        case("negative_tol", {"tol": -1.0}, x, y, x_test),
        case("nan_tol", {"tol": float("nan")}, x, y, x_test),
    ]


def other_cases():
    not_fitted = call(lambda: LinearRegression().predict(np.zeros((2, 1))))
    errors = {}
    for name, params in [
        ("fit_intercept", {"fit_intercept": "a"}),
        ("copy_X", {"copy_X": 1}),
        ("positive", {"positive": None}),
        ("n_jobs", {"n_jobs": 1.5}),
        ("tol", {"tol": "a"}),
        ("tol_none", {"tol": None}),
    ]:
        outcome = call(lambda: LinearRegression(**params).fit(np.eye(3), np.arange(3.0)))
        outcome["result"] = None
        errors[name] = {"params": params, **outcome}
    regressor = LinearRegression(fit_intercept=False, n_jobs=2, tol=0.1, copy_X=False)
    return {
        "not_fitted": not_fitted,
        "parameter_errors": errors,
        "default_repr": repr(LinearRegression()),
        "repr": repr(regressor),
        "get_params": regressor.get_params(),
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
        json.dump(output, file, indent=1, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
