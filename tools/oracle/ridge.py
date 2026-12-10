"""Write reference outputs of sklearn.linear_model.Ridge.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python ridge.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.linear_model import Ridge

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


def warning_message(warning):
    message = str(warning.message)
    if warning.category.__name__ == "LinAlgWarning" and "rcond = " in message:
        # The number is the LAPACK estimate of the reciprocal condition
        # number, which varies with the CPU; ferrikit prints the exact value.
        message = message[: message.index("rcond = ") + len("rcond = ")]
    return message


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
        "warnings": [{"category": w.category.__name__, "message": warning_message(w)} for w in caught],
        "result": result,
    }


def case(name, params, x, y, x_test, sample_weight=None, score_weight=None, fixture_rtol=None):
    regressor = Ridge(**params)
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
        "solver": regressor.solver_,
        "n_iter": regressor.n_iter_,
    }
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
    weights = rng.uniform(0.0, 3.0, 30)
    weights[[3, 11]] = 0.0
    wide = rng.standard_normal((6, 10))
    y_wide = rng.standard_normal(6)
    y_wide_multi = rng.standard_normal((6, 2))
    wide_test = rng.standard_normal((3, 10))
    constant = np.column_stack([x, np.full(30, 4.0)])
    x32 = x.astype(np.float32)
    negative = np.where(np.arange(30) == 4, -1.0, 1.0)
    # Strongly indefinite systems: the Cholesky factorization fails at the
    # first pivot on every CPU, so the fallbacks are deterministic.
    indefinite = [-100.0]
    return [
        case("default", {}, x, y, x_test),
        case("alpha_small", {"alpha": 0.01}, x, y, x_test),
        case("alpha_large", {"alpha": 50.0}, x, y, x_test),
        case("alpha_zero", {"alpha": 0.0}, x, y, x_test),
        case("no_intercept", {"fit_intercept": False}, x, y, x_test),
        case("multi_output", {}, x, y_multi, x_test),
        case("multi_output_alphas", {"alpha": [0.1, 1.0, 10.0]}, x, y_multi, x_test),
        case("multi_output_one_alpha_list", {"alpha": [2.0]}, x, y_multi, x_test),
        case("multi_output_equal_alphas", {"alpha": [2.0, 2.0, 2.0]}, x, y_multi, x_test),
        case("column_target", {}, x, y[:, None], x_test),
        case("column_target_no_intercept", {"fit_intercept": False}, x, y[:, None], x_test),
        case("sample_weight", {}, x, y, x_test, sample_weight=weights),
        case("sample_weight_alphas", {"alpha": [0.1, 1.0, 10.0]}, x, y_multi, x_test, sample_weight=weights),
        case("sample_weight_no_intercept", {"fit_intercept": False}, x, y, x_test, sample_weight=weights),
        case("score_weight", {}, x, y, x_test, score_weight=weights),
        case("constant_column", {}, constant, y, np.column_stack([x_test, np.ones(7)])),
        case("svd", {"solver": "svd"}, x, y, x_test),
        case("svd_alphas", {"solver": "svd", "alpha": [0.1, 1.0, 10.0]}, x, y_multi, x_test),
        case("svd_weights", {"solver": "svd"}, x, y, x_test, sample_weight=weights),
        case("svd_wide", {"solver": "svd"}, wide, y_wide, wide_test),
        # The centered constant column has a zero singular value; a positive
        # alpha keeps its rounding noise out of the coefficients.
        case("svd_constant_column", {"solver": "svd", "alpha": 0.5}, constant, y, np.column_stack([x_test, np.ones(7)])),
        # A small but genuine singular value, kept by the 1e-15 cutoff.
        # Its condition number of about 1e6 amplifies the CPU-dependent
        # rounding of LAPACK to about 1e-10 relative.
        case(
            "svd_small_singular_value",
            {"solver": "svd", "alpha": 0.0},
            x * np.array([1.0, 1e-6, 1.0, 1.0]),
            y,
            x_test,
            fixture_rtol=1e-8,
        ),
        case("cholesky", {"solver": "cholesky"}, x, y, x_test),
        case("wide", {}, wide, y_wide, wide_test),
        case("wide_no_intercept", {"fit_intercept": False}, wide, y_wide, wide_test),
        case("wide_alphas", {"alpha": [0.5, 5.0]}, wide, y_wide_multi, wide_test),
        case("wide_weights", {}, wide, y_wide, wide_test, sample_weight=np.array([1.0, 2.0, 0.5, 1.0, 3.0, 1.0])),
        case("indefinite_falls_back_to_svd", {"alpha": indefinite}, x, y, x_test),
        case("indefinite_alphas_fall_back_to_svd", {"alpha": [1.0, -100.0, 1.0]}, x, y_multi, x_test),
        case("indefinite_kernel_uses_lstsq", {"alpha": indefinite}, wide, y_wide, wide_test),
        case("indefinite_kernel_alphas_fall_back_to_svd", {"alpha": [1.0, -100.0]}, wide, y_wide_multi, wide_test),
        case("ill_conditioned", {"alpha": 0.0}, x * np.array([1.0, 1e-9, 1.0, 1.0]), y, x_test),
        case("single_sample", {}, x[:1], y[:1], x_test),
        case("float32", {}, x32, y.astype(np.float32), x_test.astype(np.float32)),
        case("ignored_parameters", {"copy_X": False, "max_iter": 3, "tol": 0.5, "random_state": 1}, x, y, x_test),
        case("negative_weight", {}, x, y, x_test, sample_weight=negative),
        case("negative_weight_svd", {"solver": "svd"}, x, y, x_test, sample_weight=negative),
        case("alphas_mismatch", {"alpha": [1.0, 2.0]}, x, y, x_test),
        case("lbfgs_without_positive", {"solver": "lbfgs"}, x, y, x_test),
        case("positive_with_svd", {"solver": "svd", "positive": True}, x, y, x_test),
        case("nan_x", {}, np.where(np.arange(120).reshape(30, 4) == 5, np.nan, x), y, x_test),
        case("three_dimensional_y", {}, x, y.reshape(30, 1, 1), x_test),
        case("weight_length", {}, x, y, x_test, sample_weight=np.ones(5)),
        case("zero_weights", {}, x, y, x_test, sample_weight=np.zeros(30)),
        case("length_mismatch", {}, x, y[:20], x_test),
        case("predict_features", {}, x, y, x_test[:, :3]),
        case("negative_alpha", {"alpha": -1.0}, x, y, x_test),
        case("nan_alpha", {"alpha": float("nan")}, x, y, x_test),
        case("zero_max_iter", {"max_iter": 0}, x, y, x_test),
        case("negative_tol", {"tol": -1.0}, x, y, x_test),
    ]


def other_cases():
    not_fitted = call(lambda: Ridge().predict(np.zeros((2, 1))))
    errors = {}
    for name, params in [
        ("alpha_str", {"alpha": "a"}),
        ("alpha_none", {"alpha": None}),
        ("fit_intercept", {"fit_intercept": "a"}),
        ("copy_X", {"copy_X": 1}),
        ("positive", {"positive": None}),
        ("max_iter", {"max_iter": 1.5}),
        ("tol", {"tol": "a"}),
        ("solver", {"solver": "foo"}),
        ("random_state", {"random_state": "a"}),
    ]:
        outcome = call(lambda: Ridge(**params).fit(np.eye(3), np.arange(3.0)))
        outcome["result"] = None
        if "among {" in outcome["error"]["message"]:
            # Python sets print in a hash-dependent order; ferrikit sorts.
            message = outcome["error"]["message"]
            start = message.index("{") + 1
            end = message.index("}")
            options = ", ".join(sorted(message[start:end].split(", ")))
            outcome["error"]["message"] = message[:start] + options + message[end:]
        errors[name] = {"params": params, **outcome}
    regressor = Ridge(alpha=[1.0, 2.0], solver="svd", max_iter=5, random_state=3, fit_intercept=False)
    return {
        "not_fitted": not_fitted,
        "parameter_errors": errors,
        "default_repr": repr(Ridge()),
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
