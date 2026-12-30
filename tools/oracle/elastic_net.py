"""Write reference outputs of sklearn.linear_model.ElasticNet and Lasso.

Each case fits an estimator of scikit-learn 1.9.1 on dense data and
records its fitted attributes, its predictions and score on test data, and
the warnings of the fit. Error cases record the class and message of the
exception.

In float32, the duality gap that a convergence warning prints differs in
its last digit from one CPU to another, so such messages are kept up to the
gap.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python elastic_net.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.linear_model import ElasticNet, Lasso

REFERENCE_VERSION = "1.9.1"

# The BLAS calls of the coordinate descent sum in an order that depends on
# the CPU. Regenerated values are compared at these tolerances.
FLOAT64_RTOL = 1e-9
FLOAT32_RTOL = 1e-4

ESTIMATORS = {"ElasticNet": ElasticNet, "Lasso": Lasso}


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def encode(value):
    value = np.asarray(value)
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "data": [scalar(v) for v in value.reshape(-1).tolist()],
    }


def data(seed, n_samples, n_features, n_targets=None, dtype=np.float64):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features) * rng.uniform(0.5, 2.0, n_features) + rng.uniform(-1, 1, n_features)
    shape = (n_features,) if n_targets is None else (n_features, n_targets)
    coef = rng.randn(*shape) * 2.0
    coef[rng.rand(n_features) < 0.5] = 0.0
    noise_shape = (n_samples,) if n_targets is None else (n_samples, n_targets)
    y = X @ coef + 1.5 + 0.3 * rng.randn(*noise_shape)
    return X.astype(dtype), y.astype(dtype)


def message(text, dtype):
    if dtype == np.float32 and "Duality gap" in text:
        return text[: text.index("Duality gap")]
    return text


def fit_case(name, estimator, params, X, y, X_test, y_test, sample_weight=None, warm_from=None):
    model = ESTIMATORS[estimator](**params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if warm_from is not None:
            model.fit(*warm_from)
            caught.clear()
        model.fit(X, y, sample_weight=sample_weight)
    rtol = FLOAT32_RTOL if X.dtype == np.float32 else FLOAT64_RTOL
    return {
        "name": name,
        "estimator": estimator,
        "params": params,
        "X": encode(X),
        "y": encode(y),
        "sample_weight": None if sample_weight is None else encode(sample_weight),
        "warm_from": None if warm_from is None else [encode(warm_from[0]), encode(warm_from[1])],
        "X_test": encode(X_test),
        "y_test": encode(y_test),
        "coef_": encode(model.coef_),
        "intercept_": encode(model.intercept_),
        "n_iter_": encode(model.n_iter_),
        "dual_gap_": encode(model.dual_gap_),
        "n_features_in_": model.n_features_in_,
        "predict": encode(model.predict(X_test)),
        "score": model.score(X_test, y_test),
        "warnings": [
            {"category": w.category.__name__, "message": message(str(w.message), X.dtype)} for w in caught
        ],
        "fixture_rtol": rtol,
        "fixture_atol": rtol,
    }


def fit_cases():
    X, y = data(0, 60, 6)
    X_test, y_test = data(1, 10, 6)
    Xw, yw = data(2, 25, 40)
    Xw_test, yw_test = data(3, 8, 40)
    X2, y2 = data(4, 50, 5, n_targets=3)
    X2_test, y2_test = data(5, 8, 5, n_targets=3)
    X32, y32 = data(6, 60, 6, dtype=np.float32)
    X32_test, y32_test = data(7, 10, 6, dtype=np.float32)
    weights = np.random.RandomState(8).uniform(0.2, 3.0, 60)
    return [
        fit_case("elastic_net", "ElasticNet", {"alpha": 0.1}, X, y, X_test, y_test),
        fit_case("elastic_net_default", "ElasticNet", {}, X, y, X_test, y_test),
        fit_case("l1_ratio_small", "ElasticNet", {"alpha": 0.2, "l1_ratio": 0.1}, X, y, X_test, y_test),
        fit_case("l1_ratio_zero", "ElasticNet", {"alpha": 0.2, "l1_ratio": 0.0}, X, y, X_test, y_test),
        fit_case("lasso", "Lasso", {"alpha": 0.1}, X, y, X_test, y_test),
        fit_case("lasso_default", "Lasso", {}, X, y, X_test, y_test),
        fit_case("lasso_all_zero", "Lasso", {"alpha": 100.0}, X, y, X_test, y_test),
        fit_case("lasso_no_intercept", "Lasso", {"alpha": 0.05, "fit_intercept": False}, X, y, X_test, y_test),
        fit_case("lasso_positive", "Lasso", {"alpha": 0.05, "positive": True}, X, y, X_test, y_test),
        fit_case("lasso_wide", "Lasso", {"alpha": 0.05}, Xw, yw, Xw_test, yw_test),
        fit_case("elastic_net_wide", "ElasticNet", {"alpha": 0.05, "l1_ratio": 0.7}, Xw, yw, Xw_test, yw_test),
        fit_case(
            "lasso_random",
            "Lasso",
            {"alpha": 0.05, "selection": "random", "random_state": 3},
            Xw,
            yw,
            Xw_test,
            yw_test,
        ),
        fit_case("lasso_tight", "Lasso", {"alpha": 0.01, "tol": 1e-10}, X, y, X_test, y_test),
        fit_case("lasso_not_converged", "Lasso", {"alpha": 0.001, "max_iter": 3}, Xw, yw, Xw_test, yw_test),
        fit_case("alpha_zero", "Lasso", {"alpha": 0.0, "max_iter": 50}, X, y, X_test, y_test),
        fit_case("multi_target", "ElasticNet", {"alpha": 0.1}, X2, y2, X2_test, y2_test),
        fit_case(
            "multi_target_random",
            "Lasso",
            {"alpha": 0.05, "selection": "random", "random_state": 0},
            X2,
            y2,
            X2_test,
            y2_test,
        ),
        fit_case("column_target", "Lasso", {"alpha": 0.1}, X, y[:, None], X_test, y_test[:, None]),
        fit_case(
            "column_target_no_intercept",
            "ElasticNet",
            {"alpha": 0.1, "fit_intercept": False},
            X,
            y[:, None],
            X_test,
            y_test[:, None],
        ),
        fit_case("sample_weight", "ElasticNet", {"alpha": 0.1}, X, y, X_test, y_test, sample_weight=weights),
        fit_case(
            "sample_weight_no_intercept",
            "Lasso",
            {"alpha": 0.1, "fit_intercept": False},
            X,
            y,
            X_test,
            y_test,
            sample_weight=weights,
        ),
        fit_case(
            "warm_start",
            "Lasso",
            {"alpha": 0.05, "warm_start": True},
            X,
            y,
            X_test,
            y_test,
            warm_from=(X[:40], y[:40]),
        ),
        fit_case("float32", "Lasso", {"alpha": 0.1}, X32, y32, X32_test, y32_test),
        fit_case("float32_elastic_net", "ElasticNet", {"alpha": 0.05}, X32, y32, X32_test, y32_test),
        fit_case(
            "float32_sample_weight",
            "ElasticNet",
            {"alpha": 0.05},
            X32,
            y32,
            X32_test,
            y32_test,
            sample_weight=weights.astype(np.float32),
        ),
        fit_case("float32_not_converged", "Lasso", {"alpha": 0.0001, "max_iter": 2}, X32, y32, X32_test, y32_test),
    ]


def error(function):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            function()
    except Exception as exc:  # noqa: BLE001
        return {"type": type(exc).__name__, "message": str(exc)}
    raise AssertionError("no error")


def error_cases():
    X, y = data(0, 20, 3)

    def fit(estimator="ElasticNet", X=X, y=y, **params):
        return lambda: ESTIMATORS[estimator](**params).fit(X, y)

    nan_X = X.copy()
    nan_X[0, 0] = np.nan
    fitted = ElasticNet().fit(X, y)
    return [
        {"name": name, "error": error(function)}
        for name, function in [
            ("alpha_negative", fit(alpha=-1.0)),
            ("l1_ratio_above_one", fit(l1_ratio=1.5)),
            ("max_iter_zero", fit(max_iter=0)),
            ("tol_negative", fit(tol=-1.0)),
            ("max_iter_none", fit(max_iter=None)),
            ("precompute_string", fit(precompute="auto")),
            ("lasso_alpha_negative", fit("Lasso", alpha=-0.5)),
            ("nan_features", fit(X=nan_X)),
            ("inconsistent_samples", fit(y=y[:5])),
            ("not_fitted", lambda: ElasticNet().predict(X)),
            ("wrong_features", lambda: fitted.predict(X[:, :2])),
        ]
    ]


def params_cases():
    return [
        {"estimator": name, "params": [[key, repr(value)] for key, value in cls().get_params().items()]}
        for name, cls in ESTIMATORS.items()
    ]


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        raise SystemExit(f"scikit-learn {REFERENCE_VERSION} is required, found {sklearn.__version__}")
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "fit": fit_cases(),
        "errors": error_cases(),
        "params": params_cases(),
    }
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
