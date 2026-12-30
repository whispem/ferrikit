"""Write reference outputs of sklearn.naive_bayes.GaussianNB.

Each case fits GaussianNB of scikit-learn 1.9.1, with fit or a sequence of
partial_fit calls, and records the fitted attributes, the warnings and the
outputs of predict, predict_proba, predict_log_proba,
predict_joint_log_proba and score on test data. Error cases record the
class and message of the exception; messages that print an array are
excluded, since ferrikit describes the array instead.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python gaussian_nb.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.naive_bayes import GaussianNB

REFERENCE_VERSION = "1.9.1"


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def encode(value):
    value = np.asarray(value)
    dtype = "str" if value.dtype.kind in "UO" else str(value.dtype)
    return {
        "shape": list(value.shape),
        "dtype": dtype,
        "data": [scalar(v) for v in value.reshape(-1).tolist()],
    }


def data(seed, n_samples, n_features, dtype=np.float64):
    rng = np.random.RandomState(seed)
    scales = rng.uniform(0.3, 3.0, n_features)
    offsets = rng.uniform(-2.0, 2.0, n_features)
    return (rng.randn(n_samples, n_features) * scales + offsets).astype(dtype)


def labels(X, n_classes, seed):
    scores = X @ np.random.RandomState(seed).randn(X.shape[1])
    scores = scores + np.random.RandomState(seed + 1).randn(len(X))
    edges = np.quantile(scores, np.linspace(0, 1, n_classes + 1)[1:-1])
    return np.digitize(scores, edges).astype(np.int64)


def case(name, params, calls, X_test, y_test, label_kind="int"):
    """calls: a list of ("fit" or "partial_fit", X, y, extra keyword arguments)."""
    model = GaussianNB(**params)
    recorded = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for method, X, y, kwargs in calls:
            getattr(model, method)(X, y, **kwargs)
            entry = {"method": method, "X": encode(X), "y": encode(y)}
            if "classes" in kwargs:
                entry["classes"] = encode(kwargs["classes"])
            if "sample_weight" in kwargs:
                entry["sample_weight"] = encode(kwargs["sample_weight"])
            recorded.append(entry)
        outputs = {
            "predict": encode(model.predict(X_test)),
            "predict_proba": encode(model.predict_proba(X_test)),
            "predict_log_proba": encode(model.predict_log_proba(X_test)),
            "predict_joint_log_proba": encode(model.predict_joint_log_proba(X_test)),
            "score": model.score(X_test, y_test),
        }
    return {
        "name": name,
        "label_kind": label_kind,
        "params": {k: (list(v) if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in params.items()},
        "calls": recorded,
        "X_test": encode(X_test),
        "y_test": encode(y_test),
        "classes_": encode(model.classes_),
        "theta_": encode(model.theta_),
        "var_": encode(model.var_),
        "class_count_": encode(model.class_count_),
        "class_prior_": encode(model.class_prior_),
        "epsilon_": float(model.epsilon_),
        "epsilon_dtype": str(np.asarray(model.epsilon_).dtype),
        "n_features_in_": model.n_features_in_,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
        **outputs,
    }


def fit_cases():
    X = data(0, 60, 4)
    X_test = data(1, 12, 4)
    y = labels(X, 3, 2)
    y_test = labels(X_test, 3, 2)
    names = np.array(["ant", "bee", "cat"])
    weights = np.random.RandomState(3).uniform(0.1, 3.0, len(X))
    wide = data(4, 50, 20)
    wide_test = data(5, 9, 20)
    y_wide = labels(wide, 2, 6)
    y_wide_test = labels(wide_test, 2, 6)
    X32 = X.astype(np.float32)
    X32_test = X_test.astype(np.float32)
    half = 35
    return [
        case("default", {}, [("fit", X, y, {})], X_test, y_test),
        case("priors", {"priors": [0.2, 0.5, 0.3]}, [("fit", X, y, {})], X_test, y_test),
        case("var_smoothing", {"var_smoothing": 0.05}, [("fit", X, y, {})], X_test, y_test),
        case("no_smoothing", {"var_smoothing": 0.0}, [("fit", X, y, {})], X_test, y_test),
        case("sample_weight", {}, [("fit", X, y, {"sample_weight": weights})], X_test, y_test),
        case("strings", {}, [("fit", X, names[y], {})], X_test, names[y_test], "str"),
        case("column_target", {}, [("fit", X, y[:, None], {})], X_test, y_test),
        case("wide", {}, [("fit", wide, y_wide, {})], wide_test, y_wide_test),
        case("float32", {}, [("fit", X32, y, {})], X32_test, y_test),
        case("float32_model_float64_test", {}, [("fit", X32, y, {})], X_test, y_test),
        case("float32_weights", {"var_smoothing": 1e-3}, [("fit", X32, y, {"sample_weight": weights})], X32_test, y_test),
        case(
            "partial_fit",
            {},
            [
                ("partial_fit", X[:half], y[:half], {"classes": np.array([0, 1, 2])}),
                ("partial_fit", X[half:], y[half:], {}),
            ],
            X_test,
            y_test,
        ),
        case(
            "partial_fit_unseen_class",
            {},
            [
                ("partial_fit", X[:20], np.minimum(y[:20], 1), {"classes": np.array([0, 1, 2, 3])}),
                ("partial_fit", X[20:], y[20:], {"sample_weight": weights[20:]}),
            ],
            X_test,
            y_test,
        ),
        case(
            "partial_fit_float32",
            {"priors": [0.4, 0.4, 0.2]},
            [
                ("partial_fit", X32[:30], y[:30], {"classes": np.array([0, 1, 2])}),
                ("partial_fit", X32[30:45], y[30:45], {}),
                ("partial_fit", X32[45:], y[45:], {}),
            ],
            X32_test,
            y_test,
        ),
        case(
            "fit_after_partial_fit",
            {},
            [
                ("partial_fit", X[:20], y[:20], {"classes": np.array([0, 1, 2])}),
                ("fit", X[20:], y[20:], {}),
            ],
            X_test,
            y_test,
        ),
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
    X = data(0, 10, 3)
    y = np.arange(10) % 2
    nan_X = X.copy()
    nan_X[2, 1] = np.nan
    return [
        {"name": name, "error": error(function)}
        for name, function in [
            ("inconsistent_samples", lambda: GaussianNB().fit(X, y[:5])),
            ("sample_weight_length", lambda: GaussianNB().fit(X, y, sample_weight=np.ones(4))),
            ("partial_fit_without_classes", lambda: GaussianNB().partial_fit(X, y)),
            ("priors_length", lambda: GaussianNB(priors=[0.5, 0.3, 0.2]).fit(X, y)),
            ("priors_sum", lambda: GaussianNB(priors=[0.6, 0.6]).fit(X, y)),
            ("priors_negative", lambda: GaussianNB(priors=[1.5, -0.5]).fit(X, y)),
            ("var_smoothing_negative", lambda: GaussianNB(var_smoothing=-1.0).fit(X, y)),
            ("two_outputs", lambda: GaussianNB().fit(X, np.column_stack([y, y]))),
            ("not_fitted", lambda: GaussianNB().predict(X)),
            ("wrong_features", lambda: GaussianNB().fit(X, y).predict(X[:, :2])),
            (
                "partial_fit_wrong_features",
                lambda: GaussianNB().partial_fit(X, y, classes=[0, 1]).partial_fit(X[:, :2], y),
            ),
            ("nan_features", lambda: GaussianNB().fit(nan_X, y)),
        ]
    ]


def params_cases():
    return [[key, repr(value)] for key, value in GaussianNB().get_params().items()]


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
