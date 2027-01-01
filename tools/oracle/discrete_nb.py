"""Write reference outputs of the discrete naive Bayes classifiers of
sklearn.naive_bayes: MultinomialNB, ComplementNB, BernoulliNB and
CategoricalNB.

Each case fits a classifier of scikit-learn 1.9.1, with fit or a sequence
of partial_fit calls, and records the fitted attributes, the warnings and
the outputs of predict, predict_proba, predict_log_proba,
predict_joint_log_proba and score on test data. Error cases record the
class and message of the exception; messages that print an array are
excluded, since ferrikit describes the array instead.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python discrete_nb.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB

REFERENCE_VERSION = "1.9.1"
ESTIMATORS = {
    "MultinomialNB": MultinomialNB,
    "ComplementNB": ComplementNB,
    "BernoulliNB": BernoulliNB,
    "CategoricalNB": CategoricalNB,
}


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


def counts(seed, n_samples, n_features, high=6):
    return np.random.RandomState(seed).randint(0, high, size=(n_samples, n_features)).astype(np.float64)


def labels(X, n_classes, seed):
    scores = X @ np.random.RandomState(seed).randn(X.shape[1])
    scores = scores + np.random.RandomState(seed + 1).randn(len(X))
    edges = np.quantile(scores, np.linspace(0, 1, n_classes + 1)[1:-1])
    return np.digitize(scores, edges).astype(np.int64)


def case(name, estimator, params, calls, X_test, y_test, label_kind="int"):
    """calls: a list of ("fit" or "partial_fit", X, y, extra keyword arguments)."""
    # Brute force sums of BLAS.
    model = ESTIMATORS[estimator](**params)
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
    out = {
        # Matrix products go through BLAS, whose sums are ordered otherwise.
        "fixture_rtol": 1e-12,
        "fixture_atol": 1e-12,
        "name": name,
        "estimator": estimator,
        "label_kind": label_kind,
        "params": {k: (list(v) if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in params.items()},
        "calls": recorded,
        "X_test": encode(X_test),
        "y_test": encode(y_test),
        "classes_": encode(model.classes_),
        "class_count_": encode(model.class_count_),
        "class_log_prior_": encode(model.class_log_prior_),
        "n_features_in_": model.n_features_in_,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
        **outputs,
    }
    if estimator == "CategoricalNB":
        out["category_count_"] = [encode(c) for c in model.category_count_]
        out["feature_log_prob_"] = [encode(c) for c in model.feature_log_prob_]
        out["n_categories_"] = encode(model.n_categories_)
    else:
        out["feature_count_"] = encode(model.feature_count_)
        out["feature_log_prob_"] = encode(model.feature_log_prob_)
    if estimator == "ComplementNB":
        out["feature_all_"] = encode(model.feature_all_)
    return out


def fit_cases():
    X = counts(0, 50, 6)
    X_test = counts(1, 10, 6)
    y = labels(X, 3, 2)
    y_test = labels(X_test, 3, 2)
    names = np.array(["ant", "bee", "cat"])
    weights = np.random.RandomState(3).uniform(0.1, 3.0, len(X))
    binary = (y == 1).astype(np.int64)
    binary_test = (y_test == 1).astype(np.int64)
    fractional = np.abs(np.random.RandomState(4).randn(50, 6))
    fractional_test = np.abs(np.random.RandomState(5).randn(10, 6))
    wide = counts(6, 40, 30, high=3)
    wide_test = counts(7, 8, 30, high=3)
    y_wide = labels(wide, 4, 8)
    y_wide_test = labels(wide_test, 4, 8)
    real = np.random.RandomState(9).randn(50, 6)
    real_test = np.random.RandomState(10).randn(10, 6)
    categories = counts(11, 60, 4, high=4)
    categories_test = counts(12, 10, 4, high=3)
    y_cat = labels(categories, 3, 13)
    y_cat_test = labels(categories_test, 3, 13)
    alpha = [0.5, 1.0, 2.0, 0.1, 1.5, 0.75]
    cases = []
    for est in ["MultinomialNB", "ComplementNB", "BernoulliNB"]:
        cases += [
            case(f"{est}_default", est, {}, [("fit", X, y, {})], X_test, y_test),
            case(f"{est}_alpha", est, {"alpha": 0.3, "fit_prior": False}, [("fit", X, y, {})], X_test, y_test),
            case(f"{est}_weights", est, {}, [("fit", X, y, {"sample_weight": weights})], X_test, y_test),
            case(f"{est}_strings", est, {"class_prior": [0.2, 0.5, 0.3]}, [("fit", X, names[y], {})], X_test, names[y_test], "str"),
            case(f"{est}_binary", est, {}, [("fit", X, binary, {})], X_test, binary_test),
            case(f"{est}_fractional", est, {"alpha": 0.5}, [("fit", fractional, y, {})], fractional_test, y_test),
            case(f"{est}_wide", est, {}, [("fit", wide, y_wide, {})], wide_test, y_wide_test),
            case(
                f"{est}_small_alpha",
                est,
                {"alpha": 0.0, "force_alpha": False},
                [("fit", X, y, {})],
                X_test,
                y_test,
            ),
            case(
                f"{est}_partial_fit",
                est,
                {},
                [
                    ("partial_fit", X[:20], y[:20], {"classes": np.array([0, 1, 2])}),
                    ("partial_fit", X[20:], y[20:], {"sample_weight": weights[20:]}),
                ],
                X_test,
                y_test,
            ),
            case(
                f"{est}_partial_fit_binary",
                est,
                {},
                [
                    ("partial_fit", X[:25], binary[:25], {"classes": np.array([0, 1])}),
                    ("partial_fit", X[25:], binary[25:], {}),
                ],
                X_test,
                binary_test,
            ),
            case(f"{est}_float32", est, {}, [("fit", X.astype(np.float32), y, {})], X_test.astype(np.float32), y_test),
        ]
        if est != "BernoulliNB":
            cases.append(case(f"{est}_alpha_array", est, {"alpha": alpha}, [("fit", X, y, {})], X_test, y_test))
    cases += [
        case("ComplementNB_norm", "ComplementNB", {"norm": True}, [("fit", X, y, {})], X_test, y_test),
        case("ComplementNB_one_class", "ComplementNB", {}, [("fit", X, np.zeros(50, dtype=np.int64), {})], X_test, np.zeros(10, dtype=np.int64)),
        case("MultinomialNB_one_class", "MultinomialNB", {}, [("fit", X, np.zeros(50, dtype=np.int64), {})], X_test, np.zeros(10, dtype=np.int64)),
        case("BernoulliNB_binarize", "BernoulliNB", {"binarize": 0.2}, [("fit", real, y, {})], real_test, y_test),
        case("BernoulliNB_no_binarize", "BernoulliNB", {"binarize": None}, [("fit", (X > 2).astype(np.float64), y, {})], (X_test > 2).astype(np.float64), y_test),
        case("CategoricalNB_default", "CategoricalNB", {}, [("fit", categories, y_cat, {})], categories_test, y_cat_test),
        case("CategoricalNB_alpha", "CategoricalNB", {"alpha": 0.4, "fit_prior": False}, [("fit", categories, y_cat, {})], categories_test, y_cat_test),
        case(
            "CategoricalNB_min_categories",
            "CategoricalNB",
            {"min_categories": [5, 2, 4, 6]},
            [("fit", categories, y_cat, {})],
            categories_test,
            y_cat_test,
        ),
        case("CategoricalNB_min_categories_int", "CategoricalNB", {"min_categories": 7}, [("fit", categories, y_cat, {})], categories_test, y_cat_test),
        case(
            "CategoricalNB_weights",
            "CategoricalNB",
            {"class_prior": [0.3, 0.3, 0.4]},
            [("fit", categories, names[y_cat], {"sample_weight": np.random.RandomState(14).uniform(0.5, 2, 60)})],
            categories_test,
            names[y_cat_test],
            "str",
        ),
        case(
            "CategoricalNB_partial_fit",
            "CategoricalNB",
            {},
            [
                ("partial_fit", categories[:30, :] % 2, y_cat[:30], {"classes": np.array([0, 1, 2])}),
                ("partial_fit", categories[30:], y_cat[30:], {}),
            ],
            categories_test,
            y_cat_test,
        ),
    ]
    return cases


def error(function):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            function()
    except Exception as exc:  # noqa: BLE001
        return {"type": type(exc).__name__, "message": str(exc)}
    return None


def error_cases():
    X = counts(20, 10, 3)
    y = np.arange(10) % 2
    negative = X.copy()
    negative[3, 1] = -1.0
    cases = []
    for name, est in ESTIMATORS.items():
        cases += [
            (f"{name}_alpha_negative", lambda est=est: est(alpha=-1.0).fit(X, y)),
            (f"{name}_class_prior_length", lambda est=est: est(class_prior=[0.2, 0.3, 0.5]).fit(X, y)),
            (f"{name}_not_fitted", lambda est=est: est().predict(X)),
            (f"{name}_wrong_features", lambda est=est: est().fit(X, y).predict(X[:, :2])),
            (f"{name}_partial_fit_without_classes", lambda est=est: est().partial_fit(X, y)),
            (f"{name}_partial_fit_wrong_features", lambda est=est: est().partial_fit(X, y, classes=[0, 1]).partial_fit(X[:, :2], y)),
            (f"{name}_sample_weight_length", lambda est=est: est().fit(X, y, sample_weight=np.ones(3))),
        ]
        if name != "BernoulliNB":
            cases.append((f"{name}_negative", lambda est=est: est().fit(negative, y)))
        if name != "CategoricalNB":
            cases.append((f"{name}_alpha_array_length", lambda est=est: est(alpha=[1.0, 2.0]).fit(X, y)))
            cases.append((f"{name}_alpha_array_negative", lambda est=est: est(alpha=[1.0, -2.0, 1.0]).fit(X, y)))
    cases += [
        ("CategoricalNB_category_out_of_range", lambda: CategoricalNB().fit(X, y).predict(X + 20)),
        ("CategoricalNB_min_categories_float", lambda: CategoricalNB(min_categories=[1.5, 2, 2]).fit(X, y)),
        ("CategoricalNB_min_categories_shape", lambda: CategoricalNB(min_categories=[2, 2]).fit(X, y)),
        ("CategoricalNB_negative_predict", lambda: CategoricalNB().fit(X, y).predict(negative)),
    ]
    found = [{"name": name, "error": error(function)} for name, function in cases]
    missing = [c["name"] for c in found if c["error"] is None]
    if missing:
        raise AssertionError(f"no error for {missing}")
    return found


def params_cases():
    return {name: [[k, repr(v)] for k, v in est().get_params().items()] for name, est in ESTIMATORS.items()}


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
