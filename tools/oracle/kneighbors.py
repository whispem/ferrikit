"""Write reference outputs of KNeighborsClassifier and KNeighborsRegressor.

Each case fits an estimator of scikit-learn 1.9.1 on dense data and
records the neighbors of test points and of the training points, the
predictions, the probabilities, the score, the fitted attributes and the
warnings. Error cases record the class and message of the exception.

The data have no ties between distances, except the duplicated points of
the cases that test zero distances, so that every algorithm finds the
same neighbors in the same order.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python kneighbors.py OUTPUT_JSON
"""

import copy
import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors

REFERENCE_VERSION = "1.9.1"
ESTIMATORS = {
    "KNeighborsClassifier": KNeighborsClassifier,
    "KNeighborsRegressor": KNeighborsRegressor,
    "NearestNeighbors": NearestNeighbors,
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


def data(seed, n_samples, n_features, dtype=np.float64):
    rng = np.random.RandomState(seed)
    return (rng.randn(n_samples, n_features) * rng.uniform(0.5, 2.0, n_features)).astype(dtype)


def labels(X, n_classes, seed):
    scores = X @ np.random.RandomState(seed).randn(X.shape[1]) + np.random.RandomState(seed + 1).randn(len(X))
    return np.digitize(scores, np.quantile(scores, np.linspace(0, 1, n_classes + 1)[1:-1])).astype(np.int64)


def fit_case(name, estimator, params, X, y, X_test, y_test, kind):
    # The estimator may change the dictionary of metric_params in place.
    recorded = {k: (dict(v) if isinstance(v, dict) else scalar(v)) for k, v in params.items()}
    model = ESTIMATORS[estimator](**copy.deepcopy(params))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
        dist, ind = model.kneighbors(X_test)
        train_dist, train_ind = model.kneighbors()
        two_ind = model.kneighbors(X_test, n_neighbors=2, return_distance=False)
        predicted = model.predict(X_test)
        indexed = model.predict(None)
        proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        indexed_proba = model.predict_proba(None) if hasattr(model, "predict_proba") else None
        # accuracy_score rejects multiclass-multioutput targets.
        multi = estimator == "KNeighborsClassifier" and np.ndim(y_test) == 2
        score = None if multi else model.score(X_test, y_test)
    case = {
        # Brute force euclidean distances go through BLAS, whose last bits
        # depend on the machine.
        "fixture_rtol": 1e-9,
        "name": name,
        "estimator": estimator,
        "label_kind": kind,
        "params": recorded,
        "X": encode(X),
        "y": encode(y),
        "X_test": encode(X_test),
        "y_test": encode(y_test),
        "kneighbors_distance": encode(dist),
        "kneighbors_index": encode(ind),
        "train_distance": encode(train_dist),
        "train_index": encode(train_ind),
        "kneighbors_2_index": encode(two_ind),
        "predict": encode(predicted),
        "predict_indexed": encode(indexed),
        "score": score,
        "effective_metric_": model.effective_metric_,
        "effective_metric_params_": {k: (None if v is None else scalar(float(v))) for k, v in model.effective_metric_params_.items()},
        "fit_method": model._fit_method,
        "n_samples_fit_": model.n_samples_fit_,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
    }
    if proba is not None:
        case["predict_proba"] = [encode(p) for p in proba] if isinstance(proba, list) else encode(proba)
        case["predict_proba_indexed"] = (
            [encode(p) for p in indexed_proba] if isinstance(indexed_proba, list) else encode(indexed_proba)
        )
    if hasattr(model, "classes_"):
        classes = model.classes_
        case["classes_"] = [encode(c) for c in classes] if isinstance(classes, list) else encode(classes)
        case["outputs_2d_"] = bool(model.outputs_2d_)
    return case


def fit_cases():
    X = data(0, 40, 3)
    X_test = data(1, 9, 3)
    y = labels(X, 3, 2)
    y_test = labels(X_test, 3, 2)
    names = np.array(["ant", "bee", "cat"])
    two = np.column_stack([y, labels(X, 2, 5)])
    two_test = np.column_stack([y_test, labels(X_test, 2, 5)])
    targets = X @ np.array([1.0, -2.0, 0.5]) + 0.1 * np.random.RandomState(3).randn(40)
    targets_test = X_test @ np.array([1.0, -2.0, 0.5])
    many = np.column_stack([targets, np.sin(targets)])
    many_test = np.column_stack([targets_test, np.sin(targets_test)])
    # Duplicated points: zero distances, and ties between the copies.
    X_dup = np.vstack([X[:20], X[:5]])
    y_dup = np.concatenate([y[:20], (y[:5] + 1) % 3])
    X_dup_test = np.vstack([X[:3], X_test[:4]])
    y_dup_test = np.concatenate([y[:3], y_test[:4]])
    wide = data(4, 30, 20)
    wide_test = data(5, 6, 20)
    y_wide = labels(wide, 2, 6)
    y_wide_test = labels(wide_test, 2, 6)
    C = "KNeighborsClassifier"
    R = "KNeighborsRegressor"
    return [
        fit_case("classifier", C, {}, X, y, X_test, y_test, "int"),
        fit_case("classifier_k1", C, {"n_neighbors": 1}, X, y, X_test, y_test, "int"),
        fit_case("classifier_distance", C, {"weights": "distance"}, X, y, X_test, y_test, "int"),
        fit_case("classifier_brute", C, {"algorithm": "brute", "n_neighbors": 7}, X, y, X_test, y_test, "int"),
        fit_case("classifier_kd_tree", C, {"algorithm": "kd_tree"}, X, y, X_test, y_test, "int"),
        fit_case("classifier_ball_tree", C, {"algorithm": "ball_tree", "leaf_size": 3}, X, y, X_test, y_test, "int"),
        fit_case("classifier_manhattan", C, {"p": 1}, X, y, X_test, y_test, "int"),
        fit_case("classifier_minkowski_3", C, {"p": 3}, X, y, X_test, y_test, "int"),
        fit_case("classifier_chebyshev", C, {"metric": "chebyshev"}, X, y, X_test, y_test, "int"),
        fit_case("classifier_cityblock", C, {"metric": "cityblock", "weights": "distance"}, X, y, X_test, y_test, "int"),
        fit_case("classifier_p_infinity", C, {"p": math.inf}, X, y, X_test, y_test, "int"),
        fit_case("classifier_p_below_one", C, {"p": 0.5, "algorithm": "brute"}, X, y, X_test, y_test, "int"),
        fit_case("classifier_metric_params", C, {"metric_params": {"p": 3}}, X, y, X_test, y_test, "int"),
        fit_case(
            "classifier_metric_params_manhattan",
            C,
            {"metric_params": {"p": 1}, "p": None},
            X,
            y,
            X_test,
            y_test,
            "int",
        ),
        fit_case("classifier_strings", C, {"n_neighbors": 4}, X, names[y], X_test, names[y_test], "str"),
        fit_case("classifier_multi_output", C, {}, X, two, X_test, two_test, "int"),
        fit_case("classifier_column", C, {}, X, y[:, None], X_test, y_test, "int"),
        fit_case("classifier_duplicates", C, {"weights": "distance"}, X_dup, y_dup, X_dup_test, y_dup_test, "int"),
        fit_case("classifier_wide", C, {"n_neighbors": 3}, wide, y_wide, wide_test, y_wide_test, "int"),
        fit_case(
            "classifier_float32",
            C,
            {"weights": "distance"},
            X.astype(np.float32),
            y,
            X_test.astype(np.float32),
            y_test,
            "int",
        ),
        fit_case("regressor", R, {}, X, targets, X_test, targets_test, "float"),
        fit_case("regressor_distance", R, {"weights": "distance", "n_neighbors": 6}, X, targets, X_test, targets_test, "float"),
        fit_case("regressor_multi_output", R, {"n_neighbors": 3}, X, many, X_test, many_test, "float"),
        fit_case("regressor_manhattan", R, {"p": 1, "weights": "distance"}, X, targets, X_test, targets_test, "float"),
        fit_case(
            "regressor_duplicates",
            R,
            {"weights": "distance"},
            X_dup,
            np.concatenate([targets[:20], targets[:5] + 1.0]),
            X_dup_test,
            np.concatenate([targets[:3], targets_test[:4]]),
            "float",
        ),
        fit_case(
            "regressor_float32",
            R,
            {},
            X.astype(np.float32),
            targets.astype(np.float32),
            X_test.astype(np.float32),
            targets_test.astype(np.float32),
            "float32",
        ),
    ]


def class_mode_cases():
    """Uniform votes by brute force with a metric other than the Euclidean
    one take the class mode reduction of scikit-learn, which reads metric
    and p again and accepts more neighbors than samples."""
    X = data(6, 10, 2)
    y = np.array([2, 1, 1, 0, 0, 0, 0, 1, 1, 1])
    X_test = data(7, 4, 2)
    cases = []
    for name, params in [
        ("more_neighbors_than_samples", {"n_neighbors": 12, "p": 1, "algorithm": "brute"}),
        ("more_neighbors_l2", {"n_neighbors": 15, "metric": "l2", "algorithm": "brute"}),
        ("metric_params_ignored", {"n_neighbors": 3, "p": 1, "metric_params": {"p": 3}, "algorithm": "brute"}),
    ]:
        recorded = {k: (dict(v) if isinstance(v, dict) else v) for k, v in params.items()}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = KNeighborsClassifier(**copy.deepcopy(params)).fit(X, y)
            cases.append(
                {
                    "name": name,
                    "params": recorded,
                    "X": encode(X),
                    "y": encode(y),
                    "X_test": encode(X_test),
                    "predict": encode(model.predict(X_test)),
                    "predict_proba": encode(model.predict_proba(X_test)),
                }
            )
    return cases


def rows(arrays):
    return [encode(row) for row in arrays]


def nearest_case(name, params, X, X_test, radius):
    model = NearestNeighbors(**params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X)
        dist, ind = model.kneighbors(X_test)
        train_dist, train_ind = model.kneighbors()
        unsorted_dist, unsorted_ind = model.radius_neighbors(X_test)
        sorted_dist, sorted_ind = model.radius_neighbors(X_test, sort_results=True)
        train_r_dist, train_r_ind = model.radius_neighbors(radius=radius, sort_results=True)
    return {
        "fixture_rtol": 1e-9,
        "name": name,
        "params": {k: scalar(v) for k, v in params.items()},
        "X": encode(X),
        "X_test": encode(X_test),
        "radius": radius,
        "kneighbors_distance": encode(dist),
        "kneighbors_index": encode(ind),
        "train_distance": encode(train_dist),
        "train_index": encode(train_ind),
        "radius_distance": rows(unsorted_dist),
        "radius_index": rows(unsorted_ind),
        "sorted_radius_distance": rows(sorted_dist),
        "sorted_radius_index": rows(sorted_ind),
        "train_radius_distance": rows(train_r_dist),
        "train_radius_index": rows(train_r_ind),
        "effective_metric_": model.effective_metric_,
        "effective_metric_params_": {k: (None if v is None else scalar(float(v))) for k, v in model.effective_metric_params_.items()},
        "fit_method": model._fit_method,
        "n_samples_fit_": model.n_samples_fit_,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
    }


def nearest_cases():
    X = data(8, 30, 3)
    X_test = data(9, 7, 3)
    wide = data(10, 20, 17)
    wide_test = data(11, 4, 17)
    return [
        nearest_case("default", {}, X, X_test, 1.5),
        nearest_case("brute", {"algorithm": "brute", "radius": 2.0, "n_neighbors": 4}, X, X_test, 1.0),
        nearest_case("ball_tree", {"algorithm": "ball_tree", "radius": 0.5}, X, X_test, 2.5),
        nearest_case("manhattan", {"p": 1, "radius": 3.0}, X, X_test, 2.0),
        nearest_case("minkowski_3", {"p": 3, "n_neighbors": 2}, X, X_test, 1.2),
        nearest_case("chebyshev", {"metric": "chebyshev", "radius": 1.5}, X, X_test, 1.0),
        nearest_case("wide", {"radius": 5.0}, wide, wide_test, 6.0),
        nearest_case("float32", {}, X.astype(np.float32), X_test.astype(np.float32), 1.5),
        nearest_case("tree_without_radius", {"radius": None, "n_neighbors": 3}, X, X_test, 1.0),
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
    X = data(0, 12, 3)
    y = labels(X, 3, 2)
    fitted = KNeighborsClassifier().fit(X, y)
    nan_X = X.copy()
    nan_X[0, 1] = np.nan
    return [
        {"name": name, "error": error(function)}
        for name, function in [
            ("n_neighbors_zero", lambda: KNeighborsClassifier(n_neighbors=0).fit(X, y)),
            ("leaf_size_zero", lambda: KNeighborsClassifier(leaf_size=0).fit(X, y)),
            ("p_zero", lambda: KNeighborsClassifier(p=0).fit(X, y)),
            ("p_negative", lambda: KNeighborsRegressor(p=-1.0).fit(X, X[:, 0])),
            ("p_below_one_kd_tree", lambda: KNeighborsClassifier(p=0.5, algorithm="kd_tree").fit(X, y)),
            ("too_many_neighbors", lambda: KNeighborsClassifier(n_neighbors=13).fit(X, y).predict(X)),
            ("too_many_train_neighbors", lambda: KNeighborsClassifier(n_neighbors=12).fit(X, y).kneighbors()),
            ("kneighbors_zero", lambda: fitted.kneighbors(X, n_neighbors=0)),
            ("wrong_features", lambda: fitted.predict(X[:, :2])),
            ("not_fitted", lambda: KNeighborsClassifier().predict(X)),
            ("continuous_labels", lambda: KNeighborsClassifier().fit(X, X[:, 0])),
            ("nan_features", lambda: KNeighborsClassifier().fit(nan_X, y)),
            ("p_none", lambda: KNeighborsClassifier(p=None).fit(X, y)),
            ("n_neighbors_none_predict", lambda: KNeighborsClassifier(n_neighbors=None).fit(X, y).predict(X)),
            ("n_neighbors_none_train", lambda: KNeighborsClassifier(n_neighbors=None).fit(X, y).kneighbors()),
            ("metric_not_kd_tree", lambda: KNeighborsClassifier(metric="cosine", algorithm="kd_tree").fit(X, y)),
            ("metric_not_brute", lambda: KNeighborsRegressor(metric="infinity", algorithm="brute").fit(X, X[:, 0])),
            ("n_jobs_float", lambda: KNeighborsClassifier(n_jobs=1.5).fit(X, y)),
            ("radius_negative", lambda: NearestNeighbors(radius=-1.0).fit(X)),
            ("radius_query_negative", lambda: NearestNeighbors(algorithm="brute").fit(X).radius_neighbors(X, radius=-2)),
            ("radius_none_brute", lambda: NearestNeighbors(algorithm="brute", radius=None).fit(X).radius_neighbors(X)),
            ("nearest_wrong_features", lambda: NearestNeighbors().fit(X).radius_neighbors(X[:, :2])),
            ("nearest_not_fitted", lambda: NearestNeighbors().kneighbors(X)),
            ("no_samples", lambda: KNeighborsRegressor().fit(X[:0], X[:0, 0])),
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
        "class_mode": class_mode_cases(),
        "nearest": nearest_cases(),
        "errors": error_cases(),
        "params": params_cases(),
    }
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
