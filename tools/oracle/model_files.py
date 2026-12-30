"""Write reference outputs for ferrikit model files.

Each case fits a scikit-learn estimator, exports it with
python/ferrikit_export.py and records the outputs of the fitted estimator
on test data. The Rust test loads the exported model and checks that
ferrikit gives the same outputs.

The script also checks the errors of the exporter.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python model_files.py OUTPUT_JSON
"""

import json
import math
import os
import sys

import numpy as np
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

# The exporter is imported from the repository without writing bytecode
# next to it.
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
import ferrikit_export  # noqa: E402

REFERENCE_VERSION = "1.9.1"

# Solutions of L-BFGS-B depend on the summation order of BLAS, which varies
# by CPU: regenerated fits are compared at these tolerances. The Rust test
# compares ferrikit to the outputs of the same exported model, at its own
# tolerances.
FLOAT64_FIT_RTOL = 1e-5
FLOAT32_FIT_RTOL = 1e-3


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
    scales = rng.uniform(0.5, 3.0, n_features)
    offsets = rng.uniform(-2.0, 2.0, n_features)
    return (rng.randn(n_samples, n_features) * scales + offsets).astype(dtype)


def scaler_case(name, params, X, X_test, sample_weight=None, cls=StandardScaler):
    fit_params = {} if sample_weight is None else {"sample_weight": sample_weight}
    model = cls(**params).fit(X, **fit_params)
    exported = ferrikit_export.to_dict(model)
    case = {
        "name": name,
        "estimator": cls.__name__,
        "model": exported,
        "X_test": encode(X_test),
        # copy=False transforms in place: each call gets its own copy.
        "transform": encode(model.transform(X_test.copy())),
        "inverse_transform": encode(model.inverse_transform(X_test.copy())),
    }
    if hasattr(model, "partial_fit"):
        # partial_fit continues from the fitted statistics.
        updated = cls(**params).fit(X, **fit_params)
        updated.partial_fit(X_test)
        case["partial_fit"] = ferrikit_export.to_dict(updated)["attributes"]
    return case


def regressor_case(name, cls, params, X, y, X_test, fixture_rtol=None):
    model = cls(**params).fit(X, y)
    case = {
        "name": name,
        "estimator": cls.__name__,
        "model": ferrikit_export.to_dict(model),
        "X_test": encode(X_test),
        "predict": encode(model.predict(X_test)),
    }
    if fixture_rtol is not None:
        case["fixture_rtol"] = fixture_rtol
        case["fixture_atol"] = fixture_rtol
    return case


def logistic_case(name, params, X, y, X_test, label_kind, sample_weight=None):
    model = LogisticRegression(**params).fit(X, y, sample_weight=sample_weight)
    rtol = FLOAT32_FIT_RTOL if X.dtype == np.float32 else FLOAT64_FIT_RTOL
    return {
        "name": name,
        "estimator": "LogisticRegression",
        "label_kind": label_kind,
        "fixture_rtol": rtol,
        "fixture_atol": rtol,
        "model": ferrikit_export.to_dict(model),
        "X_test": encode(X_test),
        "decision_function": encode(model.decision_function(X_test)),
        "predict_proba": encode(model.predict_proba(X_test)),
        "predict": encode(model.predict(X_test)),
    }


def scaler_cases():
    X = data(0, 40, 4)
    X_test = data(1, 7, 4)
    nan_X = X.copy()
    nan_X[[1, 5, 9], 0] = np.nan
    nan_X[3, 2] = np.nan
    nan_test = X_test.copy()
    nan_test[2, 1] = np.nan
    constant = X.copy()
    constant[:, 3] = 2.5
    weights = np.random.RandomState(2).uniform(0.1, 2.0, X.shape[0])
    return [
        scaler_case("default", {}, X, X_test),
        scaler_case("without_mean", {"with_mean": False}, X, X_test),
        scaler_case("without_std", {"with_std": False}, X, X_test),
        scaler_case("neither", {"with_mean": False, "with_std": False}, X, X_test),
        scaler_case("copy_false", {"copy": False}, X, X_test),
        scaler_case("missing_values", {}, nan_X, nan_test),
        scaler_case("constant_feature", {}, constant, X_test),
        scaler_case("sample_weight", {}, X, X_test, sample_weight=weights),
        scaler_case("float32", {}, X.astype(np.float32), X_test.astype(np.float32)),
        scaler_case("min_max", {}, X, X_test, cls=MinMaxScaler),
        scaler_case(
            "min_max_range_clip",
            {"feature_range": (-1.0, 2.0), "clip": True},
            X,
            X_test * 3.0,
            cls=MinMaxScaler,
        ),
        scaler_case("min_max_missing_values", {}, nan_X, nan_test, cls=MinMaxScaler),
        scaler_case("min_max_constant_feature", {}, constant, X_test, cls=MinMaxScaler),
        scaler_case(
            "min_max_float32", {}, X.astype(np.float32), X_test.astype(np.float32), cls=MinMaxScaler
        ),
        scaler_case("max_abs", {}, X, X_test, cls=MaxAbsScaler),
        scaler_case("max_abs_clip", {"clip": True}, X, X_test * 3.0, cls=MaxAbsScaler),
        scaler_case("max_abs_missing_values", {}, nan_X, nan_test, cls=MaxAbsScaler),
        scaler_case("robust", {}, X, X_test, cls=RobustScaler),
        scaler_case("robust_without_centering", {"with_centering": False}, X, X_test, cls=RobustScaler),
        scaler_case("robust_without_scaling", {"with_scaling": False}, X, X_test, cls=RobustScaler),
        scaler_case(
            "robust_quantile_range",
            {"quantile_range": (10.0, 90.0), "unit_variance": True},
            X,
            X_test,
            cls=RobustScaler,
        ),
        scaler_case("robust_missing_values", {}, nan_X, nan_test, cls=RobustScaler),
    ]


def regressor_cases():
    X = data(8, 30, 3)
    X_test = data(9, 6, 3)
    noise = np.random.RandomState(10).randn(30, 2) * 0.3
    y = X @ np.array([[1.5, -0.5], [0.2, 2.0], [-1.0, 0.7]]) + np.array([3.0, -1.0]) + noise
    deficient = np.column_stack([X[:, 0], X[:, 1], X[:, 0] - 2.0 * X[:, 1]])
    deficient_test = np.column_stack([X_test[:, 0], X_test[:, 1], X_test[:, 0] - 2.0 * X_test[:, 1]])
    y1 = y[:, 0]
    column = y[:, :1]
    X32 = X.astype(np.float32)
    X32_test = X_test.astype(np.float32)
    return [
        regressor_case("linear", LinearRegression, {}, X, y1, X_test),
        regressor_case("linear_column", LinearRegression, {}, X, column, X_test),
        regressor_case("linear_two_targets", LinearRegression, {}, X, y, X_test),
        regressor_case("linear_no_intercept", LinearRegression, {"fit_intercept": False}, X, y1, X_test),
        regressor_case(
            "linear_no_intercept_two_targets",
            LinearRegression,
            {"fit_intercept": False},
            X,
            y,
            X_test,
        ),
        regressor_case("linear_positive", LinearRegression, {"positive": True}, X, y1, X_test),
        regressor_case("linear_rank_deficient", LinearRegression, {}, deficient, y1, deficient_test),
        regressor_case(
            "linear_float32", LinearRegression, {}, X32, y1.astype(np.float32), X32_test, FLOAT32_FIT_RTOL
        ),
        regressor_case("ridge", Ridge, {}, X, y1, X_test),
        regressor_case("ridge_column", Ridge, {}, X, column, X_test),
        regressor_case("ridge_column_no_intercept", Ridge, {"fit_intercept": False}, X, column, X_test),
        regressor_case("ridge_two_targets", Ridge, {"alpha": np.array([0.5, 3.0])}, X, y, X_test),
        regressor_case("ridge_no_intercept", Ridge, {"fit_intercept": False, "alpha": 10.0}, X, y, X_test),
        regressor_case("ridge_svd", Ridge, {"solver": "svd"}, X, y1, X_test),
        regressor_case("ridge_lsqr", Ridge, {"solver": "lsqr"}, X, y, X_test, FLOAT64_FIT_RTOL),
        regressor_case("ridge_sparse_cg", Ridge, {"solver": "sparse_cg"}, X, y1, X_test, FLOAT64_FIT_RTOL),
        regressor_case(
            "ridge_sag",
            Ridge,
            {"solver": "sag", "random_state": 0, "max_iter": 5000, "tol": 1e-10},
            X,
            y1,
            X_test,
            FLOAT64_FIT_RTOL,
        ),
        regressor_case(
            "ridge_lbfgs_positive", Ridge, {"solver": "lbfgs", "positive": True}, X, y1, X_test, FLOAT64_FIT_RTOL
        ),
        regressor_case("ridge_float32", Ridge, {}, X32, y1.astype(np.float32), X32_test, FLOAT32_FIT_RTOL),
        regressor_case("lasso", Lasso, {"alpha": 0.1}, X, y1, X_test, FLOAT64_FIT_RTOL),
        regressor_case("lasso_column", Lasso, {"alpha": 0.1}, X, column, X_test, FLOAT64_FIT_RTOL),
        regressor_case(
            "elastic_net_two_targets",
            ElasticNet,
            {"alpha": 0.05, "l1_ratio": 0.3, "fit_intercept": False},
            X,
            y,
            X_test,
            FLOAT64_FIT_RTOL,
        ),
        regressor_case(
            "elastic_net_float32", ElasticNet, {"alpha": 0.1}, X32, y1.astype(np.float32), X32_test, FLOAT32_FIT_RTOL
        ),
    ]


def logistic_cases():
    X = data(3, 60, 3)
    X_test = data(4, 9, 3)
    # Noise keeps the classes overlapping, so that every fit has a finite
    # solution, including without penalty.
    scores = X @ np.array([1.0, -0.7, 0.4]) + np.random.RandomState(7).randn(X.shape[0]) * 1.5
    binary = (scores > np.median(scores)).astype(np.int64)
    three = np.digitize(scores, np.quantile(scores, [1 / 3, 2 / 3])).astype(np.int64)
    weights = np.random.RandomState(5).uniform(0.2, 2.0, X.shape[0])
    names = np.array(["cat", "dog", "emu"])
    return [
        logistic_case("binary", {}, X, binary, X_test, "int"),
        logistic_case("multiclass", {}, X, three, X_test, "int"),
        logistic_case("negative_labels", {}, X, binary * 5 - 3, X_test, "int"),
        logistic_case("string_labels", {}, X, names[three], X_test, "str"),
        logistic_case("string_binary", {}, X, names[binary], X_test, "str"),
        logistic_case("bool_labels", {}, X, binary.astype(bool), X_test, "bool"),
        logistic_case("float_labels", {}, X, three * 2.0 - 2.0, X_test, "float"),
        logistic_case("no_intercept", {"fit_intercept": False}, X, three, X_test, "int"),
        logistic_case("strong_penalty", {"C": 0.05}, X, three, X_test, "int"),
        logistic_case("no_penalty", {"C": math.inf}, X, binary, X_test, "int"),
        logistic_case(
            "class_weight_dict", {"class_weight": {0: 2.0, 2: 0.5}}, X, three, X_test, "int"
        ),
        logistic_case("class_weight_balanced", {"class_weight": "balanced"}, X, three, X_test, "int"),
        logistic_case("sample_weight", {}, X, three, X_test, "int", sample_weight=weights),
        logistic_case("newton_cholesky", {"solver": "newton-cholesky"}, X, three, X_test, "int"),
        logistic_case("liblinear", {"solver": "liblinear"}, X, binary, X_test, "int"),
        logistic_case(
            "saga", {"solver": "saga", "random_state": 0, "max_iter": 2000}, X, three, X_test, "int"
        ),
        logistic_case(
            "float32",
            {},
            X.astype(np.float32),
            three,
            X_test.astype(np.float32),
            "int",
        ),
        logistic_case(
            "float32_binary",
            {},
            X.astype(np.float32),
            binary,
            X_test.astype(np.float32),
            "int",
        ),
    ]


def neighbors_case(name, cls, params, X, y, X_test, label_kind="float"):
    model = cls(**params)
    model.fit(X) if y is None else model.fit(X, y)
    # predict_proba writes p into metric_params: the model is exported first.
    case = {
        "name": name,
        "estimator": cls.__name__,
        "label_kind": label_kind,
        # Brute force Euclidean distances go through BLAS.
        "fixture_rtol": 1e-9,
        "fixture_atol": 1e-12,
        "model": ferrikit_export.to_dict(model),
        "X_test": encode(X_test),
    }
    dist, ind = model.kneighbors(X_test)
    case["kneighbors_distance"] = encode(dist)
    case["kneighbors_index"] = encode(ind)
    if hasattr(model, "predict"):
        case["predict"] = encode(model.predict(X_test))
    if hasattr(model, "predict_proba"):
        case["predict_proba"] = encode(model.predict_proba(X_test))
    return case


def neighbors_cases():
    X = data(15, 40, 3)
    X_test = data(16, 8, 3)
    scores = X @ np.array([1.0, -0.7, 0.4]) + np.random.RandomState(17).randn(40)
    three = np.digitize(scores, np.quantile(scores, [1 / 3, 2 / 3])).astype(np.int64)
    names = np.array(["cat", "dog", "emu"])[three]
    targets = X @ np.array([2.0, -1.0, 0.5]) + np.random.RandomState(18).randn(40) * 0.2
    two = np.column_stack([targets, np.sin(targets)])
    return [
        neighbors_case("knn_classifier", KNeighborsClassifier, {"n_neighbors": 4}, X, three, X_test, "int"),
        neighbors_case(
            "knn_classifier_strings_distance",
            KNeighborsClassifier,
            {"weights": "distance", "p": 1},
            X,
            names,
            X_test,
            "str",
        ),
        neighbors_case(
            "knn_classifier_class_mode",
            KNeighborsClassifier,
            {"algorithm": "brute", "metric": "manhattan", "n_neighbors": 6},
            X,
            three,
            X_test,
            "int",
        ),
        neighbors_case(
            "knn_classifier_metric_params",
            KNeighborsClassifier,
            {"metric_params": {"p": 3}, "p": None},
            X,
            three,
            X_test,
            "int",
        ),
        neighbors_case("knn_regressor", KNeighborsRegressor, {}, X, targets, X_test),
        neighbors_case(
            "knn_regressor_two_targets", KNeighborsRegressor, {"weights": "distance", "n_neighbors": 3}, X, two, X_test
        ),
        neighbors_case(
            "knn_regressor_float32",
            KNeighborsRegressor,
            {"metric": "chebyshev"},
            X.astype(np.float32),
            targets.astype(np.float32),
            X_test.astype(np.float32),
        ),
        neighbors_case("nearest_neighbors", NearestNeighbors, {"n_neighbors": 3, "radius": 0.8}, X, None, X_test),
        neighbors_case(
            "nearest_neighbors_ball_tree",
            NearestNeighbors,
            {"algorithm": "ball_tree", "p": 2.5},
            X,
            None,
            X_test,
        ),
    ]


def gaussian_nb_case(name, params, X, y, X_test, label_kind, fixture_rtol=None):
    model = GaussianNB(**params).fit(X, y)
    case = {
        "name": name,
        "estimator": "GaussianNB",
        "label_kind": label_kind,
        "model": ferrikit_export.to_dict(model),
        "X_test": encode(X_test),
        "predict": encode(model.predict(X_test)),
        "predict_proba": encode(model.predict_proba(X_test)),
    }
    if fixture_rtol is not None:
        case["fixture_rtol"] = fixture_rtol
        case["fixture_atol"] = fixture_rtol
    return case


def gaussian_nb_cases():
    X = data(19, 45, 3)
    X_test = data(20, 7, 3)
    scores = X @ np.array([1.0, -0.7, 0.4]) + np.random.RandomState(21).randn(45)
    three = np.digitize(scores, np.quantile(scores, [1 / 3, 2 / 3])).astype(np.int64)
    names = np.array(["cat", "dog", "emu"])[three]
    return [
        gaussian_nb_case("gaussian_nb", {}, X, three, X_test, "int"),
        gaussian_nb_case("gaussian_nb_priors", {"priors": [0.2, 0.3, 0.5]}, X, names, X_test, "str"),
        gaussian_nb_case(
            "gaussian_nb_float32",
            {"var_smoothing": 1e-3},
            X.astype(np.float32),
            three,
            X_test.astype(np.float32),
            "int",
        ),
    ]


def check_loader(cases):
    """Each exported model loads back into an estimator with the same
    outputs, and writes the same file."""
    for case in cases:
        model = ferrikit_export.from_dict(case["model"])
        assert ferrikit_export.to_dict(model) == case["model"], case["name"]
        X_test = np.asarray(case["X_test"]["data"], dtype=case["X_test"]["dtype"]).reshape(case["X_test"]["shape"])
        for method in ["predict", "predict_proba", "decision_function", "transform", "inverse_transform"]:
            if method in case:
                expected = case[method]
                actual = encode(getattr(model, method)(X_test.copy()))
                assert actual == expected, (case["name"], method)


def check_rust_files(path):
    """The models that ferrikit fits and writes load into scikit-learn,
    which gives the outputs of ferrikit."""
    with open(path) as handle:
        cases = json.load(handle)["cases"]
    for case in cases:
        name = case["name"]
        model = ferrikit_export.from_dict(case["model"])
        assert ferrikit_export.to_dict(model) == case["model"], name
        X_test = np.asarray(case["X_test"]["data"]).reshape(case["X_test"]["shape"])
        outputs = {
            "transform": lambda: model.transform(X_test),
            "predict": lambda: model.predict(X_test),
            "predict_proba": lambda: model.predict_proba(X_test),
            "kneighbors_distance": lambda: model.kneighbors(X_test)[0],
            "kneighbors_index": lambda: model.kneighbors(X_test)[1],
        }
        for key, compute in outputs.items():
            if key not in case:
                continue
            expected = np.asarray(case[key]["data"]).reshape(case[key]["shape"])
            actual = compute()
            if case[key]["dtype"] == "int64":
                assert np.array_equal(actual, expected), (name, key)
            else:
                # The sums of BLAS and of ferrikit are ordered differently.
                assert np.allclose(actual, expected, rtol=1e-12, atol=1e-12), (name, key)
    return len(cases)


def pipeline_case(name, pipeline, X, y, X_test, label_kind, fixture_rtol=FLOAT64_FIT_RTOL):
    pipeline.fit(X, y)
    case = {
        "name": name,
        "estimator": "Pipeline",
        "label_kind": label_kind,
        "fixture_rtol": fixture_rtol,
        "fixture_atol": fixture_rtol,
        "model": ferrikit_export.to_dict(pipeline),
        "X_test": encode(X_test),
    }
    for method in ["predict", "predict_proba", "decision_function", "transform"]:
        if hasattr(pipeline, method):
            case[method] = encode(getattr(pipeline, method)(X_test))
    return case


def pipeline_cases():
    X = data(11, 50, 3)
    X_test = data(12, 8, 3)
    scores = X @ np.array([1.0, -0.7, 0.4]) + np.random.RandomState(13).randn(50)
    three = np.digitize(scores, np.quantile(scores, [1 / 3, 2 / 3])).astype(np.int64)
    names = np.array(["cat", "dog", "emu"])[three]
    targets = X @ np.array([2.0, -1.0, 0.5]) + 3.0 + np.random.RandomState(14).randn(50) * 0.2
    return [
        pipeline_case(
            "pipeline_scaler_logistic",
            make_pipeline(StandardScaler(), LogisticRegression()),
            X,
            three,
            X_test,
            "int",
        ),
        pipeline_case(
            "pipeline_string_labels",
            Pipeline([("scale", RobustScaler()), ("skip", "passthrough"), ("clf", LogisticRegression(C=0.5))]),
            X,
            names,
            X_test,
            "str",
        ),
        pipeline_case(
            "pipeline_ridge",
            Pipeline([("none", None), ("range", MinMaxScaler((-1, 1))), ("reg", Ridge(alpha=0.3))]),
            X,
            targets,
            X_test,
            "float",
        ),
        pipeline_case(
            "pipeline_nested",
            Pipeline(
                [
                    ("prep", make_pipeline(StandardScaler(), MaxAbsScaler())),
                    ("reg", LinearRegression()),
                ]
            ),
            X,
            targets,
            X_test,
            "float",
        ),
        pipeline_case(
            "pipeline_transformers",
            make_pipeline(StandardScaler(), MinMaxScaler()),
            X,
            None,
            X_test,
            "float",
        ),
        pipeline_case(
            "pipeline_scaler_kneighbors",
            make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
            X,
            names,
            X_test,
            "str",
        ),
        pipeline_case(
            "pipeline_float32",
            make_pipeline(StandardScaler(), LogisticRegression()),
            X.astype(np.float32),
            three,
            X_test.astype(np.float32),
            "int",
            FLOAT32_FIT_RTOL,
        ),
    ]


def expect_error(function, error_type, message):
    try:
        function()
    except error_type as exc:
        assert str(exc).startswith(message), str(exc)
    else:
        raise AssertionError(f"no {error_type.__name__}")


def check_exporter_errors():
    X = data(6, 20, 2)
    y = np.arange(20) % 2
    expect_error(
        lambda: ferrikit_export.to_dict(DummyRegressor().fit(X, y)),
        TypeError,
        "Cannot export a DummyRegressor: the supported estimators are "
        "ElasticNet, GaussianNB, KNeighborsClassifier, KNeighborsRegressor, Lasso, LinearRegression, "
        "LogisticRegression, MaxAbsScaler, MinMaxScaler, NearestNeighbors, Pipeline, Ridge, "
        "RobustScaler, StandardScaler.",
    )

    class Subclass(StandardScaler):
        pass

    expect_error(
        lambda: ferrikit_export.to_dict(Subclass().fit(X)),
        TypeError,
        "Cannot export a Subclass",
    )
    expect_error(
        lambda: ferrikit_export.to_dict(StandardScaler()),
        sklearn.exceptions.NotFittedError,
        "This StandardScaler instance is not fitted yet.",
    )
    model = LogisticRegression(random_state=np.random.RandomState(0)).fit(X, y)
    expect_error(
        lambda: ferrikit_export.to_dict(model),
        TypeError,
        "Cannot export the parameter 'random_state': values of type RandomState "
        "are not supported.",
    )
    expect_error(
        lambda: ferrikit_export.to_dict(make_pipeline(StandardScaler(), LogisticRegression())),
        sklearn.exceptions.NotFittedError,
        "This Pipeline instance is not fitted yet.",
    )
    expect_error(
        lambda: ferrikit_export.to_dict(make_pipeline(StandardScaler(), DummyRegressor()).fit(X, y)),
        TypeError,
        "Cannot export the parameter 'steps': values of type DummyRegressor are not supported.",
    )
    expect_error(
        lambda: ferrikit_export.to_dict(KNeighborsClassifier(n_neighbors=2).fit(X, np.column_stack([y, y]))),
        TypeError,
        "Cannot export a KNeighborsClassifier fitted on several outputs.",
    )
    text = ferrikit_export.dumps(StandardScaler().fit(X))
    assert json.loads(text)["sklearn_version"] == REFERENCE_VERSION


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        raise SystemExit(f"scikit-learn {REFERENCE_VERSION} is required, found {sklearn.__version__}")
    check_exporter_errors()
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "cases": scaler_cases()
        + logistic_cases()
        + regressor_cases()
        + neighbors_cases()
        + gaussian_nb_cases()
        + pipeline_cases(),
    }
    check_loader(output["cases"])
    rust_files = os.path.join(os.path.dirname(sys.argv[1]), "rust_model_files.json")
    assert check_rust_files(rust_files) == 14
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
