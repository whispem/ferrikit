"""Write reference outputs of sklearn.pipeline.Pipeline and make_pipeline.

Each case describes a pipeline by its steps, as estimator names with their
parameters, "passthrough" or None, so that the Rust test can build the same
pipeline. The script records the outputs of fitting and predicting, the
parameters, and the errors that scikit-learn raises, as the name of the
exception class and its message.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python pipeline.py OUTPUT_JSON
"""

import json
import math
import sys

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

REFERENCE_VERSION = "1.9.1"

ESTIMATORS = {
    cls.__name__: cls
    for cls in [
        DummyClassifier,
        DummyRegressor,
        LinearRegression,
        LogisticRegression,
        MaxAbsScaler,
        MinMaxScaler,
        Ridge,
        RobustScaler,
        StandardScaler,
    ]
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


def build_step(spec):
    """A step from its description: None, "passthrough", another string, an
    integer, {"pipeline": [...]} or {"estimator": name, "params": {...}}."""
    if spec is None or isinstance(spec, (str, int)):
        return spec
    if "pipeline" in spec:
        return Pipeline([(name, build_step(step)) for name, step in spec["pipeline"]])
    return ESTIMATORS[spec["estimator"]](**spec.get("params", {}))


def build(steps, **params):
    return Pipeline([(name, build_step(step)) for name, step in steps], **params)


def error(function):
    try:
        function()
    except Exception as exc:  # noqa: BLE001
        return {"type": type(exc).__name__, "message": str(exc)}
    raise AssertionError("no error")


def data(seed, n_samples, n_features, dtype=np.float64):
    rng = np.random.RandomState(seed)
    scales = rng.uniform(0.5, 3.0, n_features)
    offsets = rng.uniform(-2.0, 2.0, n_features)
    return (rng.randn(n_samples, n_features) * scales + offsets).astype(dtype)


X = data(0, 40, 3)
X_TEST = data(1, 7, 3)
SCORES = X @ np.array([1.0, -0.7, 0.4]) + np.random.RandomState(2).randn(40)
LABELS = np.digitize(SCORES, np.quantile(SCORES, [1 / 3, 2 / 3])).astype(np.int64)
NAMES = np.array(["cat", "dog", "emu"])[LABELS]
TARGETS = X @ np.array([2.0, -1.0, 0.5]) + 3.0 + np.random.RandomState(3).randn(40) * 0.2
WEIGHTS = np.random.RandomState(4).uniform(0.2, 2.0, 40)

# Solutions of L-BFGS-B depend on the summation order of BLAS, which varies
# by CPU: regenerated fits are compared at these tolerances.
FLOAT64_FIT_RTOL = 1e-5
FLOAT32_FIT_RTOL = 1e-3

SCALER = {"estimator": "StandardScaler"}
LOGISTIC = {"estimator": "LogisticRegression"}


def outputs(pipeline, X_test, y_test):
    """The outputs of every method that the fitted pipeline has."""
    result = {}
    for method in [
        "predict",
        "predict_proba",
        "predict_log_proba",
        "decision_function",
        "transform",
        "inverse_transform",
    ]:
        if hasattr(pipeline, method):
            result[method] = encode(getattr(pipeline, method)(X_test))
    if hasattr(pipeline, "score"):
        result["score"] = pipeline.score(X_test, y_test)
        result["score_weighted"] = pipeline.score(X_test, y_test, sample_weight=WEIGHTS[:7])
    for attribute in ["classes_", "n_features_in_"]:
        try:
            value = getattr(pipeline, attribute)
        except AttributeError as exc:
            result[attribute] = {"error": {"type": "AttributeError", "message": str(exc)}}
        else:
            result[attribute] = encode(value) if attribute == "classes_" else int(value)
    return result


def fit_case(name, steps, y, label_kind, X=X, X_test=X_TEST, fit_params=None, fit_transform=False):
    fit_params = fit_params or {}
    pipeline = build(steps)
    if fit_transform:
        transformed = pipeline.fit_transform(X, y, **fit_params)
    else:
        pipeline.fit(X, y, **fit_params)
    y_test = None if y is None else y[:7]
    rtol = FLOAT32_FIT_RTOL if X.dtype == np.float32 else FLOAT64_FIT_RTOL
    case = {
        "name": name,
        "steps": steps,
        "label_kind": label_kind,
        "fixture_rtol": rtol,
        "fixture_atol": rtol,
        "X": encode(X),
        "y": None if y is None else encode(y),
        "fit_params": {key: encode(value) for key, value in fit_params.items()},
        "X_test": encode(X_test),
        "y_test": None if y_test is None else encode(y_test),
        "outputs": outputs(pipeline, X_test, y_test),
        "methods": [
            m
            for m in [
                "predict",
                "predict_proba",
                "predict_log_proba",
                "decision_function",
                "score",
                "transform",
                "inverse_transform",
                "fit_transform",
            ]
            if hasattr(pipeline, m)
        ],
    }
    if fit_transform:
        case["fit_transform"] = encode(transformed)
    return case


def fit_cases():
    nested = {"pipeline": [["scale", SCALER], ["range", {"estimator": "MinMaxScaler"}]]}
    return [
        fit_case("scaler_logistic", [["scaler", SCALER], ["clf", LOGISTIC]], LABELS, "int"),
        fit_case(
            "string_labels",
            [["scaler", {"estimator": "RobustScaler"}], ["clf", LOGISTIC]],
            NAMES,
            "str",
        ),
        fit_case(
            "min_max_ridge",
            [["scaler", {"estimator": "MinMaxScaler"}], ["reg", {"estimator": "Ridge", "params": {"alpha": 0.5}}]],
            TARGETS,
            "float",
        ),
        fit_case(
            "passthrough_step",
            [["skip", "passthrough"], ["reg", {"estimator": "LinearRegression"}]],
            TARGETS,
            "float",
        ),
        fit_case(
            "none_step",
            [["skip", None], ["scaler", {"estimator": "MaxAbsScaler"}], ["reg", {"estimator": "LinearRegression"}]],
            TARGETS,
            "float",
        ),
        fit_case(
            "transformers",
            [["scaler", SCALER], ["range", {"estimator": "MinMaxScaler", "params": {"feature_range": (-1.0, 1.0)}}]],
            None,
            "none",
            fit_transform=True,
        ),
        fit_case(
            "final_passthrough",
            [["scaler", SCALER], ["last", "passthrough"]],
            None,
            "none",
            fit_transform=True,
        ),
        fit_case(
            "final_none",
            [["scaler", {"estimator": "MaxAbsScaler"}], ["last", None]],
            None,
            "none",
            fit_transform=True,
        ),
        fit_case(
            "sample_weight",
            [["scaler", SCALER], ["clf", LOGISTIC]],
            LABELS,
            "int",
            fit_params={"scaler__sample_weight": WEIGHTS, "clf__sample_weight": WEIGHTS},
        ),
        fit_case(
            "float32",
            [["scaler", SCALER], ["clf", LOGISTIC]],
            LABELS,
            "int",
            X=X.astype(np.float32),
            X_test=X_TEST.astype(np.float32),
        ),
        fit_case(
            "float32_regression",
            [["scaler", {"estimator": "MinMaxScaler"}], ["reg", {"estimator": "LinearRegression"}]],
            TARGETS.astype(np.float32),
            "float32",
            X=X.astype(np.float32),
            X_test=X_TEST.astype(np.float32),
        ),
        fit_case("nested", [["inner", nested], ["clf", LOGISTIC]], LABELS, "int"),
        fit_case(
            "dummy",
            [["scaler", SCALER], ["clf", {"estimator": "DummyClassifier", "params": {"strategy": "prior"}}]],
            LABELS,
            "int",
        ),
        fit_case(
            "dummy_regressor",
            [["scaler", SCALER], ["reg", {"estimator": "DummyRegressor"}]],
            TARGETS,
            "float",
        ),
        fit_case("single_step", [["clf", LOGISTIC]], LABELS, "int"),
    ]


def params_case(name, steps, deep):
    pipeline = build(steps)
    return {
        "name": name,
        "steps": steps,
        "deep": deep,
        "params": [[key, repr(value)] for key, value in pipeline.get_params(deep=deep).items()],
    }


def set_params_case(name, steps, params):
    pipeline = build(steps)
    built = {key: build_step(value) if isinstance(value, dict) or value is None else value for key, value in params}
    if any(key == "steps" for key, _ in params):
        built["steps"] = [(n, build_step(s)) for n, s in dict(params)["steps"]]
    pipeline.set_params(**built)
    return {
        "name": name,
        "steps": steps,
        "set": params,
        "params": [[key, repr(value)] for key, value in pipeline.get_params(deep=True).items()],
    }


def params_cases():
    steps = [["scaler", SCALER], ["clf", {"estimator": "LogisticRegression", "params": {"C": 0.5}}]]
    return {
        "get": [
            params_case("shallow", steps, False),
            params_case("deep", steps, True),
            params_case("passthrough", [["skip", "passthrough"], ["clf", LOGISTIC]], True),
            params_case("none", [["skip", None], ["clf", LOGISTIC]], True),
            params_case(
                "nested",
                [["inner", {"pipeline": [["scale", SCALER]]}], ["clf", LOGISTIC]],
                True,
            ),
        ],
        "set": [
            set_params_case("nested_param", steps, [["clf__C", 2.0], ["scaler__with_mean", False]]),
            set_params_case("replace_step", steps, [["scaler", "passthrough"]]),
            set_params_case("replace_with_estimator", steps, [["scaler", {"estimator": "MinMaxScaler"}]]),
            set_params_case("steps", steps, [["steps", [["only", LOGISTIC]]]]),
            set_params_case("verbose", steps, [["verbose", False]]),
        ],
    }


def error_case(name, function):
    return {"name": name, "error": error(function)}


def error_cases():
    def fit(steps, y=LABELS, **fit_params):
        return lambda: build(steps).fit(X, y, **fit_params)

    fitted_transformers = build([["scaler", SCALER]]).fit(X)
    fitted_classifier = build([["scaler", SCALER], ["clf", LOGISTIC]]).fit(X, LABELS)
    fitted_regressor = build([["reg", {"estimator": "LinearRegression"}]]).fit(X, TARGETS)
    passthrough_first = build([["skip", "passthrough"], ["clf", LOGISTIC]]).fit(X, LABELS)
    cases = [
        error_case("empty", fit([])),
        error_case("duplicate_names", fit([["a", SCALER], ["a", LOGISTIC]])),
        error_case("name_conflict", fit([["memory", SCALER], ["verbose", LOGISTIC]])),
        error_case("double_underscore", fit([["a__b", SCALER], ["clf", LOGISTIC]])),
        error_case("intermediate_string", fit([["a", "foo"], ["clf", LOGISTIC]])),
        error_case("intermediate_integer", fit([["a", 1], ["clf", LOGISTIC]])),
        error_case("intermediate_classifier", fit([["a", LOGISTIC], ["clf", LOGISTIC]])),
        error_case(
            "intermediate_regressor",
            fit([["a", {"estimator": "Ridge", "params": {"alpha": 2.0}}], ["clf", LOGISTIC]]),
        ),
        error_case("last_string", fit([["scaler", SCALER], ["last", "foo"]])),
        error_case("last_integer", fit([["scaler", SCALER], ["last", 3]])),
        error_case("fit_param_without_step", fit([["clf", LOGISTIC]], sample_weight=WEIGHTS)),
        error_case("fit_param_unknown_step", fit([["clf", LOGISTIC]], foo__sample_weight=WEIGHTS)),
        error_case("fit_param_none_step", fit([["skip", None], ["clf", LOGISTIC]], skip__sample_weight=WEIGHTS)),
        error_case(
            "fit_param_unsupported",
            fit([["scaler", {"estimator": "MinMaxScaler"}], ["clf", LOGISTIC]], scaler__sample_weight=WEIGHTS),
        ),
        error_case("missing_target", fit([["scaler", SCALER], ["clf", LOGISTIC]], y=None)),
        error_case("transform_input", lambda: build([["clf", LOGISTIC]], transform_input=["sample_weight"]).fit(X, LABELS)),
        error_case("verbose_type", lambda: build([["clf", LOGISTIC]], verbose="yes").fit(X, LABELS)),
        error_case("memory_type", lambda: build([["clf", LOGISTIC]], memory=1).fit(X, LABELS)),
        error_case("transform_input_type", lambda: build([["clf", LOGISTIC]], transform_input="x").fit(X, LABELS)),
        error_case("steps_type", lambda: Pipeline(steps="x").fit(X, LABELS)),
        error_case("not_fitted_predict", lambda: build([["scaler", SCALER], ["clf", LOGISTIC]]).predict(X)),
        error_case("not_fitted_transform", lambda: build([["scaler", SCALER]]).transform(X)),
        error_case("predict_on_transformers", lambda: fitted_transformers.predict(X)),
        error_case("predict_proba_on_regressor", lambda: fitted_regressor.predict_proba(X)),
        error_case("transform_on_classifier", lambda: fitted_classifier.transform(X)),
        error_case("inverse_transform_on_classifier", lambda: fitted_classifier.inverse_transform(X)),
        error_case("fit_transform_on_classifier", lambda: build([["clf", LOGISTIC]]).fit_transform(X, LABELS)),
        error_case("score_on_transformers", lambda: fitted_transformers.score(X)),
        error_case("classes_of_regressor", lambda: fitted_regressor.classes_),
        error_case("classes_of_passthrough", lambda: build([["scaler", SCALER], ["last", "passthrough"]]).fit(X).classes_),
        error_case("classes_not_fitted", lambda: build([["clf", LOGISTIC]]).classes_),
        error_case("n_features_in_passthrough", lambda: passthrough_first.n_features_in_),
        error_case("n_features_in_not_fitted", lambda: build([["scaler", SCALER]]).n_features_in_),
        error_case("predict_wrong_features", lambda: fitted_classifier.predict(X[:, :2])),
        error_case("set_params_invalid", lambda: build([["scaler", SCALER], ["clf", LOGISTIC]]).set_params(foo=1)),
        error_case(
            "set_params_passthrough_nested",
            lambda: build([["skip", "passthrough"], ["clf", LOGISTIC]]).set_params(skip__copy=False),
        ),
        error_case(
            "set_params_unknown_nested",
            lambda: build([["scaler", SCALER], ["clf", LOGISTIC]]).set_params(clf__foo=1),
        ),
        error_case("getitem_out_of_range", lambda: build([["clf", LOGISTIC]])[3]),
        error_case("getitem_unknown_name", lambda: build([["clf", LOGISTIC]])["foo"]),
        error_case("getitem_step_two", lambda: build([["a", SCALER], ["clf", LOGISTIC]])[::2]),
    ]
    return cases


def make_pipeline_cases():
    specs = [
        [SCALER, LOGISTIC],
        [SCALER, SCALER, {"estimator": "MinMaxScaler"}, SCALER, LOGISTIC],
        ["passthrough", None, LOGISTIC],
        ["passthrough", "passthrough", LOGISTIC],
    ]
    return [
        {"steps": spec, "names": [name for name, _ in make_pipeline(*[build_step(s) for s in spec]).steps]}
        for spec in specs
    ]


def indexing_case():
    pipeline = build([["scaler", SCALER], ["range", {"estimator": "MinMaxScaler"}], ["clf", LOGISTIC]]).fit(
        X, LABELS
    )
    head = pipeline[:2]
    return {
        "steps": [["scaler", SCALER], ["range", {"estimator": "MinMaxScaler"}], ["clf", LOGISTIC]],
        "len": len(pipeline),
        "index": {str(i): type(pipeline[i]).__name__ for i in [0, 1, 2, -1, -3]},
        "names": {name: type(pipeline[name]).__name__ for name in ["scaler", "range", "clf"]},
        "head_names": [name for name, _ in head.steps],
        "head_transform": encode(head.transform(X_TEST)),
        "tail_names": [name for name, _ in pipeline[1:].steps],
        "tail_predict": encode(pipeline[1:].predict(X_TEST)),
    }


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        raise SystemExit(f"scikit-learn {REFERENCE_VERSION} is required, found {sklearn.__version__}")
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "fit": fit_cases(),
        "params": params_cases(),
        "errors": error_cases(),
        "make_pipeline": make_pipeline_cases(),
        "indexing": indexing_case(),
    }
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
