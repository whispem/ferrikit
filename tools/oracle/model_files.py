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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler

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


def scaler_case(name, params, X, X_test, sample_weight=None):
    model = StandardScaler(**params).fit(X, sample_weight=sample_weight)
    exported = ferrikit_export.to_dict(model)
    # partial_fit continues from n_samples_seen_, mean_ and var_.
    updated = StandardScaler(**params).fit(X, sample_weight=sample_weight)
    updated.partial_fit(X_test)
    return {
        "name": name,
        "estimator": "StandardScaler",
        "model": exported,
        "X_test": encode(X_test),
        # copy=False transforms in place: each call gets its own copy.
        "transform": encode(model.transform(X_test.copy())),
        "inverse_transform": encode(model.inverse_transform(X_test.copy())),
        "partial_fit": ferrikit_export.to_dict(updated)["attributes"],
    }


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
        lambda: ferrikit_export.to_dict(MinMaxScaler().fit(X)),
        TypeError,
        "Cannot export a MinMaxScaler: the supported estimators are "
        "LogisticRegression, StandardScaler.",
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
    text = ferrikit_export.dumps(StandardScaler().fit(X))
    assert json.loads(text)["sklearn_version"] == REFERENCE_VERSION


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        raise SystemExit(f"scikit-learn {REFERENCE_VERSION} is required, found {sklearn.__version__}")
    check_exporter_errors()
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "cases": scaler_cases() + logistic_cases(),
    }
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
