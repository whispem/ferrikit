"""Write reference outputs of sklearn.compose.ColumnTransformer.

Each case builds a ColumnTransformer of scikit-learn 1.9.1 from a
description of its transformers, fits it and records fit_transform,
transform on test data, transformers_, output_indices_, the output feature
names, the representation and the parameters. Error cases record the class
and message of the exception.

A transformer is described as a list: ["StandardScaler", {params}], the
strings "drop" and "passthrough", or ["Pipeline", [transformers]]. Columns
are an integer, a list of integers or booleans, or {"slice": [start, stop,
step]}.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python column_transformer.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

REFERENCE_VERSION = "1.9.1"
TRANSFORMERS = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "MaxAbsScaler": MaxAbsScaler,
    "RobustScaler": RobustScaler,
    "LogisticRegression": LogisticRegression,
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


def build_transformer(spec):
    if isinstance(spec, str):
        return spec
    name, arg = spec
    if name == "Pipeline":
        return make_pipeline(*[build_transformer(s) for s in arg])
    params = {k: (tuple(v) if isinstance(v, list) else v) for k, v in arg.items()}
    return TRANSFORMERS[name](**params)


def build_columns(spec):
    if isinstance(spec, dict):
        return slice(*spec["slice"])
    return spec


def build(transformers, params):
    params = dict(params)
    if "remainder" in params:
        params["remainder"] = build_transformer(params["remainder"])
    return ColumnTransformer(
        [(name, build_transformer(t), build_columns(c)) for name, t, c in transformers], **params
    )


def describe(trans):
    if isinstance(trans, str):
        return trans
    if isinstance(trans, FunctionTransformer):
        return "passthrough"
    return repr(trans)


def columns_json(columns):
    if isinstance(columns, slice):
        return {"slice": [columns.start, columns.stop, columns.step]}
    if isinstance(columns, np.ndarray):
        return columns.tolist()
    return columns


def data(seed, n_samples, n_features, dtype=np.float64):
    rng = np.random.RandomState(seed)
    scales = rng.uniform(0.5, 3.0, n_features)
    offsets = rng.uniform(-2.0, 2.0, n_features)
    return (rng.randn(n_samples, n_features) * scales + offsets).astype(dtype)


def case(name, transformers, params, X, X_test, input_features=None):
    model = build(transformers, params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = model.fit_transform(X)
        transformed = model.transform(X_test)
        names = model.get_feature_names_out()
        named = model.get_feature_names_out(input_features) if input_features else None
    out = {
        "name": name,
        "transformers": transformers,
        "params": params,
        "X": encode(X),
        "X_test": encode(X_test),
        "fit_transform": encode(fitted),
        "transform": encode(transformed),
        "transformers_": [[n, describe(t), columns_json(c)] for n, t, c in model.transformers_],
        # fit_transform returns early, without output_indices_, when nothing
        # is transformed.
        "output_indices_": (
            {k: [v.start, v.stop] for k, v in model.output_indices_.items()}
            if hasattr(model, "output_indices_")
            else None
        ),
        "feature_names_out": [str(n) for n in names],
        "n_features_in_": model.n_features_in_,
        "repr": repr(model),
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
    }
    if input_features:
        out["input_features"] = input_features
        out["named_feature_names_out"] = [str(n) for n in named]
    return out


def fit_cases():
    X = data(0, 20, 5)
    X_test = data(1, 6, 5)
    nan_X = X.copy()
    nan_X[[2, 7], 1] = np.nan
    nan_X[4, 3] = np.nan
    S = ["StandardScaler", {}]
    M = ["MinMaxScaler", {}]
    return [
        case("two_scalers", [["std", S, [0, 1]], ["range", M, [3]]], {}, X, X_test),
        case("remainder_passthrough", [["std", S, [0, 2]]], {"remainder": "passthrough"}, X, X_test),
        case("remainder_estimator", [["std", S, [4]]], {"remainder": ["RobustScaler", {}]}, X, X_test),
        case(
            "drop_and_empty",
            [["std", S, [0, 2]], ["gone", "drop", [1]], ["none", M, []]],
            {"remainder": M},
            X,
            X_test,
        ),
        case("passthrough_transformer", [["keep", "passthrough", [1, 3]], ["std", S, [0]]], {}, X, X_test),
        case("slices", [["first", S, {"slice": [0, 2, None]}], ["odd", M, {"slice": [1, None, 2]}]], {}, X, X_test),
        case("negative_indices", [["last", S, [-1, -2]]], {"remainder": "passthrough"}, X, X_test),
        case(
            "boolean_masks",
            [["mask", S, [True, False, True, False, False]]],
            {"remainder": "passthrough"},
            X,
            X_test,
        ),
        case("overlapping_columns", [["a", S, [0, 1]], ["b", M, [1, 2]], ["c", S, [0, 0]]], {}, X, X_test),
        case(
            "weights",
            [["std", S, [0, 1]], ["range", M, [2]]],
            {"transformer_weights": {"std": 2.5, "range": 0.5}, "remainder": "passthrough"},
            X,
            X_test,
        ),
        case(
            "pipeline_transformer",
            [["prep", ["Pipeline", [S, ["MinMaxScaler", {"feature_range": [-1, 1]}]]], [0, 3]]],
            {"remainder": "drop"},
            X,
            X_test,
        ),
        case(
            "feature_names_plain",
            [["std", S, [0, 1]], ["range", M, [3]]],
            {"verbose_feature_names_out": False, "remainder": "passthrough"},
            X,
            X_test,
            input_features=["a", "b", "c", "d", "e"],
        ),
        case(
            "feature_names_format",
            [["std", S, [4]]],
            {"verbose_feature_names_out": "{feature_name}@{transformer_name}", "remainder": "passthrough"},
            X,
            X_test,
            input_features=["a", "b", "c", "d", "e"],
        ),
        case("missing_values", [["std", S, [1, 3]], ["abs", ["MaxAbsScaler", {}], [0]]], {"remainder": "passthrough"}, nan_X, X_test),
        case("float32", [["std", S, [0, 1]]], {"remainder": "passthrough"}, X.astype(np.float32), X_test.astype(np.float32)),
        case("float32_with_float64_output", [["std", S, [0, 1]]], {"remainder": M}, X.astype(np.float32), X_test.astype(np.float32)),
        case("no_transformers", [], {"remainder": "passthrough"}, X, X_test),
        case("nothing_left", [["gone", "drop", [0, 1, 2, 3, 4]]], {}, X, X_test),
    ]


def pipeline_cases():
    X = data(2, 40, 4)
    X_test = data(3, 8, 4)
    y = (X[:, 0] - X[:, 2] + np.random.RandomState(4).randn(40) * 0.5 > 0).astype(np.int64)
    model = make_pipeline(
        ColumnTransformer([("std", StandardScaler(), [0, 2]), ("range", MinMaxScaler(), [1])]),
        LogisticRegression(),
    ).fit(X, y)
    return [
        {
            # L-BFGS-B depends on the summation order of BLAS.
            "fixture_rtol": 1e-6,
            "fixture_atol": 1e-6,
            "name": "column_transformer_then_logistic",
            "X": encode(X),
            "y": encode(y),
            "X_test": encode(X_test),
            "predict": encode(model.predict(X_test)),
            "predict_proba": encode(model.predict_proba(X_test)),
        }
    ]


def make_cases():
    model = make_column_transformer(
        (StandardScaler(), [0]),
        (StandardScaler(), [1]),
        ("passthrough", [2]),
        (MinMaxScaler(), [3]),
        ("drop", [4]),
        remainder="passthrough",
    )
    return {
        "names": [name for name, _, _ in model.transformers],
        "repr": repr(model),
    }


def error(function):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            function()
    except Exception as exc:  # noqa: BLE001
        return {"type": type(exc).__name__, "message": str(exc)}
    raise AssertionError("no error")


def error_cases():
    X = data(5, 8, 4)
    return [
        {"name": name, "error": error(function)}
        for name, function in [
            ("scalar_column", lambda: ColumnTransformer([("a", StandardScaler(), 0)]).fit(X)),
            ("scalar_passthrough", lambda: ColumnTransformer([("a", "passthrough", 0)]).fit(X)),
            ("index_too_large", lambda: ColumnTransformer([("a", StandardScaler(), [5])]).fit(X)),
            ("index_too_small", lambda: ColumnTransformer([("a", StandardScaler(), [-5])]).fit(X)),
            ("mask_length", lambda: ColumnTransformer([("a", StandardScaler(), [True, False])]).fit(X)),
            (
                "duplicate_names",
                lambda: ColumnTransformer([("a", StandardScaler(), [0]), ("a", MinMaxScaler(), [1])]).fit(X),
            ),
            ("double_underscore", lambda: ColumnTransformer([("a__b", StandardScaler(), [0])]).fit(X)),
            ("name_conflict", lambda: ColumnTransformer([("remainder", StandardScaler(), [0])]).fit(X)),
            ("not_a_transformer", lambda: ColumnTransformer([("a", LogisticRegression(), [0])]).fit(X)),
            ("sparse_threshold", lambda: ColumnTransformer([("a", StandardScaler(), [0])], sparse_threshold=2).fit(X)),
            ("wrong_features", lambda: ColumnTransformer([("a", StandardScaler(), [0])]).fit(X).transform(X[:, :3])),
            ("not_fitted", lambda: ColumnTransformer([("a", StandardScaler(), [0])]).transform(X)),
            (
                "names_not_unique",
                lambda: ColumnTransformer(
                    [("a", StandardScaler(), [0]), ("b", MinMaxScaler(), [0])], verbose_feature_names_out=False
                )
                .fit(X)
                .get_feature_names_out(),
            ),
            (
                "input_features_length",
                lambda: ColumnTransformer([("a", StandardScaler(), [0])]).fit(X).get_feature_names_out(["p", "q"]),
            ),
        ]
    ]


def params_cases():
    model = ColumnTransformer([("a", StandardScaler(), [0])])
    return {
        "shallow": [[key, repr(value)] for key, value in model.get_params(deep=False).items()],
        "deep": [key for key in model.get_params(deep=True)],
    }


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        raise SystemExit(f"scikit-learn {REFERENCE_VERSION} is required, found {sklearn.__version__}")
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "fit": fit_cases(),
        "pipeline": pipeline_cases(),
        "make_column_transformer": make_cases(),
        "errors": error_cases(),
        "params": params_cases(),
    }
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
