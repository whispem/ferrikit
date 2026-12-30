"""Export fitted scikit-learn estimators to ferrikit model files, and load
them back.

A model file is a JSON document with the parameters and the fitted
attributes of an estimator. ferrikit loads it with the `from_model_file`
constructor of the estimator, to predict in Rust with a model trained in
Python. ferrikit also writes model files of the estimators it fits, which
`load` turns into scikit-learn estimators. The file holds no code, so unlike
a pickle it is safe to load.

Supported estimators: ElasticNet, GaussianNB, KNeighborsClassifier (fitted
on one output), KNeighborsRegressor, Lasso, LinearRegression, LogisticRegression,
MaxAbsScaler, MinMaxScaler, NearestNeighbors, Ridge, RobustScaler and
StandardScaler, and Pipeline of them, whose fitted steps are written as
model files of their own. The files of the nearest neighbors estimators
hold their training samples.

The file does not keep `feature_names_in_`: ferrikit takes arrays, whose
columns must be in the order used for fitting.

Usage from Python:

    from ferrikit_export import export, load
    export(fitted_estimator, "model.json")
    estimator = load("model.json")

The format is described in the documentation of
`ferrikit_core::model_file`. This file only needs NumPy and scikit-learn.
"""

import json
import math
import numbers

import numpy as np
import sklearn
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

__all__ = ["FORMAT", "FORMAT_VERSION", "to_dict", "dumps", "export", "from_dict", "loads", "load"]

FORMAT = "ferrikit-sklearn-model"
FORMAT_VERSION = 1

# The attributes exported for each estimator: those that every fit sets,
# then those that only some fits set, such as rank_ of LinearRegression,
# which positive=True leaves unset.
_NEIGHBORS = ["_fit_X", "n_samples_fit_", "n_features_in_", "effective_metric_", "_fit_method"]

SUPPORTED = {
    ElasticNet: (["coef_", "intercept_", "n_iter_", "dual_gap_", "n_features_in_"], []),
    GaussianNB: (
        ["classes_", "theta_", "var_", "class_count_", "class_prior_", "epsilon_", "n_features_in_"],
        [],
    ),
    KNeighborsClassifier: (_NEIGHBORS + ["_y", "classes_"], []),
    KNeighborsRegressor: (_NEIGHBORS + ["_y"], []),
    NearestNeighbors: (_NEIGHBORS, []),
    Lasso: (["coef_", "intercept_", "n_iter_", "dual_gap_", "n_features_in_"], []),
    LinearRegression: (["coef_", "intercept_", "n_features_in_"], ["rank_", "singular_"]),
    LogisticRegression: (["classes_", "coef_", "intercept_", "n_iter_", "n_features_in_"], []),
    MaxAbsScaler: (["max_abs_", "scale_", "n_samples_seen_", "n_features_in_"], []),
    Pipeline: ([], []),
    MinMaxScaler: (
        [
            "min_",
            "scale_",
            "data_min_",
            "data_max_",
            "data_range_",
            "n_samples_seen_",
            "n_features_in_",
        ],
        [],
    ),
    Ridge: (["coef_", "intercept_", "n_iter_", "solver_", "n_features_in_"], []),
    RobustScaler: (["center_", "scale_", "n_features_in_"], []),
    StandardScaler: (["mean_", "var_", "scale_", "n_samples_seen_", "n_features_in_"], []),
}


def _float(value):
    value = float(value)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _param(name, value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None if value is None else bool(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        value = float(value)
        return value if math.isfinite(value) else {"float": _float(value)}
    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        return {"tuple": [_param(name, v) for v in value]}
    if isinstance(value, list):
        return {"list": [_param(name, v) for v in value]}
    if isinstance(value, np.ndarray) and value.ndim == 1:
        return {"list": [_param(name, v) for v in value.tolist()]}
    if isinstance(value, dict):
        return {"dict": [[_param(name, k), _param(name, v)] for k, v in value.items()]}
    if type(value) in SUPPORTED:
        # A fitted step of a Pipeline.
        return {"model": to_dict(value)}
    raise TypeError(
        f"Cannot export the parameter {name!r}: values of type "
        f"{type(value).__name__} are not supported."
    )


def _array(name, value):
    array = np.asarray(value)
    if array.dtype.kind == "f":
        if array.dtype not in (np.float64, np.float32):
            raise TypeError(f"Cannot export {name}: dtype {array.dtype} is not supported.")
        dtype = array.dtype.name
        data = [_float(v) for v in array.ravel().tolist()]
    elif array.dtype.kind in "iu":
        dtype = array.dtype.name
        data = [int(v) for v in array.ravel().tolist()]
    elif array.dtype.kind == "b":
        dtype = "bool"
        data = [bool(v) for v in array.ravel().tolist()]
    elif array.dtype.kind in "UO" and all(isinstance(v, str) for v in array.ravel()):
        dtype = "str"
        data = [str(v) for v in array.ravel().tolist()]
    else:
        raise TypeError(f"Cannot export {name}: dtype {array.dtype} is not supported.")
    return {"shape": list(array.shape), "dtype": dtype, "data": data}


def _attribute(name, value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"Cannot export {name}: booleans are not supported.")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return _float(value)
    if isinstance(value, str):
        return value
    return _array(name, value)


def to_dict(estimator):
    """The model file of a fitted estimator, as a dictionary."""
    attributes = SUPPORTED.get(type(estimator))
    if attributes is None:
        supported = ", ".join(sorted(cls.__name__ for cls in SUPPORTED))
        raise TypeError(
            f"Cannot export a {type(estimator).__name__}: the supported estimators "
            f"are {supported}."
        )
    check_is_fitted(estimator)
    if isinstance(estimator, KNeighborsClassifier) and estimator.outputs_2d_:
        raise TypeError("Cannot export a KNeighborsClassifier fitted on several outputs.")
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "estimator": type(estimator).__name__,
        "sklearn_version": sklearn.__version__,
        "params": {
            name: _param(name, value)
            for name, value in sorted(estimator.get_params(deep=False).items())
        },
        "attributes": {
            name: _attribute(name, getattr(estimator, name))
            for name in attributes[0] + [n for n in attributes[1] if hasattr(estimator, n)]
        },
    }


def dumps(estimator):
    """The model file of a fitted estimator, as JSON text."""
    return json.dumps(to_dict(estimator), allow_nan=False)


def export(estimator, path):
    """Writes the model file of a fitted estimator to `path`."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps(estimator))
        f.write("\n")


_NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}


def _decode_param(value):
    if not isinstance(value, dict):
        return value
    ((kind, inner),) = value.items()
    if kind == "float":
        return float(inner)
    if kind == "tuple":
        return tuple(_decode_param(v) for v in inner)
    if kind == "list":
        return [_decode_param(v) for v in inner]
    if kind == "dict":
        return {_decode_param(k): _decode_param(v) for k, v in inner}
    if kind == "model":
        return from_dict(inner)
    raise ValueError(f"Unknown parameter value of kind {kind!r}.")


def _decode_attribute(value):
    if not isinstance(value, dict):
        # A number, a non-finite float or a string attribute such as solver_.
        if isinstance(value, str) and value in _NON_FINITE:
            return _NON_FINITE[value]
        return value
    dtype = value["dtype"]
    if dtype == "str":
        array = np.asarray(value["data"], dtype=str)
    elif dtype == "bool":
        array = np.asarray(value["data"], dtype=bool)
    elif dtype.startswith("float"):
        array = np.asarray([float(v) for v in value["data"]], dtype=np.float64).astype(dtype)
    else:
        array = np.asarray(value["data"], dtype=dtype)
    return array.reshape(value["shape"])


_BY_NAME = {cls.__name__: cls for cls in SUPPORTED}


def from_dict(document):
    """The scikit-learn estimator of a model file given as a dictionary.

    Neighbors estimators are refitted on the training samples of the file,
    which rebuilds their search trees; the others get their fitted
    attributes.
    """
    if document.get("format") != FORMAT:
        raise ValueError(f"Not a model file: the format must be {FORMAT!r}.")
    if document.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Model file format version {document.get('format_version')!r} is not supported.")
    name = document["estimator"]
    cls = _BY_NAME.get(name)
    if cls is None:
        raise TypeError(f"Cannot load a {name}.")
    estimator = cls(**{k: _decode_param(v) for k, v in document["params"].items()})
    attributes = {k: _decode_attribute(v) for k, v in document["attributes"].items()}
    expected = SUPPORTED[cls]
    missing = [a for a in expected[0] if a not in attributes]
    unknown = [a for a in attributes if a not in expected[0] + expected[1]]
    if missing or unknown:
        raise ValueError(f"Invalid model file of a {name}: missing {missing}, unknown {unknown}.")
    if cls is KNeighborsClassifier:
        estimator.fit(attributes["_fit_X"], attributes["classes_"][attributes["_y"]])
    elif cls is KNeighborsRegressor:
        estimator.fit(attributes["_fit_X"], attributes["_y"])
    elif cls is NearestNeighbors:
        estimator.fit(attributes["_fit_X"])
    else:
        for key, value in attributes.items():
            setattr(estimator, key, value)
    return estimator


def loads(text):
    """The scikit-learn estimator of a model file given as JSON text."""
    return from_dict(json.loads(text))


def load(path):
    """Reads the model file at `path` into a scikit-learn estimator."""
    with open(path, encoding="utf-8") as f:
        return loads(f.read())
