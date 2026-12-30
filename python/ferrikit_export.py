"""Export fitted scikit-learn estimators to ferrikit model files.

A model file is a JSON document with the parameters and the fitted
attributes of an estimator. ferrikit loads it with the `from_model_file`
constructor of the estimator, to predict in Rust with a model trained in
Python. The file holds no code, so unlike a pickle it is safe to load.

Supported estimators: ElasticNet, KNeighborsClassifier (fitted on one
output), KNeighborsRegressor, Lasso, LinearRegression, LogisticRegression,
MaxAbsScaler, MinMaxScaler, NearestNeighbors, Ridge, RobustScaler and
StandardScaler, and Pipeline of them, whose fitted steps are written as
model files of their own. The files of the nearest neighbors estimators
hold their training samples.

The file does not keep `feature_names_in_`: ferrikit takes arrays, whose
columns must be in the order used for fitting.

Usage from Python:

    from ferrikit_export import export
    export(fitted_estimator, "model.json")

The format is described in the documentation of
`ferrikit_core::model_file`. This file only needs NumPy and scikit-learn.
"""

import json
import math
import numbers

import numpy as np
import sklearn
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

__all__ = ["FORMAT", "FORMAT_VERSION", "to_dict", "dumps", "export"]

FORMAT = "ferrikit-sklearn-model"
FORMAT_VERSION = 1

# The attributes exported for each estimator: those that every fit sets,
# then those that only some fits set, such as rank_ of LinearRegression,
# which positive=True leaves unset.
_NEIGHBORS = ["_fit_X", "n_samples_fit_", "n_features_in_", "effective_metric_", "_fit_method"]

SUPPORTED = {
    ElasticNet: (["coef_", "intercept_", "n_iter_", "dual_gap_", "n_features_in_"], []),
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
