"""Write reference outputs of sklearn.base and sklearn.utils tags.

The estimators defined here have Rust counterparts in
crates/ferrikit-core/tests/sklearn_base.rs with the same parameters.

Usage:
    python base.py OUTPUT_JSON
"""

import dataclasses
import json
import math
import struct
import sys
import warnings

import sklearn
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    DensityMixin,
    MultiOutputMixin,
    OutlierMixin,
    RegressorMixin,
    TransformerMixin,
    clone,
    is_classifier,
    is_clusterer,
    is_outlier_detector,
    is_regressor,
)
from sklearn.utils import get_tags

REFERENCE_VERSION = "1.9.1"


class Leaf(BaseEstimator):
    def __init__(
        self,
        alpha=1.0,
        fit_intercept=True,
        solver="auto",
        max_iter=None,
        hidden=(100,),
        tol=1e-4,
    ):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.max_iter = max_iter
        self.hidden = hidden
        self.tol = tol


class Meta(BaseEstimator):
    def __init__(self, estimator=None, n_rounds=3):
        self.estimator = estimator
        self.n_rounds = n_rounds


class Chain(BaseEstimator):
    def __init__(self, steps, verbose=False):
        self.steps = steps
        self.verbose = verbose


def float_bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


FLOATS = [
    0.0,
    -0.0,
    1.0,
    -2.5,
    0.1,
    0.30000000000000004,
    1 / 3,
    1e-4,
    1e-5,
    1.5e-7,
    3.14159,
    12345.678,
    123456789012345.0,
    1e15,
    9999999999999998.0,
    1e16,
    1.5e16,
    1e22,
    1e100,
    -1e-300,
    5e-324,
    1.7976931348623157e308,
    math.inf,
    -math.inf,
    math.nan,
]

STRINGS = [
    "auto",
    "",
    "it's",
    'say "hi"',
    "both ' and \"",
    "back\\slash",
    "tab\tnew\nline\rreturn",
    "café",
    "\x01\x7f",
]


def float_cases():
    return [{"bits": float_bits(value), "repr": repr(value)} for value in FLOATS]


def string_cases():
    return [{"value": value, "repr": repr(value)} for value in STRINGS]


def repr_cases():
    estimators = {
        "leaf_default": Leaf(),
        "leaf_changed": Leaf(alpha=2.0, solver="lbfgs", max_iter=100, hidden=(50, 20)),
        "leaf_nan": Leaf(alpha=math.nan),
        "leaf_empty_tuple": Leaf(hidden=()),
        "meta_default": Meta(),
        "meta_nested_default": Meta(estimator=Leaf()),
        "meta_nested_changed": Meta(estimator=Leaf(alpha=0.5), n_rounds=5),
        "chain": Chain(steps=[("a", Leaf()), ("b", Leaf(tol=0.1))]),
        "chain_verbose": Chain(steps=[], verbose=True),
    }
    cases = {}
    for name, estimator in estimators.items():
        text = repr(estimator)
        if "\n" in text:
            raise AssertionError(f"{name} does not fit on one line: {text}")
        cases[name] = text
    return cases


def params_list(params):
    return [[key, repr(value)] for key, value in params.items()]


def get_params_cases():
    estimator = Meta(estimator=Leaf(alpha=0.5), n_rounds=5)
    return {
        "shallow": params_list(estimator.get_params(deep=False)),
        "deep": params_list(estimator.get_params(deep=True)),
    }


def run_set_params(estimator, params):
    try:
        estimator.set_params(**params)
    except Exception as error:
        return {"error": type(error).__name__, "message": str(error), "repr": repr(estimator)}
    return {"error": None, "message": None, "repr": repr(estimator)}


def set_params_cases():
    return {
        "simple": run_set_params(Leaf(), {"alpha": 3.0, "solver": "saga"}),
        "nested_after_replacement": run_set_params(
            Meta(), {"estimator": Leaf(), "estimator__alpha": 3.0}
        ),
        "nested": run_set_params(
            Meta(estimator=Leaf()), {"estimator__tol": 0.01, "n_rounds": 7}
        ),
        "unknown": run_set_params(Leaf(), {"beta": 1}),
        "unknown_after_partial_update": run_set_params(
            Leaf(), {"alpha": 5.0, "bogus": 1}
        ),
        "unknown_nested": run_set_params(Meta(estimator=Leaf()), {"estimator__beta": 1}),
        "nested_on_none": run_set_params(Meta(), {"estimator__alpha": 1.0}),
        "nested_on_int": run_set_params(Meta(), {"n_rounds__x": 1.0}),
    }


def clone_cases():
    original = Meta(estimator=Leaf(alpha=0.5), n_rounds=5)
    original.fitted_ = True
    copy = clone(original)
    return {
        "repr": repr(copy),
        "has_fitted_attribute": hasattr(copy, "fitted_"),
        "nested_is_new_object": copy.estimator is not original.estimator,
    }


def mixin_classes():
    def make(name, *mixins):
        return type(name, (*mixins, BaseEstimator), {})

    return {
        "base": make("Base"),
        "classifier": make("Classifier", ClassifierMixin),
        "regressor": make("Regressor", RegressorMixin),
        "clusterer": make("Clusterer", ClusterMixin),
        "transformer": make("Transformer", TransformerMixin),
        "density": make("Density", DensityMixin),
        "outlier": make("Outlier", OutlierMixin),
        "transformer_then_cluster": make("TC", TransformerMixin, ClusterMixin),
        "cluster_then_transformer": make("CT", ClusterMixin, TransformerMixin),
        "multi_output_regressor": make("MOR", MultiOutputMixin, RegressorMixin),
    }


def tags_cases():
    cases = {}
    for name, klass in mixin_classes().items():
        estimator = klass()
        cases[name] = {
            "tags": dataclasses.asdict(get_tags(estimator)),
            "is_classifier": is_classifier(estimator),
            "is_regressor": is_regressor(estimator),
            "is_clusterer": is_clusterer(estimator),
            "is_outlier_detector": is_outlier_detector(estimator),
        }
    return cases


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    warnings.simplefilter("error")
    output = {
        "sklearn_version": sklearn.__version__,
        "floats": float_cases(),
        "strings": string_cases(),
        "repr": repr_cases(),
        "get_params": get_params_cases(),
        "set_params": set_params_cases(),
        "clone": clone_cases(),
        "tags": tags_cases(),
    }
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False)
        file.write("\n")


if __name__ == "__main__":
    main()
