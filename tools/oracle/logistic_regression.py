"""Write reference outputs of sklearn.linear_model.LogisticRegression.

Each case sets parameters, fits one or more times (warm starts refit) and
records the fitted attributes and the outputs of decision_function,
predict_proba, predict_log_proba, predict and score on test data, with the
warnings and errors of every call.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf". Parameters that JSON cannot hold are
written as {"float": "inf"} and {"dict": [[key, value], ...]}.

Usage:
    python logistic_regression.py OUTPUT_JSON
"""

import json
import math
import re
import sys
import warnings

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

REFERENCE_VERSION = "1.9.1"

# float32 fits round every evaluation to float32, and NumPy SIMD and BLAS
# kernels round by CPU: their solutions are compared at this tolerance.
FLOAT32_RTOL = 1e-4
# Solutions of L-BFGS-B are determined to about the square root of ftol and
# their iterations depend on the summation order of BLAS.
FLOAT64_RTOL = 1e-6
# Ill-conditioned problems stop at solutions that differ by up to tol over
# the smallest curvature of the loss.
ILL_CONDITIONED_RTOL = 1e-2


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def encode(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        dtype = "str" if value.dtype.kind == "U" else str(value.dtype)
        return {"shape": list(value.shape), "dtype": dtype, "data": [scalar(v) for v in value.reshape(-1).tolist()]}
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return scalar(value.item())
    return scalar(value)


def param(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": scalar(value)}
    if isinstance(value, dict):
        return {"dict": [[k, v] for k, v in value.items()]}
    return value


def normalize_message(message):
    match = re.search(r"among \{([^}]*)\}", message)
    if match:
        options = ", ".join(sorted(match.group(1).split(", ")))
        message = message[: match.start(1)] + options + message[match.end(1) :]
    return message


def call(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = function()
            error = None
        except Exception as exc:
            result = None
            error = {"class": type(exc).__name__, "message": normalize_message(str(exc))}
    return {
        "error": error,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
        "result": encode(result),
    }


def blobs(rng, n_samples, n_features, n_classes, spread=1.0, scale=None):
    centers = rng.uniform(-3.0, 3.0, (n_classes, n_features))
    y = np.arange(n_samples) % n_classes
    rng.shuffle(y)
    x = centers[y] + spread * rng.standard_normal((n_samples, n_features))
    if scale is not None:
        x = x * scale
    return x, y


CASES = []
DATASETS = {}


def dataset(array):
    """Name of an array in the shared datasets, which every case refers to."""
    array = np.asarray(array)
    for name, existing in DATASETS.items():
        if existing.shape == array.shape and existing.dtype == array.dtype and np.array_equal(
                existing, array, equal_nan=existing.dtype.kind == "f"):
            return name
    name = f"a{len(DATASETS)}"
    DATASETS[name] = array
    return name


def add(name, x, y, params=None, fits=None, sample_weight=None, x_test=None, x_dtype="float64",
        labels=None, test_dtype=None, ill_conditioned=False, unsupported=None):
    """A case fits `fits` times; each fit is a dict of parameter updates.

    `y` holds class indices, or the labels themselves when `labels` is None.
    """
    x = np.asarray(x, dtype=float)
    x_test = x if x_test is None else np.asarray(x_test, dtype=float)
    CASES.append({
        "name": name,
        "x": dataset(x),
        "y": dataset(np.asarray(y)),
        "labels": labels,
        "x_dtype": x_dtype,
        "test_dtype": test_dtype or x_dtype,
        "params": params or {},
        "fits": fits or [{}],
        "sample_weight": None if sample_weight is None else dataset(np.asarray(sample_weight, dtype=float)),
        "x_test": dataset(x_test),
        "ill_conditioned": ill_conditioned,
        "unsupported": unsupported,
    })


def materialize(case):
    x = DATASETS[case["x"]].astype(case["x_dtype"])
    y = DATASETS[case["y"]]
    if case["labels"] is not None:
        y = np.asarray(case["labels"])[y]
    sample_weight = None if case["sample_weight"] is None else DATASETS[case["sample_weight"]]
    x_test = DATASETS[case["x_test"]].astype(case["test_dtype"])
    return x, y, sample_weight, x_test


def build_cases():
    rng = np.random.RandomState(0)
    x2, y2 = blobs(rng, 60, 3, 2, spread=2.0)
    x3, y3 = blobs(rng, 90, 4, 3, spread=1.5)
    x4, y4 = blobs(rng, 80, 2, 4, spread=1.0)
    x_test2 = rng.standard_normal((12, 3)) * 3.0
    x_test3 = rng.standard_normal((12, 4)) * 3.0
    weights2 = rng.uniform(0.2, 3.0, 60)
    weights3 = rng.uniform(0.2, 3.0, 90)
    zero_weights = weights3.copy()
    zero_weights[::7] = 0.0

    add("binary_default", x2, y2, x_test=x_test2)
    add("multiclass_default", x3, y3, x_test=x_test3)
    add("four_classes", x4, y4)
    for c in (0.01, 100.0, math.inf):
        add(f"binary_C_{c}", x2, y2, {"C": c}, x_test=x_test2)
        add(f"multiclass_C_{c}", x3, y3, {"C": c}, x_test=x_test3)
    # Without an intercept a zero row scores exactly 0: predict takes
    # classes_[0] for two classes and the first maximum otherwise.
    zero_row2 = np.vstack([x_test2, np.zeros((1, 3))])
    zero_row3 = np.vstack([x_test3, np.zeros((1, 4))])
    add("binary_no_intercept", x2, y2, {"fit_intercept": False}, x_test=zero_row2)
    add("multiclass_no_intercept", x3, y3, {"fit_intercept": False}, x_test=zero_row3)
    add("binary_sample_weight", x2, y2, sample_weight=weights2, x_test=x_test2)
    add("multiclass_sample_weight", x3, y3, sample_weight=weights3, x_test=x_test3)
    add("multiclass_zero_weights", x3, y3, sample_weight=zero_weights)
    add("binary_balanced", x2[:45], y2[:45] * (np.arange(45) % 3 == 0), {"class_weight": "balanced"})
    add("multiclass_balanced", x3, y3, {"class_weight": "balanced"}, sample_weight=weights3)
    add("binary_class_weight_dict", x2, y2, {"class_weight": {0: 2.5}})
    add("multiclass_class_weight_dict", x3, y3, {"class_weight": {0: 0.5, 1: 2.0, 2: 1.0}})
    add("class_weight_empty_dict", x3, y3, {"class_weight": {}})
    add("class_weight_missing_class", x3, y3, {"class_weight": {0: 2.0, 7: 1.0}})
    add("class_weight_string_labels", x3, y3, {"class_weight": {"b": 3.0}}, labels=["a", "b", "c"])
    add("class_weight_string_keys_for_ints", x3, y3, {"class_weight": {"a": 3.0}})
    add("class_weight_float_labels", x3, y3, {"class_weight": {1: 3.0}}, labels=[1.0, 3.0, 5.0])
    add("string_labels", x3, y3, labels=["cat", "dog", "emu"], x_test=x_test3)
    add("binary_string_labels", x2, y2, labels=["no", "yes"], x_test=x_test2)
    add("float_labels", x3, y3, labels=[-1.0, 2.0, 7.0])
    add("bool_labels", x2, y2, labels=[False, True])
    add("negative_int_labels", x3, y3, labels=[-5, 0, 12])
    add("tol_1e-8", x3, y3, {"tol": 1e-8})
    add("tol_0.1", x3, y3, {"tol": 0.1})
    add("max_iter_0", x3, y3, {"max_iter": 0})
    add("max_iter_1", x2, y2, {"max_iter": 1})
    add("max_iter_5", x3, y3, {"max_iter": 5})
    add("unscaled_features", x3, y3, {"max_iter": 30}, x_test=x_test3 * 1000.0)
    # Badly scaled features need many iterations, along which the rounding of
    # each step changes the path. The solver stops once the projected
    # gradient is below tol, which fixes the solution only to about tol
    # over the smallest curvature: these cases are compared loosely.
    add("unscaled_converges", x3 * np.array([1.0, 30.0, 0.1, 5.0]), y3, {"max_iter": 1000},
        ill_conditioned=True)
    add("unscaled_converges_slowly", x3 * np.array([1.0, 100.0, 1.0, 1.0]), y3, {"max_iter": 1000},
        ill_conditioned=True)
    add("separable", np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0, 0, 1, 1]), {"C": 1e6})
    add("warm_start", x3, y3, {"warm_start": True, "max_iter": 3}, fits=[{}, {}, {}])
    add("warm_start_binary", x2, y2, {"warm_start": True, "max_iter": 2}, fits=[{}, {}])
    add("warm_start_off", x3, y3, {"max_iter": 3}, fits=[{}, {}])
    add("warm_start_changed_intercept", x3, y3, {"warm_start": True, "max_iter": 4},
        fits=[{}, {"fit_intercept": False}])
    add("float32_binary", x2, y2, x_test=x_test2, x_dtype="float32")
    add("float32_multiclass", x3, y3, x_test=x_test3, x_dtype="float32")
    add("float32_weighted", x3, y3, {"class_weight": "balanced"}, sample_weight=weights3, x_dtype="float32")
    add("float32_fit_float64_test", x3, y3, x_test=x_test3, x_dtype="float32", test_dtype="float64")
    add("float64_fit_float32_test", x3, y3, x_test=x_test3, test_dtype="float32")
    add("one_feature", x2[:, :1], y2)
    add("one_sample_per_class", x3[:3], np.array([0, 1, 2]))
    # Probabilities that underflow to zero: log warns.
    add("extreme_scores", x2 * 50.0, y2, {"C": 1e4}, x_test=x_test2 * 100.0)
    # Deprecated and inconsistent parameters.
    add("penalty_l2", x2, y2, {"penalty": "l2"})
    add("penalty_none", x2, y2, {"penalty": None})
    add("penalty_none_with_C", x2, y2, {"penalty": None, "C": 2.0})
    add("penalty_l2_with_l1_ratio", x2, y2, {"penalty": "l2", "l1_ratio": 0.5})
    add("penalty_l2_l1_ratio_none", x2, y2, {"penalty": "l2", "l1_ratio": None})
    add("l1_ratio_none", x2, y2, {"l1_ratio": None})
    add("n_jobs", x2, y2, {"n_jobs": 2})
    add("verbose", x2, y2, {"verbose": 1})
    add("random_state", x2, y2, {"random_state": 3})
    # Errors of _check_solver and fit.
    add("penalty_l1", x2, y2, {"penalty": "l1"})
    add("l1_ratio_one", x2, y2, {"l1_ratio": 1.0})
    add("l1_ratio_half", x2, y2, {"l1_ratio": 0.5})
    add("penalty_elasticnet", x2, y2, {"penalty": "elasticnet", "l1_ratio": 0.5})
    add("dual", x2, y2, {"dual": True})
    add("newton_cg_l1", x2, y2, {"solver": "newton-cg", "l1_ratio": 1.0})
    add("liblinear_no_penalty", x2, y2, {"solver": "liblinear", "C": math.inf})
    add("sag_elasticnet_none", x2, y2, {"solver": "sag", "penalty": "elasticnet", "l1_ratio": None})
    # Solvers that ferrikit does not support yet: the parameter checks and
    # their warnings come first, then ferrikit fails with Unsupported.
    # `unsupported` counts the warnings emitted before the solver starts.
    # saga shuffles the samples: a fixed random_state keeps the fixture stable.
    add("saga_l1", x2, y2, {"solver": "saga", "penalty": "l1", "max_iter": 5, "random_state": 0},
        unsupported=2)
    add("saga_elasticnet", x2, y2, {"solver": "saga", "l1_ratio": 0.5, "max_iter": 5, "random_state": 0},
        unsupported=0)
    add("liblinear", x2, y2, {"solver": "liblinear"}, unsupported=0)
    add("liblinear_elasticnet", x2, y2, {"solver": "liblinear", "l1_ratio": 0.3})
    add("newton_cholesky", x3, y3, {"solver": "newton-cholesky"}, unsupported=0)
    add("single_class", x2, np.zeros(60, dtype=int))
    add("single_string_class", x2, np.zeros(60, dtype=int), labels=["only"])
    add("continuous_target", x2, rng.standard_normal(60))
    add("many_classes", rng.standard_normal((30, 2)), np.arange(30) % 20)
    # 13 classes for 25 samples: more than round(12.5) = 12, rounded to even.
    add("many_classes_threshold", rng.standard_normal((25, 2)), np.arange(25) % 13)
    add("many_classes_below_threshold", rng.standard_normal((25, 2)), np.arange(25) % 12)
    add("sample_weight_length", x2, y2, sample_weight=np.ones(5))
    add("negative_sample_weight", x2, y2, sample_weight=-weights2)
    add("nan_features", np.where(np.arange(180).reshape(60, 3) == 4, np.nan, x2), y2)
    add("warm_start_class_change", np.vstack([x3, x3]), np.concatenate([y3, y3]),
        {"warm_start": True}, fits=[{}, {"__data__": "binary"}])
    add("warm_start_features_change", x3, y3, {"warm_start": True}, fits=[{}, {"__data__": "fewer_features"}])
    for name, value in (("C", 0.0), ("C", -1.0), ("tol", -1.0), ("intercept_scaling", 0.0), ("l1_ratio", 2.0),
                        ("max_iter", -1), ("verbose", -1)):
        add(f"invalid_{name}_{value}", x2, y2, {name: value})


def run(case):
    x, y, sample_weight, x_test = materialize(case)
    model = LogisticRegression(**case["params"])
    fits = []
    for update in case["fits"]:
        data = update.get("__data__")
        params = {k: v for k, v in update.items() if k != "__data__"}
        model.set_params(**params)
        fx, fy = x, y
        if data == "binary":
            fy = (y == y[0]).astype(y.dtype)
        elif data == "fewer_features":
            fx = x[:, :-1]
        outcome = call(lambda: model.fit(fx, fy, sample_weight=sample_weight))
        outcome["update"] = {k: param(v) for k, v in params.items()}
        outcome["data"] = data
        if outcome["error"] is None:
            outcome["result"] = {
                "classes": encode(model.classes_),
                "coef": encode(model.coef_),
                "intercept": encode(model.intercept_),
                # Ill-conditioned fits take a CPU-dependent number of
                # iterations: two GitHub runners gave 123 and 129.
                "n_iter": None if case["ill_conditioned"] else encode(model.n_iter_),
            }
        fits.append(outcome)
    entry = {
        "name": case["name"],
        "params": {k: param(v) for k, v in case["params"].items()},
        "x": case["x"],
        "y": case["y"],
        "labels": case["labels"],
        "label_dtype": "str" if y.dtype.kind == "U" else str(y.dtype),
        "x_dtype": case["x_dtype"],
        "test_dtype": case["test_dtype"],
        "sample_weight": case["sample_weight"],
        "x_test": case["x_test"],
        "fits": fits,
    }
    if all(f["error"] is None for f in fits):
        entry["decision_function"] = call(lambda: model.decision_function(x_test))
        entry["predict_proba"] = call(lambda: model.predict_proba(x_test))
        entry["predict_log_proba"] = call(lambda: model.predict_log_proba(x_test))
        entry["predict"] = call(lambda: model.predict(x_test))
        entry["score"] = call(lambda: model.score(x, y))
    entry["ill_conditioned"] = case["ill_conditioned"]
    entry["unsupported"] = case["unsupported"] is not None
    entry["warnings_before_solver"] = case["unsupported"]
    if case["ill_conditioned"]:
        entry["fixture_rtol"] = ILL_CONDITIONED_RTOL
    elif case["x_dtype"] == "float32" or case["test_dtype"] == "float32":
        entry["fixture_rtol"] = FLOAT32_RTOL
    else:
        entry["fixture_rtol"] = FLOAT64_RTOL
    return entry


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    build_cases()
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "cases": [run(case) for case in CASES],
        "datasets": {name: encode(array) for name, array in DATASETS.items()},
    }
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
