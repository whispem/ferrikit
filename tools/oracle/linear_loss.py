"""Write reference outputs of the losses LogisticRegression is fitted with.

The reference is HalfBinomialLoss and HalfMultinomialLoss of
sklearn._loss.loss, and LinearModelLoss of sklearn.linear_model._linear_loss.
Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the strings
"nan", "inf" and "-inf".

Usage:
    python linear_loss.py OUTPUT_JSON
"""

import json
import math
import sys

import numpy as np
import sklearn
from sklearn._loss.loss import HalfBinomialLoss, HalfMultinomialLoss
from sklearn.linear_model._linear_loss import LinearModelLoss

REFERENCE_VERSION = "1.9.1"

# float32 results come from NumPy SIMD loops and BLAS kernels whose rounding
# depends on the CPU; float64 ones are compared at the default tolerance.
FLOAT32_RTOL = 1e-5


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def encode(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "data": [scalar(v) for v in value.reshape(-1).tolist()],
        }
    if isinstance(value, (np.floating, np.integer)):
        return scalar(value.item())
    return scalar(value)


def pointwise_cases():
    rng = np.random.RandomState(0)
    cases = []
    branch_points = [-800.0, -40.0, -37.0001, -37.0, -36.9, -10.0, -2.0001, -2.0, -1.9, -0.5, 0.0, 1.0,
                     17.9, 18.0, 18.1, 25.0, 33.3, 33.4, 40.0, 800.0]
    raw = np.repeat(np.array(branch_points), 3)
    y = np.tile(np.array([0.0, 0.25, 1.0]), len(branch_points))
    for dtype in (np.float64, np.float32):
        for weighted in (False, True):
            weights = rng.uniform(0.1, 3.0, raw.shape[0]) if weighted else None
            cases.append(("binomial", dtype, y, raw, weights, 2))
    for n_classes in (2, 3, 5):
        for scale in (1.0, 30.0, 800.0):
            n_samples = 20
            raw = scale * rng.standard_normal((n_samples, n_classes))
            y = rng.randint(0, n_classes, n_samples).astype(float)
            for dtype in (np.float64, np.float32):
                for weighted in (False, True):
                    weights = rng.uniform(0.1, 3.0, n_samples) if weighted else None
                    cases.append(("multinomial", dtype, y, raw, weights, n_classes))
    result = []
    for kind, dtype, y, raw, weights, n_classes in cases:
        y = y.astype(dtype)
        raw = np.ascontiguousarray(raw.astype(dtype))
        weights = None if weights is None else weights.astype(dtype)
        loss = HalfBinomialLoss() if kind == "binomial" else HalfMultinomialLoss(n_classes=n_classes)
        values = loss.loss(y_true=y, raw_prediction=raw, sample_weight=weights)
        loss_values, gradient = loss.loss_gradient(y_true=y, raw_prediction=raw, sample_weight=weights)
        proba = loss.predict_proba(raw)
        entry = {
            "kind": kind,
            "n_classes": n_classes,
            "y_true": encode(y),
            "raw_prediction": encode(raw),
            "sample_weight": encode(weights),
            "loss": encode(values),
            "loss_gradient": {"loss": encode(loss_values), "gradient": encode(gradient)},
            "predict_proba": encode(proba),
        }
        if dtype == np.float32:
            entry["fixture_rtol"] = FLOAT32_RTOL
        result.append(entry)
    return result


def linear_cases():
    # Each dataset is written once, in float64, with the evaluations made on
    # it; float32 evaluations use the dataset cast with numpy.astype.
    rng = np.random.RandomState(1)
    result = []
    for kind, n_classes in (("binomial", 2), ("multinomial", 3), ("multinomial", 4)):
        for n_samples, n_features in ((1, 2), (5, 3), (40, 4), (150, 5)):
            x = rng.standard_normal((n_samples, n_features)) * rng.uniform(0.5, 3.0, n_features)
            if kind == "binomial":
                y = rng.randint(0, 2, n_samples).astype(float)
                base = HalfBinomialLoss()
                rows = 1
            else:
                y = rng.randint(0, n_classes, n_samples).astype(float)
                base = HalfMultinomialLoss(n_classes=n_classes)
                rows = n_classes
            weights = rng.uniform(0.1, 3.0, n_samples)
            evaluations = []
            for fit_intercept in (True, False):
                n_dof = n_features + int(fit_intercept)
                for coef_kind in ("zero", "random"):
                    coef = np.zeros(rows * n_dof) if coef_kind == "zero" else rng.standard_normal(rows * n_dof)
                    for l2 in (0.0, 0.7):
                        for weighted in (False, True):
                            # LogisticRegression starts the solver in the dtype
                            # of X, so float32 data also gets float32 coef.
                            for dtype, coef_dtype in ((np.float64, np.float64), (np.float32, np.float64),
                                                      (np.float32, np.float32)):
                                xd = np.ascontiguousarray(x.astype(dtype))
                                yd = y.astype(dtype)
                                wd = weights.astype(dtype) if weighted else None
                                model = LinearModelLoss(base_loss=base, fit_intercept=fit_intercept)
                                cd = coef.astype(coef_dtype)
                                value = model.loss(cd, xd, yd, sample_weight=wd, l2_reg_strength=l2)
                                loss, grad = model.loss_gradient(cd, xd, yd, sample_weight=wd, l2_reg_strength=l2)
                                entry = {
                                    "dtype": np.dtype(dtype).name,
                                    "fit_intercept": fit_intercept,
                                    "l2_reg_strength": l2,
                                    "weighted": weighted,
                                    "coef": encode(cd),
                                    "loss": float(value),
                                    "loss_gradient": {"loss": float(loss), "gradient": encode(np.asarray(grad))},
                                    "init_zero_coef": int(model.init_zero_coef(xd).size),
                                }
                                if dtype == np.float32:
                                    entry["fixture_rtol"] = FLOAT32_RTOL
                                evaluations.append(entry)
            result.append({
                "kind": kind,
                "n_classes": n_classes,
                "x": encode(x),
                "y": encode(y),
                "sample_weight": encode(weights),
                "evaluations": evaluations,
            })
    return result


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pointwise": pointwise_cases(),
        "linear": linear_cases(),
    }
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
