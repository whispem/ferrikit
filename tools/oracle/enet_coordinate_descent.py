"""Write reference outputs of sklearn.linear_model._cd_fast.enet_coordinate_descent.

Each case calls the Cython function of scikit-learn 1.9.1 on dense
Fortran-ordered data and records the coefficients, the duality gap, the
scaled tolerance, the number of iterations and the warnings. The seed that
the function draws from its random state is recorded too, as the Rust port
takes it as an argument.

Arrays are written as objects with their shape, dtype and values in
row-major order. Floats that JSON cannot represent are written as the
strings "nan", "inf" and "-inf".

Usage:
    python enet_coordinate_descent.py OUTPUT_JSON
"""

import json
import math
import sys
import warnings

import numpy as np
import sklearn
from sklearn.linear_model import _cd_fast

REFERENCE_VERSION = "1.9.1"
RAND_R_MAX = 2147483647

# The BLAS calls of the Cython code sum in an order that depends on the
# CPU; the port sums in order. Regenerated values are compared at these
# tolerances.
FLOAT64_RTOL = 1e-9
FLOAT32_RTOL = 1e-4


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def encode(value):
    value = np.asarray(value)
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "data": [scalar(v) for v in value.reshape(-1).tolist()],
    }


def data(seed, n_samples, n_features, dtype=np.float64, sparse_truth=True):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    coef = rng.randn(n_features) * 2.0
    if sparse_truth:
        coef[rng.rand(n_features) < 0.5] = 0.0
    y = X @ coef + 0.3 * rng.randn(n_samples)
    # The estimators center the data before calling the function.
    X -= X.mean(axis=0)
    y -= y.mean()
    return np.asfortranarray(X, dtype=dtype), np.ascontiguousarray(y, dtype=dtype)


def message(text, dtype):
    """The message of a warning. In float32, the gap that it prints differs
    in its last digit from one CPU to another, so the message is kept up to
    the gap."""
    if dtype == np.float32:
        return text[: text.index("Duality gap")]
    return text


def case(
    name,
    X,
    y,
    alpha,
    beta,
    max_iter=1000,
    tol=1e-4,
    seed=0,
    random=False,
    positive=False,
    do_screening=True,
    w0=None,
):
    dtype = X.dtype
    w = np.zeros(X.shape[1], dtype=dtype) if w0 is None else np.array(w0, dtype=dtype)
    w_init = w.copy()
    drawn = int(np.random.RandomState(seed).randint(0, RAND_R_MAX))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w_out, gap, tol_out, n_iter = _cd_fast.enet_coordinate_descent(
            w,
            dtype.type(alpha),
            dtype.type(beta),
            X,
            y,
            max_iter,
            dtype.type(tol),
            np.random.RandomState(seed),
            random,
            positive,
            do_screening,
        )
    rtol = FLOAT32_RTOL if dtype == np.float32 else FLOAT64_RTOL
    return {
        "name": name,
        "X": encode(X),
        "y": encode(y),
        "w0": encode(w_init),
        "alpha": float(alpha),
        "beta": float(beta),
        "max_iter": max_iter,
        "tol": float(tol),
        "seed": drawn,
        "random": random,
        "positive": positive,
        "do_screening": do_screening,
        "w": encode(w_out),
        "gap": float(gap),
        "tol_out": float(tol_out),
        "n_iter": int(n_iter),
        "warnings": [message(str(w.message), dtype) for w in caught],
        "fixture_rtol": rtol,
        "fixture_atol": rtol,
    }


def cases():
    X, y = data(0, 60, 8)
    Xw, yw = data(1, 30, 40)
    X32, y32 = data(2, 60, 8, dtype=np.float32)
    n = X.shape[0]
    Xz = X.copy(order="F")
    Xz[:, 3] = 0.0
    return [
        case("lasso", X, y, alpha=0.1 * n, beta=0.0),
        case("lasso_strong", X, y, alpha=1.0 * n, beta=0.0),
        case("lasso_all_zero", X, y, alpha=100.0 * n, beta=0.0),
        case("elastic_net", X, y, alpha=0.05 * n, beta=0.05 * n),
        case("elastic_net_wide", Xw, yw, alpha=0.05 * 30, beta=0.02 * 30),
        case("lasso_wide", Xw, yw, alpha=0.02 * 30, beta=0.0),
        case("lasso_no_screening", Xw, yw, alpha=0.02 * 30, beta=0.0, do_screening=False),
        case("positive", X, y, alpha=0.1 * n, beta=0.0, positive=True),
        case("positive_elastic_net", Xw, yw, alpha=0.02 * 30, beta=0.01 * 30, positive=True),
        case("random", X, y, alpha=0.1 * n, beta=0.0, random=True, seed=3),
        case("random_wide", Xw, yw, alpha=0.02 * 30, beta=0.01 * 30, random=True, seed=7),
        case("tight_tolerance", X, y, alpha=0.1 * n, beta=0.0, tol=1e-10),
        case("zero_tolerance_few_iterations", X, y, alpha=0.1 * n, beta=0.0, tol=0.0, max_iter=5),
        case("not_converged", Xw, yw, alpha=0.001 * 30, beta=0.0, max_iter=3),
        case("ridge", X, y, alpha=0.0, beta=0.5 * n, max_iter=200),
        case("ridge_not_converged", Xw, yw, alpha=0.0, beta=0.01 * 30, max_iter=4),
        case("ordinary_least_squares", X, y, alpha=0.0, beta=0.0, max_iter=50),
        case("zero_column", Xz, y, alpha=0.1 * n, beta=0.0),
        case("warm_start", X, y, alpha=0.1 * n, beta=0.0, w0=np.linspace(-1.0, 1.0, 8)),
        case("warm_start_converged", X, y, alpha=100.0 * n, beta=0.0, w0=np.zeros(8)),
        case("float32", X32, y32, alpha=0.1 * n, beta=0.0),
        case("float32_elastic_net", X32, y32, alpha=0.05 * n, beta=0.05 * n),
        case("float32_not_converged", X32, y32, alpha=0.001 * n, beta=0.0, max_iter=2),
    ]


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        raise SystemExit(f"scikit-learn {REFERENCE_VERSION} is required, found {sklearn.__version__}")
    output = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "cases": cases(),
    }
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
