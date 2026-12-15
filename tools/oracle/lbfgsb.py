"""Write reference outputs of scipy.optimize.minimize with method="L-BFGS-B".

Objectives and their data are computed in plain Python floats with
sequential sums, so the Rust test can evaluate them with the same operations
and the data do not depend on the BLAS of the machine. Arrays are written as
objects with their shape, dtype and values in row-major order. Floats that
JSON cannot represent are written as the strings "nan", "inf" and "-inf".

Usage:
    python lbfgsb.py OUTPUT_JSON
"""

import json
import math
import sys

import numpy as np
import scipy
from scipy.optimize import minimize

REFERENCE_VERSION = "1.18.1"


def scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return scalar(value)


def encode(value):
    value = np.asarray(value, dtype=np.float64)
    return {"shape": list(value.shape), "dtype": str(value.dtype), "data": clean(value.reshape(-1).tolist())}


def rosenbrock(data):
    def fun(x):
        n = len(x)
        f = 0.0
        g = [0.0] * n
        for i in range(n - 1):
            a = x[i + 1] - x[i] * x[i]
            b = 1.0 - x[i]
            f += 100.0 * a * a + b * b
            g[i] += -400.0 * x[i] * a - 2.0 * b
            g[i + 1] += 200.0 * a
        return f, g

    return fun


def quadratic(data):
    # 0.5 x'Ax - b'x with A row-major of shape (n, n).
    a = data["a"]
    b = data["b"]

    def fun(x):
        n = len(x)
        f = 0.0
        g = [0.0] * n
        for i in range(n):
            ax = 0.0
            for j in range(n):
                ax += a[i][j] * x[j]
            g[i] = ax - b[i]
            f += x[i] * (0.5 * ax - b[i])
        return f, g

    return fun


def logistic(data):
    # sum_i log(1 + exp(-y_i x_i.w)) + 0.5 alpha |w|^2, y in {-1, 1}.
    features = data["x"]
    y = data["y"]
    alpha = data["alpha"]

    def fun(w):
        p = len(w)
        f = 0.0
        g = [0.0] * p
        for row, target in zip(features, y):
            z = 0.0
            for j in range(p):
                z += row[j] * w[j]
            z *= target
            if z > 0.0:
                f += math.log1p(math.exp(-z))
                s = math.exp(-z) / (1.0 + math.exp(-z))
            else:
                f += -z + math.log1p(math.exp(z))
                s = 1.0 / (1.0 + math.exp(z))
            for j in range(p):
                g[j] -= target * row[j] * s
        for j in range(p):
            f += 0.5 * alpha * w[j] * w[j]
            g[j] += alpha * w[j]
        return f, g

    return fun


def absolute(data):
    # sum |x_i|, with the sign as gradient: the line search fails near 0.
    def fun(x):
        f = 0.0
        g = []
        for value in x:
            f += abs(value)
            g.append(1.0 if value > 0.0 else (-1.0 if value < 0.0 else 0.0))
        return f, g

    return fun


def linear(data):
    # c'x, unbounded below without bounds.
    c = data["c"]

    def fun(x):
        f = 0.0
        for ci, xi in zip(c, x):
            f += ci * xi
        return f, list(c)

    return fun


def nan_outside(data):
    # sum x_i^2 inside the box |x_i| < radius, NaN outside.
    radius = data["radius"]

    def fun(x):
        if any(abs(value) >= radius for value in x):
            return math.nan, [math.nan] * len(x)
        f = 0.0
        for value in x:
            f += value * value
        return f, [2.0 * value for value in x]

    return fun


def oscillating(data):
    # sum x_i^2 + amplitude * sin(frequency * x_i): many local minima, so
    # line searches bracket and interpolate.
    amplitude = data["amplitude"]
    frequency = data["frequency"]

    def fun(x):
        f = 0.0
        g = []
        for value in x:
            f += value * value + amplitude * math.sin(frequency * value)
            g.append(2.0 * value + amplitude * frequency * math.cos(frequency * value))
        return f, g

    return fun


FAMILIES = {
    "oscillating": oscillating,
    "rosenbrock": rosenbrock,
    "quadratic": quadratic,
    "logistic": logistic,
    "absolute": absolute,
    "linear": linear,
    "nan_outside": nan_outside,
}


def spd(rng, n, scale):
    # M M' / n + diag(scale_i), with scale_i spread from 1e-3 to `scale`.
    m = rng.standard_normal((n, n)).tolist()
    a = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            total = 0.0
            for k in range(n):
                total += m[i][k] * m[j][k]
            a[i][j] = total / n
        a[i][i] += 1e-3 * (scale / 1e-3) ** (i / max(n - 1, 1))
    return a


def random_box(rng, n):
    center = rng.uniform(-1.5, 1.5, n)
    width = rng.uniform(0.1, 2.0, n)
    return [[float(c - w), float(c + w)] for c, w in zip(center, width)]


def cases():
    rng = np.random.RandomState(0)
    inf = math.inf
    result = []

    def add(name, family, data, x0, bounds=None, x0_dtype="float64", **options):
        x0 = np.asarray(x0, dtype=x0_dtype)
        result.append({"name": name, "family": family, "data": data, "x0": list(map(float, x0)),
                       "x0_dtype": x0_dtype, "bounds": bounds, "options": options})

    add("rosenbrock_2d", "rosenbrock", {}, [-1.2, 1.0])
    add("rosenbrock_5d", "rosenbrock", {}, [1.3, 0.7, 0.8, 1.9, 1.2])
    add("rosenbrock_12d", "rosenbrock", {}, rng.uniform(-2.0, 2.0, 12))
    add("rosenbrock_maxcor_1", "rosenbrock", {}, [-1.2, 1.0], maxcor=1)
    add("rosenbrock_maxcor_3", "rosenbrock", {}, rng.uniform(-2.0, 2.0, 8), maxcor=3)
    add("rosenbrock_maxcor_30", "rosenbrock", {}, rng.uniform(-2.0, 2.0, 8), maxcor=30)
    add("rosenbrock_box", "rosenbrock", {}, [-1.2, 1.0], [[-1.5, 0.5], [0.0, 2.0]])
    add("rosenbrock_box_10d", "rosenbrock", {}, rng.uniform(-2.0, 2.0, 10),
        [[-2.0, 0.8]] * 5 + [[0.5, 2.0]] * 5)
    add("rosenbrock_lower_only", "rosenbrock", {}, [3.0, 3.0, 3.0, 3.0], [[1.5, inf]] * 4)
    add("rosenbrock_upper_only", "rosenbrock", {}, [-1.0, -1.0, -1.0, -1.0], [[-inf, 0.5]] * 4)
    add("rosenbrock_mixed_bounds", "rosenbrock", {}, rng.uniform(-2.0, 2.0, 6),
        [[-inf, inf], [0.0, inf], [-inf, 0.9], [-1.0, 1.0], [1.1, 1.1], [-inf, inf]])
    add("rosenbrock_single_bound_pair", "rosenbrock", {}, [-1.2, 1.0, 0.5], [[-0.5, 0.9]])
    add("rosenbrock_x0_outside", "rosenbrock", {}, [5.0, -5.0], [[-2.0, 2.0], [-2.0, 2.0]])
    add("rosenbrock_maxiter_5", "rosenbrock", {}, [-1.2, 1.0], maxiter=5)
    add("rosenbrock_maxiter_1", "rosenbrock", {}, [-1.2, 1.0], maxiter=1)
    add("rosenbrock_maxfun_10", "rosenbrock", {}, [-1.2, 1.0], maxfun=10)
    add("rosenbrock_maxfun_1", "rosenbrock", {}, [-1.2, 1.0], maxfun=1)
    add("rosenbrock_maxls_1", "rosenbrock", {}, [-1.2, 1.0], maxls=1)
    add("rosenbrock_maxls_2", "rosenbrock", {}, rng.uniform(-2.0, 2.0, 6), maxls=2)
    add("rosenbrock_gtol_1e-1", "rosenbrock", {}, [-1.2, 1.0], gtol=1e-1)
    add("rosenbrock_ftol_1e-3", "rosenbrock", {}, [-1.2, 1.0], ftol=1e-3)
    add("rosenbrock_ftol_0", "rosenbrock", {}, [-1.2, 1.0], ftol=0.0, gtol=0.0, maxiter=200)
    add("rosenbrock_at_minimum", "rosenbrock", {}, [1.0, 1.0])
    add("rosenbrock_one_variable", "rosenbrock", {}, [3.0])
    add("rosenbrock_fixed_and_free", "rosenbrock", {}, [0.0, 0.0, 0.0], [[0.5, 0.5], [-2.0, 2.0], [-2.0, 2.0]])
    for seed, (n, scale) in enumerate([(3, 10.0), (10, 30.0), (25, 3.0), (40, 1.0)]):
        local = np.random.RandomState(10 + seed)
        data = {"a": spd(local, n, scale), "b": local.standard_normal(n).tolist()}
        add(f"quadratic_{n}_scale_{scale:g}", "quadratic", data, np.zeros(n))
        add(f"quadratic_{n}_box", "quadratic", data, np.zeros(n), [[-0.1, 0.1]] * n)
        add(f"quadratic_{n}_nonnegative", "quadratic", data, np.ones(n), [[0.0, inf]] * n, maxcor=4)
    for seed, (samples, features, alpha) in enumerate([(40, 3, 1.0), (100, 8, 0.1), (60, 20, 1e-2), (30, 5, 0.0)]):
        local = np.random.RandomState(20 + seed)
        x = local.standard_normal((samples, features))
        w = local.standard_normal(features)
        noise = local.standard_normal(samples)
        y = []
        for row, extra in zip(x.tolist(), noise.tolist()):
            z = 0.0
            for value, weight in zip(row, w.tolist()):
                z += value * weight
            y.append(1.0 if z + 0.5 * extra > 0.0 else -1.0)
        data = {"x": x.tolist(), "y": y, "alpha": alpha}
        # The options sklearn uses for LogisticRegression(solver="lbfgs").
        add(f"logistic_{samples}x{features}_alpha_{alpha:g}", "logistic", data, np.zeros(features),
            maxls=50, gtol=1e-4, ftol=64 * np.finfo(float).eps, maxiter=100)
        add(f"logistic_{samples}x{features}_defaults", "logistic", data, np.zeros(features))
        add(f"logistic_{samples}x{features}_bounded", "logistic", data, np.zeros(features),
            [[-0.3, 0.3]] * features)
    # Random problems picked because they reach rarely used branches: the
    # backtracking of the subspace minimization, the modified function of
    # the line search, a skipped update, bisections of the line search
    # interval and the Cauchy search through every breakpoint.
    def random_problems(seed):
        local = np.random.RandomState(1000 + seed)
        n = local.randint(2, 7)
        box = random_box(local, n)
        x0 = local.uniform(-3.0, 3.0, n)
        rosenbrock_maxcor = int(local.randint(1, 6))
        quadratic = {"a": spd(local, n, 10.0), "b": (3.0 * local.standard_normal(n)).tolist()}
        quadratic_maxcor = int(local.randint(1, 6))
        far_x0 = local.uniform(-6.0, 6.0, n)
        far_maxcor = int(local.randint(1, 6))
        return box, x0, rosenbrock_maxcor, quadratic, quadratic_maxcor, far_x0, far_maxcor

    for seed in (8, 16, 20):
        box, x0, maxcor, _, _, _, _ = random_problems(seed)
        add(f"random_box_rosenbrock_{seed}", "rosenbrock", {}, x0, box, maxcor=maxcor)
    box, x0, _, data, maxcor, _, _ = random_problems(7)
    add("random_box_quadratic_7", "quadratic", data, x0, box, maxcor=maxcor)
    for seed in (11, 27):
        _, _, _, _, _, x0, maxcor = random_problems(seed)
        add(f"random_start_rosenbrock_{seed}", "rosenbrock", {}, x0, maxcor=maxcor)
    for seed, bounded in ((12, False), (19, True), (32, True), (34, True)):
        local = np.random.RandomState(2000 + seed)
        n = local.randint(1, 5)
        data = {"amplitude": float(local.uniform(0.5, 20.0)), "frequency": float(local.uniform(0.5, 8.0))}
        x0 = local.uniform(-6.0, 6.0, n)
        maxcor = int(local.randint(1, 6))
        if bounded:
            add(f"oscillating_box_{seed}", "oscillating", data, x0, [[-4.0, 2.0]] * n)
        else:
            add(f"oscillating_{seed}", "oscillating", data, x0, maxcor=maxcor)
    add("linear_box_ties", "linear", {"c": [1.0, 1.0, -1.0, 2.0]}, [0.0, 0.0, 0.0, 0.0], [[-1.0, 1.0]] * 4)
    add("linear_box_ties_shifted", "linear", {"c": [1.0, 1.0, -1.0, -1.0, 0.5]}, [0.2, 0.0, 0.0, 0.3, 0.0],
        [[-1.0, 1.0]] * 5)
    # A float32 start: SciPy evaluates at points cast to float32, unless
    # bounds make numpy.clip promote the start to float64.
    add("rosenbrock_2d_float32", "rosenbrock", {}, [-1.2, 1.0], x0_dtype="float32")
    add("rosenbrock_5d_float32", "rosenbrock", {}, [1.3, 0.7, 0.8, 1.9, 1.2], x0_dtype="float32", maxcor=3)
    add("rosenbrock_box_float32", "rosenbrock", {}, [-1.2, 1.0], [[-1.5, 0.5], [0.0, 2.0]], x0_dtype="float32")
    add("rosenbrock_wide_box_float32", "rosenbrock", {}, [-1.2, 1.0, 0.3, -0.7, 2.0, 0.1], [[-3.0, 3.0]] * 6,
        x0_dtype="float32")
    add("absolute_bounded", "absolute", {}, [1.0, -2.0, 0.5], [[0.25, 3.0], [-inf, -1.0], [-1.0, 1.0]])
    add("linear_unbounded", "linear", {"c": [1.0, -2.0]}, [0.0, 0.0], maxiter=10)
    add("linear_box", "linear", {"c": [1.0, -2.0, 0.5]}, [0.0, 0.0, 0.0], [[-1.0, 1.0]] * 3)
    add("linear_one_sided", "linear", {"c": [1.0, -2.0]}, [0.0, 0.0], [[-1.0, inf], [-inf, 3.0]])
    add("nan_outside", "nan_outside", {"radius": 0.5}, [0.4, -0.3, 0.2])
    add("nan_at_start", "nan_outside", {"radius": 0.5}, [0.6, 0.0])
    add("error_upper_below_lower", "rosenbrock", {}, [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
    add("error_bounds_length", "rosenbrock", {}, [0.0, 0.0, 0.0], [[0.0, 1.0], [0.0, 1.0]])
    add("error_maxls_0", "rosenbrock", {}, [0.0, 0.0], maxls=0)
    return result


def run(case):
    fun = FAMILIES[case["family"]](case["data"])
    def wrapped(x):
        f, g = fun([float(value) for value in x])
        return f, np.array(g, dtype=np.float64)

    options = dict(case["options"])
    bounds = case["bounds"]
    if bounds is not None:
        bounds = [tuple(pair) for pair in bounds]
    # Near a minimum the gradient is the Hessian times the distance to it,
    # so its differences between machines scale with the gradient at x0.
    _, initial_gradient = fun([float(value) for value in case["x0"]])
    gradient_scale = max([1.0] + [abs(v) for v in initial_gradient if math.isfinite(v)])
    res = minimize(wrapped, np.array(case["x0"], dtype=case["x0_dtype"]), jac=True, method="L-BFGS-B", bounds=bounds, options=options)
    return {
        "x": encode(res.x),
        "fun": float(res.fun),
        "jac": dict(encode(res.jac), fixture_atol=1e-5 * gradient_scale),
        "nfev": int(res.nfev),
        "njev": int(res.njev),
        "nit": int(res.nit),
        "status": int(res.status),
        "message": str(res.message),
        "success": bool(res.success),
    }


def main():
    if scipy.__version__ != REFERENCE_VERSION:
        sys.exit(f"SciPy {REFERENCE_VERSION} is required")
    entries = []
    for case in cases():
        entry = dict(case)
        # The iterations call BLAS kernels whose summation order depends on
        # the CPU, and the iterates carry the differences along. Runs that
        # stop on the relative reduction of f determine x only to about the
        # square root of ftol: on two GitHub runners, Rosenbrock solutions
        # differ by 3e-6 with the same iteration counts.
        entry["fixture_rtol"] = 1e-5
        entry["fixture_atol"] = 1e-5
        try:
            entry["result"] = run(case)
            entry["error"] = None
        except Exception as exc:
            entry["result"] = None
            entry["error"] = {"class": type(exc).__name__, "message": str(exc)}
        entries.append(clean(entry))
    output = {"scipy_version": scipy.__version__, "numpy_version": np.__version__, "cases": entries}
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False, default=str)
        handle.write("\n")


if __name__ == "__main__":
    main()
