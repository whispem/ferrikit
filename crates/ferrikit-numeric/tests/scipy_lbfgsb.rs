//! Differential tests of `minimize_lbfgsb` against
//! `scipy.optimize.minimize(method="L-BFGS-B", jac=True)` of SciPy 1.18.1.
//!
//! The fixture is written by `tools/oracle/lbfgsb.py`. Its objectives are
//! evaluated here with the same floating point operations, in the same
//! order, so both runs see the same values at the same points.

use ferrikit_core::Result;
use ferrikit_numeric::optimize::{LbfgsbOptions, minimize_lbfgsb};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{ArrayD, IxDyn};
use serde_json::Value;

/// Iterative tolerance of docs/parity-criteria.md. The iterations are the
/// same; the BLAS and LAPACK kernels SciPy calls sum in another order, and
/// the differences grow along long runs. Runs that stop on the relative
/// reduction of f determine x only to about the square root of `ftol`, and
/// SciPy itself gives Rosenbrock solutions 3e-6 apart on two CPUs.
const RTOL: f64 = 1e-5;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/lbfgsb.json")).expect("valid fixture")
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().expect("list").iter().map(float).collect()
}

fn matrix(value: &Value) -> Vec<Vec<f64>> {
    value.as_array().expect("rows").iter().map(floats).collect()
}

type Objective = Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>)>>;

fn objective(family: &str, data: &Value) -> Objective {
    match family {
        "rosenbrock" => Box::new(|x: &[f64]| {
            let n = x.len();
            let mut f = 0.0;
            let mut g = vec![0.0; n];
            for i in 0..n.saturating_sub(1) {
                let a = x[i + 1] - x[i] * x[i];
                let b = 1.0 - x[i];
                f += 100.0 * a * a + b * b;
                g[i] += -400.0 * x[i] * a - 2.0 * b;
                g[i + 1] += 200.0 * a;
            }
            Ok((f, g))
        }),
        "quadratic" => {
            let a = matrix(&data["a"]);
            let b = floats(&data["b"]);
            Box::new(move |x: &[f64]| {
                let n = x.len();
                let mut f = 0.0;
                let mut g = vec![0.0; n];
                for i in 0..n {
                    let mut ax = 0.0;
                    for j in 0..n {
                        ax += a[i][j] * x[j];
                    }
                    g[i] = ax - b[i];
                    f += x[i] * (0.5 * ax - b[i]);
                }
                Ok((f, g))
            })
        }
        "logistic" => {
            let features = matrix(&data["x"]);
            let y = floats(&data["y"]);
            let alpha = float(&data["alpha"]);
            Box::new(move |w: &[f64]| {
                let p = w.len();
                let mut f = 0.0;
                let mut g = vec![0.0; p];
                for (row, &target) in features.iter().zip(&y) {
                    let mut z = 0.0;
                    for j in 0..p {
                        z += row[j] * w[j];
                    }
                    z *= target;
                    let s = if z > 0.0 {
                        f += (-z).exp().ln_1p();
                        (-z).exp() / (1.0 + (-z).exp())
                    } else {
                        f += -z + z.exp().ln_1p();
                        1.0 / (1.0 + z.exp())
                    };
                    for j in 0..p {
                        g[j] -= target * row[j] * s;
                    }
                }
                for j in 0..p {
                    f += 0.5 * alpha * w[j] * w[j];
                    g[j] += alpha * w[j];
                }
                Ok((f, g))
            })
        }
        "absolute" => Box::new(|x: &[f64]| {
            let mut f = 0.0;
            let mut g = Vec::with_capacity(x.len());
            for &value in x {
                f += value.abs();
                g.push(if value > 0.0 {
                    1.0
                } else if value < 0.0 {
                    -1.0
                } else {
                    0.0
                });
            }
            Ok((f, g))
        }),
        "linear" => {
            let c = floats(&data["c"]);
            Box::new(move |x: &[f64]| {
                let mut f = 0.0;
                for (ci, xi) in c.iter().zip(x) {
                    f += ci * xi;
                }
                Ok((f, c.clone()))
            })
        }
        "nan_outside" => {
            let radius = float(&data["radius"]);
            Box::new(move |x: &[f64]| {
                if x.iter().any(|value| value.abs() >= radius) {
                    return Ok((f64::NAN, vec![f64::NAN; x.len()]));
                }
                let mut f = 0.0;
                for value in x {
                    f += value * value;
                }
                Ok((f, x.iter().map(|value| 2.0 * value).collect()))
            })
        }
        "oscillating" => {
            let amplitude = float(&data["amplitude"]);
            let frequency = float(&data["frequency"]);
            Box::new(move |x: &[f64]| {
                let mut f = 0.0;
                let mut g = Vec::with_capacity(x.len());
                for &value in x {
                    f += value * value + amplitude * (frequency * value).sin();
                    g.push(2.0 * value + amplitude * frequency * (frequency * value).cos());
                }
                Ok((f, g))
            })
        }
        other => panic!("unknown family {other}"),
    }
}

fn options(value: &Value) -> LbfgsbOptions {
    let mut options = LbfgsbOptions::default();
    let usize_option = |key: &str| value.get(key).map(|v| v.as_u64().unwrap() as usize);
    if let Some(maxcor) = usize_option("maxcor") {
        options.maxcor = maxcor;
    }
    if let Some(maxfun) = usize_option("maxfun") {
        options.maxfun = maxfun;
    }
    if let Some(maxiter) = usize_option("maxiter") {
        options.maxiter = maxiter;
    }
    if let Some(maxls) = usize_option("maxls") {
        options.maxls = maxls;
    }
    if let Some(ftol) = value.get("ftol") {
        options.ftol = float(ftol);
    }
    if let Some(gtol) = value.get("gtol") {
        options.gtol = float(gtol);
    }
    options
}

fn array(values: &[f64]) -> ArrayD<f64> {
    ArrayD::from_shape_vec(IxDyn(&[values.len()]), values.to_vec()).unwrap()
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(fixture()["scipy_version"], "1.18.1");
}

/// Runs one case and panics on the first difference.
fn check_case(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let family = case["family"].as_str().unwrap();
    let fun = objective(family, &case["data"]);
    let x0 = floats(&case["x0"]);
    // Near a minimum the gradient is the Hessian times the distance to it,
    // so its rounding errors are relative to the gradient at the start.
    let (_, initial_gradient) = objective(family, &case["data"])(&x0).unwrap();
    let gradient_scale = initial_gradient
        .iter()
        .filter(|v| v.is_finite())
        .fold(1.0_f64, |m, v| m.max(v.abs()));
    let bounds: Option<Vec<(f64, f64)>> = case["bounds"].as_array().map(|pairs| {
        pairs
            .iter()
            .map(|pair| (float(&pair[0]), float(&pair[1])))
            .collect()
    });
    let options = options(&case["options"]);
    let result = if case["x0_dtype"] == "float32" {
        let x0: Vec<f32> = x0.iter().map(|&v| v as f32).collect();
        minimize_lbfgsb(fun, &x0, bounds.as_deref(), &options)
    } else {
        minimize_lbfgsb(fun, &x0, bounds.as_deref(), &options)
    };
    if let Some(expected) = case["error"].as_object() {
        let error = result.expect_err(name);
        assert_eq!(
            error.sklearn_exception(),
            expected["class"].as_str(),
            "{name}"
        );
        assert_eq!(
            error.to_string(),
            expected["message"].as_str().unwrap(),
            "{name}"
        );
        return;
    }
    let result = result.unwrap_or_else(|error| panic!("{name}: {error}"));
    let expected = &case["result"];
    assert_eq!(
        result.message,
        expected["message"].as_str().unwrap(),
        "{name}: message"
    );
    assert_eq!(
        result.nit as u64,
        expected["nit"].as_u64().unwrap(),
        "{name}: nit"
    );
    assert_eq!(
        result.nfev as u64,
        expected["nfev"].as_u64().unwrap(),
        "{name}: nfev"
    );
    assert_eq!(
        result.njev as u64,
        expected["njev"].as_u64().unwrap(),
        "{name}: njev"
    );
    assert_eq!(
        result.status,
        expected["status"].as_i64().unwrap(),
        "{name}: status"
    );
    assert_eq!(
        result.success,
        expected["success"].as_bool().unwrap(),
        "{name}: success"
    );
    let expected_x = float_array(&expected["x"]);
    let scale = expected_x.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    assert_allclose(
        array(&result.x).view(),
        expected_x.view(),
        RTOL,
        RTOL * scale,
        &format!("{name}: x"),
    );
    let expected_jac = float_array(&expected["jac"]);
    assert_allclose(
        array(&result.jac).view(),
        expected_jac.view(),
        RTOL,
        RTOL * gradient_scale,
        &format!("{name}: jac"),
    );
    let fun = array(&[result.fun]);
    let expected_fun = array(&[float(&expected["fun"])]);
    assert_allclose(
        fun.view(),
        expected_fun.view(),
        RTOL,
        RTOL,
        &format!("{name}: fun"),
    );
}

#[test]
fn minimize_lbfgsb_matches_scipy() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 50);
    // Every case runs, so that a failure lists all the cases it affects.
    let failures: Vec<&str> = cases
        .iter()
        .filter(|case| std::panic::catch_unwind(|| check_case(case)).is_err())
        .map(|case| case["name"].as_str().unwrap())
        .collect();
    assert!(failures.is_empty(), "failing cases: {failures:?}");
}
