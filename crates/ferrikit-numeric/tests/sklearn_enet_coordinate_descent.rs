//! Differential tests of `enet_coordinate_descent` against the Cython
//! function of `sklearn/linear_model/_cd_fast.pyx` in scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/enet_coordinate_descent.py`.

use ferrikit_core::{Float, Warning, capture_warnings};
use ferrikit_numeric::optimize::{EnetOptions, enet_coordinate_descent};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, Array2, Ix2};
use serde_json::Value;

/// The iterations are the same; the BLAS kernels that the Cython code calls
/// sum in another order than the port, which shows in the last bits of the
/// coefficients and of the gap.
const F64_RTOL: f64 = 1e-10;
const F64_ATOL: f64 = 1e-12;
const F32_RTOL: f64 = 1e-4;
const F32_ATOL: f64 = 1e-5;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/enet_coordinate_descent.json"))
        .expect("valid fixture")
}

fn check<F: Float>(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let float32 = F::DTYPE == "float32";
    let (rtol, atol) = if float32 {
        (F32_RTOL, F32_ATOL)
    } else {
        (F64_RTOL, F64_ATOL)
    };
    let x: Array2<F> = float_array(&case["X"])
        .into_dimensionality::<Ix2>()
        .unwrap()
        .mapv(F::from_f64);
    let y: Vec<F> = float_array(&case["y"])
        .iter()
        .map(|v| F::from_f64(*v))
        .collect();
    let mut w: Vec<F> = float_array(&case["w0"])
        .iter()
        .map(|v| F::from_f64(*v))
        .collect();
    let options = EnetOptions {
        max_iter: case["max_iter"].as_u64().unwrap() as usize,
        random: case["random"].as_bool().unwrap(),
        positive: case["positive"].as_bool().unwrap(),
        do_screening: case["do_screening"].as_bool().unwrap(),
        seed: case["seed"].as_u64().unwrap() as u32,
    };
    let (result, warnings) = capture_warnings(|| {
        enet_coordinate_descent(
            &mut w,
            F::from_f64(float(&case["alpha"])),
            F::from_f64(float(&case["beta"])),
            x.view(),
            &y,
            F::from_f64(float(&case["tol"])),
            &options,
        )
    });
    assert_eq!(
        result.n_iter as u64,
        case["n_iter"].as_u64().unwrap(),
        "{name}: n_iter"
    );
    let w = Array1::from_iter(w.iter().map(|v| v.as_f64())).into_dyn();
    assert_allclose(
        w.view(),
        float_array(&case["w"]).view(),
        rtol,
        atol,
        &format!("{name}: w"),
    );
    // The gap is a difference of terms of the size of `y @ y`, so its
    // error is relative to that size.
    let yy: f64 = y.iter().map(|v| v.as_f64() * v.as_f64()).sum();
    let scale = yy.max(1.0);
    for (label, actual, expected) in [
        ("gap", result.gap.as_f64(), float(&case["gap"])),
        ("tol", result.tol.as_f64(), float(&case["tol_out"])),
    ] {
        assert!(
            (actual - expected).abs() <= atol * scale + rtol * expected.abs(),
            "{name}: {label} {actual} != {expected}"
        );
    }
    let expected: Vec<&str> = case["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_str().unwrap())
        .collect();
    assert_eq!(warnings.len(), expected.len(), "{name}: {warnings:?}");
    for (warning, expected) in warnings.iter().zip(expected) {
        assert!(matches!(warning, Warning::Convergence { .. }), "{name}");
        // The gap printed in the message differs in its last digits when
        // the sums do.
        let message = warning.to_string();
        let prefix = &expected[..expected.find("Duality gap").unwrap()];
        assert!(message.starts_with(prefix), "{name}: {message}");
        assert_eq!(
            message.contains("Ridge/RidgeCV"),
            expected.contains("Ridge/RidgeCV"),
            "{name}: {message}"
        );
        if !float32 {
            assert_eq!(message, expected, "{name}");
        }
    }
}

#[test]
fn coordinate_descent_matches_scikit_learn() {
    for case in fixture()["cases"].as_array().unwrap() {
        if case["X"]["dtype"] == "float32" {
            check::<f32>(case);
        } else {
            check::<f64>(case);
        }
    }
}
