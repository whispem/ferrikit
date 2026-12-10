//! Differential tests of `nnls` against `scipy.optimize.nnls` of SciPy
//! 1.18.1.
//!
//! The fixture is written by `tools/oracle/nnls.py`.

use ferrikit_numeric::optimize::nnls;
use ferrikit_testing::{assert_allclose, float_array};
use ndarray::{Array1, ArrayD, Ix1, Ix2, IxDyn};
use serde_json::Value;

/// Closed-form tolerance of docs/parity-criteria.md: the active set is the
/// same, so the solution comes from the same triangular system.
const RTOL: f64 = 1e-7;
/// Absolute tolerances are relative to the norm of `b`: values that are
/// zero in exact arithmetic come out as different multiples of the machine
/// precision.
const ATOL_SCALE: f64 = 1e-12;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/nnls.json")).expect("valid fixture")
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(fixture()["scipy_version"], "1.18.1");
}

#[test]
fn nnls_matches_scipy() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let a = float_array(&case["a"])
            .into_dimensionality::<Ix2>()
            .unwrap();
        let b = float_array(&case["b"])
            .into_dimensionality::<Ix1>()
            .unwrap();
        let maxiter = case["maxiter"].as_u64().map(|v| v as usize);
        let result = nnls(a.view(), b.view(), maxiter);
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
            continue;
        }
        let result = result.unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected: Array1<f64> = float_array(&case["x"]).into_dimensionality().unwrap();
        // The active set is the same: zero coefficients are exactly zero.
        let zeros = |x: &Array1<f64>| x.iter().map(|v| *v == 0.0).collect::<Vec<_>>();
        assert_eq!(zeros(&result.x), zeros(&expected), "{name}: active set");

        let scale = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
        let atol = ATOL_SCALE * scale;
        assert_allclose(
            result.x.view().into_dyn(),
            expected.view().into_dyn(),
            RTOL,
            atol,
            &format!("{name} x"),
        );
        assert_allclose(
            ArrayD::from_elem(IxDyn(&[]), result.rnorm).view(),
            ArrayD::from_elem(IxDyn(&[]), case["rnorm"].as_f64().unwrap()).view(),
            RTOL,
            atol,
            &format!("{name} rnorm"),
        );
    }
}
