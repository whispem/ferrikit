//! Differential tests of `lstsq` against `scipy.linalg.lstsq` of SciPy
//! 1.18.1 with the `gelsd` driver.
//!
//! The fixture is written by `tools/oracle/lstsq.py`.

use ferrikit_numeric::linalg::{lstsq, svd};
use ferrikit_testing::{assert_allclose, float_array};
use ndarray::{Array2, Ix2};
use serde_json::Value;

/// Closed-form tolerance of docs/parity-criteria.md.
const RTOL: f64 = 1e-7;
/// Absolute tolerances are relative to the largest value: LAPACK and the
/// Jacobi method round differently, and singular values that are zero in
/// exact arithmetic come out as different multiples of the machine
/// precision.
const ATOL_SCALE: f64 = 1e-12;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/lstsq.json")).expect("valid fixture")
}

fn matrix(value: &Value) -> Array2<f64> {
    float_array(value).into_dimensionality::<Ix2>().unwrap()
}

fn max_abs(values: &ndarray::ArrayViewD<'_, f64>) -> f64 {
    values.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(fixture()["scipy_version"], "1.18.1");
}

#[test]
fn lstsq_matches_scipy() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 12);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let a = matrix(&case["a"]);
        let b = matrix(&case["b"]);
        let result = lstsq(a.view(), b.view(), case["cond"].as_f64()).unwrap();
        assert_eq!(result.rank as u64, case["rank"].as_u64().unwrap(), "{name}");

        let expected = float_array(&case["singular_values"]);
        let atol = ATOL_SCALE * max_abs(&expected.view());
        assert_allclose(
            result.singular_values.view().into_dyn(),
            expected.view(),
            0.0,
            atol,
            &format!("{name} singular values"),
        );

        let expected = float_array(&case["solution"]);
        let atol = ATOL_SCALE * max_abs(&expected.view());
        assert_allclose(
            result.solution.view().into_dyn(),
            expected.view(),
            RTOL,
            atol,
            &format!("{name} solution"),
        );
    }
}

#[test]
fn svd_reconstructs_the_fixture_matrices() {
    for case in fixture()["cases"].as_array().unwrap() {
        let a = matrix(&case["a"]);
        let decomposition = svd(a.view()).unwrap();
        let rebuilt = (&decomposition.u * &decomposition.s).dot(&decomposition.vt);
        let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
        assert_allclose(
            rebuilt.view().into_dyn(),
            a.view().into_dyn(),
            0.0,
            1e-13 * scale,
            case["name"].as_str().unwrap(),
        );
    }
}
