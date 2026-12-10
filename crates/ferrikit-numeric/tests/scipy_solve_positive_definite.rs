//! Differential tests of `solve_positive_definite` against
//! `scipy.linalg.solve(a, b, assume_a="pos")` of SciPy 1.18.1.
//!
//! The fixture is written by `tools/oracle/solve_positive_definite.py`.

use ferrikit_core::capture_warnings;
use ferrikit_numeric::linalg::solve_positive_definite;
use ferrikit_testing::{assert_allclose, float_array};
use ndarray::Ix2;
use serde_json::Value;

/// Closed-form tolerance of docs/parity-criteria.md.
const RTOL: f64 = 1e-7;
const ATOL: f64 = 1e-12;
/// SciPy prints the LAPACK estimate of the reciprocal condition number;
/// ferrikit prints the exact value. Only the text before it is compared.
const ILL_CONDITIONED: &str = "An ill-conditioned matrix detected: slice 0 has rcond = ";

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/solve_positive_definite.json"))
        .expect("valid fixture")
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(fixture()["scipy_version"], "1.18.1");
}

#[test]
fn solutions_match_scipy() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 7);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let a = float_array(&case["a"])
            .into_dimensionality::<Ix2>()
            .unwrap();
        let b = float_array(&case["b"])
            .into_dimensionality::<Ix2>()
            .unwrap();
        let (result, warnings) = capture_warnings(|| solve_positive_definite(a.view(), b.view()));
        let result = result.unwrap_or_else(|error| panic!("{name}: {error}"));

        let expected: Vec<&Value> = case["warnings"].as_array().unwrap().iter().collect();
        assert_eq!(warnings.len(), expected.len(), "{name}: warnings");
        for (warning, expected) in warnings.iter().zip(expected) {
            assert_eq!(warning.sklearn_category(), expected["category"], "{name}");
            let message = expected["message"].as_str().unwrap();
            assert!(message.starts_with(ILL_CONDITIONED), "{name}: {message}");
            assert!(warning.to_string().starts_with(ILL_CONDITIONED), "{name}");
        }

        match (result, case["error"].as_object()) {
            (None, Some(error)) => assert_eq!(error["class"], "LinAlgError", "{name}"),
            (Some(solution), None) => assert_allclose(
                solution.view().into_dyn(),
                float_array(&case["solution"]).view(),
                RTOL,
                ATOL,
                name,
            ),
            (None, None) => panic!("{name}: unexpected factorization failure"),
            (Some(_), Some(_)) => panic!("{name}: expected a factorization failure"),
        }
    }
}
