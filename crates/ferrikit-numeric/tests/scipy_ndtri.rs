//! Differential tests of `ndtri` against `scipy.special.ndtri` of SciPy
//! 1.18.1.
//!
//! The fixture is written by `tools/oracle/ndtri.py`.

use ferrikit_numeric::special::ndtri;
use ferrikit_testing::float;
use serde_json::Value;

/// The same Cephes algorithm in the same order of operations: results agree
/// to the last bits, so the tolerance is a few units in the last place.
const RTOL: f64 = 4.0 * f64::EPSILON;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/ndtri.json")).expect("valid fixture")
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(fixture()["scipy_version"], "1.18.1");
}

#[test]
fn ndtri_matches_scipy() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() > 100);
    for case in cases {
        let y = float(&case["y"]);
        let expected = float(&case["ndtri"]);
        let actual = ndtri(y);
        if expected.is_nan() || expected.is_infinite() {
            assert!(
                actual.is_nan() == expected.is_nan() && (expected.is_nan() || actual == expected),
                "ndtri({y}) = {actual}, expected {expected}"
            );
        } else {
            assert!(
                (actual - expected).abs() <= RTOL * expected.abs(),
                "ndtri({y}) = {actual}, expected {expected}"
            );
        }
    }
}
