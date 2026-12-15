//! Differential tests of `pairwise_sum` against `numpy.sum` of NumPy 2.5.5.
//!
//! The fixture is written by `tools/oracle/pairwise_sum.py`. NumPy sums
//! with the same additions in the same order, so the sums are compared
//! exactly.

use ferrikit_numeric::reduce::pairwise_sum;
use ferrikit_testing::{float, float_array};
use serde_json::Value;

#[test]
fn pairwise_sum_matches_numpy_exactly() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/pairwise_sum.json")).expect("valid fixture");
    assert_eq!(fixture["numpy_version"], "2.5.5");
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 40);
    for (index, case) in cases.iter().enumerate() {
        let values = float_array(&case["values"]).into_raw_vec_and_offset().0;
        let expected = float(&case["sum"]);
        let actual = if case["values"]["dtype"] == "float32" {
            let values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
            f64::from(pairwise_sum(&values))
        } else {
            pairwise_sum(&values)
        };
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "case {index}: {actual} != {expected}"
        );
    }
}
