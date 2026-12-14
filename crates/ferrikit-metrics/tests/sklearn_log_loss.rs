//! Differential tests against `sklearn.metrics.log_loss` of scikit-learn
//! 1.9.1.
//!
//! The fixture is written by `tools/oracle/log_loss.py`.

use ferrikit_core::{Float, Label, Result, Warning, capture_warnings};
use ferrikit_metrics::log_loss;
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, ArrayD, Ix1, IxDyn};
use serde_json::Value;

/// Sums of logarithms: the closed-form tolerances of
/// docs/parity-criteria.md.
const F64_RTOL: f64 = 1e-7;
/// NumPy computes float32 probabilities in float32; ferrikit in f64.
const F32_RTOL: f64 = 1e-5;
const ATOL: f64 = 1e-12;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/log_loss.json")).expect("valid fixture")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("string value")
}

fn check_outcome<R>(context: &str, case: &Value, result: &Result<R>, warnings: &[Warning]) {
    match (&case["error"], result) {
        (Value::Null, Ok(_)) => {}
        (Value::Null, Err(error)) => panic!("{context}: unexpected error {error}"),
        (expected, Ok(_)) => panic!("{context}: expected error {expected}"),
        (expected, Err(error)) => {
            assert_eq!(
                error.sklearn_exception(),
                Some(text(&expected["class"])),
                "{context}"
            );
            assert_eq!(error.to_string(), text(&expected["message"]), "{context}");
        }
    }
    let expected: Vec<(String, String)> = case["warnings"]
        .as_array()
        .expect("warnings")
        .iter()
        .map(|w| {
            (
                text(&w["category"]).to_owned(),
                text(&w["message"]).to_owned(),
            )
        })
        .collect();
    let actual: Vec<(String, String)> = warnings
        .iter()
        .map(|w| (w.sklearn_category().to_owned(), w.to_string()))
        .collect();
    assert_eq!(actual, expected, "{context}: warnings");
}

trait FromFixture: Label {
    fn from_fixture(value: &Value) -> Self;
}

impl FromFixture for i64 {
    fn from_fixture(value: &Value) -> Self {
        value.as_i64().expect("integer")
    }
}

impl FromFixture for f64 {
    fn from_fixture(value: &Value) -> Self {
        float(value)
    }
}

impl FromFixture for bool {
    fn from_fixture(value: &Value) -> Self {
        value.as_bool().expect("boolean")
    }
}

impl FromFixture for String {
    fn from_fixture(value: &Value) -> Self {
        text(value).to_owned()
    }
}

fn labels<T: FromFixture>(value: &Value) -> ArrayD<T> {
    let shape: Vec<usize> = value["shape"]
        .as_array()
        .expect("shape")
        .iter()
        .map(|n| n.as_u64().expect("dimension") as usize)
        .collect();
    let data = value["data"]
        .as_array()
        .expect("data")
        .iter()
        .map(T::from_fixture)
        .collect();
    ArrayD::from_shape_vec(IxDyn(&shape), data).expect("consistent shape")
}

fn run_case<T: FromFixture, F: Float>(case: &Value, rtol: f64) {
    let name = text(&case["name"]);
    let y_true: ArrayD<T> = labels(&case["y_true"]);
    let y_proba: ArrayD<F> = float_array(&case["y_proba"]).mapv(F::from_f64);
    let given: Option<Vec<T>> =
        (!case["labels"].is_null()).then(|| labels::<T>(&case["labels"]).into_iter().collect());
    let weights: Option<Array1<f64>> = (!case["sample_weight"].is_null()).then(|| {
        float_array(&case["sample_weight"])
            .into_dimensionality::<Ix1>()
            .expect("one dimension")
    });
    let normalize = case["normalize"].as_bool().expect("normalize");
    let (result, warnings): (Result<f64>, Vec<Warning>) = capture_warnings(|| {
        log_loss(
            y_true.view(),
            y_proba.view(),
            normalize,
            weights.as_ref().map(|w| w.view()),
            given.as_deref(),
        )
    });
    check_outcome(name, case, &result, &warnings);
    if let Ok(loss) = result {
        assert_allclose(
            ArrayD::from_elem(IxDyn(&[]), loss).view(),
            ArrayD::from_elem(IxDyn(&[]), float(&case["result"])).view(),
            rtol,
            ATOL,
            name,
        );
    }
}

fn run_labels<T: FromFixture>(case: &Value) {
    match text(&case["y_proba"]["dtype"]) {
        "float64" => run_case::<T, f64>(case, F64_RTOL),
        "float32" => run_case::<T, f32>(case, F32_RTOL),
        other => panic!("unexpected dtype {other}"),
    }
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(
        fixture()["sklearn_version"],
        ferrikit_core::SKLEARN_REFERENCE_VERSION
    );
}

#[test]
fn cases_match_python() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().expect("cases");
    assert!(cases.len() > 35);
    for case in cases {
        match text(&case["y_true"]["dtype"]) {
            "int64" => run_labels::<i64>(case),
            "float64" => run_labels::<f64>(case),
            "bool" => run_labels::<bool>(case),
            "str" => run_labels::<String>(case),
            other => panic!("unexpected dtype {other}"),
        }
    }
}
