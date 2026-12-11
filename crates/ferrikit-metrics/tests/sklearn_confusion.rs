//! Differential tests against `confusion_matrix`,
//! `multilabel_confusion_matrix` and `balanced_accuracy_score` of
//! `sklearn.metrics`, scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/confusion.py`.

use ferrikit_core::{Label, Result, Warning, capture_warnings};
use ferrikit_metrics::{
    Normalize, balanced_accuracy_score, confusion_matrix, multilabel_confusion_matrix,
};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, ArrayD, Ix1, IxDyn};
use serde_json::Value;

/// Counts are exact; normalized and weighted values are sums of a few
/// terms, so the closed-form tolerances of docs/parity-criteria.md apply.
const RTOL: f64 = 1e-7;
const ATOL: f64 = 1e-12;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/confusion.json")).expect("valid fixture")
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

fn normalize(value: &Value) -> Option<Normalize> {
    match value.as_str() {
        None => None,
        Some("true") => Some(Normalize::True),
        Some("pred") => Some(Normalize::Pred),
        Some("all") => Some(Normalize::All),
        Some(other) => panic!("unexpected normalize {other}"),
    }
}

fn run_case<T: FromFixture>(case: &Value) {
    let function = text(&case["function"]);
    let name = format!("{function} {}", text(&case["name"]));
    let y_true: ArrayD<T> = labels(&case["y_true"]);
    let y_pred: ArrayD<T> = labels(&case["y_pred"]);
    let given: Option<Vec<T>> =
        (!case["labels"].is_null()).then(|| labels::<T>(&case["labels"]).into_iter().collect());
    let weights: Option<Array1<f64>> = (!case["sample_weight"].is_null()).then(|| {
        float_array(&case["sample_weight"])
            .into_dimensionality::<Ix1>()
            .expect("one dimension")
    });
    let weights = weights.as_ref().map(|w| w.view());
    let (result, warnings): (Result<ArrayD<f64>>, Vec<Warning>) =
        capture_warnings(|| match function {
            "confusion_matrix" => confusion_matrix(
                y_true.view(),
                y_pred.view(),
                given.as_deref(),
                weights,
                normalize(&case["normalize"]),
            )
            .map(|m| m.into_dyn()),
            "multilabel_confusion_matrix" => multilabel_confusion_matrix(
                y_true.view(),
                y_pred.view(),
                weights,
                given.as_deref(),
                case["samplewise"].as_bool().expect("samplewise"),
            )
            .map(|m| m.into_dyn()),
            "balanced_accuracy_score" => balanced_accuracy_score(
                y_true.view(),
                y_pred.view(),
                weights,
                case["adjusted"].as_bool().expect("adjusted"),
            )
            .map(|score| ArrayD::from_elem(IxDyn(&[]), score)),
            other => panic!("unexpected function {other}"),
        });
    check_outcome(&name, case, &result, &warnings);
    if let Ok(actual) = result {
        let expected = match &case["result"] {
            Value::Object(_) => float_array(&case["result"]),
            value => ArrayD::from_elem(IxDyn(&[]), float(value)),
        };
        assert_allclose(actual.view(), expected.view(), RTOL, ATOL, &name);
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
    assert!(cases.len() > 60);
    for case in cases {
        match text(&case["y_true"]["dtype"]) {
            "int64" => run_case::<i64>(case),
            "float64" => run_case::<f64>(case),
            "bool" => run_case::<bool>(case),
            "str" => run_case::<String>(case),
            other => panic!("unexpected dtype {other}"),
        }
    }
}
