//! Differential tests against `precision_recall_fscore_support`,
//! `precision_score`, `recall_score`, `f1_score` and `fbeta_score` of
//! `sklearn.metrics`, scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/prf.py`.

use ferrikit_core::{Label, ParamValue, Result, Warning, capture_warnings};
use ferrikit_metrics::{
    Average, MetricValue, PrfOptions, ZeroDivision, f1_score, fbeta_score,
    precision_recall_fscore_support, precision_score, recall_score,
};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, ArrayD, Ix1, IxDyn};
use serde_json::Value;

/// Ratios of sums of a few terms: the closed-form tolerances of
/// docs/parity-criteria.md.
const RTOL: f64 = 1e-7;
const ATOL: f64 = 1e-12;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/prf.json")).expect("valid fixture")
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

fn average(value: &Value) -> Option<Average> {
    match value.as_str() {
        None => None,
        Some("binary") => Some(Average::Binary),
        Some("micro") => Some(Average::Micro),
        Some("macro") => Some(Average::Macro),
        Some("weighted") => Some(Average::Weighted),
        Some("samples") => Some(Average::Samples),
        Some(other) => panic!("unexpected average {other}"),
    }
}

fn zero_division(value: &Value) -> ZeroDivision {
    match value {
        Value::String(s) if s == "warn" => ZeroDivision::Warn,
        Value::String(s) if s == "nan" => ZeroDivision::Nan,
        value if value.as_f64() == Some(0.0) => ZeroDivision::Zero,
        value if value.as_f64() == Some(1.0) => ZeroDivision::One,
        other => panic!("unexpected zero_division {other}"),
    }
}

fn pos_label(value: &Value) -> ParamValue {
    match value {
        Value::Null => ParamValue::None,
        Value::Bool(b) => ParamValue::Bool(*b),
        Value::String(s) => ParamValue::Str(s.clone()),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        other => panic!("unexpected pos_label {other}"),
    }
}

fn compare_value(context: &str, actual: &MetricValue, expected: &Value) {
    let actual = match actual {
        MetricValue::Scalar(v) => ArrayD::from_elem(IxDyn(&[]), *v),
        MetricValue::PerOutput(values) => values.clone().into_dyn(),
    };
    let expected = match expected {
        Value::Object(_) => float_array(expected),
        value => ArrayD::from_elem(IxDyn(&[]), float(value)),
    };
    assert_allclose(actual.view(), expected.view(), RTOL, ATOL, context);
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
    let options = PrfOptions {
        labels: given.as_deref(),
        pos_label: pos_label(&case["pos_label"]),
        average: average(&case["average"]),
        sample_weight: weights.as_ref().map(|w| w.view()),
        zero_division: zero_division(&case["zero_division"]),
    };
    let beta = float(&case["beta"]);
    let (y_true, y_pred) = (y_true.view(), y_pred.view());
    let (result, warnings): (Result<Vec<Option<MetricValue>>>, Vec<Warning>) =
        capture_warnings(|| match function {
            "precision_recall_fscore_support" => {
                precision_recall_fscore_support(y_true, y_pred, beta, &options).map(|r| {
                    vec![
                        Some(r.precision),
                        Some(r.recall),
                        Some(r.fscore),
                        r.support.map(MetricValue::PerOutput),
                    ]
                })
            }
            "precision_score" => precision_score(y_true, y_pred, &options).map(|v| vec![Some(v)]),
            "recall_score" => recall_score(y_true, y_pred, &options).map(|v| vec![Some(v)]),
            "f1_score" => f1_score(y_true, y_pred, &options).map(|v| vec![Some(v)]),
            "fbeta_score" => fbeta_score(y_true, y_pred, beta, &options).map(|v| vec![Some(v)]),
            other => panic!("unexpected function {other}"),
        });
    check_outcome(&name, case, &result, &warnings);
    let Ok(values) = result else { return };
    let expected: Vec<&Value> = match &case["result"] {
        Value::Object(object) if object.contains_key("tuple") => {
            object["tuple"].as_array().unwrap().iter().collect()
        }
        value => vec![value],
    };
    assert_eq!(values.len(), expected.len(), "{name}");
    for (index, (actual, expected)) in values.iter().zip(expected).enumerate() {
        let context = format!("{name}[{index}]");
        match (actual, expected) {
            (None, Value::Null) => {}
            (Some(actual), expected) if !expected.is_null() => {
                compare_value(&context, actual, expected);
            }
            (actual, expected) => panic!("{context}: {actual:?} != {expected}"),
        }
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
    assert!(cases.len() > 350);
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
