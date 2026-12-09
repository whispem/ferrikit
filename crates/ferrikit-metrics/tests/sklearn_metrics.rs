//! Differential tests against `sklearn.metrics.accuracy_score` and
//! `sklearn.metrics.r2_score` of scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/metrics.py`.

use ferrikit_core::{Float, Label, Result, Warning, capture_warnings};
use ferrikit_metrics::{MetricValue, Multioutput, accuracy_score, r2_score};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, ArrayD, Ix1, IxDyn};
use serde_json::Value;

/// Default tolerances of docs/parity-criteria.md.
const F64_RTOL: f64 = 1e-7;
const F64_ATOL: f64 = 1e-12;
/// r2_score computes in float32 for float32 input in scikit-learn and in
/// float64 in ferrikit.
const F32_RTOL: f64 = 1e-4;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/metrics.json")).expect("valid fixture")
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

fn vector(value: &Value) -> Option<Array1<f64>> {
    (!value.is_null()).then(|| {
        float_array(value)
            .into_dimensionality::<Ix1>()
            .expect("one dimension")
    })
}

fn run_accuracy<T: FromFixture>(case: &Value) {
    let name = text(&case["name"]);
    let y_true = labels::<T>(&case["y_true"]);
    let y_pred = labels::<T>(&case["y_pred"]);
    let weights = vector(&case["sample_weight"]);
    let normalize = case["normalize"].as_bool().expect("normalize");
    let (result, warnings) = capture_warnings(|| {
        accuracy_score(
            y_true.view(),
            y_pred.view(),
            normalize,
            weights.as_ref().map(|w| w.view()),
        )
    });
    check_outcome(name, case, &result, &warnings);
    if let Ok(score) = result {
        let expected = case["result"].as_f64().expect("float result");
        assert!(
            (score - expected).abs() <= F64_ATOL + F64_RTOL * expected.abs(),
            "{name}: {score} != {expected}"
        );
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
fn accuracy_score_matches_python() {
    for case in fixture()["accuracy_score"].as_array().expect("cases") {
        match text(&case["y_true"]["dtype"]) {
            "int64" => run_accuracy::<i64>(case),
            "float64" => run_accuracy::<f64>(case),
            "bool" => run_accuracy::<bool>(case),
            "str" => run_accuracy::<String>(case),
            other => panic!("unexpected dtype {other}"),
        }
    }
}

fn multioutput(value: &Value) -> Multioutput {
    match value {
        Value::String(s) if s == "raw_values" => Multioutput::RawValues,
        Value::String(s) if s == "uniform_average" => Multioutput::UniformAverage,
        Value::String(s) if s == "variance_weighted" => Multioutput::VarianceWeighted,
        Value::Array(weights) => Multioutput::Weights(weights.iter().map(float).collect()),
        other => panic!("unexpected multioutput {other}"),
    }
}

fn run_r2<F: Float>(case: &Value, rtol: f64) {
    let name = text(&case["name"]);
    let y_true = float_array(&case["y_true"]).mapv(F::from_f64);
    let y_pred = float_array(&case["y_pred"]).mapv(F::from_f64);
    let weights = vector(&case["sample_weight"]).map(|w| w.mapv(F::from_f64));
    let force_finite = case["force_finite"].as_bool().expect("force_finite");
    let multioutput = multioutput(&case["multioutput"]);
    let (result, warnings) = capture_warnings(|| {
        r2_score(
            y_true.view(),
            y_pred.view(),
            weights.as_ref().map(|w| w.view()),
            &multioutput,
            force_finite,
        )
    });
    check_outcome(name, case, &result, &warnings);
    match (result, &case["result"]) {
        (Err(_), _) => {}
        (Ok(MetricValue::Scalar(score)), expected) => assert_allclose(
            ArrayD::from_elem(IxDyn(&[]), score).view(),
            ArrayD::from_elem(IxDyn(&[]), float(expected)).view(),
            rtol,
            F64_ATOL,
            name,
        ),
        (Ok(MetricValue::PerOutput(scores)), expected) => assert_allclose(
            scores.into_dyn().view(),
            float_array(expected).view(),
            rtol,
            F64_ATOL,
            name,
        ),
    }
}

#[test]
fn r2_score_matches_python() {
    for case in fixture()["r2_score"].as_array().expect("cases") {
        match text(&case["y_true"]["dtype"]) {
            "float64" => run_r2::<f64>(case, F64_RTOL),
            "float32" => run_r2::<f32>(case, F32_RTOL),
            other => panic!("unexpected dtype {other}"),
        }
    }
}
