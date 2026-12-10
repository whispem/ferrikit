//! Differential tests against the regression error metrics of
//! `sklearn.metrics` of scikit-learn 1.9.1: `mean_absolute_error`,
//! `mean_squared_error`, `root_mean_squared_error`,
//! `mean_absolute_percentage_error`, `median_absolute_error`, `max_error`
//! and `explained_variance_score`.
//!
//! The fixture is written by `tools/oracle/regression_metrics.py`.

use ferrikit_core::{Float, Result, Warning, capture_warnings};
use ferrikit_metrics::{
    MetricValue, Multioutput, explained_variance_score, max_error, mean_absolute_error,
    mean_absolute_percentage_error, mean_squared_error, median_absolute_error,
    root_mean_squared_error,
};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, ArrayD, Ix1, IxDyn};
use serde_json::Value;

/// Default tolerances of docs/parity-criteria.md.
const F64_RTOL: f64 = 1e-7;
const F64_ATOL: f64 = 1e-12;
/// scikit-learn computes in float32 for float32 input; ferrikit in f64.
const F32_RTOL: f64 = 1e-4;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/regression_metrics.json")).expect("valid fixture")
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

fn multioutput(value: &Value) -> Multioutput {
    match value {
        Value::String(s) if s == "raw_values" => Multioutput::RawValues,
        Value::String(s) if s == "uniform_average" => Multioutput::UniformAverage,
        Value::String(s) if s == "variance_weighted" => Multioutput::VarianceWeighted,
        Value::Array(weights) => Multioutput::Weights(weights.iter().map(float).collect()),
        other => panic!("unexpected multioutput {other}"),
    }
}

fn run_case<F: Float>(case: &Value, rtol: f64) {
    let metric = text(&case["metric"]);
    let name = format!("{metric} {}", text(&case["name"]));
    let y_true = float_array(&case["y_true"]).mapv(F::from_f64);
    let y_pred = float_array(&case["y_pred"]).mapv(F::from_f64);
    let weights: Option<Array1<F>> = (!case["sample_weight"].is_null()).then(|| {
        float_array(&case["sample_weight"])
            .mapv(F::from_f64)
            .into_dimensionality::<Ix1>()
            .expect("one dimension")
    });
    let weights = weights.as_ref().map(|w| w.view());
    let multioutput = multioutput(&case["multioutput"]);
    let force_finite = case["force_finite"].as_bool().expect("force_finite");
    let (y_true, y_pred) = (y_true.view(), y_pred.view());
    let (result, warnings) = capture_warnings(|| match metric {
        "mean_absolute_error" => mean_absolute_error(y_true, y_pred, weights, &multioutput),
        "mean_squared_error" => mean_squared_error(y_true, y_pred, weights, &multioutput),
        "root_mean_squared_error" => root_mean_squared_error(y_true, y_pred, weights, &multioutput),
        "mean_absolute_percentage_error" => {
            mean_absolute_percentage_error(y_true, y_pred, weights, &multioutput)
        }
        "median_absolute_error" => median_absolute_error(y_true, y_pred, weights, &multioutput),
        "explained_variance_score" => {
            explained_variance_score(y_true, y_pred, weights, &multioutput, force_finite)
        }
        "max_error" => max_error(y_true, y_pred).map(MetricValue::Scalar),
        other => panic!("unexpected metric {other}"),
    });
    check_outcome(&name, case, &result, &warnings);
    match (result, &case["result"]) {
        (Err(_), _) => {}
        (Ok(MetricValue::Scalar(score)), expected) => assert_allclose(
            ArrayD::from_elem(IxDyn(&[]), score).view(),
            ArrayD::from_elem(IxDyn(&[]), float(expected)).view(),
            rtol,
            F64_ATOL,
            &name,
        ),
        (Ok(MetricValue::PerOutput(scores)), expected) => assert_allclose(
            scores.into_dyn().view(),
            float_array(expected).view(),
            rtol,
            F64_ATOL,
            &name,
        ),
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
fn metrics_match_python() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().expect("cases");
    assert!(cases.len() > 160);
    for case in cases {
        match text(&case["y_true"]["dtype"]) {
            "float64" => run_case::<f64>(case, F64_RTOL),
            "float32" => run_case::<f32>(case, F32_RTOL),
            other => panic!("unexpected dtype {other}"),
        }
    }
}
