//! Differential tests against `sklearn.preprocessing.StandardScaler` of
//! scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/standard_scaler.py`. Each scenario
//! runs a sequence of calls on one scaler and records the result, errors,
//! warnings and fitted attributes after each call.

use ferrikit_core::{
    Estimator, FeatureNamesOut, FitTransform, Float, InverseTransform, ParamValue, Result,
    Transform, Warning, capture_warnings,
};
use ferrikit_preprocessing::{SamplesSeen, StandardScaler};
use ferrikit_testing::{assert_allclose, float_array};
use ndarray::{Array1, Array2, ArrayD, Ix1, Ix2};
use serde_json::Value;

/// Default tolerances of docs/parity-criteria.md.
const F64_RTOL: f64 = 1e-7;
const F64_ATOL: f64 = 1e-12;
const F32_RTOL: f64 = 1e-4;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/standard_scaler.json")).expect("valid fixture")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("string value")
}

fn check_errors_and_warnings<R>(
    context: &str,
    step: &Value,
    result: &Result<R>,
    warnings: &[Warning],
) {
    match (&step["error"], result) {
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
    let expected: Vec<(String, String)> = step["warnings"]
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

fn scaler_from(params: &Value) -> StandardScaler {
    let mut scaler = StandardScaler::new();
    let params: Vec<(&str, ParamValue)> = params
        .as_object()
        .expect("params")
        .iter()
        .map(|(key, value)| {
            (
                key.as_str(),
                ParamValue::Bool(value.as_bool().expect("bool")),
            )
        })
        .collect();
    scaler.set_params(&params).expect("valid params");
    scaler
}

fn compare_optional(context: &str, actual: Option<Array1<f64>>, expected: &Value) {
    match (actual, expected) {
        (None, Value::Null) => {}
        (Some(actual), Value::Null) => panic!("{context}: expected None, got {actual}"),
        (None, expected) => panic!("{context}: expected {expected}, got None"),
        (Some(actual), expected) => assert_allclose(
            actual.into_dyn().view(),
            float_array(expected).view(),
            F64_RTOL,
            F64_ATOL,
            context,
        ),
    }
}

fn compare_state(context: &str, scaler: &StandardScaler, state: &Value) {
    if state.is_null() {
        assert!(!scaler.is_fitted(), "{context}: should not be fitted");
        return;
    }
    assert_eq!(
        scaler.n_features_in().unwrap() as u64,
        state["n_features_in"].as_u64().unwrap(),
        "{context}"
    );
    compare_optional(
        &format!("{context} mean_"),
        scaler.mean().unwrap().map(|a| a.to_owned()),
        &state["mean"],
    );
    compare_optional(
        &format!("{context} var_"),
        scaler.var().unwrap().map(|a| a.to_owned()),
        &state["var"],
    );
    compare_optional(
        &format!("{context} scale_"),
        scaler.scale().unwrap().map(|a| a.to_owned()),
        &state["scale"],
    );
    let expected = float_array(&state["n_samples_seen"]);
    let actual = match scaler.n_samples_seen().unwrap() {
        SamplesSeen::Uniform(count) => ArrayD::from_elem(ndarray::IxDyn(&[]), count),
        SamplesSeen::PerFeature(counts) => counts.into_dyn(),
    };
    assert_allclose(
        actual.view(),
        expected.view(),
        F64_RTOL,
        F64_ATOL,
        &format!("{context} n_samples_seen_"),
    );
}

fn input<F: Float>(value: &Value) -> Array2<F> {
    float_array(value)
        .mapv(F::from_f64)
        .into_dimensionality::<Ix2>()
        .expect("two dimensions")
}

fn run_step<F: Float>(context: &str, scaler: &mut StandardScaler, step: &Value) {
    let x = input::<F>(&step["x"]);
    let sample_weight: Option<Array1<F>> = match &step["sample_weight"] {
        Value::Null => None,
        value => Some(
            float_array(value)
                .mapv(F::from_f64)
                .into_dimensionality::<Ix1>()
                .expect("one dimension"),
        ),
    };
    let weights = sample_weight.as_ref().map(|w| w.view());
    let method = text(&step["method"]);
    let (result, warnings): (Result<Option<Array2<F>>>, Vec<Warning>) =
        capture_warnings(|| match method {
            "fit" => scaler
                .fit_with_sample_weight(x.view(), weights)
                .map(|()| None),
            "partial_fit" => scaler
                .partial_fit_with_sample_weight(x.view(), weights)
                .map(|()| None),
            "fit_transform" => scaler.fit_transform(x.view()).map(Some),
            "transform" => scaler.transform(x.view()).map(Some),
            "inverse_transform" => scaler.inverse_transform(x.view()).map(Some),
            other => panic!("unknown method {other}"),
        });
    let context = format!("{context} {method}");
    check_errors_and_warnings(&context, step, &result, &warnings);
    if let Ok(Some(output)) = result {
        let expected = &step["result"];
        let rtol = if text(&expected["dtype"]) == "float32" {
            F32_RTOL
        } else {
            F64_RTOL
        };
        assert_eq!(
            text(&expected["dtype"]),
            text(&step["x"]["dtype"]),
            "{context}: dtype is preserved"
        );
        assert_allclose(
            output.mapv(Float::as_f64).into_dyn().view(),
            float_array(expected).view(),
            rtol,
            F64_ATOL,
            &context,
        );
    }
    compare_state(&context, scaler, &step["state"]);
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(
        fixture()["sklearn_version"],
        ferrikit_core::SKLEARN_REFERENCE_VERSION
    );
}

#[test]
fn scenarios_match_python() {
    let fixture = fixture();
    let scenarios = fixture["scenarios"].as_array().expect("scenarios");
    assert!(scenarios.len() > 30);
    for scenario in scenarios {
        let name = text(&scenario["name"]);
        let mut scaler = scaler_from(&scenario["params"]);
        assert_eq!(scaler.repr(), text(&scenario["repr"]), "{name}");
        for (index, step) in scenario["steps"]
            .as_array()
            .expect("steps")
            .iter()
            .enumerate()
        {
            let context = format!("{name}[{index}]");
            match text(&step["x"]["dtype"]) {
                "float64" => run_step::<f64>(&context, &mut scaler, step),
                "float32" => run_step::<f32>(&context, &mut scaler, step),
                other => panic!("unexpected dtype {other}"),
            }
        }
    }
}

#[test]
fn feature_names_out_match_python() {
    let fixture = fixture();
    let cases = &fixture["feature_names_out"];
    let unfitted = StandardScaler::new();
    let mut fitted = StandardScaler::new();
    fitted
        .fit_with_sample_weight(ndarray::array![[1.0, 2.0], [3.0, 4.0]].view(), None)
        .unwrap();
    let given = vec!["a".to_owned(), "b".to_owned()];
    let short = vec!["a".to_owned()];
    let results = [
        ("unfitted", unfitted.get_feature_names_out(None)),
        ("generated", fitted.get_feature_names_out(None)),
        ("given", fitted.get_feature_names_out(Some(&given))),
        ("wrong_length", fitted.get_feature_names_out(Some(&short))),
    ];
    for (name, result) in results {
        let case = &cases[name];
        check_errors_and_warnings(name, case, &result, &[]);
        if let Ok(names) = result {
            let expected: Vec<&str> = case["result"]
                .as_array()
                .unwrap()
                .iter()
                .map(text)
                .collect();
            assert_eq!(names, expected, "{name}");
        }
    }
}

#[test]
fn params_match_python() {
    let fixture = fixture();
    let scaler = StandardScaler::new().with_mean(false);
    assert_eq!(scaler.repr(), text(&fixture["params"]["repr"]));
    // Types are checked by set_params rather than fit, as documented in the
    // known limitations.
    let error = StandardScaler::new()
        .set_params(&[("with_mean", "yes".into())])
        .unwrap_err();
    let expected = &fixture["params"]["type_error"];
    assert_eq!(error.sklearn_exception(), expected["class"].as_str());
    assert_eq!(error.to_string(), text(&expected["message"]));
    let expected = fixture["params"]["get_params"].as_object().unwrap();
    let actual = scaler.get_params(true);
    assert_eq!(actual.len(), expected.len());
    for (key, value) in actual {
        assert_eq!(
            ParamValue::Bool(expected[&key].as_bool().unwrap()),
            value,
            "{key}"
        );
    }
}
