//! Differential tests against `sklearn.dummy.DummyRegressor` of
//! scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/dummy_regressor.py`.

use ferrikit_core::{
    Estimator, Float, ParamValue, Predict, Result, Score, Warning, capture_warnings,
};
use ferrikit_linear::dummy::DummyRegressor;
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, Array2, ArrayD, Ix1, IxDyn};
use serde_json::Value;

/// Default tolerances of docs/parity-criteria.md.
const F64_RTOL: f64 = 1e-7;
const F64_ATOL: f64 = 1e-12;
/// scikit-learn averages float32 targets in float32; ferrikit in f64.
const F32_RTOL: f64 = 1e-4;

/// Cases whose representation differs: an int given to the float parameter
/// `constant` is stored as a float, as documented in the known limitations.
const INT_FOR_FLOAT: &[&str] = &["constant_int"];

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/dummy_regressor.json")).expect("valid fixture")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("string value")
}

fn check_outcome<R>(context: &str, outcome: &Value, result: &Result<R>, warnings: &[Warning]) {
    match (&outcome["error"], result) {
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
    let expected: Vec<(String, String)> = outcome["warnings"]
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

fn param_value(value: &Value) -> ParamValue {
    match value {
        Value::Null => ParamValue::None,
        Value::String(s) if matches!(s.as_str(), "nan" | "inf" | "-inf") => {
            ParamValue::Float(float(value))
        }
        Value::String(s) => ParamValue::Str(s.clone()),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        Value::Array(items) => ParamValue::List(items.iter().map(param_value).collect()),
        other => panic!("unexpected parameter {other}"),
    }
}

fn run_case<T: Float>(case: &Value, rtol: f64) {
    let name = text(&case["name"]);
    let mut regressor = DummyRegressor::new();
    let params: Vec<(&str, ParamValue)> = case["params"]
        .as_object()
        .expect("params")
        .iter()
        .map(|(key, value)| (key.as_str(), param_value(value)))
        .collect();
    regressor.set_params(&params).expect("valid parameters");
    if !INT_FOR_FLOAT.contains(&name) {
        assert_eq!(regressor.repr(), text(&case["repr"]), "{name}");
    }

    let shape: Vec<usize> = case["x_shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap() as usize)
        .collect();
    let x = Array2::<f64>::zeros((shape[0], shape[1]));
    let y: ArrayD<T> = float_array(&case["y"]).mapv(T::from_f64);
    let weights: Option<Array1<f64>> = (!case["sample_weight"].is_null()).then(|| {
        float_array(&case["sample_weight"])
            .into_dimensionality::<Ix1>()
            .unwrap()
    });

    let (result, warnings) = capture_warnings(|| {
        regressor.fit_with_sample_weight(x.view(), y.view(), weights.as_ref().map(|w| w.view()))
    });
    check_outcome(&format!("{name} fit"), &case["fit"], &result, &warnings);
    if result.is_err() {
        assert!(
            !regressor.is_fitted(),
            "{name}: a failed fit leaves the regressor unfitted"
        );
        return;
    }

    let state = &case["state"];
    assert_eq!(
        regressor.n_features_in().unwrap() as u64,
        state["n_features_in"].as_u64().unwrap()
    );
    assert_eq!(
        regressor.n_outputs().unwrap() as u64,
        state["n_outputs"].as_u64().unwrap()
    );
    assert_allclose(
        regressor.constant_values().unwrap().into_dyn().view(),
        float_array(&state["constant"]).view(),
        rtol,
        F64_ATOL,
        &format!("{name} constant_"),
    );

    let n_test = case["n_test"].as_u64().unwrap() as usize;
    let x_test = Array2::<f64>::zeros((n_test, shape[1]));
    let (result, warnings) =
        capture_warnings(|| regressor.predict_with_std::<f64, T>(x_test.view()));
    check_outcome(
        &format!("{name} predict"),
        &case["predict"],
        &result,
        &warnings,
    );
    if let Ok((prediction, std)) = result {
        let expected = &case["predict"]["result"];
        assert_allclose(
            prediction.mapv(Float::as_f64).view(),
            float_array(&expected["prediction"]).view(),
            rtol,
            F64_ATOL,
            &format!("{name} predict"),
        );
        assert_allclose(
            std.view(),
            float_array(&expected["std"]).view(),
            0.0,
            0.0,
            name,
        );
    }

    let (result, warnings) = capture_warnings(|| {
        regressor.score(x.view(), y.view(), weights.as_ref().map(|w| w.view()))
    });
    check_outcome(&format!("{name} score"), &case["score"], &result, &warnings);
    if let Ok(score) = result {
        assert_allclose(
            ArrayD::from_elem(IxDyn(&[]), score).view(),
            ArrayD::from_elem(IxDyn(&[]), float(&case["score"]["result"])).view(),
            rtol,
            F64_ATOL,
            &format!("{name} score"),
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
fn cases_match_python() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().expect("cases");
    assert!(cases.len() > 30);
    for case in cases {
        match text(&case["y"]["dtype"]) {
            "float64" => run_case::<f64>(case, F64_RTOL),
            "float32" => run_case::<f32>(case, F32_RTOL),
            other => panic!("unexpected dtype {other}"),
        }
    }
}

#[test]
fn other_behaviours_match_python() {
    let fixture = fixture();
    let other = &fixture["other"];

    let regressor = DummyRegressor::new();
    let result = Predict::<f64, f64>::predict(&regressor, Array2::zeros((2, 1)).view());
    check_outcome("not fitted", &other["not_fitted"], &result, &[]);

    let mut regressor = DummyRegressor::new();
    let result = regressor.set_params(&[("strategy", "foo".into())]);
    check_outcome("unknown strategy", &other["unknown_strategy"], &result, &[]);

    let mut regressor = DummyRegressor::new();
    let result = regressor.fit_with_sample_weight(
        Array2::<f64>::zeros((3, 1)).view(),
        ArrayD::<f64>::zeros(IxDyn(&[2])).view(),
        None,
    );
    check_outcome("x and y lengths", &other["x_y_length"], &result, &[]);

    assert_eq!(DummyRegressor::new().repr(), text(&other["default_repr"]));
    let mut regressor = DummyRegressor::new();
    regressor
        .set_params(&[("strategy", "quantile".into()), ("quantile", 0.3.into())])
        .unwrap();
    for (key, value) in regressor.get_params(true) {
        assert_eq!(value, param_value(&other["get_params"][&key]), "{key}");
    }
}
