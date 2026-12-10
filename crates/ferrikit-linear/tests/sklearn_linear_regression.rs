//! Differential tests against `sklearn.linear_model.LinearRegression` of
//! scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/linear_regression.py`.

use ferrikit_core::{
    Estimator, Float, ParamValue, Predict, Result, Score, Warning, capture_warnings,
};
use ferrikit_linear::linear_model::LinearRegression;
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, ArrayD, ArrayViewD, Ix1, Ix2, IxDyn};
use serde_json::Value;

/// Closed-form tolerances of docs/parity-criteria.md.
const F64_RTOL: f64 = 1e-7;
const F64_ATOL: f64 = 1e-12;
/// scikit-learn solves float32 problems in float32; ferrikit in f64.
const F32_RTOL: f64 = 1e-4;
const F32_ATOL: f64 = 1e-5;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/linear_regression.json")).expect("valid fixture")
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
        Value::Bool(b) => ParamValue::Bool(*b),
        Value::String(s) if matches!(s.as_str(), "nan" | "inf" | "-inf") => {
            ParamValue::Float(float(value))
        }
        Value::String(s) => ParamValue::Str(s.clone()),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        other => panic!("unexpected parameter {other}"),
    }
}

fn params(value: &Value) -> Vec<(&str, ParamValue)> {
    value
        .as_object()
        .expect("params")
        .iter()
        .map(|(key, value)| (key.as_str(), param_value(value)))
        .collect()
}

fn close(actual: ArrayViewD<'_, f64>, expected: &Value, tolerance: (f64, f64), context: &str) {
    assert_allclose(
        actual,
        float_array(expected).view(),
        tolerance.0,
        tolerance.1,
        context,
    );
}

fn run_case<F: Float>(case: &Value, tolerance: (f64, f64)) {
    let name = text(&case["name"]);
    let mut regressor = LinearRegression::new();
    let result = regressor.set_params(&params(&case["params"]));
    assert!(result.is_ok(), "{name}: {result:?}");
    assert_eq!(regressor.repr(), text(&case["repr"]), "{name}");

    let x = float_array(&case["x"])
        .mapv(F::from_f64)
        .into_dimensionality::<Ix2>()
        .unwrap();
    let y: ArrayD<F> = float_array(&case["y"]).mapv(F::from_f64);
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
            "{name}: failed fit leaves it unfitted"
        );
        return;
    }

    let state = &case["state"];
    assert_eq!(
        regressor.n_features_in().unwrap() as u64,
        state["n_features_in"].as_u64().unwrap()
    );
    if let Some(errors) = state.get("attribute_errors") {
        // positive=True sets neither rank_ nor singular_.
        check_outcome(
            &format!("{name} rank_"),
            &serde_json::json!({"error": errors["rank_"], "warnings": []}),
            &regressor.rank(),
            &[],
        );
        check_outcome(
            &format!("{name} singular_"),
            &serde_json::json!({"error": errors["singular_"], "warnings": []}),
            &regressor.singular(),
            &[],
        );
    } else {
        assert_eq!(
            regressor.rank().unwrap() as u64,
            state["rank"].as_u64().unwrap(),
            "{name} rank_"
        );
        let singular = regressor.singular().unwrap();
        let scale = singular.iter().fold(0.0_f64, |m, v| m.max(*v));
        // Singular values that are zero in exact arithmetic come out as
        // different multiples of the machine precision.
        close(
            singular.view().into_dyn(),
            &state["singular"],
            (tolerance.0, tolerance.1.max(1e-12 * scale)),
            &format!("{name} singular_"),
        );
    }
    close(
        regressor.coef().unwrap().view(),
        &state["coef"],
        tolerance,
        &format!("{name} coef_"),
    );
    close(
        regressor.intercept().unwrap().view(),
        &state["intercept"],
        tolerance,
        &format!("{name} intercept_"),
    );

    let x_test = float_array(&case["x_test"])
        .mapv(F::from_f64)
        .into_dimensionality::<Ix2>()
        .unwrap();
    let (result, warnings) =
        capture_warnings(|| Predict::<F, F>::predict(&regressor, x_test.view()));
    check_outcome(
        &format!("{name} predict"),
        &case["predict"],
        &result,
        &warnings,
    );
    if let Ok(prediction) = result {
        close(
            prediction.mapv(Float::as_f64).view(),
            &case["predict"]["result"],
            tolerance,
            &format!("{name} predict"),
        );
    }

    let score_weight: Option<Array1<f64>> = (!case["score_weight"].is_null()).then(|| {
        float_array(&case["score_weight"])
            .into_dimensionality::<Ix1>()
            .unwrap()
    });
    let (result, warnings) = capture_warnings(|| {
        regressor.score(x.view(), y.view(), score_weight.as_ref().map(|w| w.view()))
    });
    check_outcome(&format!("{name} score"), &case["score"], &result, &warnings);
    if let Ok(score) = result {
        assert_allclose(
            ArrayD::from_elem(IxDyn(&[]), score).view(),
            ArrayD::from_elem(IxDyn(&[]), float(&case["score"]["result"])).view(),
            tolerance.0,
            tolerance.1,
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
    assert!(cases.len() > 40);
    for case in cases {
        match text(&case["x"]["dtype"]) {
            "float64" => run_case::<f64>(case, (F64_RTOL, F64_ATOL)),
            "float32" => run_case::<f32>(case, (F32_RTOL, F32_ATOL)),
            other => panic!("unexpected dtype {other}"),
        }
    }
}

#[test]
fn other_behaviours_match_python() {
    let fixture = fixture();
    let other = &fixture["other"];

    let regressor = LinearRegression::new();
    let result = Predict::<f64, f64>::predict(&regressor, ndarray::Array2::zeros((2, 1)).view());
    check_outcome("not fitted", &other["not_fitted"], &result, &[]);

    for (name, outcome) in other["parameter_errors"].as_object().unwrap() {
        let mut regressor = LinearRegression::new();
        // Types are checked by set_params rather than fit, as documented in
        // the known limitations.
        let result = regressor.set_params(&params(&outcome["params"]));
        check_outcome(name, outcome, &result, &[]);
    }

    assert_eq!(LinearRegression::new().repr(), text(&other["default_repr"]));
    let regressor = LinearRegression::new()
        .fit_intercept(false)
        .n_jobs(Some(2))
        .tol(0.1)
        .copy_x(false);
    // scikit-learn wraps long representations over several lines.
    let expected: Vec<&str> = text(&other["repr"])
        .split('\n')
        .map(str::trim_start)
        .collect();
    assert_eq!(regressor.repr(), expected.join(" "));
    for (key, value) in regressor.get_params(true) {
        assert_eq!(value, param_value(&other["get_params"][&key]), "{key}");
    }
}
