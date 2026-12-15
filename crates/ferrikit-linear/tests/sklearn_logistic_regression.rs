//! Differential tests against `sklearn.linear_model.LogisticRegression` of
//! scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/logistic_regression.py`.

use std::cmp::Ordering;

use ferrikit_core::{
    Estimator, Float, Label, ParamValue, Predict, PredictProba, Probabilities, Result, Score,
    Warning, capture_warnings,
};
use ferrikit_linear::linear_model::LogisticRegression;
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, Array2, ArrayD, Ix1, Ix2, IxDyn};
use serde_json::Value;

/// The iterations are those of SciPy; values differ by the summation order
/// of BLAS, which the iterations carry along.
const F64_RTOL: f64 = 1e-8;
/// float32 fits evaluate in float32, where NumPy and BLAS round by CPU.
const F32_RTOL: f64 = 1e-5;
/// Ill-conditioned problems stop once the projected gradient is below
/// `tol`, which fixes the solution only to about `tol` over the smallest
/// curvature; the paths of the two implementations part along the many
/// iterations, and the fixture holds no iteration count, which varies with
/// the CPU even in scikit-learn.
const ILL_CONDITIONED_RTOL: f64 = 1e-2;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/logistic_regression.json")).expect("valid fixture")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("string value")
}

/// Labels of the fixture.
trait FixtureLabel: Label + Sized {
    fn parse(value: &Value) -> Self;
}

impl FixtureLabel for i64 {
    fn parse(value: &Value) -> Self {
        value.as_i64().expect("integer label")
    }
}

impl FixtureLabel for f64 {
    fn parse(value: &Value) -> Self {
        float(value)
    }
}

impl FixtureLabel for bool {
    fn parse(value: &Value) -> Self {
        value.as_bool().expect("boolean label")
    }
}

impl FixtureLabel for String {
    fn parse(value: &Value) -> Self {
        text(value).to_owned()
    }
}

fn labels_of<T: FixtureLabel>(value: &Value) -> Vec<T> {
    value["data"]
        .as_array()
        .expect("data")
        .iter()
        .map(T::parse)
        .collect()
}

fn assert_labels<T: Label>(actual: &[T], expected: &[T], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!(a.label_cmp(e), Ordering::Equal, "{context}: {a:?} != {e:?}");
    }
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
                "{context}: {error}"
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
        Value::String(s) => ParamValue::Str(s.clone()),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        Value::Array(items) => ParamValue::List(items.iter().map(param_value).collect()),
        Value::Object(map) if map.contains_key("float") => ParamValue::Float(float(&map["float"])),
        Value::Object(map) if map.contains_key("dict") => ParamValue::Dict(
            map["dict"]
                .as_array()
                .unwrap()
                .iter()
                .map(|item| (param_value(&item[0]), param_value(&item[1])))
                .collect(),
        ),
        other => panic!("unexpected parameter {other}"),
    }
}

fn params(value: &Value) -> Vec<(String, ParamValue)> {
    value
        .as_object()
        .expect("params")
        .iter()
        .map(|(key, value)| (key.clone(), param_value(value)))
        .collect()
}

fn set_params<T: Label>(model: &mut LogisticRegression<T>, value: &Value) {
    let params = params(value);
    let params: Vec<(&str, ParamValue)> = params
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    model.set_params(&params).expect("valid parameter types");
}

fn matrix(value: &Value) -> Array2<f64> {
    float_array(value)
        .into_dimensionality::<Ix2>()
        .expect("matrix")
}

struct Data<T> {
    x: Array2<f64>,
    y: Vec<T>,
    sample_weight: Option<Array1<f64>>,
    x_test: Array2<f64>,
}

fn data<T: FixtureLabel>(case: &Value, datasets: &Value) -> Data<T> {
    let dataset = |key: &Value| &datasets[text(key)];
    let x = matrix(dataset(&case["x"]));
    let raw = dataset(&case["y"]);
    let y = match case["labels"].as_array() {
        Some(labels) => raw["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| T::parse(&labels[index.as_u64().unwrap() as usize]))
            .collect(),
        None => labels_of(raw),
    };
    let sample_weight = (!case["sample_weight"].is_null()).then(|| {
        float_array(dataset(&case["sample_weight"]))
            .into_dimensionality::<Ix1>()
            .unwrap()
    });
    let x_test = matrix(dataset(&case["x_test"]));
    Data {
        x,
        y,
        sample_weight,
        x_test,
    }
}

fn scale(values: &ArrayD<f64>) -> f64 {
    values
        .iter()
        .filter(|v| v.is_finite())
        .fold(1.0_f64, |m, v| m.max(v.abs()))
}

fn assert_close(actual: ArrayD<f64>, expected: &Value, rtol: f64, context: &str) {
    let expected = float_array(expected);
    assert_allclose(
        actual.view(),
        expected.view(),
        rtol,
        rtol * scale(&expected),
        context,
    );
}

/// Runs the fits and predictions of a case with features of type `F`.
fn run_case<T: FixtureLabel, F: Float>(case: &Value, datasets: &Value) {
    let name = text(&case["name"]);
    let ill_conditioned = case["ill_conditioned"].as_bool().unwrap();
    let rtol = if ill_conditioned {
        ILL_CONDITIONED_RTOL
    } else if F::DTYPE == "float32" || case["test_dtype"] == "float32" {
        F32_RTOL
    } else {
        F64_RTOL
    };
    let data: Data<T> = data(case, datasets);
    let x = data.x.mapv(F::from_f64);
    let y = Array1::from_vec(data.y.clone()).into_dyn();
    let mut model = LogisticRegression::<T>::new();
    set_params(&mut model, &case["params"]);
    for (number, outcome) in case["fits"].as_array().unwrap().iter().enumerate() {
        let context = format!("{name} fit {number}");
        set_params(&mut model, &outcome["update"]);
        let (fx, fy) = match outcome["data"].as_str() {
            Some("binary") => {
                let first = data.y[0].clone();
                let fy: Vec<T> = data
                    .y
                    .iter()
                    .map(|label| {
                        let positive = label.label_cmp(&first) == Ordering::Equal;
                        T::parse(&if positive { 1.into() } else { 0.into() })
                    })
                    .collect();
                (x.clone(), Array1::from_vec(fy).into_dyn())
            }
            Some("fewer_features") => {
                let n = x.ncols() - 1;
                (
                    x.slice_axis(ndarray::Axis(1), (0..n).into()).to_owned(),
                    y.clone(),
                )
            }
            _ => (x.clone(), y.clone()),
        };
        let (result, warnings) = capture_warnings(|| {
            model.fit_with_sample_weight(
                fx.view(),
                fy.view(),
                data.sample_weight.as_ref().map(|w| w.view()),
            )
        });
        if case["unsupported"].as_bool().unwrap() {
            // ferrikit stops where the unsupported solver would start, after
            // the checks and warnings that precede it.
            let error = result.expect_err(&context);
            assert!(
                matches!(error, ferrikit_core::Error::Unsupported { .. }),
                "{context}: {error}"
            );
            let before = case["warnings_before_solver"].as_u64().unwrap() as usize;
            let expected: Vec<String> = outcome["warnings"].as_array().unwrap()[..before]
                .iter()
                .map(|w| text(&w["message"]).to_owned())
                .collect();
            let actual: Vec<String> = warnings.iter().map(ToString::to_string).collect();
            assert_eq!(actual, expected, "{context}: warnings before the solver");
            return;
        }
        check_outcome(&context, outcome, &result, &warnings);
        if result.is_err() {
            assert!(
                !model.is_fitted(),
                "{context}: a failed fit leaves it unfitted"
            );
            return;
        }
        let expected = &outcome["result"];
        let classes: Vec<T> = labels_of(&expected["classes"]);
        assert_labels(
            model.classes().unwrap(),
            &classes,
            &format!("{context}: classes_"),
        );
        assert_close(
            model.coef().unwrap().clone().into_dyn(),
            &expected["coef"],
            rtol,
            &format!("{context}: coef_"),
        );
        assert_close(
            model.intercept().unwrap().clone().into_dyn(),
            &expected["intercept"],
            rtol,
            &format!("{context}: intercept_"),
        );
        if !ill_conditioned {
            let n_iter: Vec<u64> = expected["n_iter"]["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap())
                .collect();
            let actual: Vec<u64> = model.n_iter().unwrap().iter().map(|&n| n as u64).collect();
            assert_eq!(actual, n_iter, "{context}: n_iter_");
        }
    }

    if case["test_dtype"] == "float32" {
        predictions::<T, f32>(&model, case, &data, rtol);
    } else {
        predictions::<T, f64>(&model, case, &data, rtol);
    }
}

fn predictions<T: FixtureLabel, G: Float>(
    model: &LogisticRegression<T>,
    case: &Value,
    data: &Data<T>,
    rtol: f64,
) {
    let name = text(&case["name"]);
    let x_test = data.x_test.mapv(G::from_f64);
    let (result, warnings) = capture_warnings(|| model.decision_function(x_test.view()));
    let outcome = &case["decision_function"];
    check_outcome(
        &format!("{name} decision_function"),
        outcome,
        &result,
        &warnings,
    );
    if let Ok(scores) = result {
        assert_close(
            scores,
            &outcome["result"],
            rtol,
            &format!("{name} decision_function"),
        );
    }
    let (result, warnings) =
        capture_warnings(|| PredictProba::<G>::predict_proba(model, x_test.view()));
    let outcome = &case["predict_proba"];
    check_outcome(
        &format!("{name} predict_proba"),
        outcome,
        &result,
        &warnings,
    );
    if let Ok(Probabilities::Single(proba)) = result {
        assert_close(
            proba.into_dyn(),
            &outcome["result"],
            rtol,
            &format!("{name} predict_proba"),
        );
    }
    let (result, warnings) = capture_warnings(|| model.predict_log_proba(x_test.view()));
    let outcome = &case["predict_log_proba"];
    check_outcome(
        &format!("{name} predict_log_proba"),
        outcome,
        &result,
        &warnings,
    );
    if let Ok(log_proba) = result {
        // Log-probabilities of near-certain classes are tiny and amplify
        // the relative error of the probability.
        let expected = float_array(&outcome["result"]);
        assert_allclose(
            log_proba.into_dyn().view(),
            expected.view(),
            rtol,
            rtol * scale(&expected),
            &format!("{name} predict_log_proba"),
        );
    }
    let (result, warnings) = capture_warnings(|| Predict::<G, T>::predict(model, x_test.view()));
    let outcome = &case["predict"];
    check_outcome(&format!("{name} predict"), outcome, &result, &warnings);
    if let Ok(predicted) = result {
        let expected: Vec<T> = labels_of(&outcome["result"]);
        let actual: Vec<T> = predicted.iter().cloned().collect();
        assert_labels(&actual, &expected, &format!("{name} predict"));
    }
    let x = data.x.mapv(G::from_f64);
    let y = Array1::from_vec(data.y.clone()).into_dyn();
    let (result, warnings) =
        capture_warnings(|| Score::<G, T>::score(model, x.view(), y.view(), None));
    let outcome = &case["score"];
    check_outcome(&format!("{name} score"), outcome, &result, &warnings);
    if let Ok(score) = result {
        let expected = ArrayD::from_elem(IxDyn(&[]), float(&outcome["result"]));
        assert_allclose(
            ArrayD::from_elem(IxDyn(&[]), score).view(),
            expected.view(),
            1e-12,
            0.0,
            &format!("{name} score"),
        );
    }
}

fn dispatch<T: FixtureLabel>(case: &Value, datasets: &Value) {
    if case["x_dtype"] == "float32" {
        run_case::<T, f32>(case, datasets);
    } else {
        run_case::<T, f64>(case, datasets);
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
fn cases_match_sklearn() {
    let fixture = fixture();
    let datasets = &fixture["datasets"];
    let cases = fixture["cases"].as_array().expect("cases");
    assert!(cases.len() >= 70);
    // Every case runs, so that a failure lists all the cases it affects.
    let failures: Vec<&str> = cases
        .iter()
        .filter(|case| {
            std::panic::catch_unwind(|| match text(&case["label_dtype"]) {
                "int64" => dispatch::<i64>(case, datasets),
                "float64" => dispatch::<f64>(case, datasets),
                "bool" => dispatch::<bool>(case, datasets),
                "str" => dispatch::<String>(case, datasets),
                other => panic!("unexpected label dtype {other}"),
            })
            .is_err()
        })
        .map(|case| text(&case["name"]))
        .collect();
    assert!(failures.is_empty(), "failing cases: {failures:?}");
}
