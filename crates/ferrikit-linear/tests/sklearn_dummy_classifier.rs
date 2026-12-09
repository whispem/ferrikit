//! Differential tests against `sklearn.dummy.DummyClassifier` of
//! scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/dummy_classifier.py`.

use std::cmp::Ordering;
use std::sync::{Arc, Mutex};

use ferrikit_core::{
    Estimator, Label, ParamValue, Predict, PredictProba, Probabilities, RandomState, Result, Score,
    Warning, capture_warnings,
};
use ferrikit_linear::dummy::DummyClassifier;
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, Array2, ArrayD, Ix1, IxDyn};
use serde_json::Value;

const RTOL: f64 = 1e-12;
const ATOL: f64 = 1e-15;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/dummy_classifier.json")).expect("valid fixture")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("string value")
}

/// scikit-learn wraps long representations over several lines; ferrikit
/// writes them on one line, as documented in the known limitations.
fn one_line(repr: &str) -> String {
    repr.split('\n')
        .map(str::trim_start)
        .collect::<Vec<_>>()
        .join(" ")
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

fn shape(value: &Value) -> Vec<usize> {
    value["shape"]
        .as_array()
        .expect("shape")
        .iter()
        .map(|n| n.as_u64().unwrap() as usize)
        .collect()
}

fn labels<T: FixtureLabel>(value: &Value) -> ArrayD<T> {
    let data: Vec<T> = value["data"]
        .as_array()
        .expect("data")
        .iter()
        .map(T::parse)
        .collect();
    ArrayD::from_shape_vec(IxDyn(&shape(value)), data).expect("consistent shape")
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
        Value::String(s) => ParamValue::Str(s.clone()),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        Value::Array(items) => ParamValue::List(items.iter().map(param_value).collect()),
        other => panic!("unexpected parameter {other}"),
    }
}

fn params(case: &Value) -> Vec<(String, ParamValue)> {
    case["params"]
        .as_object()
        .expect("params")
        .iter()
        .map(|(key, value)| {
            let value = if value.get("random_state").is_some() {
                let seed = case["shared_seed"].as_i64().expect("shared seed");
                ParamValue::RandomState(Arc::new(Mutex::new(RandomState::new(seed).unwrap())))
            } else {
                param_value(value)
            };
            (key.clone(), value)
        })
        .collect()
}

fn check_probabilities(
    context: &str,
    outcome: &Value,
    result: Result<Probabilities>,
    warnings: &[Warning],
) {
    check_outcome(context, outcome, &result, warnings);
    let Ok(probabilities) = result else { return };
    let expected = &outcome["result"];
    let expected: Vec<&Value> = match expected.get("outputs") {
        Some(outputs) => {
            assert!(
                matches!(probabilities, Probabilities::PerOutput(_)),
                "{context}"
            );
            outputs.as_array().unwrap().iter().collect()
        }
        None => {
            assert!(
                matches!(probabilities, Probabilities::Single(_)),
                "{context}"
            );
            vec![expected]
        }
    };
    let actual = probabilities.outputs();
    assert_eq!(actual.len(), expected.len(), "{context}: outputs");
    for (matrix, expected) in actual.iter().zip(expected) {
        assert_allclose(
            matrix.view().into_dyn(),
            float_array(expected).view(),
            RTOL,
            ATOL,
            context,
        );
    }
}

fn run_case<T: FixtureLabel>(case: &Value) {
    let name = text(&case["name"]);
    let mut classifier = DummyClassifier::<T>::new();
    let params = params(case);
    let params: Vec<(&str, ParamValue)> = params
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let result = classifier.set_params(&params);
    if result.is_err() {
        // The parameter is rejected when it is set rather than at `fit`,
        // as documented in the known limitations.
        check_outcome(&format!("{name} params"), &case["fit"], &result, &[]);
        return;
    }
    assert_eq!(classifier.repr(), one_line(text(&case["repr"])), "{name}");

    let y: ArrayD<T> = labels(&case["y"]);
    let x = Array2::<f64>::zeros((y.shape()[0], 3));
    let weights: Option<Array1<f64>> = (!case["sample_weight"].is_null()).then(|| {
        float_array(&case["sample_weight"])
            .into_dimensionality::<Ix1>()
            .unwrap()
    });

    let (result, warnings) = capture_warnings(|| {
        classifier.fit_with_sample_weight(x.view(), y.view(), weights.as_ref().map(|w| w.view()))
    });
    check_outcome(&format!("{name} fit"), &case["fit"], &result, &warnings);
    if result.is_err() {
        assert!(
            !classifier.is_fitted(),
            "{name}: failed fit leaves it unfitted"
        );
        return;
    }

    let state = &case["state"];
    assert_eq!(
        classifier.n_features_in().unwrap() as u64,
        state["n_features_in"].as_u64().unwrap()
    );
    assert_eq!(
        classifier.n_outputs().unwrap() as u64,
        state["n_outputs"].as_u64().unwrap()
    );
    let classes = classifier.classes().unwrap();
    let expected_classes = state["classes"]["outputs"].as_array().unwrap();
    assert_eq!(classes.len(), expected_classes.len(), "{name} classes_");
    for (actual, expected) in classes.iter().zip(expected_classes) {
        let expected: ArrayD<T> = labels(expected);
        assert_labels(
            actual,
            expected.as_slice().unwrap(),
            &format!("{name} classes_"),
        );
    }
    let priors = classifier.class_prior().unwrap();
    let expected_priors = state["class_prior"]["outputs"].as_array().unwrap();
    assert_eq!(priors.len(), expected_priors.len(), "{name} class_prior_");
    for (actual, expected) in priors.iter().zip(expected_priors) {
        assert_allclose(
            ArrayD::from_shape_vec(IxDyn(&[actual.len()]), actual.clone())
                .unwrap()
                .view(),
            float_array(expected).view(),
            RTOL,
            ATOL,
            &format!("{name} class_prior_"),
        );
    }

    let n_test = case["n_test"].as_u64().unwrap() as usize;
    let x_test = Array2::<f64>::zeros((n_test, 3));
    for (call, outcome) in case["predict"].as_array().unwrap().iter().enumerate() {
        let context = format!("{name} predict {call}");
        let (result, warnings) =
            capture_warnings(|| Predict::<f64, T>::predict(&classifier, x_test.view()));
        check_outcome(&context, outcome, &result, &warnings);
        if let Ok(prediction) = result {
            let expected: ArrayD<T> = labels(&outcome["result"]);
            assert_eq!(prediction.shape(), expected.shape(), "{context}: shape");
            let actual: Vec<T> = prediction.iter().cloned().collect();
            let expected: Vec<T> = expected.iter().cloned().collect();
            assert_labels(&actual, &expected, &context);
        }
    }

    let (result, warnings) =
        capture_warnings(|| PredictProba::<f64>::predict_proba(&classifier, x_test.view()));
    check_probabilities(
        &format!("{name} predict_proba"),
        &case["predict_proba"],
        result,
        &warnings,
    );
    let (result, warnings) = capture_warnings(|| classifier.predict_log_proba(x_test.view()));
    check_probabilities(
        &format!("{name} predict_log_proba"),
        &case["predict_log_proba"],
        result,
        &warnings,
    );

    let (result, warnings) = capture_warnings(|| {
        Score::<f64, T>::score(
            &classifier,
            x.view(),
            y.view(),
            weights.as_ref().map(|w| w.view()),
        )
    });
    check_outcome(&format!("{name} score"), &case["score"], &result, &warnings);
    if let Ok(score) = result {
        assert_allclose(
            ArrayD::from_elem(IxDyn(&[]), score).view(),
            ArrayD::from_elem(IxDyn(&[]), float(&case["score"]["result"])).view(),
            RTOL,
            ATOL,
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
    assert!(cases.len() > 35);
    for case in cases {
        match text(&case["y"]["dtype"]) {
            "int64" => run_case::<i64>(case),
            "float64" => run_case::<f64>(case),
            "bool" => run_case::<bool>(case),
            "str" => run_case::<String>(case),
            other => panic!("unexpected dtype {other}"),
        }
    }
}

#[test]
fn other_behaviours_match_python() {
    let fixture = fixture();
    let other = &fixture["other"];

    let classifier = DummyClassifier::<i64>::new();
    let result = Predict::<f64, i64>::predict(&classifier, Array2::zeros((2, 1)).view());
    check_outcome("not fitted", &other["not_fitted"], &result, &[]);

    let mut classifier = DummyClassifier::<i64>::new();
    let result = classifier.fit_with_sample_weight(
        Array2::<f64>::zeros((3, 1)).view(),
        ArrayD::<i64>::from_shape_vec(IxDyn(&[2]), vec![1, 2])
            .unwrap()
            .view(),
        None,
    );
    check_outcome("x and y lengths", &other["x_y_length"], &result, &[]);

    for (name, outcome) in other["parameter_errors"].as_object().unwrap() {
        let mut classifier = DummyClassifier::<i64>::new();
        let params: Vec<(&str, ParamValue)> = outcome["params"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.as_str(), param_value(v)))
            .collect();
        let result = classifier.set_params(&params);
        check_outcome(name, outcome, &result, &[]);
    }

    assert_eq!(
        DummyClassifier::<i64>::new().repr(),
        text(&other["default_repr"])
    );
    let mut classifier = DummyClassifier::<i64>::new();
    classifier
        .set_params(&[(
            "random_state",
            ParamValue::RandomState(Arc::new(Mutex::new(RandomState::new(0).unwrap()))),
        )])
        .unwrap();
    assert_eq!(classifier.repr(), text(&other["shared_repr"]));
}
