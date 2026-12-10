//! Differential tests against `MinMaxScaler`, `MaxAbsScaler` and
//! `RobustScaler` of `sklearn.preprocessing`, scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/scalers.py`. Each scenario runs a
//! sequence of calls on one scaler and records the result, errors, warnings
//! and fitted attributes after each call.

use ferrikit_core::{
    Estimator, FeatureNamesOut, Fit, FitTransform, Float, InverseTransform, ParamValue, PartialFit,
    Result, Transform, Warning, capture_warnings,
};
use ferrikit_preprocessing::{MaxAbsScaler, MinMaxScaler, RobustScaler};
use ferrikit_testing::{assert_allclose, float_array};
use ndarray::{Array2, ArrayView1, Ix2};
use serde_json::Value;

/// Default tolerances of docs/parity-criteria.md.
const F64_RTOL: f64 = 1e-7;
const F64_ATOL: f64 = 1e-12;
/// scikit-learn computes float32 input in float32; ferrikit in f64.
const F32_RTOL: f64 = 1e-4;
const F32_ATOL: f64 = 1e-6;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/scalers.json")).expect("valid fixture")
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

fn param_value(value: &Value) -> ParamValue {
    match value {
        Value::Null => ParamValue::None,
        Value::Bool(b) => ParamValue::Bool(*b),
        Value::String(s) => ParamValue::Str(s.clone()),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        Value::Array(items) => ParamValue::List(items.iter().map(param_value).collect()),
        Value::Object(object) => ParamValue::Tuple(
            object["tuple"]
                .as_array()
                .expect("tuple")
                .iter()
                .map(param_value)
                .collect(),
        ),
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

/// One of the three scalers, to run the same scenarios on each.
enum Scaler {
    MinMax(MinMaxScaler),
    MaxAbs(MaxAbsScaler),
    Robust(RobustScaler),
}

impl Scaler {
    fn new(kind: &str) -> Self {
        match kind {
            "MinMaxScaler" => Self::MinMax(MinMaxScaler::new()),
            "MaxAbsScaler" => Self::MaxAbs(MaxAbsScaler::new()),
            "RobustScaler" => Self::Robust(RobustScaler::new()),
            other => panic!("unknown scaler {other}"),
        }
    }

    fn estimator(&mut self) -> &mut dyn Estimator {
        match self {
            Self::MinMax(s) => s,
            Self::MaxAbs(s) => s,
            Self::Robust(s) => s,
        }
    }

    fn call<F: Float>(&mut self, method: &str, x: &Array2<F>) -> Result<Option<Array2<F>>> {
        let x = x.view();
        macro_rules! run {
            ($scaler:expr) => {
                match method {
                    "fit" => Fit::<F>::fit($scaler, x).map(|()| None),
                    "fit_transform" => $scaler.fit_transform(x).map(Some),
                    "transform" => $scaler.transform(x).map(Some),
                    "inverse_transform" => $scaler.inverse_transform(x).map(Some),
                    other => panic!("unknown method {other}"),
                }
            };
        }
        match (self, method) {
            (Self::MinMax(s), "partial_fit") => PartialFit::<F>::partial_fit(s, x).map(|()| None),
            (Self::MaxAbs(s), "partial_fit") => PartialFit::<F>::partial_fit(s, x).map(|()| None),
            (Self::MinMax(s), _) => run!(s),
            (Self::MaxAbs(s), _) => run!(s),
            (Self::Robust(s), _) => run!(s),
        }
    }

    fn compare_state(&mut self, context: &str, state: &Value, tolerance: (f64, f64)) {
        if state.is_null() {
            assert!(
                !self.estimator().is_fitted(),
                "{context}: should not be fitted"
            );
            return;
        }
        let close = |name: &str, actual: Option<ArrayView1<'_, f64>>| {
            let expected = &state[name];
            match (actual, expected) {
                (None, Value::Null) => {}
                (Some(actual), Value::Null) => {
                    panic!("{context} {name}: expected None, got {actual}")
                }
                (None, expected) => panic!("{context} {name}: expected {expected}, got None"),
                (Some(actual), expected) => assert_allclose(
                    actual.to_owned().into_dyn().view(),
                    float_array(expected).view(),
                    tolerance.0,
                    tolerance.1,
                    &format!("{context} {name}_"),
                ),
            }
        };
        let (n_features_in, n_samples_seen) = match self {
            Self::MinMax(s) => {
                close("data_min", Some(s.data_min().unwrap()));
                close("data_max", Some(s.data_max().unwrap()));
                close("data_range", Some(s.data_range().unwrap()));
                close("scale", Some(s.scale().unwrap()));
                close("min", Some(s.min().unwrap()));
                (
                    s.n_features_in().unwrap(),
                    Some(s.n_samples_seen().unwrap()),
                )
            }
            Self::MaxAbs(s) => {
                close("max_abs", Some(s.max_abs().unwrap()));
                close("scale", Some(s.scale().unwrap()));
                (
                    s.n_features_in().unwrap(),
                    Some(s.n_samples_seen().unwrap()),
                )
            }
            Self::Robust(s) => {
                close("center", s.center().unwrap());
                close("scale", s.scale().unwrap());
                (s.n_features_in().unwrap(), None)
            }
        };
        assert_eq!(
            n_features_in as u64,
            state["n_features_in"].as_u64().unwrap(),
            "{context}"
        );
        if let Some(count) = n_samples_seen {
            assert_eq!(
                count as u64,
                state["n_samples_seen"].as_u64().unwrap(),
                "{context} n_samples_seen_"
            );
        }
    }
}

fn input<F: Float>(value: &Value) -> Array2<F> {
    float_array(value)
        .mapv(F::from_f64)
        .into_dimensionality::<Ix2>()
        .expect("two dimensions")
}

fn run_step<F: Float>(context: &str, scaler: &mut Scaler, step: &Value, tolerance: (f64, f64)) {
    let x = input::<F>(&step["x"]);
    let method = text(&step["method"]);
    let (result, warnings) = capture_warnings(|| scaler.call(method, &x));
    let context = format!("{context} {method}");
    check_errors_and_warnings(&context, step, &result, &warnings);
    if let Ok(Some(output)) = result {
        let expected = &step["result"];
        assert_eq!(
            text(&expected["dtype"]),
            text(&step["x"]["dtype"]),
            "{context}: dtype is preserved"
        );
        assert_allclose(
            output.mapv(Float::as_f64).into_dyn().view(),
            float_array(expected).view(),
            tolerance.0,
            tolerance.1,
            &context,
        );
    }
    scaler.compare_state(&context, &step["state"], tolerance);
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
    assert!(scenarios.len() > 90);
    for scenario in scenarios {
        let kind = text(&scenario["scaler"]);
        let name = format!("{kind} {}", text(&scenario["name"]));
        let mut scaler = Scaler::new(kind);
        scaler
            .estimator()
            .set_params(&params(&scenario["params"]))
            .expect("valid params");
        assert_eq!(scaler.estimator().repr(), text(&scenario["repr"]), "{name}");
        for (index, step) in scenario["steps"]
            .as_array()
            .expect("steps")
            .iter()
            .enumerate()
        {
            let context = format!("{name}[{index}]");
            match text(&step["x"]["dtype"]) {
                "float64" => run_step::<f64>(&context, &mut scaler, step, (F64_RTOL, F64_ATOL)),
                "float32" => run_step::<f32>(&context, &mut scaler, step, (F32_RTOL, F32_ATOL)),
                other => panic!("unexpected dtype {other}"),
            }
        }
    }
}

#[test]
fn parameters_match_python() {
    let fixture = fixture();
    let parameters = &fixture["parameters"];
    for (name, case) in parameters["errors"].as_object().unwrap() {
        let mut scaler = Scaler::new(text(&case["scaler"]));
        // Types are checked by set_params rather than fit, as documented in
        // the known limitations.
        let result = scaler.estimator().set_params(&params(&case["params"]));
        check_errors_and_warnings(name, case, &result, &[]);
    }
    for (kind, repr) in parameters["default_reprs"].as_object().unwrap() {
        assert_eq!(Scaler::new(kind).estimator().repr(), text(repr), "{kind}");
    }
    for (kind, case) in parameters["reprs"].as_object().unwrap() {
        let mut scaler = Scaler::new(kind);
        let expected = params(&case["get_params"]);
        scaler
            .estimator()
            .set_params(&expected)
            .expect("valid params");
        // scikit-learn wraps long representations over several lines;
        // ferrikit writes them on one line, as documented.
        let expected_repr: Vec<&str> = text(&case["repr"])
            .split('\n')
            .map(str::trim_start)
            .collect();
        assert_eq!(scaler.estimator().repr(), expected_repr.join(" "), "{kind}");
        let actual = scaler.estimator().get_params(true);
        assert_eq!(actual.len(), expected.len(), "{kind}");
        for (key, value) in expected {
            let found = actual.iter().find(|(name, _)| name == key);
            assert_eq!(found.map(|(_, v)| v), Some(&value), "{kind} {key}");
        }
    }
}

#[test]
fn feature_names_out_match_python() {
    let fixture = fixture();
    let x = ndarray::array![[1.0, 2.0], [3.0, 4.0]];
    let given = vec!["a".to_owned(), "b".to_owned()];
    let short = vec!["a".to_owned()];
    for (key, case) in fixture["feature_names_out"].as_object().unwrap() {
        let kind = text(&case["scaler"]);
        let mut scaler = Scaler::new(kind);
        if text(&case["case"]) != "unfitted" {
            scaler.call::<f64>("fit", &x).unwrap();
        }
        let input: Option<&[String]> = match text(&case["case"]) {
            "given" => Some(&given),
            "wrong_length" => Some(&short),
            _ => None,
        };
        let result = match &scaler {
            Scaler::MinMax(s) => s.get_feature_names_out(input),
            Scaler::MaxAbs(s) => s.get_feature_names_out(input),
            Scaler::Robust(s) => s.get_feature_names_out(input),
        };
        check_errors_and_warnings(key, case, &result, &[]);
        if let Ok(names) = result {
            let expected: Vec<&str> = case["result"]
                .as_array()
                .unwrap()
                .iter()
                .map(text)
                .collect();
            assert_eq!(names, expected, "{key}");
        }
    }
}
