//! `Pipeline` and `make_pipeline` against scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/pipeline.py`. Each case describes
//! its steps by estimator names and parameters, which the test builds in
//! ferrikit.

use ferrikit::base::{
    Estimator, Fit, InverseTransform, ParamValue, Predict, PredictProba, Probabilities, Score,
    Transform,
};
use ferrikit::dummy::{DummyClassifier, DummyRegressor};
use ferrikit::exceptions::{Error, Result};
use ferrikit::linear_model::{LinearRegression, LogisticRegression, Ridge};
use ferrikit::pipeline::{Pipeline, Step, make_pipeline};
use ferrikit::preprocessing::{MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler};
use ferrikit::utils::{Float, Label};
use ferrikit_testing::{assert_allclose, float_array};
use ndarray::{Array1, Array2, ArrayD, Ix1};
use serde_json::Value;

/// The final estimators are fitted by ferrikit, whose L-BFGS-B and least
/// squares agree with scikit-learn to these tolerances.
const F64_RTOL: f64 = 1e-7;
const F64_ATOL: f64 = 1e-9;
const F32_RTOL: f64 = 1e-4;
const F32_ATOL: f64 = 1e-5;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/pipeline.json")).expect("valid fixture")
}

/// A parameter value from JSON: arrays are Python tuples, as the
/// `feature_range` of the fixture.
fn param(value: &Value) -> ParamValue {
    match value {
        Value::Null => ParamValue::None,
        Value::Bool(b) => ParamValue::Bool(*b),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        Value::String(s) => ParamValue::Str(s.clone()),
        Value::Array(items) => ParamValue::Tuple(items.iter().map(param).collect()),
        Value::Object(_) => panic!("no objects in parameters"),
    }
}

/// The label type of the classifiers of a case.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Labels {
    Int,
    Str,
}

fn estimator(name: &str, labels: Labels) -> Box<dyn Estimator> {
    match (name, labels) {
        ("StandardScaler", _) => Box::new(StandardScaler::new()),
        ("MinMaxScaler", _) => Box::new(MinMaxScaler::new()),
        ("MaxAbsScaler", _) => Box::new(MaxAbsScaler::new()),
        ("RobustScaler", _) => Box::new(RobustScaler::new()),
        ("LinearRegression", _) => Box::new(LinearRegression::new()),
        ("Ridge", _) => Box::new(Ridge::new()),
        ("DummyRegressor", _) => Box::new(DummyRegressor::new()),
        ("LogisticRegression", Labels::Int) => Box::new(LogisticRegression::<i64>::new()),
        ("LogisticRegression", Labels::Str) => Box::new(LogisticRegression::<String>::new()),
        ("DummyClassifier", Labels::Int) => Box::new(DummyClassifier::<i64>::new()),
        ("DummyClassifier", Labels::Str) => Box::new(DummyClassifier::<String>::new()),
        other => panic!("unknown estimator {other:?}"),
    }
}

fn step(spec: &Value, labels: Labels) -> Step {
    match spec {
        Value::Null => Step::None,
        Value::String(s) if s == "passthrough" => Step::Passthrough,
        Value::String(_) | Value::Number(_) => Step::Other(param(spec)),
        Value::Object(object) if object.contains_key("pipeline") => {
            Step::Estimator(Box::new(pipeline(&spec["pipeline"], labels)))
        }
        Value::Object(object) => {
            let mut built = estimator(object["estimator"].as_str().unwrap(), labels);
            if let Some(Value::Object(params)) = object.get("params") {
                let params: Vec<(&str, ParamValue)> =
                    params.iter().map(|(k, v)| (k.as_str(), param(v))).collect();
                built.set_params(&params).unwrap();
            }
            Step::Estimator(built)
        }
        other => panic!("unknown step {other}"),
    }
}

fn steps(specs: &Value, labels: Labels) -> Vec<(String, Step)> {
    specs
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| (pair[0].as_str().unwrap().to_owned(), step(&pair[1], labels)))
        .collect()
}

fn pipeline(specs: &Value, labels: Labels) -> Pipeline {
    Pipeline::new(steps(specs, labels))
}

fn matrix(value: &Value) -> Array2<f64> {
    float_array(value).into_dimensionality().unwrap()
}

fn is_float32(value: &Value) -> bool {
    value["dtype"] == "float32"
}

fn tolerances(float32: bool) -> (f64, f64) {
    if float32 {
        (F32_RTOL, F32_ATOL)
    } else {
        (F64_RTOL, F64_ATOL)
    }
}

fn close(actual: ArrayD<f64>, expected: &Value, float32: bool, context: &str) {
    let (rtol, atol) = tolerances(float32);
    assert_allclose(
        actual.view(),
        float_array(expected).view(),
        rtol,
        atol,
        context,
    );
}

/// The result of a method that may be missing, as the methods of the
/// fixture: `None` when the pipeline has no such attribute.
fn available<T>(result: Result<T>, method: &str, context: &str) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(Error::Attribute { message }) => {
            assert_eq!(
                message,
                format!("This 'Pipeline' has no attribute '{method}'"),
                "{context}"
            );
            None
        }
        Err(other) => panic!("{context}: {method}: {other}"),
    }
}

fn single(probabilities: Probabilities) -> ArrayD<f64> {
    match probabilities {
        Probabilities::Single(matrix) => matrix.into_dyn(),
        Probabilities::PerOutput(_) => panic!("one output"),
    }
}

/// Fits and checks a case with features of type `F` and labels of type
/// `T`.
fn check_fit<F: Float, T: Label + PartialEq>(
    case: &Value,
    labels: Labels,
    parse: impl Fn(&Value) -> T,
) {
    let name = case["name"].as_str().unwrap();
    let float32 = F::DTYPE == "float32";
    let mut model = pipeline(&case["steps"], labels);
    let x = matrix(&case["X"]).mapv(F::from_f64);
    let y: Option<ArrayD<T>> = case["y"]
        .get("data")
        .map(|data| Array1::from_iter(data.as_array().unwrap().iter().map(&parse)).into_dyn());
    let weights: Vec<(String, Array1<f64>)> = case["fit_params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, value)| {
            (
                key.clone(),
                float_array(value).into_dimensionality::<Ix1>().unwrap(),
            )
        })
        .collect();
    let params: Vec<(&str, ndarray::ArrayView1<'_, f64>)> = weights
        .iter()
        .map(|(k, v)| (k.as_str(), v.view()))
        .collect();
    if let Some(expected) = case.get("fit_transform") {
        let transformed = model
            .fit_transform_with_params(x.view(), y.as_ref().map(|y| y.view()), &params)
            .unwrap();
        close(
            transformed.mapv(Float::as_f64).into_dyn(),
            expected,
            float32,
            &format!("{name}: fit_transform"),
        );
    } else {
        model
            .fit_with_params(x.view(), y.as_ref().map(|y| y.view()), &params)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    let x_test = matrix(&case["X_test"]).mapv(F::from_f64);
    let outputs = &case["outputs"];
    let methods: Vec<&str> = case["methods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_str().unwrap())
        .collect();
    let mut found: Vec<&str> = Vec::new();

    if let Some(predicted) = available(
        Predict::<F, T>::predict(&model, x_test.view()),
        "predict",
        name,
    ) {
        found.push("predict");
        let expected = &outputs["predict"];
        if labels == Labels::Str || expected["dtype"] == "int64" {
            let expected: Vec<T> = expected["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(&parse)
                .collect();
            assert_eq!(
                predicted.iter().cloned().collect::<Vec<T>>(),
                expected,
                "{name}: predict"
            );
        } else {
            let predicted = predicted.mapv(|v| v.float_value().unwrap());
            close(predicted, expected, float32, &format!("{name}: predict"));
        }
    }
    if let Some(proba) = available(
        PredictProba::<F>::predict_proba(&model, x_test.view()),
        "predict_proba",
        name,
    ) {
        found.push("predict_proba");
        close(
            single(proba),
            &outputs["predict_proba"],
            float32,
            &format!("{name}: predict_proba"),
        );
    }
    if let Some(log_proba) = available(
        model.predict_log_proba(x_test.view()),
        "predict_log_proba",
        name,
    ) {
        found.push("predict_log_proba");
        close(
            single(log_proba),
            &outputs["predict_log_proba"],
            float32,
            &format!("{name}: predict_log_proba"),
        );
    }
    if let Some(scores) = available(
        model.decision_function(x_test.view()),
        "decision_function",
        name,
    ) {
        found.push("decision_function");
        close(
            scores,
            &outputs["decision_function"],
            float32,
            &format!("{name}: decision_function"),
        );
    }
    let y_test: Option<ArrayD<T>> = case["y_test"]
        .get("data")
        .map(|data| Array1::from_iter(data.as_array().unwrap().iter().map(&parse)).into_dyn());
    if let Some(y_test) = &y_test {
        let weights = Array1::from_iter(fixture_weights().iter().take(y_test.len()).copied());
        if let Some(score) = available(
            Score::<F, T>::score(&model, x_test.view(), y_test.view(), None),
            "score",
            name,
        ) {
            found.push("score");
            let (rtol, atol) = tolerances(float32);
            let expected = outputs["score"].as_f64().unwrap();
            assert!(
                (score - expected).abs() <= atol + rtol * expected.abs(),
                "{name}: score {score} != {expected}"
            );
            let weighted = model
                .score(x_test.view(), y_test.view(), Some(weights.view()))
                .unwrap();
            let expected = outputs["score_weighted"].as_f64().unwrap();
            assert!(
                (weighted - expected).abs() <= atol + rtol * expected.abs(),
                "{name}: weighted score {weighted} != {expected}"
            );
        }
    }
    if let Some(transformed) = available(
        Transform::<F>::transform(&model, x_test.view()),
        "transform",
        name,
    ) {
        found.push("transform");
        close(
            transformed.mapv(Float::as_f64).into_dyn(),
            &outputs["transform"],
            float32,
            &format!("{name}: transform"),
        );
        found.push("fit_transform");
    }
    if let Some(inverse) = available(
        InverseTransform::<F>::inverse_transform(&model, x_test.view()),
        "inverse_transform",
        name,
    ) {
        found.push("inverse_transform");
        close(
            inverse.mapv(Float::as_f64).into_dyn(),
            &outputs["inverse_transform"],
            float32,
            &format!("{name}: inverse_transform"),
        );
    }
    let mut expected_methods = methods.clone();
    expected_methods.sort_unstable();
    found.sort_unstable();
    assert_eq!(found, expected_methods, "{name}: methods");

    match outputs["classes_"].get("error") {
        Some(error) => {
            let actual = model.classes::<T>().unwrap_err();
            assert_eq!(actual.sklearn_exception(), error["type"].as_str(), "{name}");
            assert_eq!(
                actual.to_string(),
                error["message"].as_str().unwrap(),
                "{name}: classes_"
            );
        }
        None => {
            let expected: Vec<T> = outputs["classes_"]["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(&parse)
                .collect();
            assert_eq!(model.classes::<T>().unwrap(), expected, "{name}: classes_");
        }
    }
    match outputs["n_features_in_"].get("error") {
        Some(error) => {
            let actual = model.n_features_in().unwrap_err();
            assert_eq!(
                actual.to_string(),
                error["message"].as_str().unwrap(),
                "{name}: n_features_in_"
            );
        }
        None => assert_eq!(
            model.n_features_in().unwrap() as u64,
            outputs["n_features_in_"].as_u64().unwrap(),
            "{name}: n_features_in_"
        ),
    }
}

fn fixture_weights() -> Vec<f64> {
    let fixture = fixture();
    let case = fixture["fit"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "sample_weight")
        .unwrap()
        .clone();
    float_array(&case["fit_params"]["clf__sample_weight"])
        .iter()
        .copied()
        .collect()
}

#[test]
fn fitted_pipelines_match_scikit_learn() {
    let int = |v: &Value| v.as_i64().unwrap();
    let string = |v: &Value| v.as_str().unwrap().to_owned();
    let real = |v: &Value| v.as_f64().unwrap();
    let real32 = |v: &Value| v.as_f64().unwrap() as f32;
    for case in fixture()["fit"].as_array().unwrap() {
        let float32 = is_float32(&case["X"]);
        match (case["label_kind"].as_str().unwrap(), float32) {
            ("int", false) => check_fit::<f64, i64>(case, Labels::Int, int),
            ("int", true) => check_fit::<f32, i64>(case, Labels::Int, int),
            ("str", false) => check_fit::<f64, String>(case, Labels::Str, string),
            ("float", false) => check_fit::<f64, f64>(case, Labels::Int, real),
            ("float32", true) => check_fit::<f32, f32>(case, Labels::Int, real32),
            ("none", false) => check_fit::<f64, f64>(case, Labels::Int, real),
            other => panic!("unknown case kind {other:?}"),
        }
    }
}

fn reprs(params: &[(String, ParamValue)]) -> Vec<(String, String)> {
    params
        .iter()
        .map(|(k, v)| (k.clone(), v.to_string()))
        .collect()
}

fn expected_params(case: &Value) -> Vec<(String, String)> {
    case["params"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| {
            (
                pair[0].as_str().unwrap().to_owned(),
                pair[1].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[test]
fn parameters_match_scikit_learn() {
    let fixture = fixture();
    for case in fixture["params"]["get"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let model = pipeline(&case["steps"], Labels::Int);
        let deep = case["deep"].as_bool().unwrap();
        assert_eq!(
            reprs(&model.get_params(deep)),
            expected_params(case),
            "{name}"
        );
    }
    for case in fixture["params"]["set"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut model = pipeline(&case["steps"], Labels::Int);
        let updates: Vec<(String, ParamValue)> = case["set"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| {
                let key = pair[0].as_str().unwrap();
                let value = match (key, &pair[1]) {
                    ("steps", specs) => ParamValue::List(
                        steps(specs, Labels::Int)
                            .into_iter()
                            .map(|(n, s)| {
                                ParamValue::Tuple(vec![ParamValue::Str(n), step_param(s)])
                            })
                            .collect(),
                    ),
                    (_, value @ Value::Object(_)) => step_param(step(value, Labels::Int)),
                    (_, value) => param(value),
                };
                (key.to_owned(), value)
            })
            .collect();
        let borrowed: Vec<(&str, ParamValue)> = updates
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        model
            .set_params(&borrowed)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            reprs(&model.get_params(true)),
            expected_params(case),
            "{name}"
        );
    }
}

fn step_param(step: Step) -> ParamValue {
    match step {
        Step::Estimator(estimator) => ParamValue::Estimator(estimator),
        Step::Passthrough => ParamValue::Str("passthrough".to_owned()),
        Step::None => ParamValue::None,
        Step::Other(value) => value,
    }
}

fn data(name: &str) -> Array2<f64> {
    let fixture = fixture();
    let case = fixture["fit"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "scaler_logistic")
        .unwrap()
        .clone();
    matrix(&case[name])
}

fn labels() -> ArrayD<i64> {
    let fixture = fixture();
    let case = fixture["fit"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "scaler_logistic")
        .unwrap()
        .clone();
    Array1::from_iter(
        case["y"]["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap()),
    )
    .into_dyn()
}

fn targets() -> ArrayD<f64> {
    let fixture = fixture();
    let case = fixture["fit"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "min_max_ridge")
        .unwrap()
        .clone();
    float_array(&case["y"])
}

fn spec(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

const SCALER: &str = r#"{"estimator": "StandardScaler"}"#;
const LOGISTIC: &str = r#"{"estimator": "LogisticRegression"}"#;

fn build(steps: &str) -> Pipeline {
    let steps = steps
        .replace("SCALER", SCALER)
        .replace("LOGISTIC", LOGISTIC);
    pipeline(&spec(&steps), Labels::Int)
}

fn fit(model: &mut Pipeline) -> Result<()> {
    let x = data("X");
    let y = labels();
    model.fit_with_params(x.view(), Some(y.view()), &[])
}

fn fit_with(steps: &str, params: &[(&str, ndarray::ArrayView1<'_, f64>)]) -> Result<()> {
    let x = data("X");
    let y = labels();
    build(steps).fit_with_params(x.view(), Some(y.view()), params)
}

fn fitted(steps: &str) -> Pipeline {
    let mut model = build(steps);
    fit(&mut model).unwrap();
    model
}

/// The error of each named case of the fixture, in ferrikit.
fn error_of(name: &str) -> Error {
    let x = data("X");
    let x_test = data("X_test");
    let weights = Array1::from(fixture_weights());
    let w = weights.view();
    let classifier = || fitted(r#"[["scaler", SCALER], ["clf", LOGISTIC]]"#);
    let transformers = || {
        let mut model = build(r#"[["scaler", SCALER]]"#);
        Fit::<f64>::fit(&mut model, x.view()).unwrap();
        model
    };
    let regressor = || {
        let mut model = build(r#"[["reg", {"estimator": "LinearRegression"}]]"#);
        model
            .fit_with_params(x.view(), Some(targets().view()), &[])
            .unwrap();
        model
    };
    let set = |param: &str, value: ParamValue| {
        build(r#"[["clf", LOGISTIC]]"#)
            .set_params(&[(param, value)])
            .unwrap_err()
    };
    let result: Result<()> = match name {
        "empty" => fit_with("[]", &[]),
        "duplicate_names" => fit_with(r#"[["a", SCALER], ["a", LOGISTIC]]"#, &[]),
        "name_conflict" => fit_with(r#"[["memory", SCALER], ["verbose", LOGISTIC]]"#, &[]),
        "double_underscore" => fit_with(r#"[["a__b", SCALER], ["clf", LOGISTIC]]"#, &[]),
        "intermediate_string" => fit_with(r#"[["a", "foo"], ["clf", LOGISTIC]]"#, &[]),
        "intermediate_integer" => fit_with(r#"[["a", 1], ["clf", LOGISTIC]]"#, &[]),
        "intermediate_classifier" => fit_with(r#"[["a", LOGISTIC], ["clf", LOGISTIC]]"#, &[]),
        "intermediate_regressor" => fit_with(
            r#"[["a", {"estimator": "Ridge", "params": {"alpha": 2.0}}], ["clf", LOGISTIC]]"#,
            &[],
        ),
        "last_string" => fit_with(r#"[["scaler", SCALER], ["last", "foo"]]"#, &[]),
        "last_integer" => fit_with(r#"[["scaler", SCALER], ["last", 3]]"#, &[]),
        "fit_param_without_step" => fit_with(r#"[["clf", LOGISTIC]]"#, &[("sample_weight", w)]),
        "fit_param_unknown_step" => {
            fit_with(r#"[["clf", LOGISTIC]]"#, &[("foo__sample_weight", w)])
        }
        "fit_param_none_step" => fit_with(
            r#"[["skip", null], ["clf", LOGISTIC]]"#,
            &[("skip__sample_weight", w)],
        ),
        "fit_param_unsupported" => fit_with(
            r#"[["scaler", {"estimator": "MinMaxScaler"}], ["clf", LOGISTIC]]"#,
            &[("scaler__sample_weight", w)],
        ),
        "missing_target" => build(r#"[["scaler", SCALER], ["clf", LOGISTIC]]"#)
            .fit_with_params::<f64, i64>(x.view(), None, &[]),
        "transform_input" => {
            let mut model = build(r#"[["clf", LOGISTIC]]"#);
            model
                .set_params(&[(
                    "transform_input",
                    ParamValue::List(vec![ParamValue::Str("sample_weight".into())]),
                )])
                .unwrap();
            fit(&mut model)
        }
        "verbose_type" => return set("verbose", ParamValue::Str("yes".into())),
        "memory_type" => return set("memory", ParamValue::Int(1)),
        "transform_input_type" => return set("transform_input", ParamValue::Str("x".into())),
        "steps_type" => return set("steps", ParamValue::Str("x".into())),
        "not_fitted_predict" => build(r#"[["scaler", SCALER], ["clf", LOGISTIC]]"#)
            .predict(x.view())
            .map(|_: ArrayD<i64>| ()),
        "not_fitted_transform" => {
            Transform::<f64>::transform(&build(r#"[["scaler", SCALER]]"#), x.view()).map(drop)
        }
        "predict_on_transformers" => {
            Predict::<f64, f64>::predict(&transformers(), x.view()).map(drop)
        }
        "predict_proba_on_regressor" => {
            PredictProba::<f64>::predict_proba(&regressor(), x.view()).map(drop)
        }
        "transform_on_classifier" => Transform::<f64>::transform(&classifier(), x.view()).map(drop),
        "inverse_transform_on_classifier" => {
            InverseTransform::<f64>::inverse_transform(&classifier(), x.view()).map(drop)
        }
        "fit_transform_on_classifier" => build(r#"[["clf", LOGISTIC]]"#)
            .fit_transform_with_params(x.view(), Some(labels().view()), &[])
            .map(drop),
        "score_on_transformers" => {
            Score::<f64, f64>::score(&transformers(), x.view(), targets().view(), None).map(drop)
        }
        "classes_of_regressor" => regressor().classes::<f64>().map(drop),
        "classes_of_passthrough" => {
            let mut model = build(r#"[["scaler", SCALER], ["last", "passthrough"]]"#);
            Fit::<f64>::fit(&mut model, x.view()).unwrap();
            model.classes::<i64>().map(drop)
        }
        "classes_not_fitted" => build(r#"[["clf", LOGISTIC]]"#).classes::<i64>().map(drop),
        "n_features_in_passthrough" => fitted(r#"[["skip", "passthrough"], ["clf", LOGISTIC]]"#)
            .n_features_in()
            .map(drop),
        "n_features_in_not_fitted" => build(r#"[["scaler", SCALER]]"#).n_features_in().map(drop),
        "predict_wrong_features" => {
            let x = Array2::from_shape_fn((x_test.nrows(), 2), |(i, j)| x_test[[i, j]]);
            Predict::<f64, i64>::predict(&classifier(), x.view()).map(drop)
        }
        "set_params_invalid" => build(r#"[["scaler", SCALER], ["clf", LOGISTIC]]"#)
            .set_params(&[("foo", ParamValue::Int(1))]),
        "set_params_passthrough_nested" => build(r#"[["skip", "passthrough"], ["clf", LOGISTIC]]"#)
            .set_params(&[("skip__copy", ParamValue::Bool(false))]),
        "set_params_unknown_nested" => build(r#"[["scaler", SCALER], ["clf", LOGISTIC]]"#)
            .set_params(&[("clf__foo", ParamValue::Int(1))]),
        "getitem_out_of_range" => build(r#"[["clf", LOGISTIC]]"#).step(3).map(drop),
        "getitem_unknown_name" => build(r#"[["clf", LOGISTIC]]"#).named_step("foo").map(drop),
        "getitem_step_two" => build(r#"[["a", SCALER], ["clf", LOGISTIC]]"#)
            .slice(None, None, Some(2))
            .map(drop),
        other => panic!("no ferrikit counterpart for {other}"),
    };
    result.expect_err(name)
}

#[test]
fn errors_match_scikit_learn() {
    for case in fixture()["errors"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let expected = &case["error"];
        let error = error_of(name);
        let message = expected["message"].as_str().unwrap();
        if name == "set_params_unknown_nested" {
            // scikit-learn lists the parameters of LogisticRegression, which
            // the test of that estimator checks.
            assert!(
                error
                    .to_string()
                    .starts_with(&message[..message.find("Valid").unwrap()]),
                "{name}: {error}"
            );
        } else {
            assert_eq!(error.to_string(), message, "{name}");
        }
        assert_eq!(
            error.sklearn_exception(),
            expected["type"].as_str(),
            "{name}: {error:?}"
        );
    }
}

#[test]
fn unsupported_parameters_fail_explicitly() {
    let x = data("X");
    let y = labels();
    for (param, value) in [
        ("memory", ParamValue::Str("cache".into())),
        ("verbose", ParamValue::Bool(true)),
    ] {
        let mut model = build(r#"[["clf", LOGISTIC]]"#);
        model.set_params(&[(param, value)]).unwrap();
        let error = model
            .fit_with_params(x.view(), Some(y.view()), &[])
            .unwrap_err();
        assert!(
            matches!(error, Error::Unsupported { .. }),
            "{param}: {error:?}"
        );
    }
}

#[test]
fn make_pipeline_names_steps_as_scikit_learn() {
    for case in fixture()["make_pipeline"].as_array().unwrap() {
        let steps: Vec<Step> = case["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|spec| step(spec, Labels::Int))
            .collect();
        let names: Vec<String> = make_pipeline(steps)
            .steps()
            .iter()
            .map(|(n, _)| n.clone())
            .collect();
        let expected: Vec<String> = case["names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(names, expected);
    }
}

fn step_name(step: &Step) -> &str {
    step.as_estimator().unwrap().estimator_name()
}

#[test]
fn indexing_matches_scikit_learn() {
    let fixture = fixture();
    let case = &fixture["indexing"];
    let mut model = pipeline(&case["steps"], Labels::Int);
    fit(&mut model).unwrap();
    assert_eq!(model.len() as u64, case["len"].as_u64().unwrap());
    for (index, expected) in case["index"].as_object().unwrap() {
        assert_eq!(
            step_name(model.step(index.parse().unwrap()).unwrap()),
            expected.as_str().unwrap()
        );
    }
    for (name, expected) in case["names"].as_object().unwrap() {
        assert_eq!(
            step_name(model.named_step(name).unwrap()),
            expected.as_str().unwrap()
        );
    }
    let x_test = data("X_test");
    let head = model.slice(None, Some(2), None).unwrap();
    let names: Vec<&str> = head.steps().iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["scaler", "range"]);
    close(
        Transform::<f64>::transform(&head, x_test.view())
            .unwrap()
            .into_dyn(),
        &case["head_transform"],
        false,
        "head transform",
    );
    let tail = model.slice(Some(1), None, None).unwrap();
    let names: Vec<&str> = tail.steps().iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["range", "clf"]);
    let predicted: ArrayD<i64> = tail.predict(x_test.view()).unwrap();
    let expected: Vec<i64> = case["tail_predict"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(predicted.iter().copied().collect::<Vec<_>>(), expected);
    assert_eq!(model.slice(Some(-1), None, None).unwrap().len(), 1);
    assert!(!model.clone().is_fitted());
}

#[test]
fn pipelines_have_the_tags_and_repr_of_scikit_learn() {
    let model = build(r#"[["scaler", SCALER], ["clf", LOGISTIC]]"#);
    assert!(ferrikit::base::is_classifier(&model));
    assert_eq!(
        model.repr(),
        "Pipeline(steps=[('scaler', StandardScaler()), ('clf', LogisticRegression())])"
    );
    let regressor = build(r#"[["reg", {"estimator": "Ridge"}]]"#);
    assert!(ferrikit::base::is_regressor(&regressor));
}
