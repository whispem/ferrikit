//! Models fitted with scikit-learn 1.9.1, exported with
//! `python/ferrikit_export.py` and loaded in ferrikit, give the outputs of
//! scikit-learn.
//!
//! The fixture is written by `tools/oracle/model_files.py`.

use ferrikit::base::{
    InverseTransform, PartialFit, Predict, PredictProba, Probabilities, Transform,
};
use ferrikit::exceptions::{Error, Warning, capture_warnings};
use ferrikit::linear_model::LogisticRegression;
use ferrikit::model_file::ModelFile;
use ferrikit::preprocessing::SamplesSeen;
use ferrikit::preprocessing::StandardScaler;
use ferrikit::utils::{Float, Label};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{ArrayD, Ix2};
use serde_json::Value;

/// Outputs are computed from the same coefficients as scikit-learn; they
/// differ by the summation order of the matrix products.
const F64_RTOL: f64 = 1e-12;
const F64_ATOL: f64 = 1e-13;
/// float32 outputs are computed in float32, where the summation order
/// shows more.
const F32_RTOL: f64 = 1e-6;
const F32_ATOL: f64 = 1e-6;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/model_files.json")).expect("valid fixture")
}

fn cases(estimator: &str) -> Vec<Value> {
    let cases: Vec<Value> = fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|case| case["estimator"] == estimator)
        .cloned()
        .collect();
    assert!(!cases.is_empty());
    cases
}

fn load(model: &Value) -> ModelFile {
    ModelFile::from_json(&serde_json::to_string(model).expect("serializable")).expect("valid file")
}

fn is_float32(array: &Value) -> bool {
    array["dtype"] == "float32"
}

fn tolerances(float32: bool) -> (f64, f64) {
    if float32 {
        (F32_RTOL, F32_ATOL)
    } else {
        (F64_RTOL, F64_ATOL)
    }
}

/// Asserts that every value is a float32 value, as the outputs of NumPy
/// for float32 data.
fn assert_float32_values(values: &ArrayD<f64>, context: &str) {
    for value in values {
        assert!(
            f64::from(*value as f32) == *value || value.is_nan(),
            "{context}: {value} is not a float32 value"
        );
    }
}

fn samples_seen(scaler: &StandardScaler) -> ArrayD<f64> {
    match scaler.n_samples_seen().unwrap() {
        SamplesSeen::Uniform(count) => ArrayD::from_elem(vec![], count),
        SamplesSeen::PerFeature(counts) => counts.into_dyn(),
    }
}

fn expected_counts(value: &Value) -> ArrayD<f64> {
    if value.is_number() {
        ArrayD::from_elem(vec![], value.as_f64().unwrap())
    } else {
        float_array(value)
    }
}

fn check_scaler_attributes(scaler: &StandardScaler, attributes: &Value, name: &str) {
    for (attribute, value) in [
        ("mean_", scaler.mean().unwrap()),
        ("var_", scaler.var().unwrap()),
        ("scale_", scaler.scale().unwrap()),
    ] {
        match value {
            Some(value) => assert_allclose(
                value.to_owned().into_dyn().view(),
                float_array(&attributes[attribute]).view(),
                F64_RTOL,
                F64_ATOL,
                &format!("{name}: {attribute}"),
            ),
            None => assert!(attributes[attribute].is_null(), "{name}: {attribute}"),
        }
    }
    assert_eq!(
        samples_seen(scaler),
        expected_counts(&attributes["n_samples_seen_"]),
        "{name}: n_samples_seen_"
    );
}

fn check_scaler<F: Float>(scaler: &StandardScaler, case: &Value, name: &str) {
    let x = float_array(&case["X_test"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    let x = x.mapv(F::from_f64);
    let (rtol, atol) = tolerances(F::DTYPE == "float32");
    let transformed = Transform::<F>::transform(scaler, x.view()).unwrap();
    assert_allclose(
        transformed.mapv(Float::as_f64).into_dyn().view(),
        float_array(&case["transform"]).view(),
        rtol,
        atol,
        &format!("{name}: transform"),
    );
    let inverse = InverseTransform::<F>::inverse_transform(scaler, x.view()).unwrap();
    assert_allclose(
        inverse.mapv(Float::as_f64).into_dyn().view(),
        float_array(&case["inverse_transform"]).view(),
        rtol,
        atol,
        &format!("{name}: inverse_transform"),
    );
    let mut updated = scaler.clone();
    PartialFit::<F>::partial_fit(&mut updated, x.view()).unwrap();
    check_scaler_attributes(
        &updated,
        &case["partial_fit"],
        &format!("{name}: partial_fit"),
    );
}

#[test]
fn standard_scaler_matches_scikit_learn() {
    for case in cases("StandardScaler") {
        let name = case["name"].as_str().unwrap();
        let attributes = &case["model"]["attributes"];
        let (scaler, warnings) =
            capture_warnings(|| StandardScaler::from_model_file(&load(&case["model"])));
        let scaler = scaler.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(warnings.is_empty(), "{name}: {warnings:?}");
        assert_eq!(
            scaler.n_features_in().unwrap(),
            attributes["n_features_in_"].as_u64().unwrap() as usize
        );
        check_scaler_attributes(&scaler, attributes, name);
        if is_float32(&case["X_test"]) {
            check_scaler::<f32>(&scaler, &case, name);
        } else {
            check_scaler::<f64>(&scaler, &case, name);
        }
    }
}

/// Labels of the fixture.
trait FixtureLabel: Label + PartialEq + Sized {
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
        value.as_str().expect("string label").to_owned()
    }
}

fn labels<T: FixtureLabel>(array: &Value) -> Vec<T> {
    array["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(T::parse)
        .collect()
}

fn check_logistic_outputs<F: Float, T: FixtureLabel>(
    model: &LogisticRegression<T>,
    case: &Value,
    name: &str,
) {
    let x = float_array(&case["X_test"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    let x = x.mapv(F::from_f64);
    let float32 = F::DTYPE == "float32";
    let (rtol, atol) = tolerances(float32);
    let scores = model.decision_function(x.view()).unwrap();
    if float32 {
        assert_float32_values(&scores, &format!("{name}: decision_function"));
    }
    assert_allclose(
        scores.view(),
        float_array(&case["decision_function"]).view(),
        rtol,
        atol,
        &format!("{name}: decision_function"),
    );
    let Probabilities::Single(proba) = PredictProba::<F>::predict_proba(model, x.view()).unwrap()
    else {
        panic!("{name}: one output");
    };
    let proba = proba.into_dyn();
    if float32 {
        assert_float32_values(&proba, &format!("{name}: predict_proba"));
    }
    assert_allclose(
        proba.view(),
        float_array(&case["predict_proba"]).view(),
        rtol,
        atol,
        &format!("{name}: predict_proba"),
    );
    let predicted: ArrayD<T> = Predict::<F, T>::predict(model, x.view()).unwrap();
    assert_eq!(
        predicted.iter().cloned().collect::<Vec<T>>(),
        labels::<T>(&case["predict"]),
        "{name}: predict"
    );
}

fn check_logistic<T: FixtureLabel>(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let attributes = &case["model"]["attributes"];
    let (model, warnings) =
        capture_warnings(|| LogisticRegression::<T>::from_model_file(&load(&case["model"])));
    let model = model.unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(warnings.is_empty(), "{name}: {warnings:?}");
    assert_eq!(
        model.classes().unwrap(),
        labels::<T>(&attributes["classes_"])
    );
    assert_eq!(
        model.coef().unwrap().clone().into_dyn(),
        float_array(&attributes["coef_"]),
        "{name}: coef_"
    );
    assert_eq!(
        model.intercept().unwrap().clone().into_dyn(),
        float_array(&attributes["intercept_"]),
        "{name}: intercept_"
    );
    assert_eq!(
        model.n_iter().unwrap(),
        vec![attributes["n_iter_"]["data"][0].as_u64().unwrap() as usize]
    );
    if is_float32(&case["X_test"]) {
        check_logistic_outputs::<f32, T>(&model, case, name);
    } else {
        check_logistic_outputs::<f64, T>(&model, case, name);
    }
}

#[test]
fn logistic_regression_matches_scikit_learn() {
    for case in cases("LogisticRegression") {
        match case["label_kind"].as_str().unwrap() {
            "int" => check_logistic::<i64>(&case),
            "float" => check_logistic::<f64>(&case),
            "bool" => check_logistic::<bool>(&case),
            "str" => check_logistic::<String>(&case),
            other => panic!("unknown label kind {other}"),
        }
    }
}

fn case(name: &str) -> Value {
    fixture()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))["model"]
        .clone()
}

fn scaler_error(model: &Value) -> String {
    StandardScaler::from_model_file(&load(model))
        .unwrap_err()
        .to_string()
}

fn logistic_error(model: &Value) -> Error {
    LogisticRegression::<i64>::from_model_file(&load(model)).unwrap_err()
}

#[test]
fn inconsistent_scaler_files_are_rejected() {
    let base = case("default");
    let mut cases: Vec<(Value, &str)> = Vec::new();
    let mut edit = |f: &dyn Fn(&mut Value), message: &'static str| {
        let mut model = base.clone();
        f(&mut model);
        cases.push((model, message));
    };
    edit(
        &|m| m["estimator"] = "LogisticRegression".into(),
        "Invalid model file: it holds a LogisticRegression, not a StandardScaler.",
    );
    edit(
        &|m| m["attributes"]["feature_names_in_"] = Value::Null,
        "Invalid model file: StandardScaler has no supported attribute `feature_names_in_`.",
    );
    edit(
        &|m| {
            m["attributes"].as_object_mut().unwrap().remove("var_");
        },
        "Invalid model file: the attribute `var_` is missing.",
    );
    edit(
        &|m| m["attributes"]["mean_"] = Value::Null,
        "Invalid model file: `mean_` must not be None.",
    );
    edit(
        &|m| m["params"]["with_std"] = false.into(),
        "Invalid model file: `var_` must be None.",
    );
    edit(
        &|m| m["attributes"]["n_features_in_"] = 3.into(),
        "Invalid model file: `mean_` must have the shape (3,).",
    );
    edit(
        &|m| {
            m["attributes"]["n_samples_seen_"] =
                serde_json::json!({"shape": [2], "dtype": "int64", "data": [1, 2]})
        },
        "Invalid model file: `n_samples_seen_` must be a number or have the shape (4,).",
    );
    edit(
        &|m| m["params"]["with_mean"] = "yes".into(),
        "The 'with_mean' parameter of StandardScaler must be",
    );
    edit(
        &|m| m["params"]["alpha"] = 1.0.into(),
        "Invalid model file: StandardScaler has no parameter `alpha`.",
    );
    edit(
        &|m| {
            m["params"].as_object_mut().unwrap().remove("copy");
        },
        "Invalid model file: the parameter `copy` is missing.",
    );
    for (model, message) in cases {
        let error = scaler_error(&model);
        assert!(
            error.starts_with(message),
            "{error:?} does not start with {message:?}"
        );
    }
}

#[test]
fn inconsistent_logistic_files_are_rejected() {
    let multiclass = case("multiclass");
    let binary = case("binary");
    let mut cases: Vec<(Value, &str)> = Vec::new();
    let mut edit = |base: &Value, f: &dyn Fn(&mut Value), message: &'static str| {
        let mut model = base.clone();
        f(&mut model);
        cases.push((model, message));
    };
    edit(
        &multiclass,
        &|m| m["attributes"]["classes_"]["data"] = serde_json::json!([0, 2, 1]),
        "Invalid model file: `classes_` must be sorted and unique.",
    );
    edit(
        &binary,
        &|m| {
            m["attributes"]["classes_"] =
                serde_json::json!({"shape": [1], "dtype": "int64", "data": [0]})
        },
        "Invalid model file: `classes_` must hold at least two classes.",
    );
    edit(
        &binary,
        &|m| m["attributes"]["coef_"]["shape"] = serde_json::json!([3, 1]),
        "Invalid model file: `coef_` must have the shape (1, 3).",
    );
    edit(
        &multiclass,
        &|m| {
            m["attributes"]["intercept_"] =
                serde_json::json!({"shape": [1], "dtype": "float64", "data": [0.5]})
        },
        "Invalid model file: `intercept_` must have the shape (3,).",
    );
    edit(
        &binary,
        &|m| m["attributes"]["intercept_"]["dtype"] = "float32".into(),
        "Invalid model file: `coef_` and `intercept_` must have the same dtype.",
    );
    edit(
        &binary,
        &|m| m["attributes"]["coef_"]["dtype"] = "int64".into(),
        "Invalid model file: `coef_` must be a float64 or float32 array, not int64.",
    );
    edit(
        &binary,
        &|m| m["attributes"]["n_iter_"]["data"] = serde_json::json!([-1]),
        "Invalid model file: `n_iter_` must hold one non-negative integer.",
    );
    edit(
        &binary,
        &|m| m["params"]["solver"] = "fast".into(),
        "The 'solver' parameter of LogisticRegression must be",
    );
    for (model, message) in cases {
        let error = logistic_error(&model).to_string();
        assert!(
            error.starts_with(message),
            "{error:?} does not start with {message:?}"
        );
    }

    let strings = case("string_labels");
    let error = logistic_error(&strings);
    assert!(matches!(error, Error::InvalidType { .. }), "{error:?}");
    assert_eq!(
        error.to_string(),
        "The labels of the model file have the dtype str, which cannot be loaded as int64."
    );
}

#[test]
fn files_of_another_scikit_learn_version_warn() {
    let mut model = case("binary");
    model["sklearn_version"] = "1.8.0".into();
    let (result, warnings) =
        capture_warnings(|| LogisticRegression::<i64>::from_model_file(&load(&model)));
    assert!(result.is_ok());
    assert_eq!(warnings.len(), 1);
    assert!(matches!(&warnings[0], Warning::User { .. }));
    assert_eq!(
        warnings[0].to_string(),
        "The LogisticRegression was fitted with scikit-learn 1.8.0; ferrikit is verified \
         against scikit-learn 1.9.1. Its predictions may differ."
    );
}

#[test]
fn model_files_are_read_from_disk() {
    let path = std::env::temp_dir().join(format!("ferrikit-model-{}.json", std::process::id()));
    std::fs::write(&path, serde_json::to_string(&case("default")).unwrap()).unwrap();
    let scaler = StandardScaler::from_model_file(&ModelFile::read(&path).unwrap()).unwrap();
    assert_eq!(scaler.n_features_in().unwrap(), 4);
    std::fs::remove_file(&path).unwrap();
    let error = ModelFile::read(&path).unwrap_err();
    assert!(matches!(error, Error::Runtime { .. }), "{error:?}");
    assert!(error.to_string().starts_with("Cannot read "), "{error}");
}
