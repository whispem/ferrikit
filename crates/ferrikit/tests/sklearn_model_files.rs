//! Models fitted with scikit-learn 1.9.1, exported with
//! `python/ferrikit_export.py` and loaded in ferrikit, give the outputs of
//! scikit-learn.
//!
//! The fixture is written by `tools/oracle/model_files.py`.

use ferrikit::base::{
    InverseTransform, PartialFit, Predict, PredictProba, Probabilities, Transform,
};
use ferrikit::exceptions::{Error, Warning, capture_warnings};
use ferrikit::linear_model::{ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge};
use ferrikit::model_file::ModelFile;
use ferrikit::preprocessing::{
    MaxAbsScaler, MinMaxScaler, RobustScaler, SamplesSeen, StandardScaler,
};
use ferrikit::utils::{Float, Label};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{ArrayD, ArrayView1, Ix2};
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

/// Loads the scaler of a case, which must give no warning.
fn load_quiet<S>(
    case: &Value,
    from: impl FnOnce(&ModelFile) -> ferrikit::exceptions::Result<S>,
) -> S {
    let name = case["name"].as_str().unwrap();
    let (loaded, warnings) = capture_warnings(|| from(&load(&case["model"])));
    assert!(warnings.is_empty(), "{name}: {warnings:?}");
    loaded.unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn check_transforms<F: Float, S: Transform<F> + InverseTransform<F>>(
    scaler: &S,
    case: &Value,
    name: &str,
) {
    let x = float_array(&case["X_test"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    let x = x.mapv(F::from_f64);
    let float32 = F::DTYPE == "float32";
    let (rtol, atol) = tolerances(float32);
    for (output, values) in [
        ("transform", scaler.transform(x.view()).unwrap()),
        (
            "inverse_transform",
            scaler.inverse_transform(x.view()).unwrap(),
        ),
    ] {
        let values = values.mapv(Float::as_f64).into_dyn();
        if float32 {
            assert_float32_values(&values, &format!("{name}: {output}"));
        }
        assert_allclose(
            values.view(),
            float_array(&case[output]).view(),
            rtol,
            atol,
            &format!("{name}: {output}"),
        );
    }
}

/// Compares fitted attributes at the tolerance of their dtype in
/// scikit-learn, which keeps some of them in the dtype of `X`.
fn check_vectors(vectors: &[(&str, ArrayView1<'_, f64>)], attributes: &Value, name: &str) {
    for (attribute, value) in vectors {
        let (rtol, atol) = tolerances(is_float32(&attributes[*attribute]));
        assert_allclose(
            value.to_owned().into_dyn().view(),
            float_array(&attributes[*attribute]).view(),
            rtol,
            atol,
            &format!("{name}: {attribute}"),
        );
    }
}

fn check_min_max(scaler: &MinMaxScaler, attributes: &Value, name: &str) {
    check_vectors(
        &[
            ("data_min_", scaler.data_min().unwrap()),
            ("data_max_", scaler.data_max().unwrap()),
            ("data_range_", scaler.data_range().unwrap()),
            ("scale_", scaler.scale().unwrap()),
            ("min_", scaler.min().unwrap()),
        ],
        attributes,
        name,
    );
    assert_eq!(
        scaler.n_samples_seen().unwrap() as u64,
        attributes["n_samples_seen_"].as_u64().unwrap(),
        "{name}: n_samples_seen_"
    );
}

fn check_max_abs(scaler: &MaxAbsScaler, attributes: &Value, name: &str) {
    check_vectors(
        &[
            ("max_abs_", scaler.max_abs().unwrap()),
            ("scale_", scaler.scale().unwrap()),
        ],
        attributes,
        name,
    );
    assert_eq!(
        scaler.n_samples_seen().unwrap() as u64,
        attributes["n_samples_seen_"].as_u64().unwrap(),
        "{name}: n_samples_seen_"
    );
}

fn check_partial_fit<F: Float, S: PartialFit<F> + Clone>(
    scaler: &S,
    case: &Value,
    name: &str,
    check: impl Fn(&S, &Value, &str),
) {
    let x = float_array(&case["X_test"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    let mut updated = scaler.clone();
    updated.partial_fit(x.mapv(F::from_f64).view()).unwrap();
    check(
        &updated,
        &case["partial_fit"],
        &format!("{name}: partial_fit"),
    );
}

#[test]
fn min_max_scaler_matches_scikit_learn() {
    for case in cases("MinMaxScaler") {
        let name = case["name"].as_str().unwrap();
        let scaler = load_quiet(&case, MinMaxScaler::from_model_file);
        check_min_max(&scaler, &case["model"]["attributes"], name);
        if is_float32(&case["X_test"]) {
            check_transforms::<f32, _>(&scaler, &case, name);
            check_partial_fit::<f32, _>(&scaler, &case, name, check_min_max);
        } else {
            check_transforms::<f64, _>(&scaler, &case, name);
            check_partial_fit::<f64, _>(&scaler, &case, name, check_min_max);
        }
    }
}

#[test]
fn max_abs_scaler_matches_scikit_learn() {
    for case in cases("MaxAbsScaler") {
        let name = case["name"].as_str().unwrap();
        let scaler = load_quiet(&case, MaxAbsScaler::from_model_file);
        check_max_abs(&scaler, &case["model"]["attributes"], name);
        check_transforms::<f64, _>(&scaler, &case, name);
        check_partial_fit::<f64, _>(&scaler, &case, name, check_max_abs);
    }
}

#[test]
fn robust_scaler_matches_scikit_learn() {
    for case in cases("RobustScaler") {
        let name = case["name"].as_str().unwrap();
        let attributes = &case["model"]["attributes"];
        let scaler = load_quiet(&case, RobustScaler::from_model_file);
        for (attribute, value) in [
            ("center_", scaler.center().unwrap()),
            ("scale_", scaler.scale().unwrap()),
        ] {
            match value {
                Some(value) => check_vectors(&[(attribute, value)], attributes, name),
                None => assert!(attributes[attribute].is_null(), "{name}: {attribute}"),
            }
        }
        check_transforms::<f64, _>(&scaler, &case, name);
    }
}

fn check_prediction<F: Float, R: Predict<F, F>>(model: &R, case: &Value, name: &str) {
    let x = float_array(&case["X_test"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    let float32 = F::DTYPE == "float32";
    let (rtol, atol) = tolerances(float32);
    let predicted = model
        .predict(x.mapv(F::from_f64).view())
        .unwrap()
        .mapv(Float::as_f64);
    if float32 {
        assert_float32_values(&predicted, &format!("{name}: predict"));
    }
    assert_allclose(
        predicted.view(),
        float_array(&case["predict"]).view(),
        rtol,
        atol,
        &format!("{name}: predict"),
    );
}

fn expected_intercept(value: &Value) -> ArrayD<f64> {
    if value.is_number() {
        ArrayD::from_elem(vec![], value.as_f64().unwrap())
    } else {
        float_array(value)
    }
}

#[test]
fn linear_regression_matches_scikit_learn() {
    for case in cases("LinearRegression") {
        let name = case["name"].as_str().unwrap();
        let attributes = &case["model"]["attributes"];
        let model = load_quiet(&case, LinearRegression::from_model_file);
        assert_eq!(
            model.coef().unwrap(),
            float_array(&attributes["coef_"]),
            "{name}: coef_"
        );
        assert_eq!(
            model.intercept().unwrap(),
            expected_intercept(&attributes["intercept_"]),
            "{name}: intercept_"
        );
        if attributes.get("rank_").is_some() {
            assert_eq!(
                model.rank().unwrap() as u64,
                attributes["rank_"].as_u64().unwrap()
            );
            assert_eq!(
                model.singular().unwrap().into_dyn(),
                float_array(&attributes["singular_"]),
                "{name}: singular_"
            );
        } else {
            assert!(
                matches!(model.rank(), Err(Error::Attribute { .. })),
                "{name}"
            );
        }
        if is_float32(&case["X_test"]) {
            check_prediction::<f32, _>(&model, &case, name);
        } else {
            check_prediction::<f64, _>(&model, &case, name);
        }
    }
}

#[test]
fn ridge_matches_scikit_learn() {
    for case in cases("Ridge") {
        let name = case["name"].as_str().unwrap();
        let attributes = &case["model"]["attributes"];
        let model = load_quiet(&case, Ridge::from_model_file);
        assert_eq!(
            model.coef().unwrap(),
            float_array(&attributes["coef_"]),
            "{name}: coef_"
        );
        assert_eq!(
            model.intercept().unwrap(),
            expected_intercept(&attributes["intercept_"]),
            "{name}: intercept_"
        );
        assert_eq!(
            model.solver_used().unwrap().as_str(),
            attributes["solver_"].as_str().unwrap()
        );
        let n_iter = model.n_iter().unwrap();
        match attributes["n_iter_"].get("data") {
            Some(data) => assert_eq!(
                n_iter.unwrap(),
                data.as_array()
                    .unwrap()
                    .iter()
                    .map(|n| n.as_u64().unwrap() as usize)
                    .collect::<Vec<_>>(),
                "{name}: n_iter_"
            ),
            None => assert_eq!(n_iter, None, "{name}: n_iter_"),
        }
        if is_float32(&case["X_test"]) {
            check_prediction::<f32, _>(&model, &case, name);
        } else {
            check_prediction::<f64, _>(&model, &case, name);
        }
    }
}

/// `n_iter_` or `dual_gap_` of a file: a number or an array.
fn numbers(value: &Value) -> ArrayD<f64> {
    if value.is_number() {
        ArrayD::from_elem(vec![], value.as_f64().unwrap())
    } else {
        float_array(value)
    }
}

macro_rules! coordinate_descent_test {
    ($test:ident, $estimator:ident, $name:literal) => {
        #[test]
        fn $test() {
            for case in cases($name) {
                let name = case["name"].as_str().unwrap();
                let attributes = &case["model"]["attributes"];
                let model = load_quiet(&case, $estimator::from_model_file);
                assert_eq!(
                    model.coef().unwrap(),
                    float_array(&attributes["coef_"]),
                    "{name}: coef_"
                );
                assert_eq!(
                    model.intercept().unwrap(),
                    expected_intercept(&attributes["intercept_"]),
                    "{name}: intercept_"
                );
                assert_eq!(
                    model.n_iter().unwrap().mapv(|n| n as f64),
                    numbers(&attributes["n_iter_"]),
                    "{name}: n_iter_"
                );
                assert_eq!(
                    model.dual_gap().unwrap(),
                    numbers(&attributes["dual_gap_"]),
                    "{name}: dual_gap_"
                );
                if is_float32(&case["X_test"]) {
                    check_prediction::<f32, _>(&model, &case, name);
                } else {
                    check_prediction::<f64, _>(&model, &case, name);
                }
            }
        }
    };
}

coordinate_descent_test!(lasso_matches_scikit_learn, Lasso, "Lasso");
coordinate_descent_test!(elastic_net_matches_scikit_learn, ElasticNet, "ElasticNet");

#[test]
fn inconsistent_coordinate_descent_files_are_rejected() {
    let mut model = case("elastic_net_two_targets");
    model["attributes"]["n_iter_"] = 5.into();
    let error = ElasticNet::from_model_file(&load(&model)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid model file: `n_iter_` must hold one non-negative integer per target, 2."
    );
    let mut model = case("lasso");
    model["attributes"]["dual_gap_"] =
        serde_json::json!({"shape": [2], "dtype": "float64", "data": [0.0, 0.0]});
    let error = Lasso::from_model_file(&load(&model)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid model file: `dual_gap_` must hold one value per target, 1."
    );
    let error = Lasso::from_model_file(&load(&case("elastic_net_two_targets"))).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid model file: it holds an ElasticNet, not a Lasso."
    );
}

fn first_error(model: &Value, load: fn(&ModelFile) -> Option<Error>) -> String {
    load(&ModelFile::from_json(&serde_json::to_string(model).unwrap()).unwrap())
        .expect("an error")
        .to_string()
}

#[test]
fn inconsistent_files_of_other_estimators_are_rejected() {
    fn linear(file: &ModelFile) -> Option<Error> {
        LinearRegression::from_model_file(file).err()
    }
    fn ridge(file: &ModelFile) -> Option<Error> {
        Ridge::from_model_file(file).err()
    }
    fn robust(file: &ModelFile) -> Option<Error> {
        RobustScaler::from_model_file(file).err()
    }
    fn min_max(file: &ModelFile) -> Option<Error> {
        MinMaxScaler::from_model_file(file).err()
    }
    type Edit = fn(&mut Value);
    type Loader = fn(&ModelFile) -> Option<Error>;
    let cases: [(&str, Loader, Edit, &str); 11] = [
        (
            "linear",
            linear,
            |m| m["attributes"]["coef_"]["shape"] = serde_json::json!([1, 3]),
            "Invalid model file: `intercept_` has the shape [], which does not match `coef_`.",
        ),
        (
            "linear",
            linear,
            |m| {
                m["attributes"]["coef_"] =
                    serde_json::json!({"shape": [1, 2], "dtype": "float64", "data": [1.0, 2.0]})
            },
            "Invalid model file: `coef_` has the shape [1, 2], which does not match 3 features.",
        ),
        (
            "linear_no_intercept",
            linear,
            |m| m["attributes"]["intercept_"] = 1.5.into(),
            "Invalid model file: `intercept_` must be 0.0 without fit_intercept.",
        ),
        (
            "linear",
            linear,
            |m| {
                m["attributes"].as_object_mut().unwrap().remove("rank_");
            },
            "Invalid model file: `rank_` and `singular_` are missing.",
        ),
        (
            "linear_positive",
            linear,
            |m| m["attributes"]["rank_"] = 3.into(),
            "Invalid model file: `rank_` and `singular_` must be absent with positive=True.",
        ),
        (
            "ridge_two_targets",
            ridge,
            |m| m["attributes"]["intercept_"] = 0.5.into(),
            "Invalid model file: `intercept_` has the shape [], which does not match `coef_`.",
        ),
        (
            "ridge",
            ridge,
            |m| {
                m["attributes"]["coef_"] = serde_json::json!({"shape": [1, 3], "dtype": "float64", "data": [1.0, 2.0, 3.0]})
            },
            "Invalid model file: `coef_` has the shape [1, 3], which does not match 3 features.",
        ),
        (
            "ridge",
            ridge,
            |m| m["attributes"]["solver_"] = "auto".into(),
            "Invalid model file: `solver_` must name a solver other than \"auto\".",
        ),
        (
            "ridge_lsqr",
            ridge,
            |m| m["attributes"]["n_iter_"]["data"] = serde_json::json!([3]),
            "Invalid model file: `n_iter_` has 1 values for the shape [2].",
        ),
        (
            "robust_without_centering",
            robust,
            |m| m["params"]["with_centering"] = true.into(),
            "Invalid model file: `center_` must not be None.",
        ),
        (
            "min_max",
            min_max,
            |m| m["attributes"]["scale_"]["shape"] = serde_json::json!([2]),
            "Invalid model file: `scale_` has 4 values for the shape [2].",
        ),
    ];
    for (base, load, edit, message) in cases {
        let mut model = case(base);
        edit(&mut model);
        let error = first_error(&model, load);
        assert_eq!(error, message, "{base}");
    }
}

fn check_pipeline<F: Float, T: FixtureLabel>(case: &Value) {
    use ferrikit::base::Estimator;
    use ferrikit::model_file::load_pipeline;
    let name = case["name"].as_str().unwrap();
    let (pipeline, warnings) = capture_warnings(|| load_pipeline::<T>(&load(&case["model"])));
    let pipeline = pipeline.unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(warnings.is_empty(), "{name}: {warnings:?}");
    assert!(pipeline.is_fitted(), "{name}");
    let x = float_array(&case["X_test"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    let x = x.mapv(F::from_f64);
    let float32 = F::DTYPE == "float32";
    let (rtol, atol) = tolerances(float32);
    if let Some(expected) = case.get("predict") {
        let predicted: ArrayD<T> = Predict::<F, T>::predict(&pipeline, x.view()).unwrap();
        if expected["dtype"] == "float64" || expected["dtype"] == "float32" {
            let predicted = predicted.mapv(|v| v.float_value().unwrap());
            assert_allclose(
                predicted.view(),
                float_array(expected).view(),
                rtol,
                atol,
                &format!("{name}: predict"),
            );
        } else {
            assert_eq!(
                predicted.iter().cloned().collect::<Vec<T>>(),
                labels::<T>(expected),
                "{name}: predict"
            );
        }
    }
    if let Some(expected) = case.get("predict_proba") {
        let Probabilities::Single(proba) =
            PredictProba::<F>::predict_proba(&pipeline, x.view()).unwrap()
        else {
            panic!("{name}: one output");
        };
        let proba = proba.into_dyn();
        if float32 {
            assert_float32_values(&proba, &format!("{name}: predict_proba"));
        }
        assert_allclose(
            proba.view(),
            float_array(expected).view(),
            rtol,
            atol,
            &format!("{name}: predict_proba"),
        );
    }
    if let Some(expected) = case.get("decision_function") {
        let scores = pipeline.decision_function(x.view()).unwrap();
        assert_allclose(
            scores.view(),
            float_array(expected).view(),
            rtol,
            atol,
            &format!("{name}: decision_function"),
        );
    }
    if let Some(expected) = case.get("transform") {
        let transformed = Transform::<F>::transform(&pipeline, x.view()).unwrap();
        assert_allclose(
            transformed.mapv(Float::as_f64).into_dyn().view(),
            float_array(expected).view(),
            rtol,
            atol,
            &format!("{name}: transform"),
        );
    }
}

#[test]
fn pipelines_match_scikit_learn() {
    for case in cases("Pipeline") {
        let float32 = is_float32(&case["X_test"]);
        match (case["label_kind"].as_str().unwrap(), float32) {
            ("int", false) => check_pipeline::<f64, i64>(&case),
            ("int", true) => check_pipeline::<f32, i64>(&case),
            ("str", false) => check_pipeline::<f64, String>(&case),
            ("float", false) => check_pipeline::<f64, f64>(&case),
            other => panic!("unknown case kind {other:?}"),
        }
    }
}

#[test]
fn any_estimator_loads_with_load() {
    use ferrikit::model_file::load as load_estimator;
    for case in fixture()["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let file = load(&case["model"]);
        let loaded = match case["label_kind"].as_str() {
            Some("str") => load_estimator::<String>(&file),
            Some("bool") => load_estimator::<bool>(&file),
            Some("float") => load_estimator::<f64>(&file),
            _ => load_estimator::<i64>(&file),
        };
        let loaded = loaded.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            loaded.estimator_name(),
            case["estimator"].as_str().unwrap(),
            "{name}"
        );
        assert!(loaded.is_fitted(), "{name}");
    }
}

#[test]
fn inconsistent_pipeline_files_are_rejected() {
    use ferrikit::model_file::load_pipeline;
    let mut model = case("pipeline_scaler_logistic");
    model["params"]["steps"]["list"][1]["tuple"][1]["model"]["estimator"] =
        "DummyClassifier".into();
    let error = load_pipeline::<i64>(&load(&model)).unwrap_err();
    assert!(matches!(error, Error::Unsupported { .. }), "{error:?}");
    assert_eq!(
        error.to_string(),
        "loading a DummyClassifier from a model file is not supported by ferrikit"
    );

    let model = case("pipeline_string_labels");
    let error = load_pipeline::<i64>(&load(&model)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "The labels of the model file have the dtype str, which cannot be loaded as int64."
    );

    let mut scaler = case("default");
    scaler["params"]["copy"] = serde_json::json!({"model": case("default")});
    let error = StandardScaler::from_model_file(&load(&scaler)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid model file: the parameter `copy` of StandardScaler holds a model file, which \
         only the steps of a Pipeline can."
    );

    let error = load_pipeline::<i64>(&load(&case("default"))).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid model file: it holds a StandardScaler, not a Pipeline."
    );
}

fn matrix<F: Float>(value: &Value) -> ndarray::Array2<F> {
    float_array(value)
        .into_dimensionality::<Ix2>()
        .unwrap()
        .mapv(F::from_f64)
}

/// Neighbors of the test samples, which have no ties among their
/// neighbors.
fn check_kneighbors(
    found: (ndarray::Array2<f64>, ndarray::Array2<usize>),
    case: &Value,
    name: &str,
) {
    // Brute force Euclidean distances of scikit-learn go through BLAS.
    assert_allclose(
        found.0.into_dyn().view(),
        float_array(&case["kneighbors_distance"]).view(),
        1e-9,
        1e-12,
        &format!("{name}: kneighbors distances"),
    );
    assert_eq!(
        found.1.into_dyn().mapv(|i| i as f64),
        float_array(&case["kneighbors_index"]),
        "{name}: kneighbors indices"
    );
}

fn check_knn_classifier<T: FixtureLabel>(case: &Value) {
    use ferrikit::neighbors::KNeighborsClassifier;
    let name = case["name"].as_str().unwrap();
    let (model, warnings) =
        capture_warnings(|| KNeighborsClassifier::<T>::from_model_file(&load(&case["model"])));
    let model = model.unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(warnings.is_empty(), "{name}: {warnings:?}");
    let x = matrix::<f64>(&case["X_test"]);
    check_kneighbors(model.kneighbors(Some(x.view()), None).unwrap(), case, name);
    let predicted: ArrayD<T> = Predict::<f64, T>::predict(&model, x.view()).unwrap();
    assert_eq!(
        predicted.iter().cloned().collect::<Vec<T>>(),
        labels::<T>(&case["predict"]),
        "{name}: predict"
    );
    let Probabilities::Single(proba) =
        PredictProba::<f64>::predict_proba(&model, x.view()).unwrap()
    else {
        panic!("{name}: one output");
    };
    assert_allclose(
        proba.into_dyn().view(),
        float_array(&case["predict_proba"]).view(),
        F64_RTOL,
        F64_ATOL,
        &format!("{name}: predict_proba"),
    );
}

#[test]
fn nearest_neighbors_estimators_match_scikit_learn() {
    use ferrikit::neighbors::{KNeighborsRegressor, NearestNeighbors};
    for case in cases("KNeighborsClassifier") {
        match case["label_kind"].as_str().unwrap() {
            "int" => check_knn_classifier::<i64>(&case),
            "str" => check_knn_classifier::<String>(&case),
            other => panic!("unknown label kind {other}"),
        }
    }
    for case in cases("KNeighborsRegressor") {
        let name = case["name"].as_str().unwrap();
        let model = load_quiet(&case, KNeighborsRegressor::from_model_file);
        if is_float32(&case["X_test"]) {
            let x = matrix::<f32>(&case["X_test"]);
            check_kneighbors(model.kneighbors(Some(x.view()), None).unwrap(), &case, name);
            check_prediction::<f32, _>(&model, &case, name);
        } else {
            let x = matrix::<f64>(&case["X_test"]);
            check_kneighbors(model.kneighbors(Some(x.view()), None).unwrap(), &case, name);
            check_prediction::<f64, _>(&model, &case, name);
        }
    }
    for case in cases("NearestNeighbors") {
        let name = case["name"].as_str().unwrap();
        let model = load_quiet(&case, NearestNeighbors::from_model_file);
        let x = matrix::<f64>(&case["X_test"]);
        check_kneighbors(model.kneighbors(Some(x.view()), None).unwrap(), &case, name);
    }
}

#[test]
fn inconsistent_neighbors_files_are_rejected() {
    use ferrikit::neighbors::{KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors};
    let classifier = |model: &Value| {
        KNeighborsClassifier::<i64>::from_model_file(&load(model))
            .unwrap_err()
            .to_string()
    };
    let mut model = case("knn_classifier");
    model["attributes"]["_fit_method"] = "brute".into();
    assert_eq!(
        classifier(&model),
        "Invalid model file: `_fit_method` is 'brute', but the parameters give 'kd_tree'."
    );
    let mut model = case("knn_classifier");
    model["params"]["p"] = 1.into();
    assert_eq!(
        classifier(&model),
        "Invalid model file: `effective_metric_` is 'euclidean', but the parameters give \
         'manhattan'."
    );
    let mut model = case("knn_classifier");
    model["attributes"]["_y"]["data"][0] = 3.into();
    assert_eq!(
        classifier(&model),
        "Invalid model file: `_y` must hold indices of `classes_`, from 0 to 2."
    );
    let mut model = case("knn_classifier");
    model["attributes"]["n_samples_fit_"] = 39.into();
    assert_eq!(
        classifier(&model),
        "Invalid model file: `_fit_X` has 40 samples, but `n_samples_fit_` is 39."
    );
    let mut model = case("knn_classifier");
    model["attributes"]["n_features_in_"] = 2.into();
    assert_eq!(
        classifier(&model),
        "Invalid model file: `_fit_X` has 3 features, but `n_features_in_` is 2."
    );
    let model = case("knn_classifier_strings_distance");
    assert_eq!(
        classifier(&model),
        "The labels of the model file have the dtype str, which cannot be loaded as int64."
    );
    let mut model = case("knn_regressor");
    model["attributes"]["_y"]["shape"] = serde_json::json!([20, 2]);
    assert_eq!(
        KNeighborsRegressor::from_model_file(&load(&model))
            .unwrap_err()
            .to_string(),
        "Invalid model file: `_y` must hold one or more targets for each of the 40 samples."
    );
    let model = case("knn_regressor");
    assert_eq!(
        NearestNeighbors::from_model_file(&load(&model))
            .unwrap_err()
            .to_string(),
        "Invalid model file: it holds a KNeighborsRegressor, not a NearestNeighbors."
    );
}

/// Compares a file written by ferrikit with the file of the exporter: the
/// same keys and values, except that ferrikit writes float32 arrays as
/// float64 and may write an integral count as an integer.
fn same_file(actual: &Value, expected: &Value, path: &str) -> Result<(), String> {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            let mut a_keys: Vec<&String> = a.keys().collect();
            let mut e_keys: Vec<&String> = e.keys().collect();
            a_keys.sort();
            e_keys.sort();
            if a_keys != e_keys {
                return Err(format!("{path}: keys {a_keys:?} != {e_keys:?}"));
            }
            for (key, value) in e {
                if key == "dtype" && value == "float32" && a[key] == "float64" {
                    continue;
                }
                same_file(&a[key], value, &format!("{path}.{key}"))?;
            }
            Ok(())
        }
        (Value::Array(a), Value::Array(e)) => {
            if a.len() != e.len() {
                return Err(format!("{path}: {} values != {}", a.len(), e.len()));
            }
            for (i, (a, e)) in a.iter().zip(e).enumerate() {
                same_file(a, e, &format!("{path}[{i}]"))?;
            }
            Ok(())
        }
        (Value::Number(a), Value::Number(e)) => {
            if a.as_f64() == e.as_f64() {
                Ok(())
            } else {
                Err(format!("{path}: {a} != {e}"))
            }
        }
        (a, e) if a == e => Ok(()),
        (a, e) => Err(format!("{path}: {a} != {e}")),
    }
}

#[test]
fn loaded_models_write_the_files_of_the_exporter() {
    use ferrikit::model_file::load as load_estimator;
    for case in fixture()["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let file = load(&case["model"]);
        let loaded = match case["label_kind"].as_str() {
            Some("str") => load_estimator::<String>(&file),
            Some("bool") => load_estimator::<bool>(&file),
            Some("float") => load_estimator::<f64>(&file),
            _ => load_estimator::<i64>(&file),
        }
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let written = loaded
            .model_file()
            .unwrap_or_else(|| panic!("{name}: no model file"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let text = written.to_json();
        let actual: Value = serde_json::from_str(&text).expect("valid JSON");
        if let Err(message) = same_file(&actual, &case["model"], name) {
            panic!("{message}");
        }
        // The text is what Python writes: it parses back to the same file.
        let again = ModelFile::from_json(&text).unwrap().to_json();
        assert_eq!(again, text, "{name}");
    }
}

#[test]
fn gaussian_nb_matches_scikit_learn() {
    use ferrikit::naive_bayes::GaussianNB;
    fn check<T: FixtureLabel>(case: &Value) {
        let name = case["name"].as_str().unwrap();
        let model = load_quiet(case, GaussianNB::<T>::from_model_file);
        let float32 = is_float32(&case["X_test"]);
        let (rtol, atol) = tolerances(float32);
        let x = matrix::<f64>(&case["X_test"]);
        let (predicted, proba) = if float32 {
            let x = x.mapv(|v| v as f32);
            (
                Predict::<f32, T>::predict(&model, x.view()).unwrap(),
                PredictProba::<f32>::predict_proba(&model, x.view()).unwrap(),
            )
        } else {
            (
                Predict::<f64, T>::predict(&model, x.view()).unwrap(),
                PredictProba::<f64>::predict_proba(&model, x.view()).unwrap(),
            )
        };
        assert_eq!(
            predicted.iter().cloned().collect::<Vec<T>>(),
            labels::<T>(&case["predict"]),
            "{name}: predict"
        );
        assert_allclose(
            proba.outputs()[0].clone().into_dyn().view(),
            float_array(&case["predict_proba"]).view(),
            rtol,
            atol,
            &format!("{name}: predict_proba"),
        );
    }
    for case in cases("GaussianNB") {
        match case["label_kind"].as_str().unwrap() {
            "int" => check::<i64>(&case),
            "str" => check::<String>(&case),
            other => panic!("unknown label kind {other}"),
        }
    }
}

/// Models fitted by ferrikit, written as model files, with their outputs.
/// `tools/oracle/model_files.py` loads the files into scikit-learn and
/// checks that it gives the same outputs.
fn rust_fitted_cases() -> Value {
    use ferrikit::base::{Estimator, Fit, FitSupervised};
    use ferrikit::naive_bayes::GaussianNB;
    use ferrikit::neighbors::{
        KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors, Weights,
    };
    use ferrikit::pipeline::{Step, make_pipeline};
    let x = ndarray::Array2::from_shape_fn((30, 3), |(i, j)| {
        // No ties between distances, so that the neighbors are the same.
        ((i * 37 + j * 11) as f64 * 0.731).sin() * 2.0 + j as f64 * 0.25
    });
    let x_test = ndarray::Array2::from_shape_fn((6, 3), |(i, j)| {
        ((i * 13 + j * 7) as f64 * 1.37).cos() * 1.5 + 0.1
    });
    let classes = ndarray::Array1::from_shape_fn(30, |i| ((i * 7) % 3) as i64).into_dyn();
    let targets = x
        .rows()
        .into_iter()
        .map(|r| 1.5 * r[0] - 0.5 * r[1] + 0.25 * r[2] + 2.0)
        .collect::<ndarray::Array1<f64>>()
        .into_dyn();
    let encode = |a: ArrayD<f64>| {
        serde_json::json!({
            "shape": a.shape(),
            "dtype": "float64",
            "data": a.iter().copied().collect::<Vec<f64>>(),
        })
    };
    let mut cases = Vec::new();
    let mut push = |name: &str, model: &dyn Estimator, outputs: Vec<(&str, Value)>| {
        let file = model.model_file().unwrap().unwrap();
        let mut case = serde_json::json!({
            "name": name,
            "model": serde_json::from_str::<Value>(&file.to_json()).unwrap(),
            "X_test": encode(x_test.clone().into_dyn()),
        });
        for (key, value) in outputs {
            case[key] = value;
        }
        cases.push(case);
    };
    let ints = |a: ArrayD<i64>| serde_json::json!({"shape": a.shape(), "dtype": "int64", "data": a.iter().copied().collect::<Vec<i64>>()});
    macro_rules! transformer {
        ($name:expr, $model:expr) => {{
            let mut model = $model;
            Fit::<f64>::fit(&mut model, x.view()).unwrap();
            let transformed = Transform::<f64>::transform(&model, x_test.view()).unwrap();
            push(
                $name,
                &model,
                vec![("transform", encode(transformed.into_dyn()))],
            );
        }};
    }
    transformer!("standard_scaler", StandardScaler::new());
    transformer!("min_max_scaler", MinMaxScaler::new());
    transformer!("max_abs_scaler", MaxAbsScaler::new());
    transformer!("robust_scaler", RobustScaler::new());
    macro_rules! regressor {
        ($name:expr, $model:expr) => {{
            let mut model = $model;
            FitSupervised::<f64, f64>::fit(&mut model, x.view(), targets.view()).unwrap();
            let predicted = Predict::<f64, f64>::predict(&model, x_test.view()).unwrap();
            push($name, &model, vec![("predict", encode(predicted))]);
        }};
    }
    regressor!("linear_regression", LinearRegression::new());
    regressor!(
        "ridge",
        Ridge::new().alpha(ferrikit::linear_model::RidgeAlpha::Scalar(0.5))
    );
    regressor!("lasso", Lasso::new().alpha(0.05));
    regressor!("elastic_net", ElasticNet::new().alpha(0.05));
    regressor!(
        "knn_regressor",
        KNeighborsRegressor::new()
            .n_neighbors(4)
            .weights(Weights::Distance)
    );
    macro_rules! classifier {
        ($name:expr, $model:expr) => {{
            let mut model = $model;
            FitSupervised::<f64, i64>::fit(&mut model, x.view(), classes.view()).unwrap();
            let predicted = Predict::<f64, i64>::predict(&model, x_test.view()).unwrap();
            let proba = PredictProba::<f64>::predict_proba(&model, x_test.view()).unwrap();
            push(
                $name,
                &model,
                vec![
                    ("predict", ints(predicted)),
                    (
                        "predict_proba",
                        encode(proba.outputs()[0].clone().into_dyn()),
                    ),
                ],
            );
        }};
    }
    classifier!("logistic_regression", LogisticRegression::<i64>::new());
    classifier!("gaussian_nb", GaussianNB::<i64>::new());
    classifier!(
        "knn_classifier",
        KNeighborsClassifier::<i64>::new().n_neighbors(5)
    );
    classifier!(
        "pipeline",
        make_pipeline(vec![
            Step::estimator(StandardScaler::new()),
            Step::estimator(LogisticRegression::<i64>::new()),
        ])
    );
    let mut nearest = NearestNeighbors::new().n_neighbors(3);
    Fit::<f64>::fit(&mut nearest, x.view()).unwrap();
    let (distances, indices) = nearest.kneighbors(Some(x_test.view()), None).unwrap();
    push(
        "nearest_neighbors",
        &nearest,
        vec![
            ("kneighbors_distance", encode(distances.into_dyn())),
            (
                "kneighbors_index",
                ints(indices.mapv(|i| i as i64).into_dyn()),
            ),
        ],
    );
    serde_json::json!({ "cases": cases })
}

#[test]
fn ferrikit_writes_the_committed_files() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/rust_model_files.json"
    );
    let actual = rust_fitted_cases();
    if std::env::var_os("FERRIKIT_WRITE_FIXTURES").is_some() {
        let mut text = serde_json::to_string_pretty(&actual).unwrap();
        text.push('\n');
        std::fs::write(path, text).unwrap();
    }
    let committed: Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("committed fixture")).unwrap();
    assert_eq!(
        actual, committed,
        "rerun with FERRIKIT_WRITE_FIXTURES=1 to update the fixture"
    );
    // Each file loads back into ferrikit with the same outputs.
    for case in committed["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let loaded = ferrikit::model_file::load::<i64>(&load(&case["model"]))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let again = loaded.model_file().unwrap().unwrap();
        let again: Value = serde_json::from_str(&again.to_json()).unwrap();
        assert_eq!(again, case["model"], "{name}");
    }
}
