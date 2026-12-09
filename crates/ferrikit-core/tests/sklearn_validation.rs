//! Differential tests against `sklearn.utils.validation` and
//! `sklearn.utils.multiclass` in scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/validation.py`.

use ferrikit_core::multiclass::{UniqueLabels, is_multilabel, type_of_target, unique_labels};
use ferrikit_core::validation::{
    CheckOptions, Finiteness, IncludeBoundaries, Scalar, assert_all_finite, check_array,
    check_consistent_length, check_scalar, check_symmetric, check_x_y, column_or_1d,
};
use ferrikit_core::{Error, Label, Result, Warning, capture_warnings};
use ndarray::{ArrayD, Ix2, IxDyn};
use serde_json::Value;

/// Cases whose message embeds the NumPy representation of an array.
/// ferrikit returns the same error class with a description of the shape or
/// type instead.
const NUMPY_REPR_MESSAGES: &[&str] = &["cube_raise", "continuous", "multioutput"];

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/validation.json")).expect("valid fixture")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("string value")
}

fn float(value: &Value) -> f64 {
    match value {
        Value::String(s) if s == "nan" => f64::NAN,
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        other => other.as_f64().expect("float value"),
    }
}

trait FromFixture: Label {
    fn from_fixture(value: &Value) -> Self;
}

impl FromFixture for f64 {
    fn from_fixture(value: &Value) -> Self {
        float(value)
    }
}

impl FromFixture for f32 {
    fn from_fixture(value: &Value) -> Self {
        float(value) as f32
    }
}

impl FromFixture for i64 {
    fn from_fixture(value: &Value) -> Self {
        value.as_i64().expect("integer value")
    }
}

impl FromFixture for bool {
    fn from_fixture(value: &Value) -> Self {
        value.as_bool().expect("boolean value")
    }
}

impl FromFixture for String {
    fn from_fixture(value: &Value) -> Self {
        text(value).to_owned()
    }
}

fn array<T: FromFixture>(value: &Value) -> ArrayD<T> {
    let shape: Vec<usize> = value["shape"]
        .as_array()
        .expect("shape")
        .iter()
        .map(|n| n.as_u64().expect("dimension") as usize)
        .collect();
    let data = value["data"]
        .as_array()
        .expect("data")
        .iter()
        .map(T::from_fixture)
        .collect();
    ArrayD::from_shape_vec(IxDyn(&shape), data).expect("consistent shape")
}

fn same_label<T: Label>(a: &T, b: &T) -> bool {
    a.label_cmp(b) == std::cmp::Ordering::Equal
}

fn check_outcome<R>(section: &str, case: &Value, result: &Result<R>, warnings: &[Warning]) {
    let name = case["name"].as_str().unwrap_or("");
    let context = format!("{section}/{name}");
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
            if !NUMPY_REPR_MESSAGES.contains(&name) {
                assert_eq!(error.to_string(), text(&expected["message"]), "{context}");
            }
        }
    }
    let expected_warnings: Vec<(&str, &str)> = case["warnings"]
        .as_array()
        .expect("warnings")
        .iter()
        .map(|w| (text(&w["category"]), text(&w["message"])))
        .collect();
    let actual: Vec<(&str, String)> = warnings
        .iter()
        .map(|w| (w.sklearn_category(), w.to_string()))
        .collect();
    assert_eq!(
        actual.len(),
        expected_warnings.len(),
        "{context}: {actual:?}"
    );
    for ((category, message), (expected_category, expected_message)) in
        actual.iter().zip(&expected_warnings)
    {
        assert_eq!(category, expected_category, "{context}");
        assert_eq!(message, expected_message, "{context}");
    }
}

fn options(kwargs: &Value) -> CheckOptions {
    let mut options = CheckOptions::default();
    if let Some(name) = kwargs["input_name"].as_str() {
        options.input_name = name.to_owned();
    }
    if let Some(estimator) = kwargs["estimator"].as_str() {
        options.estimator = Some(estimator.to_owned());
    }
    options.ensure_all_finite = match &kwargs["ensure_all_finite"] {
        Value::Null | Value::Bool(true) => Finiteness::Required,
        Value::Bool(false) => Finiteness::NotChecked,
        Value::String(s) if s == "allow-nan" => Finiteness::AllowNan,
        other => panic!("unexpected ensure_all_finite {other}"),
    };
    if let Some(n) = kwargs["ensure_min_samples"].as_u64() {
        options.ensure_min_samples = n as usize;
    }
    if let Some(n) = kwargs["ensure_min_features"].as_u64() {
        options.ensure_min_features = n as usize;
    }
    if let Some(flag) = kwargs["ensure_non_negative"].as_bool() {
        options.ensure_non_negative = flag;
    }
    options
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(
        fixture()["sklearn_version"],
        ferrikit_core::SKLEARN_REFERENCE_VERSION
    );
}

fn run_check_array<F: FromFixture + ferrikit_core::Float>(case: &Value) {
    let x = array::<F>(&case["x"])
        .into_dimensionality::<Ix2>()
        .expect("two dimensions");
    let options = options(&case["kwargs"]);
    let (result, warnings) = capture_warnings(|| check_array(x.view(), &options));
    check_outcome("check_array", case, &result, &warnings);
}

#[test]
fn check_array_matches_python() {
    for case in fixture()["check_array"].as_array().expect("cases") {
        match text(&case["dtype"]) {
            "float64" => run_check_array::<f64>(case),
            "float32" => run_check_array::<f32>(case),
            other => panic!("unexpected dtype {other}"),
        }
    }
}

fn run_assert_all_finite<T: FromFixture>(case: &Value) {
    let x = array::<T>(&case["x"]);
    let kwargs = &case["kwargs"];
    let result = assert_all_finite(
        x.view(),
        kwargs["allow_nan"].as_bool().unwrap_or(false),
        kwargs["estimator_name"].as_str(),
        kwargs["input_name"].as_str().unwrap_or(""),
    );
    check_outcome("assert_all_finite", case, &result, &[]);
}

#[test]
fn assert_all_finite_matches_python() {
    for case in fixture()["assert_all_finite"].as_array().expect("cases") {
        match text(&case["dtype"]) {
            "float64" => run_assert_all_finite::<f64>(case),
            "float32" => run_assert_all_finite::<f32>(case),
            other => panic!("unexpected dtype {other}"),
        }
    }
}

#[test]
fn check_consistent_length_matches_python() {
    for case in fixture()["check_consistent_length"]
        .as_array()
        .expect("cases")
    {
        let lengths: Vec<usize> = case["lengths"]
            .as_array()
            .expect("lengths")
            .iter()
            .map(|n| n.as_u64().expect("length") as usize)
            .collect();
        let result = check_consistent_length(&lengths);
        check_outcome("check_consistent_length", case, &result, &[]);
    }
}

fn run_column_or_1d<T: FromFixture>(case: &Value) {
    let y = array::<T>(&case["y"]);
    let warn_on_column = case["warn"].as_bool().expect("warn");
    let (result, warnings) = capture_warnings(|| column_or_1d(y.view(), warn_on_column));
    check_outcome("column_or_1d", case, &result, &warnings);
    if let Ok(flat) = result {
        let expected = array::<T>(&case["result"]);
        assert_eq!(flat.len(), expected.len());
        assert!(
            flat.iter()
                .zip(expected.iter())
                .all(|(a, b)| same_label(a, b))
        );
    }
}

#[test]
fn column_or_1d_matches_python() {
    for case in fixture()["column_or_1d"].as_array().expect("cases") {
        match text(&case["dtype"]) {
            "int64" => run_column_or_1d::<i64>(case),
            "float64" => run_column_or_1d::<f64>(case),
            other => panic!("unexpected dtype {other}"),
        }
    }
}

fn run_check_x_y<T: FromFixture>(case: &Value) {
    let x = array::<f64>(&case["x"])
        .into_dimensionality::<Ix2>()
        .expect("two dimensions");
    let y = array::<T>(&case["y"]);
    let kwargs = &case["kwargs"];
    let multi_output = kwargs["multi_output"].as_bool().unwrap_or(false);
    let options = options(kwargs);
    let (result, warnings) =
        capture_warnings(|| check_x_y(x.view(), y.view(), multi_output, &options));
    check_outcome("check_x_y", case, &result, &warnings);
}

#[test]
fn check_x_y_matches_python() {
    for case in fixture()["check_x_y"].as_array().expect("cases") {
        match text(&case["y_dtype"]) {
            "int64" => run_check_x_y::<i64>(case),
            "float64" => run_check_x_y::<f64>(case),
            "str" => run_check_x_y::<String>(case),
            other => panic!("unexpected dtype {other}"),
        }
    }
}

fn boundaries(kwargs: &Value) -> IncludeBoundaries {
    match kwargs["include_boundaries"].as_str() {
        None | Some("both") => IncludeBoundaries::Both,
        Some("left") => IncludeBoundaries::Left,
        Some("right") => IncludeBoundaries::Right,
        Some("neither") => IncludeBoundaries::Neither,
        Some(other) => panic!("unexpected include_boundaries {other}"),
    }
}

fn run_check_scalar<S: Scalar, B: Scalar>(
    case: &Value,
    x: S,
    bound: impl Fn(&Value) -> Option<B>,
) -> Result<()> {
    let kwargs = &case["kwargs"];
    check_scalar(
        x,
        text(&case["scalar_name"]),
        bound(&kwargs["min_val"]),
        bound(&kwargs["max_val"]),
        boundaries(kwargs),
    )
}

#[test]
fn check_scalar_matches_python() {
    for case in fixture()["check_scalar"].as_array().expect("cases") {
        let bound_types: Vec<&str> = case["bound_type"]
            .as_object()
            .expect("bound types")
            .values()
            .map(text)
            .collect();
        let int_bounds = bound_types.iter().all(|t| *t == "int");
        let result = match (text(&case["x_type"]), int_bounds) {
            ("float", true) => run_check_scalar(case, float(&case["x"]), Value::as_i64),
            ("float", false) => run_check_scalar(case, float(&case["x"]), Value::as_f64),
            ("int", true) => run_check_scalar(case, case["x"].as_i64().unwrap(), Value::as_i64),
            (other, _) => panic!("unexpected scalar type {other}"),
        };
        check_outcome("check_scalar", case, &result, &[]);
    }
}

#[test]
fn check_symmetric_matches_python() {
    for case in fixture()["check_symmetric"].as_array().expect("cases") {
        let matrix = array::<f64>(&case["array"])
            .into_dimensionality::<Ix2>()
            .expect("two dimensions");
        let kwargs = &case["kwargs"];
        let (result, warnings) = capture_warnings(|| {
            check_symmetric(
                matrix.view(),
                kwargs["tol"].as_f64().unwrap_or(1e-10),
                kwargs["raise_warning"].as_bool().unwrap_or(true),
                kwargs["raise_exception"].as_bool().unwrap_or(false),
            )
        });
        check_outcome("check_symmetric", case, &result, &warnings);
        if let Ok(symmetric) = result {
            let expected = array::<f64>(&case["result"]);
            assert_eq!(symmetric.shape(), expected.shape());
            assert!(
                symmetric
                    .iter()
                    .zip(expected.iter())
                    .all(|(a, b)| same_label(a, b))
            );
        }
    }
}

fn run_type_of_target<T: FromFixture>(case: &Value) {
    let y = array::<T>(&case["y"]);
    let kwargs = &case["kwargs"];
    let (result, warnings) = capture_warnings(|| {
        type_of_target(
            y.view(),
            kwargs["input_name"].as_str().unwrap_or(""),
            kwargs["raise_unknown"].as_bool().unwrap_or(false),
        )
    });
    check_outcome("type_of_target", case, &result, &warnings);
    if let Ok(target_type) = result {
        assert_eq!(
            target_type.as_str(),
            text(&case["result"]),
            "{}",
            case["name"]
        );
    }
    let (multilabel, _) = capture_warnings(|| is_multilabel(y.view()));
    assert_eq!(
        multilabel,
        case["is_multilabel"].as_bool().unwrap(),
        "{}",
        case["name"]
    );
}

fn dispatch(
    case: &Value,
    key: &str,
    int: fn(&Value),
    float64: fn(&Value),
    float32: fn(&Value),
    boolean: fn(&Value),
    string: fn(&Value),
) {
    match text(&case[key]) {
        "int64" => int(case),
        "float64" => float64(case),
        "float32" => float32(case),
        "bool" => boolean(case),
        "str" => string(case),
        other => panic!("unexpected dtype {other}"),
    }
}

#[test]
fn type_of_target_matches_python() {
    for case in fixture()["type_of_target"].as_array().expect("cases") {
        dispatch(
            case,
            "dtype",
            run_type_of_target::<i64>,
            run_type_of_target::<f64>,
            run_type_of_target::<f32>,
            run_type_of_target::<bool>,
            run_type_of_target::<String>,
        );
    }
}

fn run_unique_labels<T: FromFixture>(case: &Value) {
    let ys: Vec<ArrayD<T>> = case["ys"]
        .as_array()
        .expect("ys")
        .iter()
        .map(array::<T>)
        .collect();
    let views: Vec<_> = ys.iter().map(|y| y.view()).collect();
    let (result, warnings) = capture_warnings(|| unique_labels(&views));
    check_outcome("unique_labels", case, &result, &warnings);
    match result {
        Ok(UniqueLabels::Labels(labels)) => {
            let expected = array::<T>(&case["result"]);
            assert_eq!(labels.len(), expected.len(), "{}", case["name"]);
            assert!(
                labels
                    .iter()
                    .zip(expected.iter())
                    .all(|(a, b)| same_label(a, b))
            );
        }
        Ok(UniqueLabels::IndicatorColumns(n)) => {
            let expected = array::<i64>(&case["result"]);
            assert_eq!(
                expected.iter().copied().collect::<Vec<_>>(),
                (0..n as i64).collect::<Vec<_>>()
            );
        }
        Err(Error::InvalidInput { .. }) => {}
        Err(other) => panic!("unexpected error {other}"),
    }
}

#[test]
fn unique_labels_matches_python() {
    for case in fixture()["unique_labels"].as_array().expect("cases") {
        dispatch(
            case,
            "dtype",
            run_unique_labels::<i64>,
            run_unique_labels::<f64>,
            run_unique_labels::<f32>,
            run_unique_labels::<bool>,
            run_unique_labels::<String>,
        );
    }
}
