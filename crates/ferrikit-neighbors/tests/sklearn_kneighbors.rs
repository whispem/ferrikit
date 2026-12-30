//! Differential tests against `sklearn.neighbors.KNeighborsClassifier` and
//! `KNeighborsRegressor` of scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/kneighbors.py`.

use ferrikit_core::{
    Estimator, Fit, FitSupervised, Float, Label, ParamValue, Predict, PredictProba, Result, Score,
    Warning, capture_warnings,
};
use ferrikit_neighbors::neighbors::{
    Algorithm, KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors, RadiusNeighbors,
};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array2, ArrayD, ArrayView2, Ix2, IxDyn};
use serde_json::Value;

/// Brute force Euclidean distances of scikit-learn go through BLAS, whose
/// sums are ordered differently.
const RTOL: f64 = 1e-9;
const ATOL: f64 = 1e-12;
const F32_RTOL: f64 = 1e-6;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/kneighbors.json")).expect("valid fixture")
}

fn param(key: &str, value: &Value) -> ParamValue {
    match value {
        Value::Null => ParamValue::None,
        Value::Bool(b) => ParamValue::Bool(*b),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        Value::String(s) if key == "p" && s == "inf" => ParamValue::Float(f64::INFINITY),
        Value::String(s) => ParamValue::Str(s.clone()),
        Value::Object(items) => ParamValue::Dict(
            items
                .iter()
                .map(|(k, v)| (ParamValue::Str(k.clone()), param(k, v)))
                .collect(),
        ),
        other => panic!("unexpected parameter {other}"),
    }
}

fn set_params(model: &mut dyn Estimator, case: &Value) {
    let params: Vec<(String, ParamValue)> = case["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), param(k, v)))
        .collect();
    let params: Vec<(&str, ParamValue)> = params
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    model.set_params(&params).unwrap();
}

fn matrix<F: Float>(value: &Value) -> Array2<F> {
    float_array(value)
        .into_dimensionality::<Ix2>()
        .unwrap()
        .mapv(F::from_f64)
}

fn indices(value: &Value) -> Array2<usize> {
    float_array(value)
        .into_dimensionality::<Ix2>()
        .unwrap()
        .mapv(|i| i as usize)
}

fn check_warnings(name: &str, warnings: &[Warning], case: &Value) {
    let expected = case["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), expected.len(), "{name}: {warnings:?}");
    for (warning, expected) in warnings.iter().zip(expected) {
        assert_eq!(warning.sklearn_category(), expected["category"], "{name}");
        assert_eq!(warning.to_string(), expected["message"], "{name}");
    }
}

/// Compares neighbors. Samples at equal distances may come in another
/// order, so indices are compared as sets within each run of equal
/// expected distances. In the cases with duplicated samples, a tie can also
/// straddle the last neighbor, and which of the tied samples is kept
/// depends on the tree; the last run is then checked by its distances only.
fn check_neighbors(
    name: &str,
    what: &str,
    (distances, found): (Array2<f64>, Array2<usize>),
    expected_distances: &Value,
    expected_indices: &Value,
    rtol: f64,
) {
    let expected_distances = float_array(expected_distances)
        .into_dimensionality::<Ix2>()
        .unwrap();
    let expected_indices = indices(expected_indices);
    assert_allclose(
        distances.view().into_dyn(),
        expected_distances.view().into_dyn(),
        rtol,
        ATOL,
        &format!("{name}: {what} distances"),
    );
    assert_eq!(found.dim(), expected_indices.dim(), "{name}: {what}");
    for q in 0..found.nrows() {
        let row = expected_distances.row(q);
        let mut start = 0;
        while start < row.len() {
            let end = (start..row.len())
                .find(|&j| row[j] != row[start])
                .unwrap_or(row.len());
            if end == row.len() && name.contains("duplicates") {
                break;
            }
            let mut a: Vec<usize> = (start..end).map(|j| found[[q, j]]).collect();
            let mut b: Vec<usize> = (start..end).map(|j| expected_indices[[q, j]]).collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "{name}: {what} indices of query {q}");
            start = end;
        }
    }
}

/// Neighbors found with two neighbors, without distances: the first two of
/// the full search, as a set when the second and third are tied.
fn check_two_neighbors(name: &str, found: Array2<usize>, case: &Value) {
    let expected = indices(&case["kneighbors_2_index"]);
    let distances = float_array(&case["kneighbors_distance"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    assert_eq!(found.dim(), expected.dim(), "{name}: two neighbors");
    for q in 0..found.nrows() {
        if distances.ncols() > 2 && distances[[q, 1]] == distances[[q, 2]] {
            continue;
        }
        let mut a = found.row(q).to_vec();
        let mut b = expected.row(q).to_vec();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "{name}: two neighbors of query {q}");
    }
}

fn check_effective_metric(
    name: &str,
    case: &Value,
    metric: &str,
    params: &[(String, ParamValue)],
    fit_method: &str,
    n_samples_fit: usize,
) {
    assert_eq!(metric, case["effective_metric_"], "{name}");
    let expected = case["effective_metric_params_"].as_object().unwrap();
    assert_eq!(params.len(), expected.len(), "{name}: {params:?}");
    for (key, value) in params {
        let expected = &expected[key];
        match value {
            ParamValue::None => assert!(expected.is_null(), "{name}: {key}"),
            other => {
                let actual = match other {
                    ParamValue::Int(v) => *v as f64,
                    ParamValue::Float(v) => *v,
                    other => panic!("{name}: {other}"),
                };
                assert_eq!(actual, float(expected), "{name}: {key}");
            }
        }
    }
    assert_eq!(fit_method, case["fit_method"], "{name}");
    assert_eq!(
        n_samples_fit as u64,
        case["n_samples_fit_"].as_u64().unwrap()
    );
}

/// Labels of the fixture.
trait FixtureLabel: Label + PartialEq + Sized {
    fn parse(value: &Value) -> Self;
}

impl FixtureLabel for i64 {
    fn parse(value: &Value) -> Self {
        value.as_i64().unwrap()
    }
}

impl FixtureLabel for String {
    fn parse(value: &Value) -> Self {
        value.as_str().unwrap().to_owned()
    }
}

fn labels<T: FixtureLabel>(value: &Value) -> ArrayD<T> {
    let shape: Vec<usize> = value["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap() as usize)
        .collect();
    let data: Vec<T> = value["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(T::parse)
        .collect();
    ArrayD::from_shape_vec(IxDyn(&shape), data).unwrap()
}

fn check_classifier<F: Float, T: FixtureLabel>(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let rtol = if F::DTYPE == "float32" {
        F32_RTOL
    } else {
        RTOL
    };
    let mut model = KNeighborsClassifier::<T>::new();
    set_params(&mut model, case);
    let x = matrix::<F>(&case["X"]);
    let x_test = matrix::<F>(&case["X_test"]);
    let y = labels::<T>(&case["y"]);
    let (result, warnings) =
        capture_warnings(|| FitSupervised::<F, T>::fit(&mut model, x.view(), y.view()));
    result.unwrap_or_else(|e| panic!("{name}: {e}"));
    check_warnings(name, &warnings, case);
    check_effective_metric(
        name,
        case,
        model.effective_metric().unwrap(),
        model.effective_metric_params().unwrap(),
        model.fit_method().unwrap().as_str(),
        model.n_samples_fit().unwrap(),
    );
    let classes = model.classes().unwrap();
    let expected_classes: Vec<Vec<T>> = match &case["classes_"] {
        Value::Array(outputs) => outputs
            .iter()
            .map(|c| labels::<T>(c).into_iter().collect())
            .collect(),
        single => vec![labels::<T>(single).into_iter().collect()],
    };
    assert_eq!(classes, expected_classes.as_slice(), "{name}: classes_");
    assert_eq!(model.outputs_2d().unwrap(), case["outputs_2d_"], "{name}");

    check_neighbors(
        name,
        "kneighbors",
        model.kneighbors(Some(x_test.view()), None).unwrap(),
        &case["kneighbors_distance"],
        &case["kneighbors_index"],
        rtol,
    );
    check_neighbors(
        name,
        "train kneighbors",
        model.kneighbors(None::<ArrayView2<'_, F>>, None).unwrap(),
        &case["train_distance"],
        &case["train_index"],
        rtol,
    );
    check_two_neighbors(
        name,
        model.kneighbors(Some(x_test.view()), Some(2)).unwrap().1,
        case,
    );
    let predicted = Predict::<F, T>::predict(&model, x_test.view()).unwrap();
    assert_eq!(predicted, labels::<T>(&case["predict"]), "{name}: predict");
    assert_eq!(
        model.predict_indexed().unwrap(),
        labels::<T>(&case["predict_indexed"]),
        "{name}: predict(None)"
    );
    for (key, probabilities) in [
        (
            "predict_proba",
            PredictProba::<F>::predict_proba(&model, x_test.view()).unwrap(),
        ),
        (
            "predict_proba_indexed",
            model.predict_proba_indexed().unwrap(),
        ),
    ] {
        let expected: Vec<&Value> = match &case[key] {
            Value::Array(outputs) => outputs.iter().collect(),
            single => vec![single],
        };
        let outputs = probabilities.outputs();
        assert_eq!(outputs.len(), expected.len(), "{name}");
        for (actual, expected) in outputs.iter().zip(expected) {
            assert_allclose(
                actual.view().into_dyn(),
                float_array(expected).view(),
                1e-12,
                1e-15,
                &format!("{name}: {key}"),
            );
        }
    }
    if !case["score"].is_null() {
        let y_test = labels::<T>(&case["y_test"]);
        let score = Score::<F, T>::score(&model, x_test.view(), y_test.view(), None).unwrap();
        assert_eq!(score, float(&case["score"]), "{name}: score");
    }
}

fn check_regressor<F: Float>(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let rtol = if F::DTYPE == "float32" {
        F32_RTOL
    } else {
        RTOL
    };
    let mut model = KNeighborsRegressor::new();
    set_params(&mut model, case);
    let x = matrix::<F>(&case["X"]);
    let x_test = matrix::<F>(&case["X_test"]);
    let y = float_array(&case["y"]).mapv(F::from_f64);
    let (result, warnings) =
        capture_warnings(|| FitSupervised::<F, F>::fit(&mut model, x.view(), y.view()));
    result.unwrap_or_else(|e| panic!("{name}: {e}"));
    check_warnings(name, &warnings, case);
    check_effective_metric(
        name,
        case,
        model.effective_metric().unwrap(),
        model.effective_metric_params().unwrap(),
        model.fit_method().unwrap().as_str(),
        model.n_samples_fit().unwrap(),
    );
    check_neighbors(
        name,
        "kneighbors",
        model.kneighbors(Some(x_test.view()), None).unwrap(),
        &case["kneighbors_distance"],
        &case["kneighbors_index"],
        rtol,
    );
    check_neighbors(
        name,
        "train kneighbors",
        model.kneighbors(None::<ArrayView2<'_, F>>, None).unwrap(),
        &case["train_distance"],
        &case["train_index"],
        rtol,
    );
    check_two_neighbors(
        name,
        model.kneighbors(Some(x_test.view()), Some(2)).unwrap().1,
        case,
    );
    assert_eq!(case["predict"]["dtype"], F::DTYPE, "{name}");
    let predicted = Predict::<F, F>::predict(&model, x_test.view()).unwrap();
    let ptol = if F::DTYPE == "float32" { 1e-6 } else { 1e-12 };
    assert_allclose(
        predicted.mapv(Float::as_f64).view(),
        float_array(&case["predict"]).view(),
        ptol,
        1e-12,
        &format!("{name}: predict"),
    );
    assert_allclose(
        model
            .predict_indexed::<F>()
            .unwrap()
            .mapv(Float::as_f64)
            .view(),
        float_array(&case["predict_indexed"]).view(),
        ptol,
        1e-12,
        &format!("{name}: predict(None)"),
    );
    let y_test = float_array(&case["y_test"]).mapv(F::from_f64);
    let score = Score::<F, F>::score(&model, x_test.view(), y_test.view(), None).unwrap();
    let expected = float(&case["score"]);
    assert!(
        (score - expected).abs() <= ptol * expected.abs().max(1.0),
        "{name}: score {score} != {expected}"
    );
}

#[test]
fn fits_match_scikit_learn() {
    let fixture = fixture();
    let cases = fixture["fit"].as_array().unwrap();
    assert_eq!(cases.len(), 26);
    for case in cases {
        let float32 = case["X"]["dtype"] == "float32";
        match (
            case["estimator"].as_str().unwrap(),
            case["label_kind"].as_str().unwrap(),
            float32,
        ) {
            ("KNeighborsClassifier", "int", false) => check_classifier::<f64, i64>(case),
            ("KNeighborsClassifier", "int", true) => check_classifier::<f32, i64>(case),
            ("KNeighborsClassifier", "str", false) => check_classifier::<f64, String>(case),
            ("KNeighborsRegressor", _, false) => check_regressor::<f64>(case),
            ("KNeighborsRegressor", _, true) => check_regressor::<f32>(case),
            other => panic!("unknown case {other:?}"),
        }
    }
}

/// The errors of the fixture use 12 samples with 3 features; they depend
/// only on the shapes, so the test builds data of the same shapes.
fn error_of(name: &str) -> ferrikit_core::Error {
    let x = Array2::from_shape_fn((12, 3), |(i, j)| {
        ((i * 7 + j * 3) % 11) as f64 - 5.0 + j as f64 * 0.1
    });
    let y = ndarray::Array1::from_shape_fn(12, |i| (i % 3) as i64).into_dyn();
    let targets = x.column(1).mapv(|v| v + 0.37).into_dyn();
    let classifier = |params: &[(&str, ParamValue)]| -> Result<KNeighborsClassifier<i64>> {
        let mut model = KNeighborsClassifier::new();
        model.set_params(params)?;
        FitSupervised::<f64, i64>::fit(&mut model, x.view(), y.view())?;
        Ok(model)
    };
    let regressor = |params: &[(&str, ParamValue)]| -> Result<KNeighborsRegressor> {
        let mut model = KNeighborsRegressor::new();
        model.set_params(params)?;
        FitSupervised::<f64, f64>::fit(&mut model, x.view(), targets.view())?;
        Ok(model)
    };
    let predict = |model: KNeighborsClassifier<i64>, x: ArrayView2<'_, f64>| {
        Predict::<f64, i64>::predict(&model, x).map(drop)
    };
    let result: Result<()> =
        match name {
            "n_neighbors_zero" => classifier(&[("n_neighbors", ParamValue::Int(0))]).map(drop),
            "leaf_size_zero" => classifier(&[("leaf_size", ParamValue::Int(0))]).map(drop),
            "p_zero" => classifier(&[("p", ParamValue::Int(0))]).map(drop),
            "p_negative" => regressor(&[("p", ParamValue::Float(-1.0))]).map(drop),
            "p_below_one_kd_tree" => classifier(&[
                ("p", ParamValue::Float(0.5)),
                ("algorithm", ParamValue::from("kd_tree")),
            ])
            .map(drop),
            "too_many_neighbors" => classifier(&[("n_neighbors", ParamValue::Int(13))])
                .and_then(|model| predict(model, x.view())),
            "too_many_train_neighbors" => classifier(&[("n_neighbors", ParamValue::Int(12))])
                .and_then(|model| {
                    model
                        .kneighbors(None::<ArrayView2<'_, f64>>, None)
                        .map(drop)
                }),
            "kneighbors_zero" => classifier(&[])
                .and_then(|model| model.kneighbors(Some(x.view()), Some(0)).map(drop)),
            "wrong_features" => {
                let narrow = Array2::from_shape_fn((x.nrows(), 2), |(i, j)| x[[i, j]]);
                classifier(&[]).and_then(|model| predict(model, narrow.view()))
            }
            "not_fitted" => predict(KNeighborsClassifier::new(), x.view()),
            "continuous_labels" => {
                let mut model = KNeighborsClassifier::<f64>::new();
                FitSupervised::<f64, f64>::fit(&mut model, x.view(), targets.view())
            }
            "nan_features" => {
                let mut x = x.clone();
                x[[0, 1]] = f64::NAN;
                FitSupervised::<f64, i64>::fit(&mut KNeighborsClassifier::new(), x.view(), y.view())
            }
            "p_none" => classifier(&[("p", ParamValue::None)]).map(drop),
            "n_neighbors_none_predict" => classifier(&[("n_neighbors", ParamValue::None)])
                .and_then(|model| predict(model, x.view())),
            "n_neighbors_none_train" => {
                classifier(&[("n_neighbors", ParamValue::None)]).and_then(|model| {
                    model
                        .kneighbors(None::<ArrayView2<'_, f64>>, None)
                        .map(drop)
                })
            }
            "metric_not_kd_tree" => classifier(&[
                ("metric", ParamValue::from("cosine")),
                ("algorithm", ParamValue::from("kd_tree")),
            ])
            .map(drop),
            "metric_not_brute" => regressor(&[
                ("metric", ParamValue::from("infinity")),
                ("algorithm", ParamValue::from("brute")),
            ])
            .map(drop),
            "n_jobs_float" => classifier(&[("n_jobs", ParamValue::Float(1.5))]).map(drop),
            "radius_negative" => {
                let mut model = NearestNeighbors::new();
                model
                    .set_params(&[("radius", ParamValue::Float(-1.0))])
                    .unwrap();
                Fit::<f64>::fit(&mut model, x.view())
            }
            "radius_query_negative" => {
                let mut model = NearestNeighbors::new().algorithm(Algorithm::Brute);
                Fit::<f64>::fit(&mut model, x.view()).unwrap();
                model
                    .radius_neighbors(Some(x.view()), Some(-2.0), false)
                    .map(drop)
            }
            "radius_none_brute" => {
                let mut model = NearestNeighbors::new().algorithm(Algorithm::Brute);
                model.set_params(&[("radius", ParamValue::None)]).unwrap();
                Fit::<f64>::fit(&mut model, x.view()).unwrap();
                model
                    .radius_neighbors(Some(x.view()), None, false)
                    .map(drop)
            }
            "nearest_wrong_features" => {
                let mut model = NearestNeighbors::new();
                Fit::<f64>::fit(&mut model, x.view()).unwrap();
                let narrow = Array2::from_shape_fn((x.nrows(), 2), |(i, j)| x[[i, j]]);
                model
                    .radius_neighbors(Some(narrow.view()), None, false)
                    .map(drop)
            }
            "nearest_not_fitted" => NearestNeighbors::new()
                .kneighbors(Some(x.view()), None)
                .map(drop),
            "no_samples" => {
                let empty = Array2::<f64>::zeros((0, 3));
                let none = ArrayD::<f64>::zeros(IxDyn(&[0]));
                FitSupervised::<f64, f64>::fit(
                    &mut KNeighborsRegressor::new(),
                    empty.view(),
                    none.view(),
                )
            }
            other => panic!("no counterpart for {other}"),
        };
    result.expect_err(name)
}

#[test]
fn errors_match_scikit_learn() {
    for case in fixture()["errors"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let error = error_of(name);
        let expected = &case["error"];
        assert_eq!(
            error.to_string(),
            expected["message"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            error.sklearn_exception(),
            expected["type"].as_str(),
            "{name}: {error:?}"
        );
    }
}

#[test]
fn parameters_match_scikit_learn() {
    for case in fixture()["params"].as_array().unwrap() {
        let params = match case["estimator"].as_str().unwrap() {
            "KNeighborsClassifier" => KNeighborsClassifier::<i64>::new().get_params(false),
            "KNeighborsRegressor" => KNeighborsRegressor::new().get_params(false),
            _ => NearestNeighbors::new().get_params(false),
        };
        let actual: Vec<(String, String)> = params
            .iter()
            .map(|(k, v)| (k.clone(), v.to_string()))
            .collect();
        let expected: Vec<(String, String)> = case["params"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                (
                    p[0].as_str().unwrap().to_owned(),
                    p[1].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn invalid_names_are_rejected_with_sorted_options() {
    let mut model = KNeighborsClassifier::<i64>::new();
    // scikit-learn prints the options of a set, whose order varies.
    let error = model
        .set_params(&[("weights", ParamValue::from("bogus"))])
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "The 'weights' parameter of KNeighborsClassifier must be a str among {'distance', \
         'uniform'}, a callable or None. Got 'bogus' instead."
    );
    let error = model
        .set_params(&[("algorithm", ParamValue::None)])
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "The 'algorithm' parameter of KNeighborsClassifier must be a str among {'auto', \
         'ball_tree', 'brute', 'kd_tree'}. Got None instead."
    );
    let error = model
        .set_params(&[("metric", ParamValue::from("bogus"))])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("The 'metric' parameter of KNeighborsClassifier must be a str among {'braycurtis', 'canberra',"),
        "{error}"
    );
}

#[test]
fn metrics_without_a_port_are_unsupported() {
    let x = Array2::from_shape_fn((6, 2), |(i, j)| (i * 2 + j) as f64);
    let y = ndarray::Array1::from_shape_fn(6, |i| (i % 2) as i64).into_dyn();
    for metric in ["cosine", "precomputed", "p"] {
        let mut model = KNeighborsClassifier::<i64>::new();
        model
            .set_params(&[("metric", ParamValue::from(metric))])
            .unwrap();
        let error = FitSupervised::<f64, i64>::fit(&mut model, x.view(), y.view()).unwrap_err();
        assert!(
            matches!(error, ferrikit_core::Error::Unsupported { .. }),
            "{metric}: {error:?}"
        );
    }
}

#[test]
fn class_mode_votes_match_scikit_learn() {
    for case in fixture()["class_mode"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut model = KNeighborsClassifier::<i64>::new();
        set_params(&mut model, case);
        let x = matrix::<f64>(&case["X"]);
        let x_test = matrix::<f64>(&case["X_test"]);
        let y = labels::<i64>(&case["y"]);
        let (result, _) =
            capture_warnings(|| FitSupervised::<f64, i64>::fit(&mut model, x.view(), y.view()));
        result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let predicted = Predict::<f64, i64>::predict(&model, x_test.view()).unwrap();
        assert_eq!(predicted, labels::<i64>(&case["predict"]), "{name}");
        let probabilities = PredictProba::<f64>::predict_proba(&model, x_test.view()).unwrap();
        assert_allclose(
            probabilities.outputs()[0].view().into_dyn(),
            float_array(&case["predict_proba"]).view(),
            1e-12,
            1e-15,
            name,
        );
    }
}

/// Compares neighbors within a radius: in order when sorted, as sets
/// otherwise, since the order of scikit-learn depends on the tree.
fn check_radius(
    name: &str,
    what: &str,
    found: &RadiusNeighbors,
    distances: &Value,
    indices: &Value,
    sorted: bool,
) {
    let expected_distances = distances.as_array().unwrap();
    let expected_indices = indices.as_array().unwrap();
    assert_eq!(
        found.indices.len(),
        expected_indices.len(),
        "{name}: {what}"
    );
    for (q, (row, expected)) in found.indices.iter().zip(expected_indices).enumerate() {
        let expected: Vec<usize> = float_array(expected).iter().map(|i| *i as usize).collect();
        let expected_distance = float_array(&expected_distances[q]);
        let mut pairs: Vec<(usize, f64)> = row
            .iter()
            .copied()
            .zip(found.distances[q].iter().copied())
            .collect();
        let mut expected_pairs: Vec<(usize, f64)> = expected
            .iter()
            .copied()
            .zip(expected_distance.iter().copied())
            .collect();
        if !sorted {
            pairs.sort_by_key(|p| p.0);
            expected_pairs.sort_by_key(|p| p.0);
        }
        let indices: Vec<usize> = pairs.iter().map(|p| p.0).collect();
        let expected_indices: Vec<usize> = expected_pairs.iter().map(|p| p.0).collect();
        assert_eq!(indices, expected_indices, "{name}: {what} of query {q}");
        for ((_, d), (_, e)) in pairs.iter().zip(&expected_pairs) {
            assert!(
                (d - e).abs() <= ATOL + RTOL * e.abs(),
                "{name}: {what} of query {q}: {d} != {e}"
            );
        }
    }
}

fn check_nearest<F: Float>(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let rtol = if F::DTYPE == "float32" {
        F32_RTOL
    } else {
        RTOL
    };
    let mut model = NearestNeighbors::new();
    set_params(&mut model, case);
    let x = matrix::<F>(&case["X"]);
    let x_test = matrix::<F>(&case["X_test"]);
    let (result, warnings) = capture_warnings(|| Fit::<F>::fit(&mut model, x.view()));
    result.unwrap_or_else(|e| panic!("{name}: {e}"));
    check_warnings(name, &warnings, case);
    check_effective_metric(
        name,
        case,
        model.effective_metric().unwrap(),
        model.effective_metric_params().unwrap(),
        model.fit_method().unwrap().as_str(),
        model.n_samples_fit().unwrap(),
    );
    check_neighbors(
        name,
        "kneighbors",
        model.kneighbors(Some(x_test.view()), None).unwrap(),
        &case["kneighbors_distance"],
        &case["kneighbors_index"],
        rtol,
    );
    check_neighbors(
        name,
        "train kneighbors",
        model.kneighbors(None::<ArrayView2<'_, F>>, None).unwrap(),
        &case["train_distance"],
        &case["train_index"],
        rtol,
    );
    let found = model
        .radius_neighbors(Some(x_test.view()), None, false)
        .unwrap();
    check_radius(
        name,
        "radius_neighbors",
        &found,
        &case["radius_distance"],
        &case["radius_index"],
        false,
    );
    let found = model
        .radius_neighbors(Some(x_test.view()), None, true)
        .unwrap();
    check_radius(
        name,
        "sorted radius_neighbors",
        &found,
        &case["sorted_radius_distance"],
        &case["sorted_radius_index"],
        true,
    );
    let radius = float(&case["radius"]);
    let found = model
        .radius_neighbors(None::<ArrayView2<'_, F>>, Some(radius), true)
        .unwrap();
    check_radius(
        name,
        "train radius_neighbors",
        &found,
        &case["train_radius_distance"],
        &case["train_radius_index"],
        true,
    );
}

#[test]
fn nearest_neighbors_match_scikit_learn() {
    let fixture = fixture();
    let cases = fixture["nearest"].as_array().unwrap();
    assert_eq!(cases.len(), 9);
    for case in cases {
        if case["X"]["dtype"] == "float32" {
            check_nearest::<f32>(case);
        } else {
            check_nearest::<f64>(case);
        }
    }
}
