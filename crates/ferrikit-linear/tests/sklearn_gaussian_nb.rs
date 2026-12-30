//! Differential tests against `sklearn.naive_bayes.GaussianNB` of
//! scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/gaussian_nb.py`.

use ferrikit_core::{
    Estimator, Float, Label, ParamValue, Predict, PredictProba, Result, Score, capture_warnings,
};
use ferrikit_linear::naive_bayes::GaussianNB;
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, Array2, ArrayD, Ix1, Ix2, IxDyn};
use serde_json::Value;

/// The sums are made in the order of NumPy; what is left are the last bits
/// of `exp` and `log`.
const F64_RTOL: f64 = 1e-12;
const F64_ATOL: f64 = 1e-14;
const F32_RTOL: f64 = 1e-6;
const F32_ATOL: f64 = 1e-6;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/gaussian_nb.json")).expect("valid fixture")
}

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

fn matrix<F: Float>(value: &Value) -> Array2<F> {
    float_array(value)
        .into_dimensionality::<Ix2>()
        .unwrap()
        .mapv(F::from_f64)
}

fn params(case: &Value) -> Vec<(String, ParamValue)> {
    case["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            let value = match v {
                Value::Array(items) => {
                    ParamValue::List(items.iter().map(|p| ParamValue::Float(float(p))).collect())
                }
                other => ParamValue::Float(float(other)),
            };
            (k.clone(), value)
        })
        .collect()
}

fn fit<F: Float, T: FixtureLabel>(case: &Value) -> GaussianNB<T> {
    let mut model = GaussianNB::<T>::new();
    let params = params(case);
    let params: Vec<(&str, ParamValue)> = params
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    model.set_params(&params).unwrap();
    for call in case["calls"].as_array().unwrap() {
        let x = matrix::<F>(&call["X"]);
        let y = labels::<T>(&call["y"]);
        let weights = call
            .get("sample_weight")
            .map(|w| float_array(w).into_dimensionality::<Ix1>().unwrap());
        let weights = weights.as_ref().map(|w| w.view());
        if call["method"] == "fit" {
            model.fit_with_sample_weight(x.view(), y.view(), weights)
        } else {
            let classes: Option<Vec<T>> = call
                .get("classes")
                .map(|c| labels::<T>(c).into_iter().collect());
            model.partial_fit(x.view(), y.view(), classes.as_deref(), weights)
        }
        .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
    }
    model
}

fn check<F: Float, G: Float, T: FixtureLabel>(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let (rtol, atol) = if F::DTYPE == "float32" {
        (F32_RTOL, F32_ATOL)
    } else {
        (F64_RTOL, F64_ATOL)
    };
    let (model, warnings) = capture_warnings(|| fit::<F, T>(case));
    let context = |what: &str| format!("{name}: {what}");
    assert_eq!(
        model.classes().unwrap(),
        labels::<T>(&case["classes_"]).as_slice().unwrap(),
        "{name}"
    );
    assert_eq!(model.is_float32().unwrap(), F::DTYPE == "float32", "{name}");
    for (what, actual) in [
        ("theta_", model.theta().unwrap().clone().into_dyn()),
        ("var_", model.var().unwrap().clone().into_dyn()),
        (
            "class_count_",
            Array1::from(model.class_count().unwrap().to_vec()).into_dyn(),
        ),
        (
            "class_prior_",
            Array1::from(model.class_prior().unwrap().to_vec()).into_dyn(),
        ),
    ] {
        assert_allclose(
            actual.view(),
            float_array(&case[what]).view(),
            rtol,
            atol,
            &context(what),
        );
    }
    let epsilon = float(&case["epsilon_"]);
    assert!(
        (model.epsilon().unwrap() - epsilon).abs() <= rtol * epsilon.abs(),
        "{name}: epsilon_"
    );
    assert_eq!(
        model.n_features_in().unwrap() as u64,
        case["n_features_in_"].as_u64().unwrap()
    );
    let x_test = matrix::<G>(&case["X_test"]);
    let (outputs, predict_warnings) = capture_warnings(|| {
        let predicted = Predict::<G, T>::predict(&model, x_test.view()).unwrap();
        let proba = PredictProba::<G>::predict_proba(&model, x_test.view()).unwrap();
        let log_proba = model.predict_log_proba(x_test.view()).unwrap();
        let jll = model.predict_joint_log_proba(x_test.view()).unwrap();
        let y_test = labels::<T>(&case["y_test"]);
        let score = Score::<G, T>::score(&model, x_test.view(), y_test.view(), None).unwrap();
        (predicted, proba, log_proba, jll, score)
    });
    let warnings: Vec<_> = warnings.into_iter().chain(predict_warnings).collect();
    let expected = case["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), expected.len(), "{name}: {warnings:?}");
    for (warning, expected) in warnings.iter().zip(expected) {
        assert_eq!(warning.sklearn_category(), expected["category"], "{name}");
        assert_eq!(warning.to_string(), expected["message"], "{name}");
    }
    let (predicted, proba, log_proba, jll, score) = outputs;
    assert_eq!(predicted, labels::<T>(&case["predict"]), "{name}: predict");
    let (rtol, atol) = if case["predict_proba"]["dtype"] == "float32" {
        (F32_RTOL, F32_ATOL)
    } else {
        (F64_RTOL, F64_ATOL)
    };
    assert_allclose(
        proba.outputs()[0].view().into_dyn(),
        float_array(&case["predict_proba"]).view(),
        rtol,
        atol,
        &context("predict_proba"),
    );
    // Log probabilities of order -100 keep the absolute error of their
    // terms.
    for (what, actual) in [
        ("predict_log_proba", log_proba),
        ("predict_joint_log_proba", jll),
    ] {
        assert_allclose(
            actual.into_dyn().view(),
            float_array(&case[what]).view(),
            rtol,
            atol * 100.0,
            &context(what),
        );
    }
    assert_eq!(score, float(&case["score"]), "{name}: score");
}

#[test]
fn fits_match_scikit_learn() {
    let fixture = fixture();
    let cases = fixture["fit"].as_array().unwrap();
    assert_eq!(cases.len(), 15);
    for case in cases {
        let fit32 = case["calls"][0]["X"]["dtype"] == "float32";
        let test32 = case["X_test"]["dtype"] == "float32";
        match (case["label_kind"].as_str().unwrap(), fit32, test32) {
            ("int", false, false) => check::<f64, f64, i64>(case),
            ("int", true, true) => check::<f32, f32, i64>(case),
            ("int", true, false) => check::<f32, f64, i64>(case),
            ("str", false, false) => check::<f64, f64, String>(case),
            other => panic!("unknown case {other:?}"),
        }
    }
}

/// The errors of the fixture use 10 samples with 3 features and two
/// classes; they depend only on the shapes.
fn error_of(name: &str) -> ferrikit_core::Error {
    let x = Array2::from_shape_fn((10, 3), |(i, j)| {
        ((i * 7 + j * 3) % 11) as f64 - 5.0 + j as f64 * 0.1
    });
    let y = Array1::from_shape_fn(10, |i| (i % 2) as i64).into_dyn();
    let with = |params: &[(&str, ParamValue)]| -> Result<GaussianNB<i64>> {
        let mut model = GaussianNB::new();
        model.set_params(params)?;
        model.fit_with_sample_weight(x.view(), y.view(), None)?;
        Ok(model)
    };
    let priors =
        |values: &[f64]| ParamValue::List(values.iter().map(|v| ParamValue::Float(*v)).collect());
    let narrow = Array2::from_shape_fn((10, 2), |(i, j)| x[[i, j]]);
    let result: Result<()> = match name {
        "inconsistent_samples" => {
            let short = Array1::from_shape_fn(5, |i| (i % 2) as i64).into_dyn();
            GaussianNB::new().fit_with_sample_weight(x.view(), short.view(), None)
        }
        "sample_weight_length" => {
            let weights = Array1::<f64>::ones(4);
            GaussianNB::new().fit_with_sample_weight(x.view(), y.view(), Some(weights.view()))
        }
        "partial_fit_without_classes" => {
            GaussianNB::new().partial_fit(x.view(), y.view(), None, None)
        }
        "priors_length" => with(&[("priors", priors(&[0.5, 0.3, 0.2]))]).map(drop),
        "priors_sum" => with(&[("priors", priors(&[0.6, 0.6]))]).map(drop),
        "priors_negative" => with(&[("priors", priors(&[1.5, -0.5]))]).map(drop),
        "var_smoothing_negative" => with(&[("var_smoothing", ParamValue::Float(-1.0))]).map(drop),
        "two_outputs" => {
            let y2 = Array2::from_shape_fn((10, 2), |(i, _)| (i % 2) as i64).into_dyn();
            GaussianNB::new().fit_with_sample_weight(x.view(), y2.view(), None)
        }
        "not_fitted" => Predict::<f64, i64>::predict(&GaussianNB::new(), x.view()).map(drop),
        "wrong_features" => with(&[])
            .and_then(|model| Predict::<f64, i64>::predict(&model, narrow.view()).map(drop)),
        "partial_fit_wrong_features" => {
            let mut model = GaussianNB::new();
            model
                .partial_fit(x.view(), y.view(), Some(&[0, 1]), None)
                .unwrap();
            model.partial_fit(narrow.view(), y.view(), None, None)
        }
        "nan_features" => {
            let mut x = x.clone();
            x[[2, 1]] = f64::NAN;
            GaussianNB::new().fit_with_sample_weight(x.view(), y.view(), None)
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
    let params = GaussianNB::<i64>::new().get_params(false);
    let actual: Vec<(String, String)> = params
        .iter()
        .map(|(k, v)| (k.clone(), v.to_string()))
        .collect();
    let expected: Vec<(String, String)> = fixture()["params"]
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
    assert_eq!(
        GaussianNB::<i64>::new()
            .priors(Some(vec![0.25, 0.75]))
            .repr(),
        "GaussianNB(priors=[0.25, 0.75])"
    );
}

#[test]
fn errors_that_print_arrays_are_described() {
    let x = Array2::from_shape_fn((6, 2), |(i, j)| (i * 2 + j) as f64 * 0.3);
    let y = Array1::from_shape_fn(6, |i| (i % 2) as i64).into_dyn();
    let mut model = GaussianNB::<i64>::new();
    model
        .partial_fit(x.view(), y.view(), Some(&[0, 1]), None)
        .unwrap();
    let unknown = Array1::from_shape_fn(6, |i| (i % 3) as i64).into_dyn();
    let error = model
        .partial_fit(x.view(), unknown.view(), None, None)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "The target label(s) in y do not exist in the initial classes"
    );
    let error = model
        .partial_fit(x.view(), y.view(), Some(&[0, 1, 2]), None)
        .unwrap_err();
    assert!(
        error.to_string().starts_with("`classes` holds 3 classes"),
        "{error}"
    );
    let continuous = x.column(0).mapv(|v| v + 0.5).into_dyn();
    let error = GaussianNB::<f64>::new()
        .fit_with_sample_weight(x.view(), continuous.view(), None)
        .unwrap_err();
    assert!(
        error.to_string().starts_with("Unknown label type"),
        "{error}"
    );
    let x32 = x.mapv(|v| v as f32);
    let error = model
        .partial_fit(x32.view(), y.view(), None, None)
        .unwrap_err();
    assert!(
        matches!(error, ferrikit_core::Error::Unsupported { .. }),
        "{error:?}"
    );
}
