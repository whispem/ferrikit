//! Differential tests against `sklearn.linear_model.ElasticNet` and `Lasso`
//! of scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/elastic_net.py`.

use ferrikit_core::{
    Estimator, FitSupervised, Float, ParamValue, Predict, Result, Score, capture_warnings,
};
use ferrikit_linear::linear_model::{ElasticNet, Lasso};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array2, ArrayD, Ix1, Ix2};
use serde_json::Value;

/// The iterations are the same as in scikit-learn; the sums of BLAS differ
/// in order, which shows in the last bits.
const F64_RTOL: f64 = 1e-9;
const F64_ATOL: f64 = 1e-11;
const F32_RTOL: f64 = 1e-4;
const F32_ATOL: f64 = 1e-4;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/elastic_net.json")).expect("valid fixture")
}

fn param(value: &Value) -> ParamValue {
    match value {
        Value::Null => ParamValue::None,
        Value::Bool(b) => ParamValue::Bool(*b),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        Value::String(s) => ParamValue::Str(s.clone()),
        other => panic!("unexpected parameter {other}"),
    }
}

/// The operations of the test on either estimator.
trait Model: Estimator + FitSupervised<f64, f64> + FitSupervised<f32, f32> + Sized {
    fn build() -> Self;
    fn fit_weighted<F: Float>(
        &mut self,
        x: &Array2<F>,
        y: &ArrayD<F>,
        weights: Option<&ndarray::Array1<f64>>,
    ) -> Result<()>;
    fn coef(&self) -> ArrayD<f64>;
    fn intercept(&self) -> ArrayD<f64>;
    fn n_iter(&self) -> ArrayD<usize>;
    fn dual_gap(&self) -> ArrayD<f64>;
    fn n_features_in(&self) -> usize;
    fn predict_as<F: Float>(&self, x: &Array2<F>) -> ArrayD<F>;
    fn score_as<F: Float>(&self, x: &Array2<F>, y: &ArrayD<F>) -> f64;
}

macro_rules! model {
    ($name:ident) => {
        impl Model for $name {
            fn build() -> Self {
                $name::new()
            }
            fn fit_weighted<F: Float>(
                &mut self,
                x: &Array2<F>,
                y: &ArrayD<F>,
                weights: Option<&ndarray::Array1<f64>>,
            ) -> Result<()> {
                self.fit_with_sample_weight(x.view(), y.view(), weights.map(|w| w.view()))
            }
            fn coef(&self) -> ArrayD<f64> {
                $name::coef(self).unwrap()
            }
            fn intercept(&self) -> ArrayD<f64> {
                $name::intercept(self).unwrap()
            }
            fn n_iter(&self) -> ArrayD<usize> {
                $name::n_iter(self).unwrap()
            }
            fn dual_gap(&self) -> ArrayD<f64> {
                $name::dual_gap(self).unwrap()
            }
            fn n_features_in(&self) -> usize {
                $name::n_features_in(self).unwrap()
            }
            fn predict_as<F: Float>(&self, x: &Array2<F>) -> ArrayD<F> {
                Predict::<F, F>::predict(self, x.view()).unwrap()
            }
            fn score_as<F: Float>(&self, x: &Array2<F>, y: &ArrayD<F>) -> f64 {
                Score::<F, F>::score(self, x.view(), y.view(), None).unwrap()
            }
        }
    };
}

model!(ElasticNet);
model!(Lasso);

fn matrix<F: Float>(value: &Value) -> Array2<F> {
    float_array(value)
        .into_dimensionality::<Ix2>()
        .unwrap()
        .mapv(F::from_f64)
}

fn target<F: Float>(value: &Value) -> ArrayD<F> {
    float_array(value).mapv(F::from_f64)
}

fn check_fit<F: Float, M: Model>(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let float32 = F::DTYPE == "float32";
    let (rtol, atol) = if float32 {
        (F32_RTOL, F32_ATOL)
    } else {
        (F64_RTOL, F64_ATOL)
    };
    let mut model = M::build();
    let params: Vec<(String, ParamValue)> = case["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), param(v)))
        .collect();
    let params: Vec<(&str, ParamValue)> = params
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    model.set_params(&params).unwrap();
    if let Value::Array(warm) = &case["warm_from"] {
        model
            .fit_weighted(&matrix::<F>(&warm[0]), &target::<F>(&warm[1]), None)
            .unwrap();
    }
    let weights = case["sample_weight"].get("data").map(|_| {
        float_array(&case["sample_weight"])
            .into_dimensionality::<Ix1>()
            .unwrap()
    });
    let (result, warnings) = capture_warnings(|| {
        model.fit_weighted(
            &matrix::<F>(&case["X"]),
            &target::<F>(&case["y"]),
            weights.as_ref(),
        )
    });
    result.unwrap_or_else(|e| panic!("{name}: {e}"));
    let expected: Vec<&Value> = case["warnings"].as_array().unwrap().iter().collect();
    assert_eq!(warnings.len(), expected.len(), "{name}: {warnings:?}");
    for (warning, expected) in warnings.iter().zip(expected) {
        assert_eq!(
            warning.sklearn_category(),
            expected["category"].as_str().unwrap(),
            "{name}"
        );
        let message = warning.to_string();
        let expected = expected["message"].as_str().unwrap();
        if float32 {
            assert!(message.starts_with(expected), "{name}: {message}");
        } else {
            assert_eq!(message, expected, "{name}");
        }
    }
    assert_eq!(
        model.n_iter().iter().map(|n| *n as u64).collect::<Vec<_>>(),
        float_array(&case["n_iter_"])
            .iter()
            .map(|n| *n as u64)
            .collect::<Vec<_>>(),
        "{name}: n_iter_"
    );
    assert_eq!(
        model.n_iter().shape(),
        float_array(&case["n_iter_"]).shape(),
        "{name}: n_iter_"
    );
    assert_eq!(
        model.n_features_in() as u64,
        case["n_features_in_"].as_u64().unwrap()
    );
    let context = |what: &str| format!("{name}: {what}");
    assert_allclose(
        model.coef().view(),
        float_array(&case["coef_"]).view(),
        rtol,
        atol,
        &context("coef_"),
    );
    assert_allclose(
        model.intercept().view(),
        float_array(&case["intercept_"]).view(),
        rtol,
        atol,
        &context("intercept_"),
    );
    // The gap is a difference of terms of the size of y @ y / n_samples.
    let y = float_array(&case["y"]);
    let scale = y.iter().map(|v| v * v).sum::<f64>() / y.shape()[0] as f64;
    assert_allclose(
        model.dual_gap().view(),
        float_array(&case["dual_gap_"]).view(),
        rtol,
        atol * scale.max(1.0),
        &context("dual_gap_"),
    );
    let x_test = matrix::<F>(&case["X_test"]);
    let predicted = model.predict_as(&x_test).mapv(Float::as_f64);
    assert_allclose(
        predicted.view(),
        float_array(&case["predict"]).view(),
        rtol,
        atol,
        &context("predict"),
    );
    let score = model.score_as(&x_test, &target::<F>(&case["y_test"]));
    let expected = float(&case["score"]);
    assert!(
        (score - expected).abs() <= atol + rtol * expected.abs(),
        "{name}: score {score} != {expected}"
    );
}

#[test]
fn fits_match_scikit_learn() {
    for case in fixture()["fit"].as_array().unwrap() {
        let float32 = case["X"]["dtype"] == "float32";
        match (case["estimator"].as_str().unwrap(), float32) {
            ("ElasticNet", false) => check_fit::<f64, ElasticNet>(case),
            ("ElasticNet", true) => check_fit::<f32, ElasticNet>(case),
            ("Lasso", false) => check_fit::<f64, Lasso>(case),
            ("Lasso", true) => check_fit::<f32, Lasso>(case),
            other => panic!("unknown case {other:?}"),
        }
    }
}

fn fixture_data() -> (Array2<f64>, ArrayD<f64>) {
    // The errors of the fixture use the first 20 samples of seed 0 with 3
    // features; the test rebuilds data of the same shape.
    let x = Array2::from_shape_fn((20, 3), |(i, j)| {
        ((i * 7 + j * 3) % 11) as f64 - 5.0 + j as f64 * 0.1
    });
    let y = x.column(0).mapv(|v| v * 2.0 + 1.0).into_dyn();
    (x, y)
}

fn error_of(name: &str) -> ferrikit_core::Error {
    let (x, y) = fixture_data();
    let fit = |model: &mut dyn FnMut() -> Result<()>| model();
    let elastic = |params: &[(&str, ParamValue)]| {
        let mut model = ElasticNet::new();
        model.set_params(params)?;
        model.fit(x.view(), y.view())
    };
    let result: Result<()> = match name {
        "alpha_negative" => elastic(&[("alpha", ParamValue::Float(-1.0))]),
        "l1_ratio_above_one" => elastic(&[("l1_ratio", ParamValue::Float(1.5))]),
        "max_iter_zero" => elastic(&[("max_iter", ParamValue::Int(0))]),
        "tol_negative" => elastic(&[("tol", ParamValue::Float(-1.0))]),
        "max_iter_none" => elastic(&[("max_iter", ParamValue::None)]),
        "precompute_string" => elastic(&[("precompute", ParamValue::Str("auto".into()))]),
        "lasso_alpha_negative" => fit(&mut || {
            let mut model = Lasso::new();
            model.set_params(&[("alpha", ParamValue::Float(-0.5))])?;
            model.fit(x.view(), y.view())
        }),
        "nan_features" => {
            let mut x = x.clone();
            x[[0, 0]] = f64::NAN;
            ElasticNet::new().fit(x.view(), y.view())
        }
        "inconsistent_samples" => {
            let y: ArrayD<f64> = ndarray::Array1::from_iter(y.iter().take(5).copied()).into_dyn();
            ElasticNet::new().fit(x.view(), y.view())
        }
        "not_fitted" => Predict::<f64, f64>::predict(&ElasticNet::new(), x.view()).map(drop),
        "wrong_features" => {
            let mut model = ElasticNet::new();
            model.fit(x.view(), y.view()).unwrap();
            let x = Array2::from_shape_fn((x.nrows(), 2), |(i, j)| x[[i, j]]);
            Predict::<f64, f64>::predict(&model, x.view()).map(drop)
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
            "ElasticNet" => ElasticNet::new().get_params(false),
            _ => Lasso::new().get_params(false),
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
fn selection_and_precompute_are_checked() {
    let mut model = ElasticNet::new();
    let error = model
        .set_params(&[("selection", ParamValue::Str("sometimes".into()))])
        .unwrap_err();
    // scikit-learn prints the options of a set, whose order varies.
    assert_eq!(
        error.to_string(),
        "The 'selection' parameter of ElasticNet must be a str among {'cyclic', 'random'}. Got \
         'sometimes' instead."
    );
    let (x, y) = fixture_data();
    let mut model = Lasso::new();
    model
        .set_params(&[("precompute", ParamValue::Bool(true))])
        .unwrap();
    let error = model.fit(x.view(), y.view()).unwrap_err();
    assert!(
        matches!(error, ferrikit_core::Error::Unsupported { .. }),
        "{error:?}"
    );
    assert_eq!(Lasso::new().repr(), "Lasso()");
    assert_eq!(ElasticNet::new().alpha(0.5).repr(), "ElasticNet(alpha=0.5)");
}
