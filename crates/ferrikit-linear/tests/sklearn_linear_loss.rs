//! Differential tests of the logistic losses against `HalfBinomialLoss` and
//! `HalfMultinomialLoss` of `sklearn._loss.loss` and `LinearModelLoss` of
//! `sklearn.linear_model._linear_loss`, scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/linear_loss.py`.

use ferrikit_core::Float;
use ferrikit_linear::loss::{BaseLoss, HalfBinomialLoss, HalfMultinomialLoss, LinearModelLoss};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, Ix1, Ix2, IxDyn};
use serde_json::Value;

/// Linear model losses differ by the summation order of the matrix
/// products, which BLAS chooses by CPU.
const F64_RTOL: f64 = 1e-13;
const F32_RTOL: f64 = 1e-6;
/// Pointwise losses use the same libm functions in the same order as the
/// Cython code: they agree to a few units in the last place.
const POINTWISE_F64_RTOL: f64 = 2.0 * f64::EPSILON;
const POINTWISE_F32_RTOL: f64 = 2.0 * f32::EPSILON as f64;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/linear_loss.json")).expect("valid fixture")
}

/// Asserts closeness of every value relative to itself.
fn assert_ulps(actual: ArrayD<f64>, expected: &ArrayD<f64>, rtol: f64, context: &str) {
    assert_allclose(actual.view(), expected.view(), rtol, 0.0, context);
}

/// Asserts closeness with an absolute tolerance relative to the largest
/// finite magnitude of the expected values, as the fixture comparison does.
fn assert_close(actual: ArrayD<f64>, expected: &ArrayD<f64>, rtol: f64, context: &str) {
    let scale = expected
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert_allclose(actual.view(), expected.view(), rtol, rtol * scale, context);
}

fn to_f64<F: Float, D: ndarray::Dimension>(array: &ndarray::Array<F, D>) -> ArrayD<f64> {
    array.mapv(Float::as_f64).into_dyn()
}

fn vector<F: Float>(value: &Value) -> Array1<F> {
    float_array(value)
        .into_dimensionality::<Ix1>()
        .expect("vector")
        .mapv(F::from_f64)
}

fn matrix<F: Float>(value: &Value) -> Array2<F> {
    float_array(value)
        .into_dimensionality::<Ix2>()
        .expect("matrix")
        .mapv(F::from_f64)
}

fn check_pointwise<F: Float>(case: &Value, rtol: f64, context: &str) {
    let y = vector::<F>(&case["y_true"]);
    let weights = (!case["sample_weight"].is_null()).then(|| vector::<F>(&case["sample_weight"]));
    let weights = weights.as_ref().map(|w| w.view());
    let expected_loss = float_array(&case["loss"]);
    let expected_pair_loss = float_array(&case["loss_gradient"]["loss"]);
    let expected_gradient = float_array(&case["loss_gradient"]["gradient"]);
    let expected_proba = float_array(&case["predict_proba"]);
    if case["kind"] == "binomial" {
        let raw = vector::<F>(&case["raw_prediction"]);
        let loss = HalfBinomialLoss;
        let values = loss.loss(y.view(), raw.view(), weights).unwrap();
        assert_ulps(
            to_f64(&values),
            &expected_loss,
            rtol,
            &format!("{context}: loss"),
        );
        let (values, gradient) = loss.loss_gradient(y.view(), raw.view(), weights).unwrap();
        assert_ulps(
            to_f64(&values),
            &expected_pair_loss,
            rtol,
            &format!("{context}: loss_gradient loss"),
        );
        assert_ulps(
            to_f64(&gradient),
            &expected_gradient,
            rtol,
            &format!("{context}: gradient"),
        );
        let proba = loss.predict_proba(raw.view());
        assert_ulps(
            to_f64(&proba),
            &expected_proba,
            rtol,
            &format!("{context}: predict_proba"),
        );
    } else {
        let raw = matrix::<F>(&case["raw_prediction"]);
        let loss = HalfMultinomialLoss::new(case["n_classes"].as_u64().unwrap() as usize);
        let values = loss.loss(y.view(), raw.view(), weights).unwrap();
        assert_ulps(
            to_f64(&values),
            &expected_loss,
            rtol,
            &format!("{context}: loss"),
        );
        let (values, gradient) = loss.loss_gradient(y.view(), raw.view(), weights).unwrap();
        assert_ulps(
            to_f64(&values),
            &expected_pair_loss,
            rtol,
            &format!("{context}: loss_gradient loss"),
        );
        assert_ulps(
            to_f64(&gradient),
            &expected_gradient,
            rtol,
            &format!("{context}: gradient"),
        );
        let proba = loss.predict_proba(raw.view());
        assert_ulps(
            to_f64(&proba),
            &expected_proba,
            rtol,
            &format!("{context}: predict_proba"),
        );
    }
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(fixture()["sklearn_version"], "1.9.1");
}

#[test]
fn pointwise_losses_match_sklearn() {
    let fixture = fixture();
    let cases = fixture["pointwise"].as_array().unwrap();
    assert!(cases.len() >= 40);
    for (index, case) in cases.iter().enumerate() {
        let context = format!("pointwise case {index} ({})", case["kind"]);
        if case["y_true"]["dtype"] == "float32" {
            check_pointwise::<f32>(case, POINTWISE_F32_RTOL, &context);
        } else {
            check_pointwise::<f64>(case, POINTWISE_F64_RTOL, &context);
        }
    }
}

fn evaluate<F: Float, C: Float>(
    model: &LinearModelLoss,
    evaluation: &Value,
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    rtol: f64,
    context: &str,
) {
    let x = x.mapv(F::from_f64);
    let y = y.mapv(F::from_f64);
    let weights = weights.map(|w| w.mapv(F::from_f64));
    let weights = weights.as_ref().map(|w| w.view());
    let coef: Vec<C> = float_array(&evaluation["coef"])
        .iter()
        .map(|&c| C::from_f64(c))
        .collect();
    let l2 = float(&evaluation["l2_reg_strength"]);
    let loss = model.loss(&coef, x.view(), y.view(), weights, l2).unwrap();
    let expected = ArrayD::from_elem(IxDyn(&[]), float(&evaluation["loss"]));
    assert_close(
        ArrayD::from_elem(IxDyn(&[]), loss),
        &expected,
        rtol,
        &format!("{context}: loss"),
    );
    let (loss, grad) = model
        .loss_gradient(&coef, x.view(), y.view(), weights, l2)
        .unwrap();
    let expected = ArrayD::from_elem(IxDyn(&[]), float(&evaluation["loss_gradient"]["loss"]));
    assert_close(
        ArrayD::from_elem(IxDyn(&[]), loss),
        &expected,
        rtol,
        &format!("{context}: loss_gradient loss"),
    );
    let expected = float_array(&evaluation["loss_gradient"]["gradient"]);
    let grad: Vec<f64> = grad.iter().map(|g| g.as_f64()).collect();
    let grad = ArrayD::from_shape_vec(IxDyn(&[grad.len()]), grad).unwrap();
    assert_close(grad, &expected, rtol, &format!("{context}: gradient"));
    assert_eq!(
        model.init_zero_coef::<C>(x.ncols()).len() as u64,
        evaluation["init_zero_coef"].as_u64().unwrap(),
        "{context}: init_zero_coef"
    );
}

#[test]
fn linear_model_loss_matches_sklearn() {
    let fixture = fixture();
    let datasets = fixture["linear"].as_array().unwrap();
    let mut evaluated = 0;
    for (index, dataset) in datasets.iter().enumerate() {
        let x = matrix::<f64>(&dataset["x"]);
        let y = vector::<f64>(&dataset["y"]);
        let weights = vector::<f64>(&dataset["sample_weight"]);
        let base_loss = if dataset["kind"] == "binomial" {
            BaseLoss::HalfBinomial(HalfBinomialLoss)
        } else {
            BaseLoss::HalfMultinomial(HalfMultinomialLoss::new(
                dataset["n_classes"].as_u64().unwrap() as usize,
            ))
        };
        for (number, evaluation) in dataset["evaluations"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let model =
                LinearModelLoss::new(base_loss, evaluation["fit_intercept"].as_bool().unwrap());
            let weights = evaluation["weighted"]
                .as_bool()
                .unwrap()
                .then(|| weights.view());
            let context = format!("dataset {index} evaluation {number}");
            let float32_coef = evaluation["coef"]["dtype"] == "float32";
            match (evaluation["dtype"] == "float32", float32_coef) {
                (true, true) => evaluate::<f32, f32>(
                    &model,
                    evaluation,
                    x.view(),
                    y.view(),
                    weights,
                    F32_RTOL,
                    &context,
                ),
                (true, false) => evaluate::<f32, f64>(
                    &model,
                    evaluation,
                    x.view(),
                    y.view(),
                    weights,
                    F32_RTOL,
                    &context,
                ),
                (false, _) => evaluate::<f64, f64>(
                    &model,
                    evaluation,
                    x.view(),
                    y.view(),
                    weights,
                    F64_RTOL,
                    &context,
                ),
            }
            evaluated += 1;
        }
    }
    assert!(evaluated >= 500);
}
