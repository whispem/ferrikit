//! Default `score` methods of the scikit-learn mixins.

use ferrikit_core::{Float, Label, Predict, Result};
use ndarray::{ArrayView1, ArrayView2, ArrayViewD};

use crate::classification::accuracy_score;
use crate::regression::{MetricValue, Multioutput, r2_score};

/// Accuracy of the predictions of a classifier, as `ClassifierMixin.score`.
pub fn classifier_score<F: Float, T: Label, E: Predict<F, T> + ?Sized>(
    estimator: &E,
    x: ArrayView2<'_, F>,
    y: ArrayViewD<'_, T>,
    sample_weight: Option<ArrayView1<'_, f64>>,
) -> Result<f64> {
    let y_pred = estimator.predict(x)?;
    accuracy_score(y, y_pred.view(), true, sample_weight)
}

/// R^2 of the predictions of a regressor, as `RegressorMixin.score`.
pub fn regressor_score<F: Float, T: Float, E: Predict<F, T> + ?Sized>(
    estimator: &E,
    x: ArrayView2<'_, F>,
    y: ArrayViewD<'_, T>,
    sample_weight: Option<ArrayView1<'_, f64>>,
) -> Result<f64> {
    let y_pred = estimator.predict(x)?;
    let sample_weight = sample_weight.map(|w| w.mapv(T::from_f64));
    let score = r2_score(
        y,
        y_pred.view(),
        sample_weight.as_ref().map(|w| w.view()),
        &Multioutput::UniformAverage,
        true,
    )?;
    Ok(match score {
        MetricValue::Scalar(value) => value,
        MetricValue::PerOutput(_) => unreachable!("uniform_average returns a scalar"),
    })
}
