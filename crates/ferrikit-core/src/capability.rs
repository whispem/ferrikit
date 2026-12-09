//! Capability traits of estimators.
//!
//! scikit-learn estimators expose methods such as `fit`, `transform` or
//! `predict` depending on their kind. In ferrikit each of these methods is a
//! trait, generic over the float type of the features. The traits are object
//! safe so that meta-estimators can hold them as trait objects.
//!
//! [`Fit`] covers estimators that learn from the features only, such as
//! transformers; `y` is not taken because scikit-learn ignores it for them.
//! Estimators that learn from a target implement [`FitSupervised`].
//!
//! Targets are arrays of any dimension: one dimension for a single output and
//! two dimensions for several outputs, as in scikit-learn. Predictions follow
//! the same convention.

use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD};

use crate::data::{Float, Label};
use crate::error::Result;
use crate::estimator::Estimator;

/// Learns from features only, as `fit(X, y=None)` of an unsupervised
/// estimator.
pub trait Fit<F: Float>: Estimator {
    /// Fits the estimator, replacing any previous fitted state.
    fn fit(&mut self, x: ArrayView2<'_, F>) -> Result<()>;
}

/// Updates the fitted state with a new batch, as `partial_fit`.
pub trait PartialFit<F: Float>: Estimator {
    /// Fits on one batch, keeping what was learned from previous batches.
    fn partial_fit(&mut self, x: ArrayView2<'_, F>) -> Result<()>;
}

/// Transforms features, as `transform`.
pub trait Transform<F: Float>: Estimator {
    /// Returns the transformed features.
    fn transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>>;
}

/// Reverts a transformation, as `inverse_transform`.
pub trait InverseTransform<F: Float>: Estimator {
    /// Returns the features in the original space.
    fn inverse_transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>>;
}

/// Fits and transforms in one call, as `TransformerMixin.fit_transform`.
///
/// Implemented for every type that implements [`Fit`] and [`Transform`].
pub trait FitTransform<F: Float>: Fit<F> + Transform<F> {
    /// Fits on `x`, then transforms `x`.
    fn fit_transform(&mut self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        self.fit(x)?;
        self.transform(x)
    }
}

impl<F: Float, T: Fit<F> + Transform<F> + ?Sized> FitTransform<F> for T {}

/// Names of the output features, as `get_feature_names_out`.
pub trait FeatureNamesOut: Estimator {
    /// Returns the output feature names. `input_features` overrides the
    /// names of the input features.
    fn get_feature_names_out(&self, input_features: Option<&[String]>) -> Result<Vec<String>>;
}

/// Learns from features and a target, as `fit(X, y)` of a supervised
/// estimator.
pub trait FitSupervised<F: Float, T: Label>: Estimator {
    /// Fits the estimator, replacing any previous fitted state.
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()>;
}

/// Predicts targets, as `predict`.
pub trait Predict<F: Float, T: Label>: Estimator {
    /// Returns one prediction per sample: shape `(n_samples,)` for a single
    /// output and `(n_samples, n_outputs)` otherwise.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>>;
}

/// Scores predictions against a target, as `score`.
pub trait Score<F: Float, T: Label>: Estimator {
    /// Returns the score of the estimator on `x` and `y`: R^2 for regressors
    /// and accuracy for classifiers, as the scikit-learn mixins define it.
    fn score(
        &self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<f64>;
}

/// Class probabilities, as returned by `predict_proba`.
#[derive(Debug, Clone, PartialEq)]
pub enum Probabilities {
    /// One matrix of shape `(n_samples, n_classes)` for a single output.
    Single(Array2<f64>),
    /// One matrix per output, as the list returned by scikit-learn for
    /// multi-output classifiers.
    PerOutput(Vec<Array2<f64>>),
}

impl Probabilities {
    /// The matrices, one per output.
    pub fn outputs(&self) -> Vec<&Array2<f64>> {
        match self {
            Self::Single(matrix) => vec![matrix],
            Self::PerOutput(matrices) => matrices.iter().collect(),
        }
    }
}

/// Predicts class probabilities, as `predict_proba`.
pub trait PredictProba<F: Float>: Estimator {
    /// Returns the probability of each class, in the order of `classes_`.
    fn predict_proba(&self, x: ArrayView2<'_, F>) -> Result<Probabilities>;
}
