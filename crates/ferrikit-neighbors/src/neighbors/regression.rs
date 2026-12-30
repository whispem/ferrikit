//! `sklearn.neighbors.KNeighborsRegressor`.

use ferrikit_core::dynamic::{
    DynEstimator, Features, FitParams, FloatTarget, Output, Target, put_float_predictions,
    requires_y,
};
use ferrikit_core::validation::{CheckOptions, check_is_fitted, check_x_y};
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Param, ParamValue, Predict, Result, Score, Tags,
    with_features, with_float_target,
};
use ferrikit_metrics::regressor_score;
use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, Ix2, IxDyn};

use ferrikit_core::model_file::{Attribute, ModelFile};

use super::base::{
    Algorithm, Index, MODEL_ATTRIBUTES, Settings, Weights, build_index, distance_weights,
    index_attributes, index_from_model_file, kneighbors,
};

const REGRESSOR: &str = "KNeighborsRegressor";

#[derive(Debug, Clone, PartialEq)]
struct RegressorFitted {
    index: Index,
    n_features_in: usize,
    /// Training targets, one column per output.
    y: Array2<f64>,
    y_1d: bool,
}

/// Regressor that averages the targets of the nearest training samples, as
/// `sklearn.neighbors.KNeighborsRegressor`.
///
/// Neighbors are found by an exact brute force search whatever
/// `algorithm`; see the [module documentation](super). With uniform weights
/// the mean is computed in the type of the target, as NumPy does; with
/// distance weights it is computed in `f64` and converted to that type,
/// where scikit-learn returns `float64`.
#[derive(Debug, Clone, Default)]
pub struct KNeighborsRegressor {
    settings: Settings,
    fitted: Option<RegressorFitted>,
}

impl KNeighborsRegressor {
    /// A regressor with the default parameters: five neighbors, uniform
    /// weights and the Euclidean distance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `n_neighbors`.
    pub fn n_neighbors(mut self, n_neighbors: usize) -> Self {
        self.settings.n_neighbors = Some(n_neighbors as i64);
        self
    }

    /// Sets `weights`.
    pub fn weights(mut self, weights: Weights) -> Self {
        self.settings.weights = Some(weights);
        self
    }

    /// Sets `algorithm`.
    pub fn algorithm(mut self, algorithm: Algorithm) -> Self {
        self.settings.algorithm = algorithm;
        self
    }

    /// Sets `p`, the power of the Minkowski metric.
    pub fn p(mut self, p: f64) -> Self {
        self.settings.p = ParamValue::Float(p);
        self
    }

    /// Sets `metric`. Use [`Estimator::set_params`] for an invalid name to
    /// get the error of scikit-learn.
    pub fn metric(mut self, metric: &str) -> Self {
        self.settings.metric = metric.to_owned();
        self
    }

    /// Loads a regressor fitted with scikit-learn from a model file written
    /// by `python/ferrikit_export.py`. The file holds the training samples
    /// and their targets.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        let mut attributes = MODEL_ATTRIBUTES.to_vec();
        attributes.push("_y");
        file.expect(REGRESSOR, &attributes, &[])?;
        let mut model = Self::new();
        file.apply_params(&mut model)?;
        let (index, n_features_in) = index_from_model_file(&model.settings, REGRESSOR, file)?;
        let y = file.numeric("_y")?;
        let y_1d = y.ndim() == 1;
        let n_samples = index.fit_x.nrows();
        let y = match y.ndim() {
            1 => y.into_shape_with_order((n_samples, 1)).ok(),
            2 => y.into_dimensionality::<Ix2>().ok(),
            _ => None,
        }
        .filter(|y| y.nrows() == n_samples && y.ncols() > 0)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Invalid model file: `_y` must hold one or more targets for each of the \
                 {n_samples} samples."
            ))
        })?;
        model.fitted = Some(RegressorFitted {
            index,
            n_features_in,
            y,
            y_1d,
        });
        Ok(model)
    }

    fn fitted(&self) -> Result<&RegressorFitted> {
        self.fitted
            .as_ref()
            .ok_or_else(|| Error::not_fitted(REGRESSOR))
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.n_features_in)
    }

    /// Number of training samples, as `n_samples_fit_`.
    pub fn n_samples_fit(&self) -> Result<usize> {
        Ok(self.fitted()?.index.fit_x.nrows())
    }

    /// The metric used, as `effective_metric_`.
    pub fn effective_metric(&self) -> Result<&str> {
        Ok(&self.fitted()?.index.effective_metric)
    }

    /// The parameters of the metric, as `effective_metric_params_`.
    pub fn effective_metric_params(&self) -> Result<&[(String, ParamValue)]> {
        Ok(&self.fitted()?.index.effective_metric_params)
    }

    /// The algorithm resolved by `fit`, as the private `_fit_method` of
    /// scikit-learn. ferrikit searches by brute force whatever its value.
    pub fn fit_method(&self) -> Result<Algorithm> {
        Ok(self.fitted()?.index.fit_method)
    }

    /// Distances and indices of the nearest training samples of each row of
    /// `x`, closest first, as `kneighbors(X, n_neighbors)`. With `x` set to
    /// `None`, the neighbors of the training samples, each without itself.
    /// `n_neighbors` set to `None` uses the parameter.
    pub fn kneighbors<F: Float>(
        &self,
        x: Option<ArrayView2<'_, F>>,
        n_neighbors: Option<usize>,
    ) -> Result<(Array2<f64>, Array2<usize>)> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        kneighbors(
            &self.settings,
            &fitted.index,
            REGRESSOR,
            fitted.n_features_in,
            x,
            n_neighbors,
        )
    }

    /// Fits the regressor: stores the training samples and their targets.
    pub fn fit_samples<F: Float, T: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
    ) -> Result<()> {
        self.fitted = None;
        self.settings.validate(REGRESSOR)?;
        check_x_y(x, y.view(), true, &CheckOptions::for_estimator(REGRESSOR))?;
        let n_samples = x.nrows();
        let y_1d = y.ndim() == 1;
        let y = if y_1d {
            y.mapv(Float::as_f64)
                .into_shape_with_order(IxDyn(&[n_samples, 1]))
                .expect("one column")
        } else {
            y.mapv(Float::as_f64)
        };
        let y = y
            .into_dimensionality::<Ix2>()
            .map_err(|_| Error::invalid_input("y should be a 1d or 2d array"))?;
        let index = build_index(&self.settings, REGRESSOR, x)?;
        self.fitted = Some(RegressorFitted {
            index,
            n_features_in: x.ncols(),
            y,
            y_1d,
        });
        Ok(())
    }
}

impl Estimator for KNeighborsRegressor {
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            let mut attributes = index_attributes(&fitted.index, fitted.n_features_in);
            let y = if fitted.y_1d {
                fitted.y.column(0).to_owned().into_dyn()
            } else {
                fitted.y.clone().into_dyn()
            };
            attributes.push(("_y", Attribute::floats(y)));
            ModelFile::of_estimator(self, attributes)
        }))
    }

    fn estimator_name(&self) -> &'static str {
        REGRESSOR
    }

    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.neighbors._regression")
    }

    fn clone_fitted(&self) -> Option<Box<dyn Estimator>> {
        Some(Box::new(self.clone()))
    }

    fn as_dyn(&self) -> Option<&dyn DynEstimator> {
        Some(self)
    }

    fn as_dyn_mut(&mut self) -> Option<&mut dyn DynEstimator> {
        Some(self)
    }

    fn params(&self) -> Vec<Param> {
        self.settings.params(false)
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        self.settings.set_param(REGRESSOR, name, value)
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(Self {
            settings: self.settings.clone(),
            fitted: None,
        })
    }

    /// Tags of scikit-learn 1.9.1, except `input_tags.sparse`, which is
    /// `false` because ferrikit does not support sparse input.
    fn tags(&self) -> Tags {
        Tags::base().regressor_mixin().multi_output_mixin()
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float, T: Float> FitSupervised<F, T> for KNeighborsRegressor {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_samples(x, y)
    }
}

impl<F: Float, T: Float> Predict<F, T> for KNeighborsRegressor {
    /// Mean of the targets of the neighbors, weighted by `weights`.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        self.predictions(Some(x))
    }
}

impl KNeighborsRegressor {
    /// Predictions for the training samples, each from its neighbors
    /// without itself, as `predict(None)`.
    pub fn predict_indexed<T: Float>(&self) -> Result<ArrayD<T>> {
        self.predictions(None::<ArrayView2<'_, f64>>)
    }

    fn predictions<F: Float, T: Float>(&self, x: Option<ArrayView2<'_, F>>) -> Result<ArrayD<T>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let (distances, indices) = kneighbors(
            &self.settings,
            &fitted.index,
            REGRESSOR,
            fitted.n_features_in,
            x,
            None,
        )?;
        let (n_queries, k) = indices.dim();
        let n_outputs = fitted.y.ncols();
        let predicted = match self.settings.weights {
            Some(Weights::Distance) => {
                let weights = distance_weights(&distances);
                Array2::from_shape_fn((n_queries, n_outputs), |(q, j)| {
                    let (num, denom) = (0..k).fold((0.0, 0.0), |(num, denom), c| {
                        let w = weights[[q, c]];
                        (num + fitted.y[[indices[[q, c]], j]] * w, denom + w)
                    });
                    T::from_f64(num / denom)
                })
            }
            _ => Array2::from_shape_fn((n_queries, n_outputs), |(q, j)| {
                let sum = (0..k).fold(T::zero(), |sum, c| {
                    sum + T::from_f64(fitted.y[[indices[[q, c]], j]])
                });
                sum / T::from_f64(k as f64)
            }),
        };
        Ok(if fitted.y_1d {
            predicted.column(0).to_owned().into_dyn()
        } else {
            predicted.into_dyn()
        })
    }
}

impl<F: Float, T: Float> Score<F, T> for KNeighborsRegressor {
    /// R^2 of the predictions, as `RegressorMixin.score`.
    fn score(
        &self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<f64> {
        regressor_score(self, x, y, sample_weight)
    }
}

impl DynEstimator for KNeighborsRegressor {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let y = y.ok_or_else(|| requires_y(REGRESSOR))?;
        if params.sample_weight.is_some() {
            return Err(Error::invalid_type(
                "KNeighborsRegressor.fit() got an unexpected keyword argument 'sample_weight'",
            ));
        }
        let y = FloatTarget::of(y, REGRESSOR)?;
        with_features!(x, |x| with_float_target!(y, |y| self.fit_samples(x, y)))
    }

    fn dyn_predict(&self, x: Features<'_>, mut output: Output<'_>) -> Option<Result<()>> {
        Some(with_features!(x, |x| put_float_predictions(
            &mut output,
            REGRESSOR,
            || Predict::<_, f64>::predict(self, x),
            || Predict::<_, f32>::predict(self, x),
        )))
    }

    fn dyn_score(
        &self,
        x: Features<'_>,
        y: Target<'_>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Option<Result<f64>> {
        let score = || {
            let y = FloatTarget::of(y, REGRESSOR)?;
            with_features!(x, |x| with_float_target!(y, |y| {
                Score::score(self, x, y, sample_weight)
            }))
        };
        Some(score())
    }

    fn dyn_n_features_in(&self) -> Option<Result<usize>> {
        Some(self.n_features_in())
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn uniform_weights_average_the_neighbors() {
        let x = array![[0.0], [1.0], [2.0], [10.0]];
        let y = array![1.0, 2.0, 6.0, 100.0].into_dyn();
        let mut model = KNeighborsRegressor::new().n_neighbors(3);
        FitSupervised::<f64, f64>::fit(&mut model, x.view(), y.view()).unwrap();
        let predicted = Predict::<f64, f64>::predict(&model, array![[1.0]].view()).unwrap();
        assert_eq!(predicted, array![3.0].into_dyn());
    }
}
