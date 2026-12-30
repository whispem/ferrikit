//! `sklearn.neighbors.NearestNeighbors`.

use ferrikit_core::dynamic::{DynEstimator, Features, FitParams, Target};
use ferrikit_core::validation::{CheckOptions, check_array, check_is_fitted};
use ferrikit_core::with_features;
use ferrikit_core::{Error, Estimator, Fit, Float, Param, ParamValue, Result, Tags};
use ndarray::{Array2, ArrayView2};

use ferrikit_core::model_file::ModelFile;

use super::base::{
    Algorithm, Index, MODEL_ATTRIBUTES, RadiusNeighbors, Settings, build_index, index_attributes,
    index_from_model_file, kneighbors, radius_neighbors,
};

const ESTIMATOR: &str = "NearestNeighbors";

#[derive(Debug, Clone, PartialEq)]
struct Fitted {
    index: Index,
    n_features_in: usize,
}

/// Searches the nearest training samples of queries, as
/// `sklearn.neighbors.NearestNeighbors`.
///
/// Neighbors are found by an exact brute force search whatever
/// `algorithm`; see the [module documentation](super).
#[derive(Debug, Clone, Default)]
pub struct NearestNeighbors {
    settings: Settings,
    fitted: Option<Fitted>,
}

impl NearestNeighbors {
    /// A search with the default parameters: five neighbors, a radius of
    /// one and the Euclidean distance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `n_neighbors`.
    pub fn n_neighbors(mut self, n_neighbors: usize) -> Self {
        self.settings.n_neighbors = Some(n_neighbors as i64);
        self
    }

    /// Sets `radius`.
    pub fn radius(mut self, radius: f64) -> Self {
        self.settings.radius = ParamValue::Float(radius);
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

    /// Loads a search fitted with scikit-learn from a model file written by
    /// `python/ferrikit_export.py`. The file holds the training samples.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        file.expect(ESTIMATOR, &MODEL_ATTRIBUTES, &[])?;
        let mut model = Self::new();
        file.apply_params(&mut model)?;
        let (index, n_features_in) = index_from_model_file(&model.settings, ESTIMATOR, file)?;
        model.fitted = Some(Fitted {
            index,
            n_features_in,
        });
        Ok(model)
    }

    fn fitted(&self) -> Result<&Fitted> {
        self.fitted
            .as_ref()
            .ok_or_else(|| Error::not_fitted(ESTIMATOR))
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
            ESTIMATOR,
            fitted.n_features_in,
            x,
            n_neighbors,
        )
    }

    /// The training samples within `radius` of each row of `x`, as
    /// `radius_neighbors(X, radius, sort_results=sort_results)`. With `x`
    /// set to `None`, those of the training samples, each without itself.
    /// `radius` set to `None` uses the parameter.
    ///
    /// Without `sort_results`, neighbors are in the order of their index;
    /// scikit-learn gives them in an order that depends on `algorithm`.
    pub fn radius_neighbors<F: Float>(
        &self,
        x: Option<ArrayView2<'_, F>>,
        radius: Option<f64>,
        sort_results: bool,
    ) -> Result<RadiusNeighbors> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        radius_neighbors(
            &self.settings,
            &fitted.index,
            ESTIMATOR,
            fitted.n_features_in,
            x,
            radius,
            sort_results,
        )
    }
}

impl Estimator for NearestNeighbors {
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            ModelFile::of_estimator(self, index_attributes(&fitted.index, fitted.n_features_in))
        }))
    }

    fn estimator_name(&self) -> &'static str {
        ESTIMATOR
    }

    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.neighbors._unsupervised")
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
        self.settings.params(true)
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        self.settings.set_param(ESTIMATOR, name, value)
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
        Tags::base().multi_output_mixin()
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float> Fit<F> for NearestNeighbors {
    /// Stores the training samples.
    fn fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.fitted = None;
        self.settings.validate(ESTIMATOR)?;
        check_array(x, &CheckOptions::for_estimator(ESTIMATOR))?;
        let index = build_index(&self.settings, ESTIMATOR, x)?;
        self.fitted = Some(Fitted {
            index,
            n_features_in: x.ncols(),
        });
        Ok(())
    }
}

impl DynEstimator for NearestNeighbors {
    /// `y` is ignored, as in scikit-learn.
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        _y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        if params.sample_weight.is_some() {
            return Err(Error::invalid_type(
                "NearestNeighbors.fit() got an unexpected keyword argument 'sample_weight'",
            ));
        }
        with_features!(x, |x| Fit::fit(self, x))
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
    fn radius_neighbors_leave_out_the_query_itself() {
        let x = array![[0.0], [0.5], [3.0]];
        let mut model = NearestNeighbors::new().n_neighbors(1);
        Fit::<f64>::fit(&mut model, x.view()).unwrap();
        let found = model
            .radius_neighbors(None::<ArrayView2<'_, f64>>, Some(1.0), true)
            .unwrap();
        assert_eq!(found.indices, vec![vec![1], vec![0], vec![]]);
        assert_eq!(found.distances, vec![vec![0.5], vec![0.5], vec![]]);
    }
}
