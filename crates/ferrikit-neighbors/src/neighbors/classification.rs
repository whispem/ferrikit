//! `sklearn.neighbors.KNeighborsClassifier`.

use ferrikit_core::dynamic::{DynEstimator, Features, FitParams, Output, Target};
use ferrikit_core::multiclass::check_classification_targets;
use ferrikit_core::validation::{CheckOptions, check_is_fitted, check_x_y};
use ferrikit_core::with_features;
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Label, Param, ParamValue, Predict, PredictProba,
    Probabilities, Result, Score, Tags, Warning, warn,
};
use ferrikit_metrics::classifier_score;
use ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, Ix2, IxDyn};

use ferrikit_core::model_file::{Attribute, ModelFile};

use super::base::{
    Algorithm, CLASS_MODE_METRICS, Distance, Index, MODEL_ATTRIBUTES, Settings, Weights,
    build_index, check_queries, distance_weights, index_attributes, index_from_model_file,
    kneighbors, search,
};

const CLASSIFIER: &str = "KNeighborsClassifier";

#[derive(Debug, Clone, PartialEq)]
struct ClassifierFitted<T> {
    index: Index,
    n_features_in: usize,
    classes: Vec<Vec<T>>,
    /// Index of the class of each training sample, one column per output.
    y: Array2<usize>,
    outputs_2d: bool,
}

/// Classifier that votes among the nearest training samples, as
/// `sklearn.neighbors.KNeighborsClassifier`.
///
/// Neighbors are found by an exact brute force search whatever
/// `algorithm`; see the [module documentation](super). Ties between classes
/// go to the smallest class, as in scikit-learn.
#[derive(Debug, Clone)]
pub struct KNeighborsClassifier<T: Label> {
    settings: Settings,
    fitted: Option<ClassifierFitted<T>>,
}

impl<T: Label> Default for KNeighborsClassifier<T> {
    fn default() -> Self {
        Self {
            settings: Settings::default(),
            fitted: None,
        }
    }
}

/// Index of the first largest value.
fn argmax(values: impl Iterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (index, value) in values.enumerate() {
        if value > best.1 {
            best = (index, value);
        }
    }
    best.0
}

impl<T: Label> KNeighborsClassifier<T> {
    /// A classifier with the default parameters: five neighbors, uniform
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

    /// Loads a classifier fitted with scikit-learn on one output from a
    /// model file written by `python/ferrikit_export.py`. The file holds
    /// the training samples and the index of their classes.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        let mut attributes = MODEL_ATTRIBUTES.to_vec();
        attributes.extend(["_y", "classes_"]);
        file.expect(CLASSIFIER, &attributes, &[])?;
        let mut model = Self::new();
        file.apply_params(&mut model)?;
        let (index, n_features_in) = index_from_model_file(&model.settings, CLASSIFIER, file)?;
        let invalid =
            |message: String| Error::invalid_input(format!("Invalid model file: {message}"));
        let classes: Vec<T> = file.labels("classes_")?;
        if classes.is_empty()
            || classes
                .windows(2)
                .any(|pair| pair[0].label_cmp(&pair[1]) != std::cmp::Ordering::Less)
        {
            return Err(invalid(
                "`classes_` must be sorted, unique and not empty.".to_owned(),
            ));
        }
        let y = file.numeric("_y")?;
        let n_samples = index.fit_x.nrows();
        if y.ndim() != 1 || y.len() != n_samples {
            return Err(invalid(format!(
                "`_y` must hold one class index for each of the {n_samples} samples."
            )));
        }
        let encoded = y
            .iter()
            .map(|v| {
                (v.fract() == 0.0 && *v >= 0.0 && *v < classes.len() as f64).then_some(*v as usize)
            })
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(|| {
                invalid(format!(
                    "`_y` must hold indices of `classes_`, from 0 to {}.",
                    classes.len() - 1
                ))
            })?;
        model.fitted = Some(ClassifierFitted {
            index,
            n_features_in,
            classes: vec![classes],
            y: Array2::from_shape_vec((n_samples, 1), encoded).expect("one index per sample"),
            outputs_2d: false,
        });
        Ok(model)
    }

    fn fitted(&self) -> Result<&ClassifierFitted<T>> {
        self.fitted
            .as_ref()
            .ok_or_else(|| Error::not_fitted(CLASSIFIER))
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.n_features_in)
    }

    /// Number of training samples, as `n_samples_fit_`.
    pub fn n_samples_fit(&self) -> Result<usize> {
        Ok(self.fitted()?.index.fit_x.nrows())
    }

    /// Sorted classes of each output, as `classes_` (one list per output).
    pub fn classes(&self) -> Result<&[Vec<T>]> {
        Ok(&self.fitted()?.classes)
    }

    /// Whether the training target had several outputs, as `outputs_2d_`.
    pub fn outputs_2d(&self) -> Result<bool> {
        Ok(self.fitted()?.outputs_2d)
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
            CLASSIFIER,
            fitted.n_features_in,
            x,
            n_neighbors,
        )
    }

    /// Fits the classifier: stores the training samples and their classes.
    pub fn fit_samples<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
    ) -> Result<()> {
        self.fitted = None;
        self.settings.validate(CLASSIFIER)?;
        check_x_y(x, y.view(), true, &CheckOptions::for_estimator(CLASSIFIER))?;
        let n_samples = x.nrows();
        let (y, outputs_2d) = match y.ndim() {
            1 => (
                y.to_owned()
                    .into_shape_with_order(IxDyn(&[n_samples, 1]))
                    .expect("one column"),
                false,
            ),
            2 if y.shape()[1] == 1 => {
                warn(Warning::DataConversion {
                    message: "A column-vector y was passed when a 1d array was expected. Please \
                              change the shape of y to (n_samples,), for example using ravel()."
                        .to_owned(),
                });
                (y.to_owned(), false)
            }
            _ => (y.to_owned(), true),
        };
        let y = y
            .into_dimensionality::<Ix2>()
            .map_err(|_| Error::invalid_input("y should be a 1d or 2d array"))?;
        check_classification_targets(y.view())?;
        let mut classes = Vec::with_capacity(y.ncols());
        let mut encoded = Array2::zeros(y.dim());
        for (k, column) in y.columns().into_iter().enumerate() {
            let classes_k = ferrikit_core::data::unique_sorted(column.iter());
            for (i, value) in column.iter().enumerate() {
                encoded[[i, k]] = classes_k
                    .binary_search_by(|c| c.label_cmp(value))
                    .expect("every value is a class");
            }
            classes.push(classes_k);
        }
        let index = build_index(&self.settings, CLASSIFIER, x)?;
        self.fitted = Some(ClassifierFitted {
            index,
            n_features_in: x.ncols(),
            classes,
            y: encoded,
            outputs_2d,
        });
        Ok(())
    }

    /// The distance of the class mode reduction of scikit-learn, when the
    /// uniform vote takes it: brute force, one output, and a metric other
    /// than the Euclidean one. scikit-learn then reads `metric` and `p`
    /// again instead of the metric found by `fit`, and does not check that
    /// there are enough training samples.
    fn class_mode_distance(&self, fitted: &ClassifierFitted<T>) -> Result<Option<Distance>> {
        if self.settings.weights != Some(Weights::Uniform)
            || fitted.index.fit_method != Algorithm::Brute
            || fitted.outputs_2d
        {
            return Ok(None);
        }
        let metric = self.settings.metric.as_str();
        if metric == "minkowski" {
            let p = match &self.settings.p {
                ParamValue::Int(p) => *p as f64,
                ParamValue::Float(p) => *p,
                _ => {
                    return Err(Error::unsupported(
                        "KNeighborsClassifier(algorithm='brute', p=None) with uniform weights",
                    ));
                }
            };
            if p == 2.0 {
                return Ok(None);
            }
            if p.is_infinite() {
                return Err(Error::unsupported(
                    "KNeighborsClassifier(algorithm='brute', p=inf) with uniform weights",
                ));
            }
            return Ok(Some(Distance::Minkowski(p)));
        }
        if !CLASS_MODE_METRICS.contains(&metric) {
            return Ok(None);
        }
        Distance::of_name(metric)
            .map(Some)
            .ok_or_else(|| Error::unsupported(format!("{CLASSIFIER}(metric='{metric}')")))
    }

    /// Neighbors of the rows of `x`, or of the training samples without
    /// themselves, and their weights.
    fn neighbors<F: Float>(
        &self,
        fitted: &ClassifierFitted<T>,
        x: Option<ArrayView2<'_, F>>,
        class_mode: bool,
    ) -> Result<(Array2<usize>, Array2<f64>)> {
        // scikit-learn takes the class mode reduction only for an array X.
        if class_mode
            && let Some(x) = x
            && let Some(distance) = self.class_mode_distance(fitted)?
        {
            let queries = check_queries(CLASSIFIER, fitted.n_features_in, x)?;
            let k = self.settings.n_neighbors.ok_or_else(|| {
                Error::unsupported("KNeighborsClassifier(n_neighbors=None) with uniform weights")
            })? as usize;
            let n_samples_fit = fitted.index.fit_x.nrows();
            let (_, found) = search(
                &fitted.index.fit_x,
                distance,
                queries.view(),
                k.min(n_samples_fit),
            );
            // The reduction of scikit-learn starts from neighbors of index
            // zero, which stay when there are fewer samples than neighbors.
            let indices = Array2::from_shape_fn((x.nrows(), k), |(q, j)| {
                if j < found.ncols() { found[[q, j]] } else { 0 }
            });
            let weights = Array2::ones(indices.dim());
            return Ok((indices, weights));
        }
        let (distances, indices) = kneighbors(
            &self.settings,
            &fitted.index,
            CLASSIFIER,
            fitted.n_features_in,
            x,
            None,
        )?;
        let weights = match self.settings.weights {
            Some(Weights::Distance) => distance_weights(&distances),
            _ => Array2::ones(indices.dim()),
        };
        Ok((indices, weights))
    }

    /// Weighted votes for the classes of output `k`, one row per query.
    fn votes(
        fitted: &ClassifierFitted<T>,
        k: usize,
        indices: &Array2<usize>,
        weights: &Array2<f64>,
    ) -> Array2<f64> {
        let mut votes = Array2::zeros((indices.nrows(), fitted.classes[k].len()));
        for j in 0..indices.ncols() {
            for q in 0..indices.nrows() {
                votes[[q, fitted.y[[indices[[q, j]], k]]]] += weights[[q, j]];
            }
        }
        votes
    }
}

impl<T: Label> KNeighborsClassifier<T> {
    /// Class probabilities of the training samples, each voted by its
    /// neighbors without itself, as `predict_proba(None)`.
    pub fn predict_proba_indexed(&self) -> Result<Probabilities> {
        self.probabilities(None::<ArrayView2<'_, f64>>)
    }

    /// Classes of the training samples, each voted by its neighbors without
    /// itself, as `predict(None)`.
    pub fn predict_indexed(&self) -> Result<ArrayD<T>> {
        self.labels(None::<ArrayView2<'_, f64>>)
    }

    fn probabilities<F: Float>(&self, x: Option<ArrayView2<'_, F>>) -> Result<Probabilities> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let (indices, weights) = self.neighbors(fitted, x, true)?;
        let mut outputs: Vec<Array2<f64>> = (0..fitted.classes.len())
            .map(|k| {
                let mut votes = Self::votes(fitted, k, &indices, &weights);
                for mut row in votes.rows_mut() {
                    let total: f64 = row.sum();
                    row /= total;
                }
                votes
            })
            .collect();
        Ok(if fitted.outputs_2d {
            Probabilities::PerOutput(outputs)
        } else {
            Probabilities::Single(outputs.pop().expect("one output"))
        })
    }

    fn labels<F: Float>(&self, x: Option<ArrayView2<'_, F>>) -> Result<ArrayD<T>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let n_outputs = fitted.classes.len();
        let class_mode = x.is_some()
            && self.settings.weights == Some(Weights::Uniform)
            && fitted.index.fit_method == Algorithm::Brute
            && CLASS_MODE_METRICS.contains(&self.settings.metric.as_str());
        let votes: Vec<Array2<f64>> = if class_mode {
            self.probabilities(x)?
                .outputs()
                .into_iter()
                .cloned()
                .collect()
        } else {
            let (indices, weights) = self.neighbors(fitted, x, false)?;
            (0..n_outputs)
                .map(|k| Self::votes(fitted, k, &indices, &weights))
                .collect()
        };
        let n_queries = votes[0].nrows();
        let mut predicted = Vec::with_capacity(n_queries * n_outputs);
        for q in 0..n_queries {
            for (k, votes) in votes.iter().enumerate() {
                let best = argmax(votes.row(q).iter().copied());
                predicted.push(fitted.classes[k][best].clone());
            }
        }
        let shape = if fitted.outputs_2d {
            vec![n_queries, n_outputs]
        } else {
            vec![n_queries]
        };
        Ok(ArrayD::from_shape_vec(IxDyn(&shape), predicted).expect("one label per query"))
    }
}

impl<T: Label> Estimator for KNeighborsClassifier<T> {
    /// The model file of a classifier fitted on one output.
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            if fitted.outputs_2d {
                return Err(Error::invalid_type(
                    "Cannot export a KNeighborsClassifier fitted on several outputs.",
                ));
            }
            let mut attributes = index_attributes(&fitted.index, fitted.n_features_in);
            attributes.push((
                "_y",
                Attribute::Ints(fitted.y.column(0).mapv(|i| i as i64).into_dyn(), "int64"),
            ));
            attributes.push(("classes_", Attribute::labels(&fitted.classes[0])));
            ModelFile::of_estimator(self, attributes)
        }))
    }

    fn estimator_name(&self) -> &'static str {
        CLASSIFIER
    }

    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.neighbors._classification")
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
        self.settings.set_param(CLASSIFIER, name, value)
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
        let mut tags = Tags::base().classifier_mixin().multi_output_mixin();
        if let Some(classifier_tags) = tags.classifier_tags.as_mut() {
            classifier_tags.multi_label = true;
        }
        tags
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float, T: Label> FitSupervised<F, T> for KNeighborsClassifier<T> {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_samples(x, y)
    }
}

impl<F: Float, T: Label> PredictProba<F> for KNeighborsClassifier<T> {
    /// Weighted share of each class among the neighbors.
    fn predict_proba(&self, x: ArrayView2<'_, F>) -> Result<Probabilities> {
        self.probabilities(Some(x))
    }
}

impl<F: Float, T: Label> Predict<F, T> for KNeighborsClassifier<T> {
    /// The class with the largest weighted vote among the neighbors.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        self.labels(Some(x))
    }
}

impl<F: Float, T: Label> Score<F, T> for KNeighborsClassifier<T> {
    /// Accuracy of the predictions, as `ClassifierMixin.score`.
    fn score(
        &self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<f64> {
        classifier_score(self, x, y, sample_weight)
    }
}

impl<T: Label> DynEstimator for KNeighborsClassifier<T> {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let y = y.ok_or_else(|| ferrikit_core::dynamic::requires_y(CLASSIFIER))?;
        if params.sample_weight.is_some() {
            return Err(Error::invalid_type(
                "KNeighborsClassifier.fit() got an unexpected keyword argument 'sample_weight'",
            ));
        }
        let y = y.labels::<T>(CLASSIFIER)?;
        with_features!(x, |x| self.fit_samples(x, y))
    }

    fn dyn_predict(&self, x: Features<'_>, mut output: Output<'_>) -> Option<Result<()>> {
        Some(with_features!(x, |x| {
            Predict::<_, T>::predict(self, x).and_then(|labels| output.put(labels, CLASSIFIER))
        }))
    }

    fn dyn_predict_proba(&self, x: Features<'_>) -> Option<Result<Probabilities>> {
        Some(with_features!(x, |x| PredictProba::predict_proba(self, x)))
    }

    fn dyn_score(
        &self,
        x: Features<'_>,
        y: Target<'_>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Option<Result<f64>> {
        let score = || {
            let y = y.labels::<T>(CLASSIFIER)?;
            with_features!(x, |x| Score::score(self, x, y, sample_weight))
        };
        Some(score())
    }

    fn dyn_classes(&self, mut output: Output<'_>) -> Option<Result<()>> {
        let mut classes = || match self.classes()? {
            [classes] => output.put(Array1::from(classes.clone()).into_dyn(), CLASSIFIER),
            _ => Err(Error::unsupported(
                "classes_ of a multi-output KNeighborsClassifier through a meta-estimator",
            )),
        };
        Some(classes())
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
    fn votes_go_to_the_smallest_class_on_ties() {
        let x = array![[0.0], [1.0], [10.0], [11.0]];
        let y = array![2_i64, 1, 2, 1].into_dyn();
        let mut model = KNeighborsClassifier::<i64>::new().n_neighbors(4);
        FitSupervised::<f64, i64>::fit(&mut model, x.view(), y.view()).unwrap();
        let predicted = Predict::<f64, i64>::predict(&model, array![[5.0]].view()).unwrap();
        assert_eq!(predicted, array![1].into_dyn());
    }

    #[test]
    fn repr_shows_changed_parameters() {
        let model = KNeighborsClassifier::<i64>::new()
            .n_neighbors(3)
            .weights(Weights::Distance);
        assert_eq!(
            model.repr(),
            "KNeighborsClassifier(n_neighbors=3, weights='distance')"
        );
    }
}
