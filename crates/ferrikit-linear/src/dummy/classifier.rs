//! `sklearn.dummy.DummyClassifier`.

use std::cmp::Ordering;

use ferrikit_core::dynamic::{DynEstimator, Features, FitParams, Output, Target};
use ferrikit_core::validation::{check_consistent_length, check_is_fitted, check_sample_weight};
use ferrikit_core::with_features;
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Label, Param, ParamValue, Predict, PredictProba,
    Probabilities, Result, Score, Seed, Tags, Warning, check_random_state, pyfmt, warn,
};
use ferrikit_metrics::classifier_score;
use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, IxDyn};

const CLASSIFIER: &str = "DummyClassifier";

/// Strategy of [`DummyClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClassifierStrategy {
    /// `"most_frequent"`: predicts the most frequent class; probabilities are
    /// one for that class.
    MostFrequent,
    /// `"prior"`: predicts the most frequent class; probabilities are the
    /// class frequencies.
    #[default]
    Prior,
    /// `"stratified"`: draws classes from the class frequencies.
    Stratified,
    /// `"uniform"`: draws classes uniformly.
    Uniform,
    /// `"constant"`: predicts a class given by the user.
    Constant,
}

impl ClassifierStrategy {
    const SORTED: [Self; 5] = [
        Self::Constant,
        Self::MostFrequent,
        Self::Prior,
        Self::Stratified,
        Self::Uniform,
    ];

    /// Name used by scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MostFrequent => "most_frequent",
            Self::Prior => "prior",
            Self::Stratified => "stratified",
            Self::Uniform => "uniform",
            Self::Constant => "constant",
        }
    }

    fn parse(value: &ParamValue) -> Result<Self> {
        if let ParamValue::Str(name) = value
            && let Some(strategy) = Self::SORTED.into_iter().find(|s| s.as_str() == name)
        {
            return Ok(strategy);
        }
        // scikit-learn prints the options of a set, whose order depends on
        // string hashing; ferrikit sorts them.
        let options = Self::SORTED
            .iter()
            .map(|s| pyfmt::format_str(s.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        Err(Error::invalid_parameter(
            "strategy",
            format!(
                "The 'strategy' parameter of {CLASSIFIER} must be a str among {{{options}}}. \
                 Got {value} instead."
            ),
        ))
    }
}

/// The `constant` parameter of [`DummyClassifier`]: one label, or one label
/// per output.
#[derive(Debug, Clone, PartialEq)]
pub enum ClassifierConstant<T> {
    /// A single label.
    Scalar(T),
    /// One label per output, a Python list.
    Values(Vec<T>),
}

impl<T: Label> ClassifierConstant<T> {
    fn to_param(&self) -> ParamValue {
        match self {
            Self::Scalar(value) => value.to_param(),
            Self::Values(values) => ParamValue::List(values.iter().map(Label::to_param).collect()),
        }
    }

    fn from_param(value: &ParamValue) -> Result<Option<Self>> {
        let type_error = || {
            value.type_error(
                CLASSIFIER,
                "constant",
                "an instance of 'int', an instance of 'str', an array-like or None",
            )
        };
        match value {
            ParamValue::None => Ok(None),
            ParamValue::List(items) | ParamValue::Tuple(items) => items
                .iter()
                .map(|item| T::from_param(item).ok_or_else(type_error))
                .collect::<Result<Vec<_>>>()
                .map(|values| Some(Self::Values(values))),
            scalar => T::from_param(scalar)
                .map(|value| Some(Self::Scalar(value)))
                .ok_or_else(type_error),
        }
    }

    fn values(&self) -> Vec<T> {
        match self {
            Self::Scalar(value) => vec![value.clone()],
            Self::Values(values) => values.clone(),
        }
    }

    /// Python `str` of the parameter, as printed by `str.format`.
    fn python_str(&self) -> String {
        match self.to_param() {
            ParamValue::Str(text) => text,
            other => other.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ClassifierFitted<T> {
    n_features_in: usize,
    n_outputs: usize,
    strategy: ClassifierStrategy,
    classes: Vec<Vec<T>>,
    class_prior: Vec<Vec<f64>>,
}

/// Classifier that ignores the features, as
/// `sklearn.dummy.DummyClassifier`.
///
/// Predictions depend only on the class distribution of the training target
/// and on the [`ClassifierStrategy`]. Randomised strategies draw from
/// `random_state` with the streams of NumPy.
#[derive(Debug, Clone)]
pub struct DummyClassifier<T: Label> {
    /// Strategy used to predict.
    pub strategy: ClassifierStrategy,
    /// Source of randomness for the stratified and uniform strategies.
    pub random_state: Seed,
    /// Label predicted by [`ClassifierStrategy::Constant`].
    pub constant: Option<ClassifierConstant<T>>,
    fitted: Option<ClassifierFitted<T>>,
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

fn same<T: Label>(a: &T, b: &T) -> bool {
    a.label_cmp(b) == Ordering::Equal
}

impl<T: Label> Default for DummyClassifier<T> {
    fn default() -> Self {
        Self {
            strategy: ClassifierStrategy::default(),
            random_state: Seed::None,
            constant: None,
            fitted: None,
        }
    }
}

impl<T: Label> DummyClassifier<T> {
    /// A classifier with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `strategy`.
    pub fn strategy(mut self, strategy: ClassifierStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Sets `random_state`.
    pub fn random_state(mut self, random_state: Seed) -> Self {
        self.random_state = random_state;
        self
    }

    /// Sets `constant`.
    pub fn constant(mut self, constant: Option<ClassifierConstant<T>>) -> Self {
        self.constant = constant;
        self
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

    /// Number of outputs of the training target, as `n_outputs_`.
    pub fn n_outputs(&self) -> Result<usize> {
        Ok(self.fitted()?.n_outputs)
    }

    /// Sorted classes of each output, as `classes_` (one list per output).
    pub fn classes(&self) -> Result<&[Vec<T>]> {
        Ok(&self.fitted()?.classes)
    }

    /// Frequency of each class of each output, as `class_prior_`.
    pub fn class_prior(&self) -> Result<&[Vec<f64>]> {
        Ok(&self.fitted()?.class_prior)
    }

    fn validate_params(&self) -> Result<()> {
        if let Some(ClassifierConstant::Scalar(value)) = &self.constant
            && T::KIND == ferrikit_core::LabelKind::Float
        {
            // scikit-learn accepts an int, a str or an array-like.
            return Err(value.to_param().type_error(
                CLASSIFIER,
                "constant",
                "an instance of 'int', an instance of 'str', an array-like or None",
            ));
        }
        Ok(())
    }

    /// Fits with sample weights, as `fit(X, y, sample_weight=...)`.
    pub fn fit_with_sample_weight<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.fitted = None;
        self.validate_params()?;
        let y = match y.ndim() {
            0 => y
                .to_owned()
                .into_shape_with_order(IxDyn(&[1, 1]))
                .expect("one value"),
            1 => {
                let n = y.len();
                y.to_owned()
                    .into_shape_with_order(IxDyn(&[n, 1]))
                    .expect("one column")
            }
            2 => y.to_owned(),
            _ => {
                return Err(Error::invalid_input(
                    "too many values to unpack (expected 2)",
                ));
            }
        };
        let (n_samples, n_outputs) = (y.shape()[0], y.shape()[1]);
        check_consistent_length(&[x.nrows(), n_samples])?;
        let sample_weight = match sample_weight {
            Some(weights) => Some(check_sample_weight(Some(weights), x.nrows())?),
            None => None,
        };
        let constant = if self.strategy == ClassifierStrategy::Constant {
            let constant = self.constant.as_ref().ok_or_else(|| {
                Error::invalid_input(
                    "Constant target value has to be specified when the constant strategy is \
                     used.",
                )
            })?;
            if constant.values().len() != n_outputs {
                return Err(Error::invalid_input(format!(
                    "Constant target value should have shape ({n_outputs}, 1)."
                )));
            }
            Some(constant)
        } else {
            None
        };

        let mut classes = Vec::with_capacity(n_outputs);
        let mut class_prior = Vec::with_capacity(n_outputs);
        for k in 0..n_outputs {
            let column: Vec<T> = (0..n_samples).map(|i| y[[i, k]].clone()).collect();
            let classes_k = ferrikit_core::data::unique_sorted(column.iter());
            let mut counts = vec![0.0; classes_k.len()];
            for (i, value) in column.iter().enumerate() {
                let index = classes_k
                    .binary_search_by(|c| c.label_cmp(value))
                    .expect("every value is a class");
                counts[index] += sample_weight.as_ref().map_or(1.0, |w| w[i]);
            }
            let total: f64 = counts.iter().sum();
            class_prior.push(counts.iter().map(|c| c / total).collect());
            classes.push(classes_k);
        }

        if let Some(constant) = constant {
            for (k, value) in constant.values().iter().enumerate() {
                if !classes[k].iter().any(|c| same(c, value)) {
                    let possible =
                        ParamValue::List(classes[k].iter().map(Label::to_param).collect());
                    return Err(Error::invalid_input(format!(
                        "The constant target value must be present in the training data. You \
                         provided constant={}. Possible values are: {possible}.",
                        constant.python_str()
                    )));
                }
            }
        }

        self.fitted = Some(ClassifierFitted {
            n_features_in: x.ncols(),
            n_outputs,
            strategy: self.strategy,
            classes,
            class_prior,
        });
        Ok(())
    }

    /// Logarithm of the class probabilities, as `predict_log_proba`. NumPy
    /// warns once per output when a probability is zero.
    pub fn predict_log_proba<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<Probabilities> {
        let log = |matrix: &Array2<f64>| {
            if matrix.iter().any(|p| *p == 0.0) {
                warn(Warning::Runtime {
                    message: "divide by zero encountered in log".to_owned(),
                });
            }
            matrix.mapv(f64::ln)
        };
        Ok(match self.predict_proba(x)? {
            Probabilities::Single(matrix) => Probabilities::Single(log(&matrix)),
            Probabilities::PerOutput(matrices) => {
                Probabilities::PerOutput(matrices.iter().map(log).collect())
            }
        })
    }
}

impl<T: Label> Estimator for DummyClassifier<T> {
    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.dummy")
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

    fn estimator_name(&self) -> &'static str {
        CLASSIFIER
    }

    fn params(&self) -> Vec<Param> {
        vec![
            Param::new("strategy", self.strategy.as_str(), "prior"),
            Param::new(
                "random_state",
                self.random_state.to_param(),
                ParamValue::None,
            ),
            Param::new(
                "constant",
                self.constant
                    .as_ref()
                    .map_or(ParamValue::None, ClassifierConstant::to_param),
                ParamValue::None,
            ),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "strategy" => self.strategy = ClassifierStrategy::parse(&value)?,
            "random_state" => self.random_state = Seed::from_param(&value, CLASSIFIER)?,
            "constant" => self.constant = ClassifierConstant::from_param(&value)?,
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        // clone deep-copies a RandomState instance, as sklearn.base.clone does.
        let random_state =
            Seed::from_param(&self.random_state.to_param().clone(), CLASSIFIER).unwrap_or_default();
        Box::new(Self {
            strategy: self.strategy,
            random_state,
            constant: self.constant.clone(),
            fitted: None,
        })
    }

    /// Tags of scikit-learn 1.9.1, except `input_tags.sparse`, which is
    /// `false` because ferrikit does not support sparse input.
    fn tags(&self) -> Tags {
        let mut tags = Tags::base().classifier_mixin().multi_output_mixin();
        if let Some(classifier_tags) = tags.classifier_tags.as_mut() {
            classifier_tags.poor_score = true;
        }
        tags.no_validation = true;
        tags
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float, T: Label> FitSupervised<F, T> for DummyClassifier<T> {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_with_sample_weight(x, y, None)
    }
}

impl<F: Float, T: Label> PredictProba<F> for DummyClassifier<T> {
    /// As in scikit-learn, the features are not validated: only their
    /// number of rows is used.
    fn predict_proba(&self, x: ArrayView2<'_, F>) -> Result<Probabilities> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let n_samples = x.nrows();
        let rng = check_random_state(&self.random_state)?;
        let mut outputs = Vec::with_capacity(fitted.n_outputs);
        for k in 0..fitted.n_outputs {
            let prior = &fitted.class_prior[k];
            let n_classes = fitted.classes[k].len();
            let one_hot = |index: usize| {
                let mut out = Array2::<f64>::zeros((n_samples, n_classes));
                out.column_mut(index).fill(1.0);
                out
            };
            let out = match fitted.strategy {
                ClassifierStrategy::MostFrequent => one_hot(argmax(prior)),
                ClassifierStrategy::Prior => {
                    Array2::from_shape_fn((n_samples, n_classes), |(_, j)| prior[j])
                }
                ClassifierStrategy::Stratified => {
                    let counts = rng
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .multinomial(1, prior, Some(&[n_samples]))?;
                    Array2::from_shape_fn((n_samples, n_classes), |(i, j)| counts[[i, j]] as f64)
                }
                ClassifierStrategy::Uniform => {
                    Array2::from_elem((n_samples, n_classes), 1.0 / n_classes as f64)
                }
                ClassifierStrategy::Constant => {
                    let constant = self
                        .constant
                        .as_ref()
                        .map(ClassifierConstant::values)
                        .unwrap_or_default();
                    let mut out = Array2::<f64>::zeros((n_samples, n_classes));
                    for (j, class) in fitted.classes[k].iter().enumerate() {
                        if constant.get(k).is_some_and(|c| same(c, class)) {
                            out.column_mut(j).fill(1.0);
                        }
                    }
                    out
                }
            };
            outputs.push(out);
        }
        Ok(if fitted.n_outputs == 1 {
            Probabilities::Single(outputs.pop().expect("one output"))
        } else {
            Probabilities::PerOutput(outputs)
        })
    }
}

impl<F: Float, T: Label> Predict<F, T> for DummyClassifier<T> {
    /// As in scikit-learn, the features are not validated: only their
    /// number of rows is used.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let n_samples = x.nrows();
        let n_outputs = fitted.n_outputs;
        let rng = check_random_state(&self.random_state)?;
        let mut columns: Vec<Vec<T>> = Vec::with_capacity(n_outputs);
        match fitted.strategy {
            ClassifierStrategy::MostFrequent | ClassifierStrategy::Prior => {
                for k in 0..n_outputs {
                    let class = fitted.classes[k][argmax(&fitted.class_prior[k])].clone();
                    columns.push(vec![class; n_samples]);
                }
            }
            ClassifierStrategy::Stratified => {
                let probabilities = PredictProba::<F>::predict_proba(self, x)?;
                for (k, matrix) in probabilities.outputs().into_iter().enumerate() {
                    columns.push(
                        matrix
                            .rows()
                            .into_iter()
                            .map(|row| {
                                let row: Vec<f64> = row.to_vec();
                                fitted.classes[k][argmax(&row)].clone()
                            })
                            .collect(),
                    );
                }
            }
            ClassifierStrategy::Uniform => {
                let mut rng = rng.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                for k in 0..n_outputs {
                    let n_classes = fitted.classes[k].len() as i64;
                    let draws = rng.randint_array(0, n_classes, &[n_samples])?;
                    columns.push(
                        draws
                            .iter()
                            .map(|index| fitted.classes[k][*index as usize].clone())
                            .collect(),
                    );
                }
            }
            ClassifierStrategy::Constant => {
                let constant = self
                    .constant
                    .as_ref()
                    .map(ClassifierConstant::values)
                    .unwrap_or_default();
                for value in constant {
                    columns.push(vec![value; n_samples]);
                }
            }
        }
        if n_outputs == 1 {
            let column = columns.pop().expect("one output");
            return Ok(ArrayD::from_shape_vec(IxDyn(&[n_samples]), column).expect("one per sample"));
        }
        let values: Vec<T> = (0..n_samples)
            .flat_map(|i| columns.iter().map(move |column| column[i].clone()))
            .collect();
        Ok(
            ArrayD::from_shape_vec(IxDyn(&[n_samples, n_outputs]), values)
                .expect("one row per sample"),
        )
    }
}

impl<F: Float, T: Label> Score<F, T> for DummyClassifier<T> {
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

impl<T: Label> DynEstimator for DummyClassifier<T> {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let y = y.ok_or_else(|| {
            Error::invalid_input(format!(
                "Found input variables with inconsistent numbers of samples: [{}, 1]",
                x.nrows()
            ))
        })?;
        let y = y.labels::<T>(CLASSIFIER)?;
        with_features!(x, |x| self.fit_with_sample_weight(
            x,
            y,
            params.sample_weight
        ))
    }

    fn dyn_predict(&self, x: Features<'_>, mut output: Output<'_>) -> Option<Result<()>> {
        Some(with_features!(x, |x| {
            Predict::<_, T>::predict(self, x).and_then(|labels| output.put(labels, CLASSIFIER))
        }))
    }

    fn dyn_predict_proba(&self, x: Features<'_>) -> Option<Result<Probabilities>> {
        Some(with_features!(x, |x| PredictProba::predict_proba(self, x)))
    }

    fn dyn_predict_log_proba(&self, x: Features<'_>) -> Option<Result<Probabilities>> {
        Some(with_features!(x, |x| self.predict_log_proba(x)))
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
        let mut classes = || {
            let classes = self.classes()?;
            match classes {
                [classes] => output.put(
                    ndarray::Array1::from(classes.clone()).into_dyn(),
                    CLASSIFIER,
                ),
                _ => Err(Error::unsupported(
                    "classes_ of a multi-output DummyClassifier through a meta-estimator",
                )),
            }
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
    fn prior_predicts_the_most_frequent_class() {
        let x = Array2::<f64>::zeros((4, 1));
        let y = array![1_i64, 2, 2, 3].into_dyn();
        let mut classifier = DummyClassifier::<i64>::new();
        FitSupervised::<f64, i64>::fit(&mut classifier, x.view(), y.view()).unwrap();
        let predicted = Predict::<f64, i64>::predict(&classifier, x.view()).unwrap();
        assert_eq!(predicted, array![2, 2, 2, 2].into_dyn());
        assert_eq!(classifier.class_prior().unwrap(), &[vec![0.25, 0.5, 0.25]]);
    }

    #[test]
    fn repr_of_a_string_constant() {
        let classifier = DummyClassifier::<String>::new()
            .strategy(ClassifierStrategy::Constant)
            .constant(Some(ClassifierConstant::Scalar("a".to_owned())));
        assert_eq!(
            classifier.repr(),
            "DummyClassifier(constant='a', strategy='constant')"
        );
    }

    #[test]
    fn clone_copies_a_shared_random_state() {
        let shared = std::sync::Arc::new(std::sync::Mutex::new(
            ferrikit_core::RandomState::new(0).unwrap(),
        ));
        let classifier = DummyClassifier::<i64>::new().random_state(Seed::Shared(shared.clone()));
        let copy = classifier.clone_unfitted();
        let params = copy.get_params(false);
        let random_state = &params.iter().find(|(k, _)| k == "random_state").unwrap().1;
        match random_state {
            ParamValue::RandomState(state) => assert!(!std::sync::Arc::ptr_eq(state, &shared)),
            other => panic!("unexpected {other}"),
        }
    }
}
