//! The discrete naive Bayes classifiers of `sklearn.naive_bayes`:
//! [`MultinomialNB`], [`ComplementNB`], [`BernoulliNB`] and
//! [`CategoricalNB`].
//!
//! They share `_BaseDiscreteNB`: class and feature counts, weighted by the
//! sample weights, updated by `fit` and `partial_fit`, then smoothed by
//! `alpha`. Counts and probabilities are `float64` whatever the type of the
//! data, as in scikit-learn. Sums follow the order of NumPy; the matrix
//! products, which scikit-learn hands to BLAS, are summed in order, so
//! their last bits may differ.

use ferrikit_core::dynamic::{DynEstimator, Features, FitParams, Output, Target, requires_y};
use ferrikit_core::multiclass::{TargetType, UniqueLabels, type_of_target, unique_labels};
use ferrikit_core::validation::{
    CheckOptions, check_array, check_is_fitted, check_n_features, check_sample_weight, check_x_y,
    column_or_1d,
};
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Label, Param, ParamValue, Predict, PredictProba,
    Probabilities, Result, Score, Tags, Warning, warn, with_features,
};
use ferrikit_metrics::classifier_score;
use ferrikit_numeric::reduce::pairwise_sum;
use ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, IxDyn};

use super::common::{argmax_rows, column_sums, log_proba};

/// The `alpha` parameter: additive smoothing.
#[derive(Debug, Clone, PartialEq)]
pub enum Alpha {
    /// The same smoothing for every feature.
    Scalar(f64),
    /// One smoothing per feature.
    PerFeature(Vec<f64>),
}

impl Alpha {
    fn to_param(&self) -> ParamValue {
        match self {
            Self::Scalar(a) => ParamValue::Float(*a),
            Self::PerFeature(values) => {
                ParamValue::List(values.iter().map(|v| ParamValue::Float(*v)).collect())
            }
        }
    }

    fn min(&self) -> f64 {
        match self {
            Self::Scalar(a) => *a,
            Self::PerFeature(values) => values.iter().copied().fold(f64::INFINITY, f64::min),
        }
    }

    fn at(&self, j: usize) -> f64 {
        match self {
            Self::Scalar(a) => *a,
            Self::PerFeature(values) => values[j],
        }
    }
}

/// What makes each classifier.
#[derive(Debug, Clone, PartialEq)]
enum Kind {
    Multinomial,
    Complement {
        norm: bool,
    },
    Bernoulli {
        binarize: Option<f64>,
    },
    /// `None`, an `int` or a list, kept for the representation.
    Categorical {
        min_categories: ParamValue,
    },
}

impl Kind {
    fn name(&self) -> &'static str {
        match self {
            Self::Multinomial => "MultinomialNB",
            Self::Complement { .. } => "ComplementNB",
            Self::Bernoulli { .. } => "BernoulliNB",
            Self::Categorical { .. } => "CategoricalNB",
        }
    }

    fn checks_non_negative(&self) -> bool {
        !matches!(self, Self::Bernoulli { .. })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Counts {
    Features {
        feature_count: Array2<f64>,
        feature_all: Option<Array1<f64>>,
        feature_log_prob: Array2<f64>,
    },
    Categories {
        category_count: Vec<Array2<f64>>,
        n_categories: Vec<i64>,
        feature_log_prob: Vec<Array2<f64>>,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct Fitted<T> {
    classes: Vec<T>,
    n_features_in: usize,
    class_count: Vec<f64>,
    class_log_prior: Vec<f64>,
    counts: Counts,
}

/// The state and parameters shared by the four classifiers.
#[derive(Debug, Clone)]
struct Core<T: Label> {
    alpha: Alpha,
    force_alpha: bool,
    fit_prior: bool,
    class_prior: Option<Vec<f64>>,
    kind: Kind,
    fitted: Option<Fitted<T>>,
}

fn number(value: &ParamValue) -> Option<f64> {
    match value {
        ParamValue::Int(v) => Some(*v as f64),
        ParamValue::Float(v) => Some(*v),
        _ => None,
    }
}

fn numbers(value: &ParamValue) -> Option<Vec<f64>> {
    match value {
        ParamValue::List(items) | ParamValue::Tuple(items) => items.iter().map(number).collect(),
        _ => None,
    }
}

impl<T: Label> Core<T> {
    fn new(kind: Kind) -> Self {
        Self {
            alpha: Alpha::Scalar(1.0),
            force_alpha: true,
            fit_prior: true,
            class_prior: None,
            kind,
            fitted: None,
        }
    }

    fn name(&self) -> &'static str {
        self.kind.name()
    }

    fn fitted(&self) -> Result<&Fitted<T>> {
        self.fitted
            .as_ref()
            .ok_or_else(|| Error::not_fitted(self.name()))
    }

    fn params(&self) -> Vec<Param> {
        let mut params = vec![
            Param::new("alpha", self.alpha.to_param(), 1.0),
            Param::new(
                "class_prior",
                self.class_prior.as_ref().map_or(ParamValue::None, |p| {
                    ParamValue::List(p.iter().map(|v| ParamValue::Float(*v)).collect())
                }),
                ParamValue::None,
            ),
            Param::new("fit_prior", self.fit_prior, true),
            Param::new("force_alpha", self.force_alpha, true),
        ];
        match &self.kind {
            Kind::Multinomial => {}
            Kind::Complement { norm } => params.push(Param::new("norm", *norm, false)),
            Kind::Bernoulli { binarize } => params.push(Param::new(
                "binarize",
                binarize.map_or(ParamValue::None, ParamValue::Float),
                0.0,
            )),
            Kind::Categorical { min_categories } => params.push(Param::new(
                "min_categories",
                min_categories.clone(),
                ParamValue::None,
            )),
        }
        params
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let estimator = self.name();
        let categorical = matches!(self.kind, Kind::Categorical { .. });
        match name {
            "alpha" => {
                self.alpha = match (number(&value), numbers(&value)) {
                    (Some(a), _) => Alpha::Scalar(a),
                    (None, Some(values)) if !categorical => Alpha::PerFeature(values),
                    _ => {
                        let expected = if categorical {
                            "a float in the range [0.0, inf)"
                        } else {
                            "a float in the range [0.0, inf) or an array-like"
                        };
                        return Err(value.type_error(estimator, name, expected));
                    }
                }
            }
            "class_prior" => {
                self.class_prior = match &value {
                    ParamValue::None => None,
                    other => Some(numbers(other).ok_or_else(|| {
                        other.type_error(estimator, name, "an array-like or None")
                    })?),
                }
            }
            "fit_prior" | "force_alpha" | "norm" => {
                let flag = match value {
                    ParamValue::Bool(b) => b,
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "an instance of 'bool' or an instance of 'numpy.bool'",
                        ));
                    }
                };
                match name {
                    "fit_prior" => self.fit_prior = flag,
                    "force_alpha" => self.force_alpha = flag,
                    _ => {
                        if let Kind::Complement { norm } = &mut self.kind {
                            *norm = flag;
                        }
                    }
                }
            }
            "binarize" => {
                let binarize = match &value {
                    ParamValue::None => None,
                    other => Some(
                        number(other)
                            .ok_or_else(|| other.type_error(estimator, name, "None or a float"))?,
                    ),
                };
                if let Kind::Bernoulli { binarize: b } = &mut self.kind {
                    *b = binarize;
                }
            }
            "min_categories" => {
                let valid = matches!(
                    value,
                    ParamValue::None
                        | ParamValue::Int(_)
                        | ParamValue::List(_)
                        | ParamValue::Tuple(_)
                );
                if !valid {
                    return Err(value.type_error(
                        estimator,
                        name,
                        "None, an array-like or an int in the range [1, inf)",
                    ));
                }
                if let Kind::Categorical { min_categories } = &mut self.kind {
                    *min_categories = value;
                }
            }
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn validate_params(&self) -> Result<()> {
        let estimator = self.name();
        if let Alpha::Scalar(a) = self.alpha
            && (a.is_nan() || a < 0.0)
        {
            let expected = if matches!(self.kind, Kind::Categorical { .. }) {
                "a float in the range [0.0, inf)"
            } else {
                "a float in the range [0.0, inf) or an array-like"
            };
            return Err(self
                .alpha
                .to_param()
                .type_error(estimator, "alpha", expected));
        }
        if let Kind::Categorical {
            min_categories: ParamValue::Int(n),
        } = &self.kind
            && *n < 1
        {
            return Err(ParamValue::Int(*n).type_error(
                estimator,
                "min_categories",
                "None, an array-like or an int in the range [1, inf)",
            ));
        }
        Ok(())
    }

    /// `_check_alpha`: the smoothing, raised to `1e-10` with a warning when
    /// it is smaller and `force_alpha` is false.
    fn check_alpha(&self, n_features: usize) -> Result<Alpha> {
        if let Alpha::PerFeature(values) = &self.alpha {
            if values.len() != n_features {
                return Err(Error::invalid_input(format!(
                    "When alpha is an array, it should contains `n_features`. Got {} elements \
                     instead of {n_features}.",
                    values.len()
                )));
            }
            if self.alpha.min() < 0.0 {
                return Err(Error::invalid_input(
                    "All values in alpha must be greater than 0.",
                ));
            }
        }
        const LOWER: f64 = 1e-10;
        if self.alpha.min() < LOWER && !self.force_alpha {
            warn(Warning::User {
                message: "alpha too small will result in numeric errors, setting alpha = 1.0e-10. \
                          Use `force_alpha=True` to keep alpha unchanged."
                    .to_owned(),
            });
            return Ok(match &self.alpha {
                Alpha::Scalar(a) => Alpha::Scalar(a.max(LOWER)),
                Alpha::PerFeature(values) => {
                    Alpha::PerFeature(values.iter().map(|a| a.max(LOWER)).collect())
                }
            });
        }
        Ok(self.alpha.clone())
    }

    /// The samples as `float64`, validated as by `_check_X_y` or
    /// `_check_X`: binarized for `BernoulliNB`, truncated to integers for
    /// `CategoricalNB`.
    fn prepare<F: Float>(&self, x: ArrayView2<'_, F>) -> Array2<f64> {
        let x = x.mapv(Float::as_f64);
        match &self.kind {
            Kind::Bernoulli {
                binarize: Some(threshold),
            } => x.mapv(|v| if v > *threshold { 1.0 } else { 0.0 }),
            Kind::Categorical { .. } => x.mapv(f64::trunc),
            _ => x,
        }
    }

    fn check_non_negative(&self, x: &Array2<f64>) -> Result<()> {
        if x.iter().any(|v| *v < 0.0) {
            return Err(Error::invalid_input(format!(
                "Negative values in data passed to {} (input X).",
                self.name()
            )));
        }
        Ok(())
    }

    fn unique_classes(y: &Array1<T>) -> Result<Vec<T>> {
        match unique_labels(&[y.view().into_dyn()])? {
            UniqueLabels::Labels(classes) => Ok(classes),
            UniqueLabels::IndicatorColumns(_) => Err(Error::invalid_input(
                "Multioutput target data is not supported with label binarization",
            )),
        }
    }

    fn fit<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.fitted = None;
        self.validate_params()?;
        let name = self.name();
        let y = column_or_1d(y, true)?;
        check_x_y(x, y.view(), false, &CheckOptions::for_estimator(name))?;
        let classes = Self::unique_classes(&y)?;
        let indicator = Self::binarize_labels(&classes, y.view(), true)?;
        self.update(x, indicator, classes, sample_weight, true)
    }

    fn partial_fit<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        classes: Option<&[T]>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.validate_params()?;
        let name = self.name();
        let first_call = self.fitted.is_none();
        let y = column_or_1d(y, true)?;
        check_x_y(x, y.view(), false, &CheckOptions::for_estimator(name))?;
        if let (false, Some(fitted)) = (first_call, &self.fitted) {
            check_n_features(name, fitted.n_features_in, x.ncols())?;
        }
        let classes = match (classes, &self.fitted) {
            (None, None) => {
                return Err(Error::invalid_input(
                    "classes must be passed on the first call to partial_fit.",
                ));
            }
            (None, Some(fitted)) => fitted.classes.clone(),
            (Some(given), fitted) => {
                let given = Self::unique_classes(&Array1::from(given.to_vec()))?;
                if let Some(fitted) = fitted {
                    let same = given.len() == fitted.classes.len()
                        && given
                            .iter()
                            .zip(&fitted.classes)
                            .all(|(a, b)| a.label_cmp(b) == std::cmp::Ordering::Equal);
                    if !same {
                        // scikit-learn prints both arrays.
                        return Err(Error::invalid_input(format!(
                            "`classes` holds {} classes that are not the same as on last call \
                             to partial_fit, which had {}.",
                            given.len(),
                            fitted.classes.len()
                        )));
                    }
                }
                given
            }
        };
        let indicator = Self::binarize_labels(&classes, y.view(), false)?;
        let first = self.fitted.is_none();
        self.update(x, indicator, classes, sample_weight, first)
    }

    /// The class indicator matrix of `y`, as `LabelBinarizer` in `fit` and
    /// `label_binarize` in `partial_fit`, with two columns for two classes
    /// and a column of ones for a single class. In `partial_fit`, labels
    /// that are not classes count for no class, or for the first of two
    /// classes when `y` is binary, as in scikit-learn.
    fn binarize_labels(classes: &[T], y: ArrayView1<'_, T>, fit: bool) -> Result<Array2<f64>> {
        let n_classes = classes.len();
        let mut out = Array2::<f64>::zeros((y.len(), n_classes.max(1)));
        if n_classes == 1 {
            out.fill(1.0);
            return Ok(out);
        }
        let binary = if fit {
            n_classes == 2
        } else {
            let target = type_of_target(y, "y", false)?;
            if !matches!(target, TargetType::Binary | TargetType::Multiclass) {
                return Err(Error::invalid_input(format!(
                    "{} target data is not supported with label binarization",
                    target.as_str()
                )));
            }
            n_classes == 2 && target == TargetType::Binary
        };
        for (i, label) in y.iter().enumerate() {
            match classes.binary_search_by(|c| c.label_cmp(label)) {
                Ok(c) => out[[i, c]] = 1.0,
                Err(_) if binary => out[[i, 0]] = 1.0,
                Err(_) => {}
            }
        }
        Ok(out)
    }

    fn update<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        mut indicator: Array2<f64>,
        classes: Vec<T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
        first_call: bool,
    ) -> Result<()> {
        let n_features = x.ncols();
        if let Some(w) = sample_weight {
            let w = check_sample_weight(Some(w), x.nrows())?;
            for (mut row, weight) in indicator.rows_mut().into_iter().zip(w.iter()) {
                row.mapv_inplace(|v| v * weight);
            }
        }
        let x = self.prepare(x);
        let n_classes = classes.len();
        let (mut class_count, mut counts) = match (first_call, self.fitted.clone()) {
            (false, Some(fitted)) => (fitted.class_count, fitted.counts),
            _ => (
                vec![0.0; n_classes],
                match self.kind {
                    Kind::Categorical { .. } => Counts::Categories {
                        category_count: vec![Array2::zeros((n_classes, 0)); n_features],
                        n_categories: vec![0; n_features],
                        feature_log_prob: Vec::new(),
                    },
                    _ => Counts::Features {
                        feature_count: Array2::zeros((n_classes, n_features)),
                        feature_all: None,
                        feature_log_prob: Array2::zeros((n_classes, n_features)),
                    },
                },
            ),
        };
        // _count
        if self.kind.checks_non_negative() {
            self.check_non_negative(&x)?;
        }
        for (count, add) in class_count.iter_mut().zip(column_sums(&indicator)) {
            *count += add;
        }
        match &mut counts {
            Counts::Features {
                feature_count,
                feature_all,
                ..
            } => {
                for c in 0..n_classes {
                    for j in 0..n_features {
                        let mut sum = 0.0;
                        for i in 0..x.nrows() {
                            sum += indicator[[i, c]] * x[[i, j]];
                        }
                        feature_count[[c, j]] += sum;
                    }
                }
                if matches!(self.kind, Kind::Complement { .. }) {
                    *feature_all = Some(Array1::from(column_sums(feature_count)));
                }
            }
            Counts::Categories {
                category_count,
                n_categories,
                ..
            } => {
                *n_categories = self.validate_n_categories(&x)?;
                for (i, cat_count) in category_count.iter_mut().enumerate() {
                    let needed = n_categories[i] as usize;
                    if needed > cat_count.ncols() {
                        let old = cat_count.clone();
                        *cat_count = Array2::from_shape_fn((n_classes, needed), |(c, k)| {
                            if k < old.ncols() { old[[c, k]] } else { 0.0 }
                        });
                    }
                    for c in 0..n_classes {
                        let mut bins = vec![0.0; cat_count.ncols()];
                        for s in 0..x.nrows() {
                            let y = indicator[[s, c]];
                            if y != 0.0 {
                                bins[x[[s, i]] as usize] += y;
                            }
                        }
                        for (k, add) in bins.into_iter().enumerate() {
                            cat_count[[c, k]] += add;
                        }
                    }
                }
            }
        }
        let alpha = self.check_alpha(n_features)?;
        // _update_feature_log_prob
        match &mut counts {
            Counts::Features {
                feature_count,
                feature_all,
                feature_log_prob,
            } => {
                *feature_log_prob = self.feature_log_prob(
                    feature_count,
                    feature_all.as_ref(),
                    &class_count,
                    &alpha,
                )?;
            }
            Counts::Categories {
                category_count,
                feature_log_prob,
                ..
            } => {
                let a = alpha.at(0);
                *feature_log_prob = category_count
                    .iter()
                    .map(|count| {
                        let smoothed = count.mapv(|v| v + a);
                        let mut out = smoothed.mapv(f64::ln);
                        for (mut row, source) in out.rows_mut().into_iter().zip(smoothed.rows()) {
                            let total = pairwise_sum(&source.to_vec()).ln();
                            row.mapv_inplace(|v| v - total);
                        }
                        out
                    })
                    .collect();
            }
        }
        // _update_class_log_prior
        let class_log_prior = match &self.class_prior {
            Some(prior) => {
                if prior.len() != n_classes {
                    return Err(Error::invalid_input(
                        "Number of priors must match number of classes.",
                    ));
                }
                prior.iter().map(|p| p.ln()).collect()
            }
            None if self.fit_prior => {
                let total = pairwise_sum(&class_count).ln();
                class_count.iter().map(|c| c.ln() - total).collect()
            }
            None => vec![-(n_classes as f64).ln(); n_classes],
        };
        self.fitted = Some(Fitted {
            classes,
            n_features_in: n_features,
            class_count,
            class_log_prior,
            counts,
        });
        Ok(())
    }

    fn feature_log_prob(
        &self,
        feature_count: &Array2<f64>,
        feature_all: Option<&Array1<f64>>,
        class_count: &[f64],
        alpha: &Alpha,
    ) -> Result<Array2<f64>> {
        let (n_classes, n_features) = feature_count.dim();
        let row_sums = |a: &Array2<f64>| -> Vec<f64> {
            a.rows()
                .into_iter()
                .map(|r| pairwise_sum(&r.to_vec()))
                .collect()
        };
        Ok(match &self.kind {
            Kind::Multinomial => {
                let smoothed = Array2::from_shape_fn(feature_count.dim(), |(c, j)| {
                    feature_count[[c, j]] + alpha.at(j)
                });
                let totals = row_sums(&smoothed);
                Array2::from_shape_fn(smoothed.dim(), |(c, j)| {
                    smoothed[[c, j]].ln() - totals[c].ln()
                })
            }
            Kind::Complement { norm } => {
                let all = feature_all.expect("counted");
                let comp = Array2::from_shape_fn((n_classes, n_features), |(c, j)| {
                    all[j] + alpha.at(j) - feature_count[[c, j]]
                });
                let totals = row_sums(&comp);
                let logged =
                    Array2::from_shape_fn(comp.dim(), |(c, j)| (comp[[c, j]] / totals[c]).ln());
                if *norm {
                    let summed = row_sums(&logged);
                    Array2::from_shape_fn(logged.dim(), |(c, j)| logged[[c, j]] / summed[c])
                } else {
                    logged.mapv(|v| -v)
                }
            }
            Kind::Bernoulli { .. } => {
                let Alpha::Scalar(a) = alpha else {
                    return Err(Error::unsupported(
                        "BernoulliNB with one alpha per feature, which scikit-learn adds to the \
                         class counts",
                    ));
                };
                Array2::from_shape_fn(feature_count.dim(), |(c, j)| {
                    (feature_count[[c, j]] + a).ln() - (class_count[c] + a * 2.0).ln()
                })
            }
            Kind::Categorical { .. } => unreachable!("categories are counted apart"),
        })
    }

    /// `_validate_n_categories`: the number of categories of each feature,
    /// from the largest value of the batch and `min_categories`.
    fn validate_n_categories(&self, x: &Array2<f64>) -> Result<Vec<i64>> {
        let from_x: Vec<i64> = (0..x.ncols())
            .map(|j| x.column(j).iter().fold(0.0_f64, |m, v| m.max(*v)) as i64 + 1)
            .collect();
        let Kind::Categorical { min_categories } = &self.kind else {
            unreachable!("only for CategoricalNB")
        };
        let minimum: Vec<ParamValue> = match min_categories {
            ParamValue::None => return Ok(from_x),
            ParamValue::List(items) | ParamValue::Tuple(items) => items.clone(),
            other => vec![other.clone()],
        };
        let dtype = if minimum.iter().all(|v| matches!(v, ParamValue::Int(_))) {
            None
        } else if minimum.iter().all(|v| matches!(v, ParamValue::Bool(_))) {
            Some("bool")
        } else {
            Some("float64")
        };
        if let Some(dtype) = dtype {
            return Err(Error::invalid_input(format!(
                "'min_categories' should have integral type. Got {dtype} instead."
            )));
        }
        let minimum: Vec<i64> = minimum
            .iter()
            .map(|v| match v {
                ParamValue::Int(i) => *i,
                _ => unreachable!("integers"),
            })
            .collect();
        let scalar = matches!(min_categories, ParamValue::Int(_));
        if !scalar && minimum.len() != 1 && minimum.len() != from_x.len() {
            return Err(Error::invalid_input(format!(
                "operands could not be broadcast together with shapes ({},) ({},) ",
                from_x.len(),
                minimum.len()
            )));
        }
        Ok(from_x
            .iter()
            .enumerate()
            .map(|(j, n)| (*n).max(minimum[if minimum.len() == 1 { 0 } else { j }]))
            .collect())
    }

    /// `_check_X` of the predict methods.
    fn checked<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<(&Fitted<T>, Array2<f64>)> {
        let name = self.name();
        check_is_fitted_core(self.fitted.is_some(), name)?;
        let fitted = self.fitted()?;
        check_array(x, &CheckOptions::for_estimator(name))?;
        check_n_features(name, fitted.n_features_in, x.ncols())?;
        let x = self.prepare(x);
        if matches!(self.kind, Kind::Categorical { .. }) {
            self.check_non_negative(&x)?;
        }
        Ok((fitted, x))
    }

    fn joint_log_likelihood<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<Array2<f64>> {
        let (fitted, x) = self.checked(x)?;
        let n_classes = fitted.classes.len();
        let dot = |flp: &Array2<f64>| {
            Array2::from_shape_fn((x.nrows(), n_classes), |(q, c)| {
                let mut sum = 0.0;
                for j in 0..x.ncols() {
                    sum += x[[q, j]] * flp[[c, j]];
                }
                sum
            })
        };
        let prior = &fitted.class_log_prior;
        Ok(match (&self.kind, &fitted.counts) {
            (
                Kind::Multinomial,
                Counts::Features {
                    feature_log_prob, ..
                },
            ) => {
                let mut jll = dot(feature_log_prob);
                for mut row in jll.rows_mut() {
                    for (v, p) in row.iter_mut().zip(prior) {
                        *v += p;
                    }
                }
                jll
            }
            (
                Kind::Complement { .. },
                Counts::Features {
                    feature_log_prob, ..
                },
            ) => {
                let mut jll = dot(feature_log_prob);
                if n_classes == 1 {
                    jll.mapv_inplace(|v| v + prior[0]);
                }
                jll
            }
            (
                Kind::Bernoulli { .. },
                Counts::Features {
                    feature_log_prob, ..
                },
            ) => {
                let neg = feature_log_prob.mapv(|v| (1.0 - v.exp()).ln());
                let mut jll = dot(&(feature_log_prob - &neg));
                let offset: Vec<f64> = neg
                    .rows()
                    .into_iter()
                    .zip(prior)
                    .map(|(row, p)| p + pairwise_sum(&row.to_vec()))
                    .collect();
                for mut row in jll.rows_mut() {
                    for (v, o) in row.iter_mut().zip(&offset) {
                        *v += o;
                    }
                }
                jll
            }
            (
                Kind::Categorical { .. },
                Counts::Categories {
                    feature_log_prob, ..
                },
            ) => {
                let mut jll = Array2::<f64>::zeros((x.nrows(), n_classes));
                for (i, flp) in feature_log_prob.iter().enumerate() {
                    let width = flp.ncols();
                    if let Some(v) = x.column(i).iter().find(|v| **v as usize >= width) {
                        return Err(Error::index(format!(
                            "index {} is out of bounds for axis 1 with size {width}",
                            *v as i64
                        )));
                    }
                    for q in 0..x.nrows() {
                        let k = x[[q, i]] as usize;
                        for c in 0..n_classes {
                            jll[[q, c]] += flp[[c, k]];
                        }
                    }
                }
                for mut row in jll.rows_mut() {
                    for (v, p) in row.iter_mut().zip(prior) {
                        *v += p;
                    }
                }
                jll
            }
            _ => unreachable!("counts follow the kind"),
        })
    }

    fn predict<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        let jll = self.joint_log_likelihood(x)?;
        let classes = &self.fitted()?.classes;
        let labels: Vec<T> = argmax_rows(&jll)
            .into_iter()
            .map(|best| classes[best].clone())
            .collect();
        Ok(ArrayD::from_shape_vec(IxDyn(&[labels.len()]), labels).expect("one label per row"))
    }

    fn tags(&self) -> Tags {
        let mut tags = Tags::base().classifier_mixin();
        if let Some(classifier) = tags.classifier_tags.as_mut() {
            classifier.poor_score = true;
        }
        match self.kind {
            Kind::Multinomial | Kind::Complement { .. } => tags.input_tags.positive_only = true,
            Kind::Categorical { .. } => {
                tags.input_tags.positive_only = true;
                tags.input_tags.categorical = true;
            }
            Kind::Bernoulli { .. } => {}
        }
        tags
    }
}

fn check_is_fitted_core(fitted: bool, name: &str) -> Result<()> {
    if fitted {
        Ok(())
    } else {
        Err(Error::not_fitted(name))
    }
}

macro_rules! discrete_nb {
    ($(#[$doc:meta])* $name:ident, $kind:expr) => {
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $name<T: Label> {
            core: Core<T>,
        }

        impl<T: Label> Default for $name<T> {
            fn default() -> Self {
                Self { core: Core::new($kind) }
            }
        }

        impl<T: Label> $name<T> {
            /// A classifier with the default parameters.
            pub fn new() -> Self {
                Self::default()
            }

            /// Sets `alpha`.
            pub fn alpha(mut self, alpha: Alpha) -> Self {
                self.core.alpha = alpha;
                self
            }

            /// Sets `force_alpha`.
            pub fn force_alpha(mut self, force_alpha: bool) -> Self {
                self.core.force_alpha = force_alpha;
                self
            }

            /// Sets `fit_prior`.
            pub fn fit_prior(mut self, fit_prior: bool) -> Self {
                self.core.fit_prior = fit_prior;
                self
            }

            /// Sets `class_prior`.
            pub fn class_prior(mut self, class_prior: Option<Vec<f64>>) -> Self {
                self.core.class_prior = class_prior;
                self
            }

            /// Fits on `x` and `y`, with optional sample weights, as
            /// `fit(X, y, sample_weight)`.
            pub fn fit_with_sample_weight<F: Float>(
                &mut self,
                x: ArrayView2<'_, F>,
                y: ArrayViewD<'_, T>,
                sample_weight: Option<ArrayView1<'_, f64>>,
            ) -> Result<()> {
                self.core.fit(x, y, sample_weight)
            }

            /// Fits on one more batch, as `partial_fit(X, y, classes,
            /// sample_weight)`. `classes` must be given at the first call.
            pub fn partial_fit<F: Float>(
                &mut self,
                x: ArrayView2<'_, F>,
                y: ArrayViewD<'_, T>,
                classes: Option<&[T]>,
                sample_weight: Option<ArrayView1<'_, f64>>,
            ) -> Result<()> {
                self.core.partial_fit(x, y, classes, sample_weight)
            }

            /// Number of features seen during `fit`, as `n_features_in_`.
            pub fn n_features_in(&self) -> Result<usize> {
                Ok(self.core.fitted()?.n_features_in)
            }

            /// Sorted classes, as `classes_`.
            pub fn classes(&self) -> Result<&[T]> {
                Ok(&self.core.fitted()?.classes)
            }

            /// Number or total weight of the samples of each class, as
            /// `class_count_`.
            pub fn class_count(&self) -> Result<&[f64]> {
                Ok(&self.core.fitted()?.class_count)
            }

            /// Logarithm of the prior of each class, as `class_log_prior_`.
            pub fn class_log_prior(&self) -> Result<&[f64]> {
                Ok(&self.core.fitted()?.class_log_prior)
            }

            /// Joint log probabilities `log P(x, y)` of each class, as
            /// `predict_joint_log_proba`.
            pub fn predict_joint_log_proba<F: Float>(
                &self,
                x: ArrayView2<'_, F>,
            ) -> Result<Array2<f64>> {
                self.core.joint_log_likelihood(x)
            }

            /// Logarithm of the class probabilities, as
            /// `predict_log_proba`.
            pub fn predict_log_proba<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<Array2<f64>> {
                self.core.joint_log_likelihood(x).map(|jll| log_proba(&jll))
            }
        }

        impl<T: Label> Estimator for $name<T> {
            fn estimator_name(&self) -> &'static str {
                self.core.name()
            }

            fn python_module(&self) -> Option<&'static str> {
                Some("sklearn.naive_bayes")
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
                self.core.params()
            }

            fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
                self.core.set_param(name, value)
            }

            fn clone_unfitted(&self) -> Box<dyn Estimator> {
                let mut core = self.core.clone();
                core.fitted = None;
                Box::new(Self { core })
            }

            /// Tags of scikit-learn 1.9.1, except `input_tags.sparse`, which
            /// is `false` because ferrikit does not support sparse input.
            fn tags(&self) -> Tags {
                self.core.tags()
            }

            fn is_fitted(&self) -> bool {
                self.core.fitted.is_some()
            }
        }

        impl<F: Float, T: Label> FitSupervised<F, T> for $name<T> {
            fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
                self.core.fit(x, y, None)
            }
        }

        impl<F: Float, T: Label> PredictProba<F> for $name<T> {
            /// `exp(predict_log_proba(X))`.
            fn predict_proba(&self, x: ArrayView2<'_, F>) -> Result<Probabilities> {
                self.predict_log_proba(x)
                    .map(|log| Probabilities::Single(log.mapv(f64::exp)))
            }
        }

        impl<F: Float, T: Label> Predict<F, T> for $name<T> {
            /// The class of the largest joint log likelihood.
            fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
                check_is_fitted(self, None)?;
                self.core.predict(x)
            }
        }

        impl<F: Float, T: Label> Score<F, T> for $name<T> {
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

        impl<T: Label> DynEstimator for $name<T> {
            fn dyn_fit(
                &mut self,
                x: Features<'_>,
                y: Option<Target<'_>>,
                params: &FitParams<'_>,
            ) -> Result<()> {
                let name = self.core.name();
                let y = y.ok_or_else(|| requires_y(name))?;
                let y = y.labels::<T>(name)?;
                with_features!(x, |x| self.core.fit(x, y, params.sample_weight))
            }

            fn dyn_predict(&self, x: Features<'_>, mut output: Output<'_>) -> Option<Result<()>> {
                let name = self.core.name();
                Some(with_features!(x, |x| {
                    Predict::<_, T>::predict(self, x).and_then(|labels| output.put(labels, name))
                }))
            }

            fn dyn_predict_proba(&self, x: Features<'_>) -> Option<Result<Probabilities>> {
                Some(with_features!(x, |x| PredictProba::predict_proba(self, x)))
            }

            fn dyn_predict_log_proba(&self, x: Features<'_>) -> Option<Result<Probabilities>> {
                Some(with_features!(x, |x| self
                    .predict_log_proba(x)
                    .map(Probabilities::Single)))
            }

            fn dyn_score(
                &self,
                x: Features<'_>,
                y: Target<'_>,
                sample_weight: Option<ArrayView1<'_, f64>>,
            ) -> Option<Result<f64>> {
                let score = || {
                    let y = y.labels::<T>(self.core.name())?;
                    with_features!(x, |x| Score::score(self, x, y, sample_weight))
                };
                Some(score())
            }

            fn dyn_classes(&self, mut output: Output<'_>) -> Option<Result<()>> {
                let mut classes = || {
                    let classes = self.classes()?.to_vec();
                    output.put(Array1::from(classes).into_dyn(), self.core.name())
                };
                Some(classes())
            }

            fn dyn_n_features_in(&self) -> Option<Result<usize>> {
                Some(self.n_features_in())
            }
        }
    };
}

discrete_nb!(
    /// Naive Bayes classifier for multinomial models, such as word counts,
    /// as `sklearn.naive_bayes.MultinomialNB`. See the [module
    /// documentation](super).
    MultinomialNB,
    Kind::Multinomial
);

discrete_nb!(
    /// Complement naive Bayes classifier, as
    /// `sklearn.naive_bayes.ComplementNB`. See the [module
    /// documentation](super).
    ComplementNB,
    Kind::Complement { norm: false }
);

discrete_nb!(
    /// Naive Bayes classifier for binary features, as
    /// `sklearn.naive_bayes.BernoulliNB`. See the [module
    /// documentation](super). One `alpha` per feature returns
    /// [`Error::Unsupported`]: scikit-learn adds it to the class counts,
    /// which have one value per class.
    BernoulliNB,
    Kind::Bernoulli { binarize: Some(0.0) }
);

discrete_nb!(
    /// Naive Bayes classifier for categorical features coded as `0`, `1`,
    /// ..., as `sklearn.naive_bayes.CategoricalNB`. See the [module
    /// documentation](super). Values are truncated to integers, as
    /// scikit-learn converts them; non-finite values are rejected, where
    /// scikit-learn converts them to arbitrary integers.
    CategoricalNB,
    Kind::Categorical {
        min_categories: ParamValue::None
    }
);

macro_rules! feature_counts {
    ($name:ident) => {
        impl<T: Label> $name<T> {
            /// Number or weight of the occurrences of each feature in each
            /// class, as `feature_count_`.
            pub fn feature_count(&self) -> Result<&Array2<f64>> {
                match &self.core.fitted()?.counts {
                    Counts::Features { feature_count, .. } => Ok(feature_count),
                    Counts::Categories { .. } => unreachable!("features are counted"),
                }
            }

            /// Empirical log probability of each feature given a class, as
            /// `feature_log_prob_`.
            pub fn feature_log_prob(&self) -> Result<&Array2<f64>> {
                match &self.core.fitted()?.counts {
                    Counts::Features {
                        feature_log_prob, ..
                    } => Ok(feature_log_prob),
                    Counts::Categories { .. } => unreachable!("features are counted"),
                }
            }
        }
    };
}

feature_counts!(MultinomialNB);
feature_counts!(ComplementNB);
feature_counts!(BernoulliNB);

impl<T: Label> ComplementNB<T> {
    /// Sets `norm`, the second normalization of the weights.
    pub fn norm(mut self, norm: bool) -> Self {
        self.core.kind = Kind::Complement { norm };
        self
    }

    /// Number or weight of the occurrences of each feature, as
    /// `feature_all_`.
    pub fn feature_all(&self) -> Result<&Array1<f64>> {
        match &self.core.fitted()?.counts {
            Counts::Features {
                feature_all: Some(all),
                ..
            } => Ok(all),
            _ => unreachable!("ComplementNB counts all features"),
        }
    }
}

impl<T: Label> BernoulliNB<T> {
    /// Sets `binarize`, the threshold above which a feature is one; `None`
    /// takes the data as already binary.
    pub fn binarize(mut self, binarize: Option<f64>) -> Self {
        self.core.kind = Kind::Bernoulli { binarize };
        self
    }
}

impl<T: Label> CategoricalNB<T> {
    /// Sets `min_categories`: `None`, an `int` or a list of `int`.
    pub fn min_categories(mut self, min_categories: ParamValue) -> Self {
        self.core.kind = Kind::Categorical { min_categories };
        self
    }

    /// Number or weight of the samples of each class in each category, one
    /// matrix per feature, as `category_count_`.
    pub fn category_count(&self) -> Result<&[Array2<f64>]> {
        match &self.core.fitted()?.counts {
            Counts::Categories { category_count, .. } => Ok(category_count),
            Counts::Features { .. } => unreachable!("categories are counted"),
        }
    }

    /// Log probability of each category given a class, one matrix per
    /// feature, as `feature_log_prob_`.
    pub fn feature_log_prob(&self) -> Result<&[Array2<f64>]> {
        match &self.core.fitted()?.counts {
            Counts::Categories {
                feature_log_prob, ..
            } => Ok(feature_log_prob),
            Counts::Features { .. } => unreachable!("categories are counted"),
        }
    }

    /// Number of categories of each feature in the last batch, as
    /// `n_categories_`.
    pub fn n_categories(&self) -> Result<&[i64]> {
        match &self.core.fitted()?.counts {
            Counts::Categories { n_categories, .. } => Ok(n_categories),
            Counts::Features { .. } => unreachable!("categories are counted"),
        }
    }
}
