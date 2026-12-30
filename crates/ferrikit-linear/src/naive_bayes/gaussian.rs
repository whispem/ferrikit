//! `sklearn.naive_bayes.GaussianNB`.

use ferrikit_core::dynamic::{DynEstimator, Features, FitParams, Output, Target, requires_y};
use ferrikit_core::model_file::{Attribute, FloatDtype, ModelFile};
use ferrikit_core::multiclass::{UniqueLabels, unique_labels};
use ferrikit_core::validation::{
    CheckOptions, assert_all_finite, check_is_fitted, check_n_features, check_sample_weight,
    check_x_y, column_or_1d,
};
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Label, Param, ParamValue, Predict, PredictProba,
    Probabilities, Result, Score, Tags, Warning, warn, with_features,
};
use ferrikit_metrics::classifier_score;
use ferrikit_numeric::reduce::pairwise_sum;
use ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, Axis, IxDyn};

const ESTIMATOR: &str = "GaussianNB";

/// The fitted attributes of a model file, in the order of the exporter.
const MODEL_ATTRIBUTES: [&str; 7] = [
    "classes_",
    "theta_",
    "var_",
    "class_count_",
    "class_prior_",
    "epsilon_",
    "n_features_in_",
];

/// The fitted state, with the values of the floating-point type of the
/// first batch kept as `f64`.
#[derive(Debug, Clone, PartialEq)]
struct Fitted<T> {
    classes: Vec<T>,
    n_features_in: usize,
    float32: bool,
    theta: Array2<f64>,
    var: Array2<f64>,
    class_count: Vec<f64>,
    class_prior: Vec<f64>,
    epsilon: f64,
}

/// Gaussian naive Bayes classifier, as `sklearn.naive_bayes.GaussianNB`.
///
/// Each feature follows a normal distribution within each class, with its
/// own mean `theta_` and variance `var_`. Fitting and prediction are
/// computed in the floating-point type of the data, in the order of NumPy.
#[derive(Debug, Clone)]
pub struct GaussianNB<T: Label> {
    /// Prior probabilities of the classes, in the order of `classes_`;
    /// `None` uses the class frequencies.
    pub priors: Option<Vec<f64>>,
    /// Share of the largest feature variance added to every variance, for
    /// numerical stability.
    pub var_smoothing: f64,
    fitted: Option<Fitted<T>>,
}

impl<T: Label> Default for GaussianNB<T> {
    fn default() -> Self {
        Self {
            priors: None,
            var_smoothing: 1e-9,
            fitted: None,
        }
    }
}

/// Sums of the columns of a C-ordered matrix, as `numpy.sum(axis=0)`:
/// sequential down each column, or pairwise for a single column, which
/// NumPy reads as one contiguous run.
fn column_sums<F: Float>(a: &Array2<F>) -> Vec<F> {
    if a.ncols() == 1 {
        let column: Vec<F> = a.column(0).to_vec();
        return vec![pairwise_sum(&column)];
    }
    let mut sums = vec![F::zero(); a.ncols()];
    for row in a.rows() {
        for (sum, value) in sums.iter_mut().zip(row) {
            *sum = *sum + *value;
        }
    }
    sums
}

/// `numpy.mean(a, axis=0)` and `numpy.var(a, axis=0)`.
fn mean_var<F: Float>(a: &Array2<F>) -> (Vec<F>, Vec<F>) {
    let n = F::from_f64(a.nrows() as f64);
    let mean: Vec<F> = column_sums(a).into_iter().map(|s| s / n).collect();
    let squares = Array2::from_shape_fn(a.dim(), |(i, j)| {
        let d = a[[i, j]] - mean[j];
        d * d
    });
    let var = column_sums(&squares).into_iter().map(|s| s / n).collect();
    (mean, var)
}

/// `numpy.average(a, axis=0, weights=w)`.
fn weighted_mean<F: Float>(a: &Array2<F>, w: &[F]) -> Vec<F> {
    let scale = pairwise_sum(w);
    let products = Array2::from_shape_fn(a.dim(), |(i, j)| a[[i, j]] * w[i]);
    column_sums(&products)
        .into_iter()
        .map(|s| s / scale)
        .collect()
}

/// `GaussianNB._update_mean_variance`: the mean and variance of a class
/// after a new batch, combined with those of `n_past` previous samples.
fn update_mean_variance<F: Float>(
    n_past: F,
    mu: Vec<F>,
    var: Vec<F>,
    x: &Array2<F>,
    weights: Option<&[F]>,
) -> (Vec<F>, Vec<F>) {
    if x.nrows() == 0 {
        return (mu, var);
    }
    let (n_new, new_mu, new_var) = match weights {
        Some(w) => {
            let n_new = pairwise_sum(w).as_f64();
            // np.isclose(n_new, 0.0)
            if n_new.abs() <= 1e-8 {
                return (mu, var);
            }
            let new_mu = weighted_mean(x, w);
            let squares = Array2::from_shape_fn(x.dim(), |(i, j)| {
                let d = x[[i, j]] - new_mu[j];
                d * d
            });
            (n_new, new_mu, weighted_mean(&squares, w))
        }
        None => {
            let (mean, var) = mean_var(x);
            (x.nrows() as f64, mean, var)
        }
    };
    if n_past == F::zero() {
        return (new_mu, new_var);
    }
    // The counts are Python numbers, cast to the type of the arrays.
    let n_new_f = F::from_f64(n_new);
    let n_total = F::from_f64((n_past + n_new_f).as_f64());
    let total_mu = new_mu
        .iter()
        .zip(&mu)
        .map(|(new, old)| (n_new_f * *new + n_past * *old) / n_total)
        .collect();
    let factor = n_new_f * n_past / n_total;
    let total_var = var
        .iter()
        .zip(&new_var)
        .zip(mu.iter().zip(&new_mu))
        .map(|((old_var, new_var), (old_mu, new_mu))| {
            let d = *old_mu - *new_mu;
            let ssd = n_past * *old_var + n_new_f * *new_var + factor * (d * d);
            ssd / n_total
        })
        .collect();
    (total_mu, total_var)
}

/// `numpy.isclose(a, 1.0)`.
fn is_close_to_one(a: f64) -> bool {
    (a - 1.0).abs() <= 1e-8 + 1e-5
}

impl<T: Label> GaussianNB<T> {
    /// A classifier with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `priors`.
    pub fn priors(mut self, priors: Option<Vec<f64>>) -> Self {
        self.priors = priors;
        self
    }

    /// Sets `var_smoothing`.
    pub fn var_smoothing(mut self, var_smoothing: f64) -> Self {
        self.var_smoothing = var_smoothing;
        self
    }

    /// Loads a classifier fitted with scikit-learn from a model file written
    /// by `python/ferrikit_export.py`.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        file.expect(ESTIMATOR, &MODEL_ATTRIBUTES, &[])?;
        let mut model = Self::new();
        file.apply_params(&mut model)?;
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
        let n_classes = classes.len();
        let n_features_in = file.usize("n_features_in_")?;
        let (theta, dtype) = file.float_array("theta_")?;
        let matrix = |name: &str, values: ArrayD<f64>| {
            values
                .into_dimensionality::<ndarray::Ix2>()
                .ok()
                .filter(|m| m.dim() == (n_classes, n_features_in))
                .ok_or_else(|| {
                    invalid(format!(
                        "`{name}` must have the shape ({n_classes}, {n_features_in})."
                    ))
                })
        };
        let theta = matrix("theta_", theta)?;
        let (var, var_dtype) = file.float_array("var_")?;
        let var = matrix("var_", var)?;
        let vector = |name: &str| -> Result<(Vec<f64>, FloatDtype)> {
            let (values, dtype) = file.float_array(name)?;
            if values.shape() != [n_classes] {
                return Err(invalid(format!(
                    "`{name}` must have the shape ({n_classes},)."
                )));
            }
            Ok((values.iter().copied().collect(), dtype))
        };
        let (class_count, count_dtype) = vector("class_count_")?;
        let (class_prior, prior_dtype) = vector("class_prior_")?;
        if [var_dtype, count_dtype, prior_dtype]
            .iter()
            .any(|d| *d != dtype)
        {
            return Err(invalid(
                "the arrays must all be float64 or all be float32.".to_owned(),
            ));
        }
        let epsilon = file.numeric("epsilon_")?;
        if epsilon.ndim() != 0 {
            return Err(invalid("`epsilon_` must be a number.".to_owned()));
        }
        model.fitted = Some(Fitted {
            classes,
            n_features_in,
            float32: dtype == FloatDtype::Float32,
            theta,
            var,
            class_count,
            class_prior,
            epsilon: epsilon[[]],
        });
        Ok(model)
    }

    fn fitted(&self) -> Result<&Fitted<T>> {
        self.fitted
            .as_ref()
            .ok_or_else(|| Error::not_fitted(ESTIMATOR))
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.n_features_in)
    }

    /// Sorted classes, as `classes_`.
    pub fn classes(&self) -> Result<&[T]> {
        Ok(&self.fitted()?.classes)
    }

    /// Mean of each feature in each class, as `theta_`.
    pub fn theta(&self) -> Result<&Array2<f64>> {
        Ok(&self.fitted()?.theta)
    }

    /// Variance of each feature in each class, with `epsilon_` added, as
    /// `var_`.
    pub fn var(&self) -> Result<&Array2<f64>> {
        Ok(&self.fitted()?.var)
    }

    /// Number or total weight of the training samples of each class, as
    /// `class_count_`.
    pub fn class_count(&self) -> Result<&[f64]> {
        Ok(&self.fitted()?.class_count)
    }

    /// Prior probability of each class, as `class_prior_`.
    pub fn class_prior(&self) -> Result<&[f64]> {
        Ok(&self.fitted()?.class_prior)
    }

    /// Value added to the variances, as `epsilon_`.
    pub fn epsilon(&self) -> Result<f64> {
        Ok(self.fitted()?.epsilon)
    }

    /// Whether the model was fitted on `float32` data, so that its
    /// attributes are `float32` values.
    pub fn is_float32(&self) -> Result<bool> {
        Ok(self.fitted()?.float32)
    }

    fn validate_params(&self) -> Result<()> {
        if self.var_smoothing.is_nan() || self.var_smoothing < 0.0 {
            return Err(ParamValue::Float(self.var_smoothing).type_error(
                ESTIMATOR,
                "var_smoothing",
                "a float in the range [0.0, inf)",
            ));
        }
        Ok(())
    }

    /// Fits on `x` and `y`, with optional sample weights, as
    /// `fit(X, y, sample_weight)`.
    pub fn fit_with_sample_weight<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.fitted = None;
        self.validate_params()?;
        let y = column_or_1d(y, true)?;
        assert_all_finite(y.view(), false, Some(ESTIMATOR), "y")?;
        let classes = Self::unique_classes(&y)?;
        self.update(x, y.view(), Some(classes), sample_weight)
    }

    /// Fits on one more batch, as `partial_fit(X, y, classes,
    /// sample_weight)`. `classes` must be given at the first call.
    ///
    /// A batch must have the floating-point type of the first one.
    pub fn partial_fit<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        classes: Option<&[T]>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.validate_params()?;
        let classes = match (classes, &self.fitted) {
            (None, None) => {
                return Err(Error::invalid_input(
                    "classes must be passed on the first call to partial_fit.",
                ));
            }
            (None, Some(_)) => None,
            (Some(classes), fitted) => {
                let classes = Self::unique_classes(&Array1::from(classes.to_vec()))?;
                if let Some(fitted) = fitted {
                    let same = classes.len() == fitted.classes.len()
                        && classes
                            .iter()
                            .zip(&fitted.classes)
                            .all(|(a, b)| a.label_cmp(b) == std::cmp::Ordering::Equal);
                    if !same {
                        // scikit-learn prints both arrays.
                        return Err(Error::invalid_input(format!(
                            "`classes` holds {} classes that are not the same as on last call \
                             to partial_fit, which had {}.",
                            classes.len(),
                            fitted.classes.len()
                        )));
                    }
                    None
                } else {
                    Some(classes)
                }
            }
        };
        let y = column_or_1d(y, true)?;
        self.update(x, y.view(), classes, sample_weight)
    }

    fn unique_classes(y: &Array1<T>) -> Result<Vec<T>> {
        match unique_labels(&[y.view().into_dyn()])? {
            UniqueLabels::Labels(classes) => Ok(classes),
            UniqueLabels::IndicatorColumns(_) => Err(Error::invalid_input(
                "Unknown label type: multilabel-indicator",
            )),
        }
    }

    /// `GaussianNB._partial_fit`. `classes` is `Some` on the first call.
    fn update<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayView1<'_, T>,
        classes: Option<Vec<T>>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let first_call = classes.is_some();
        check_x_y(x, y, false, &CheckOptions::for_estimator(ESTIMATOR))?;
        let float32 = F::DTYPE == "float32";
        if let (false, Some(fitted)) = (first_call, &self.fitted) {
            check_n_features(ESTIMATOR, fitted.n_features_in, x.ncols())?;
            if fitted.float32 != float32 {
                return Err(Error::unsupported(
                    "partial_fit of a GaussianNB with a batch of another floating-point type",
                ));
            }
        }
        let n_features = x.ncols();
        let weights: Option<Vec<F>> = match sample_weight {
            Some(w) => {
                let w = w.mapv(F::from_f64);
                Some(check_sample_weight(Some(w.view()), x.nrows())?.to_vec())
            }
            None => None,
        };
        let x = x.to_owned();
        let (_, variances) = mean_var(&x);
        let largest = variances
            .iter()
            .copied()
            .fold(F::neg_infinity(), |a: F, b| if b > a { b } else { a });
        let epsilon = F::from_f64(self.var_smoothing) * largest;

        let (classes, mut theta, mut var, mut class_count, mut class_prior) = match classes {
            Some(classes) => {
                let n_classes = classes.len();
                let prior = match &self.priors {
                    Some(priors) => {
                        let priors: Vec<F> = priors.iter().map(|p| F::from_f64(*p)).collect();
                        if priors.len() != n_classes {
                            return Err(Error::invalid_input(
                                "Number of priors must match number of classes.",
                            ));
                        }
                        if !is_close_to_one(pairwise_sum(&priors).as_f64()) {
                            return Err(Error::invalid_input("The sum of the priors should be 1."));
                        }
                        if priors.iter().any(|p| *p < F::zero()) {
                            return Err(Error::invalid_input("Priors must be non-negative."));
                        }
                        priors
                    }
                    None => vec![F::zero(); n_classes],
                };
                (
                    classes,
                    Array2::<F>::zeros((n_classes, n_features)),
                    Array2::<F>::zeros((n_classes, n_features)),
                    vec![F::zero(); n_classes],
                    prior,
                )
            }
            None => {
                let fitted = self.fitted.as_ref().expect("fitted by a previous call");
                let to_f = |a: &Array2<f64>| a.mapv(F::from_f64);
                let mut var = to_f(&fitted.var);
                // scikit-learn subtracts the epsilon of the new batch.
                var.mapv_inplace(|v| v - epsilon);
                (
                    fitted.classes.clone(),
                    to_f(&fitted.theta),
                    var,
                    fitted.class_count.iter().map(|c| F::from_f64(*c)).collect(),
                    fitted.class_prior.iter().map(|p| F::from_f64(*p)).collect(),
                )
            }
        };

        let unique_y = ferrikit_core::data::unique_sorted(y.iter());
        let mut positions = Vec::with_capacity(unique_y.len());
        for value in &unique_y {
            match classes.binary_search_by(|c| c.label_cmp(value)) {
                Ok(i) => positions.push(i),
                Err(_) => {
                    // scikit-learn prints the labels and the classes.
                    return Err(Error::invalid_input(
                        "The target label(s) in y do not exist in the initial classes",
                    ));
                }
            }
        }
        for (value, &i) in unique_y.iter().zip(&positions) {
            let rows: Vec<usize> = (0..y.len())
                .filter(|&r| y[r].label_cmp(value) == std::cmp::Ordering::Equal)
                .collect();
            let x_i = x.select(Axis(0), &rows);
            let w_i: Option<Vec<F>> = weights
                .as_ref()
                .map(|w| rows.iter().map(|&r| w[r]).collect());
            let n_i = match &w_i {
                Some(w) => pairwise_sum(w),
                None => F::from_f64(rows.len() as f64),
            };
            let (new_theta, new_var) = update_mean_variance(
                class_count[i],
                theta.row(i).to_vec(),
                var.row(i).to_vec(),
                &x_i,
                w_i.as_deref(),
            );
            theta.row_mut(i).assign(&Array1::from(new_theta));
            var.row_mut(i).assign(&Array1::from(new_var));
            class_count[i] = class_count[i] + n_i;
        }
        var.mapv_inplace(|v| v + epsilon);
        if self.priors.is_none() {
            let total = pairwise_sum(&class_count);
            class_prior = class_count.iter().map(|c| *c / total).collect();
        }
        self.fitted = Some(Fitted {
            classes,
            n_features_in: n_features,
            float32,
            theta: theta.mapv(Float::as_f64),
            var: var.mapv(Float::as_f64),
            class_count: class_count.iter().map(|c| c.as_f64()).collect(),
            class_prior: class_prior.iter().map(|p| p.as_f64()).collect(),
            epsilon: epsilon.as_f64(),
        });
        Ok(())
    }

    /// `_joint_log_likelihood` in the type `G` of the computation; the
    /// terms that only involve the model are in its own type `M`.
    fn joint_log_likelihood<M: Float, G: Float>(fitted: &Fitted<T>, x: &Array2<G>) -> Array2<G> {
        let n_classes = fitted.classes.len();
        let mut jll = Array2::<G>::zeros((x.nrows(), n_classes));
        let two_pi = M::from_f64(2.0 * std::f64::consts::PI);
        for i in 0..n_classes {
            let prior = M::from_f64(fitted.class_prior[i]);
            if prior == M::zero() {
                warn(Warning::Runtime {
                    message: "divide by zero encountered in log".to_owned(),
                });
            }
            let joint_i = prior.ln();
            let log_var: Vec<M> = fitted
                .var
                .row(i)
                .iter()
                .map(|v| (two_pi * M::from_f64(*v)).ln())
                .collect();
            let n_ij = M::from_f64(-0.5) * pairwise_sum(&log_var);
            let theta: Vec<G> = fitted
                .theta
                .row(i)
                .iter()
                .map(|t| G::from_f64(*t))
                .collect();
            let var: Vec<G> = fitted.var.row(i).iter().map(|v| G::from_f64(*v)).collect();
            for (q, row) in x.rows().into_iter().enumerate() {
                let terms: Vec<G> = row
                    .iter()
                    .zip(theta.iter().zip(&var))
                    .map(|(x, (t, v))| {
                        let d = *x - *t;
                        d * d / *v
                    })
                    .collect();
                let n = G::from_f64(n_ij.as_f64()) - G::from_f64(0.5) * pairwise_sum(&terms);
                jll[[q, i]] = G::from_f64(joint_i.as_f64()) + n;
            }
        }
        jll
    }

    /// The joint log likelihood in the type `G` of NumPy's promotion of the
    /// model and the data.
    fn jll_in<M: Float, G: Float, F: Float>(fitted: &Fitted<T>, x: ArrayView2<'_, F>) -> Array2<G> {
        let x = x.mapv(|v| G::from_f64(v.as_f64()));
        Self::joint_log_likelihood::<M, G>(fitted, &x)
    }

    fn checked<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<&Fitted<T>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        ferrikit_core::validation::check_array(x, &CheckOptions::for_estimator(ESTIMATOR))?;
        check_n_features(ESTIMATOR, fitted.n_features_in, x.ncols())?;
        Ok(fitted)
    }

    /// Applies `f` to the joint log likelihood in the type of the
    /// computation, returning `f64` values.
    fn with_jll<F: Float>(
        &self,
        x: ArrayView2<'_, F>,
        f: &dyn Fn(Jll) -> Array2<f64>,
    ) -> Result<Array2<f64>> {
        let fitted = self.checked(x)?;
        Ok(match (fitted.float32, F::DTYPE == "float32") {
            (true, true) => f(Jll::F32(Self::jll_in::<f32, f32, F>(fitted, x))),
            (true, false) => f(Jll::F64(Self::jll_in::<f32, f64, F>(fitted, x))),
            (false, _) => f(Jll::F64(Self::jll_in::<f64, f64, F>(fitted, x))),
        })
    }

    /// Joint log probabilities `log P(x, y)` of each class, as
    /// `predict_joint_log_proba`.
    pub fn predict_joint_log_proba<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<Array2<f64>> {
        self.with_jll(x, &|jll| match jll {
            Jll::F32(a) => a.mapv(Float::as_f64),
            Jll::F64(a) => a,
        })
    }

    /// Logarithm of the class probabilities, as `predict_log_proba`.
    pub fn predict_log_proba<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<Array2<f64>> {
        self.with_jll(x, &|jll| match jll {
            Jll::F32(a) => log_proba(&a).mapv(Float::as_f64),
            Jll::F64(a) => log_proba(&a),
        })
    }
}

/// A joint log likelihood in the type of its computation.
enum Jll {
    F32(Array2<f32>),
    F64(Array2<f64>),
}

/// `jll - _logsumexp(jll, axis=1)`, row by row.
fn log_proba<G: Float>(jll: &Array2<G>) -> Array2<G> {
    let mut out = jll.clone();
    for mut row in out.rows_mut() {
        let max = row
            .iter()
            .copied()
            .fold(G::neg_infinity(), |a: G, b| if b > a { b } else { a });
        let m = G::from_f64(row.iter().filter(|v| **v == max).count() as f64);
        let shift = if max.is_finite() { max } else { G::zero() };
        let exps: Vec<G> = row
            .iter()
            .map(|v| {
                if *v == max {
                    G::zero()
                } else {
                    (*v - shift).exp()
                }
            })
            .collect();
        let mut s = pairwise_sum(&exps);
        if s != G::zero() {
            s = s / m;
        }
        let lse = s.ln_1p() + m.ln() + max;
        row.mapv_inplace(|v| v - lse);
    }
    out
}

impl<T: Label> Estimator for GaussianNB<T> {
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            let dtype = if fitted.float32 {
                FloatDtype::Float32
            } else {
                FloatDtype::Float64
            };
            let vector = |v: &[f64]| Attribute::Floats(Array1::from(v.to_vec()).into_dyn(), dtype);
            ModelFile::of_estimator(
                self,
                vec![
                    ("classes_", Attribute::labels(&fitted.classes)),
                    (
                        "theta_",
                        Attribute::Floats(fitted.theta.clone().into_dyn(), dtype),
                    ),
                    (
                        "var_",
                        Attribute::Floats(fitted.var.clone().into_dyn(), dtype),
                    ),
                    ("class_count_", vector(&fitted.class_count)),
                    ("class_prior_", vector(&fitted.class_prior)),
                    ("epsilon_", Attribute::Float(fitted.epsilon)),
                    (
                        "n_features_in_",
                        Attribute::Int(fitted.n_features_in as i64),
                    ),
                ],
            )
        }))
    }

    fn estimator_name(&self) -> &'static str {
        ESTIMATOR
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
        vec![
            Param::new(
                "priors",
                self.priors.as_ref().map_or(ParamValue::None, |p| {
                    ParamValue::List(p.iter().map(|v| ParamValue::Float(*v)).collect())
                }),
                ParamValue::None,
            ),
            Param::new("var_smoothing", self.var_smoothing, 1e-9),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "priors" => {
                self.priors = match &value {
                    ParamValue::None => None,
                    ParamValue::List(items) | ParamValue::Tuple(items) => Some(
                        items
                            .iter()
                            .map(|item| match item {
                                ParamValue::Int(v) => Ok(*v as f64),
                                ParamValue::Float(v) => Ok(*v),
                                _ => Err(Error::unsupported(
                                    "GaussianNB(priors=...) with values that are not numbers",
                                )),
                            })
                            .collect::<Result<Vec<f64>>>()?,
                    ),
                    other => {
                        return Err(other.type_error(ESTIMATOR, name, "an array-like or None"));
                    }
                }
            }
            "var_smoothing" => {
                self.var_smoothing = match value {
                    ParamValue::Int(_) | ParamValue::Float(_) => {
                        value.expect_float(ESTIMATOR, name)?
                    }
                    other => {
                        return Err(other.type_error(
                            ESTIMATOR,
                            name,
                            "a float in the range [0.0, inf)",
                        ));
                    }
                }
            }
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(Self {
            fitted: None,
            ..self.clone()
        })
    }

    /// Tags of scikit-learn 1.9.1, except `array_api_support`, which is
    /// `false` because ferrikit works on ndarray arrays only.
    fn tags(&self) -> Tags {
        Tags::base().classifier_mixin()
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float, T: Label> FitSupervised<F, T> for GaussianNB<T> {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_with_sample_weight(x, y, None)
    }
}

impl<F: Float, T: Label> PredictProba<F> for GaussianNB<T> {
    /// `exp(predict_log_proba(X))`, computed in the type of the data.
    fn predict_proba(&self, x: ArrayView2<'_, F>) -> Result<Probabilities> {
        self.with_jll(x, &|jll| match jll {
            Jll::F32(a) => log_proba(&a).mapv(|v| v.exp().as_f64()),
            Jll::F64(a) => log_proba(&a).mapv(f64::exp),
        })
        .map(Probabilities::Single)
    }
}

impl<F: Float, T: Label> Predict<F, T> for GaussianNB<T> {
    /// The class of the largest joint log likelihood.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        let jll = self.predict_joint_log_proba(x)?;
        let classes = &self.fitted()?.classes;
        let labels: Vec<T> = jll
            .rows()
            .into_iter()
            .map(|row| {
                // argmax: the first largest value, or the first NaN.
                let mut best = 0;
                for (j, v) in row.iter().enumerate() {
                    if v.is_nan() {
                        best = j;
                        break;
                    }
                    if *v > row[best] {
                        best = j;
                    }
                }
                classes[best].clone()
            })
            .collect();
        Ok(ArrayD::from_shape_vec(IxDyn(&[labels.len()]), labels).expect("one label per row"))
    }
}

impl<F: Float, T: Label> Score<F, T> for GaussianNB<T> {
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

impl<T: Label> DynEstimator for GaussianNB<T> {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let y = y.ok_or_else(|| requires_y(ESTIMATOR))?;
        let y = y.labels::<T>(ESTIMATOR)?;
        with_features!(x, |x| self.fit_with_sample_weight(
            x,
            y,
            params.sample_weight
        ))
    }

    fn dyn_predict(&self, x: Features<'_>, mut output: Output<'_>) -> Option<Result<()>> {
        Some(with_features!(x, |x| {
            Predict::<_, T>::predict(self, x).and_then(|labels| output.put(labels, ESTIMATOR))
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
            let y = y.labels::<T>(ESTIMATOR)?;
            with_features!(x, |x| Score::score(self, x, y, sample_weight))
        };
        Some(score())
    }

    fn dyn_classes(&self, mut output: Output<'_>) -> Option<Result<()>> {
        let mut classes = || {
            let classes = self.classes()?.to_vec();
            output.put(Array1::from(classes).into_dyn(), ESTIMATOR)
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
    fn column_sums_follow_numpy() {
        let a = array![[1.0_f64, 2.0], [3.0, 4.0], [5.0, 6.0]];
        assert_eq!(column_sums(&a), vec![9.0, 12.0]);
        let (mean, var) = mean_var(&a);
        assert_eq!(mean, vec![3.0, 4.0]);
        assert!((var[0] - 8.0 / 3.0).abs() < 1e-15);
    }

    #[test]
    fn log_proba_handles_impossible_classes() {
        let jll = array![[f64::NEG_INFINITY, -1.0, -1.0]];
        let out = log_proba(&jll);
        assert_eq!(out[[0, 0]], f64::NEG_INFINITY);
        assert!((out[[0, 1]] + 2f64.ln()).abs() < 1e-15);
    }
}
