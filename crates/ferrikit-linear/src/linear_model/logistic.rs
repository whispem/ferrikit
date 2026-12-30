//! `sklearn.linear_model.LogisticRegression`.

use ferrikit_core::dynamic::{DynEstimator, Features, FitParams, Output, Target, requires_y};
use ferrikit_core::model_file::{Attribute, FloatDtype, ModelFile};
use ferrikit_core::multiclass::{TargetType, type_of_target};
use ferrikit_core::validation::{
    CheckOptions, check_array, check_is_fitted, check_n_features, check_sample_weight, check_x_y,
    column_or_1d,
};
use ferrikit_core::with_features;
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Label, Param, ParamValue, Predict, PredictProba,
    Probabilities, Result, Score, Seed, Tags, Warning, pyfmt, warn,
};
use ferrikit_metrics::classifier_score;
use ferrikit_numeric::optimize::{LbfgsbOptions, minimize_lbfgsb};
use ferrikit_numeric::reduce::pairwise_sum;
use ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, IxDyn};

use crate::loss::{BaseLoss, HalfBinomialLoss, HalfMultinomialLoss, LinearModelLoss};

const CLASSIFIER: &str = "LogisticRegression";
const BOOL: &str = "an instance of 'bool' or an instance of 'numpy.bool'";

/// The `penalty` parameter of [`LogisticRegression`], deprecated since
/// scikit-learn 1.8 in favour of `l1_ratio` and `C`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogisticPenalty {
    /// `"deprecated"`, the default: the penalty follows `l1_ratio` and `C`.
    #[default]
    Deprecated,
    /// `"l1"`.
    L1,
    /// `"l2"`.
    L2,
    /// `"elasticnet"`.
    ElasticNet,
    /// `None`: no penalty.
    None,
}

impl LogisticPenalty {
    fn to_param(self) -> ParamValue {
        match self {
            Self::Deprecated => "deprecated".into(),
            Self::L1 => "l1".into(),
            Self::L2 => "l2".into(),
            Self::ElasticNet => "elasticnet".into(),
            Self::None => ParamValue::None,
        }
    }

    fn parse(value: &ParamValue) -> Result<Self> {
        match value {
            ParamValue::None => return Ok(Self::None),
            ParamValue::Str(name) => match name.as_str() {
                "deprecated" => return Ok(Self::Deprecated),
                "l1" => return Ok(Self::L1),
                "l2" => return Ok(Self::L2),
                "elasticnet" => return Ok(Self::ElasticNet),
                _ => {}
            },
            _ => {}
        }
        Err(value.type_error(
            CLASSIFIER,
            "penalty",
            "a str among {'elasticnet', 'l1', 'l2'} or None",
        ))
    }
}

/// A resolved penalty, as the strings `_check_solver` receives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Penalty {
    L1,
    L2,
    ElasticNet,
    None,
}

impl Penalty {
    fn as_str(self) -> &'static str {
        match self {
            Self::L1 => "l1",
            Self::L2 => "l2",
            Self::ElasticNet => "elasticnet",
            Self::None => "None",
        }
    }
}

/// The `solver` parameter of [`LogisticRegression`]. Only `"lbfgs"` is
/// supported by ferrikit yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogisticSolver {
    /// `"lbfgs"`: L-BFGS-B on the penalized loss.
    #[default]
    Lbfgs,
    /// `"liblinear"`. Not supported by ferrikit yet.
    Liblinear,
    /// `"newton-cg"`. Not supported by ferrikit yet.
    NewtonCg,
    /// `"newton-cholesky"`. Not supported by ferrikit yet.
    NewtonCholesky,
    /// `"sag"`. Not supported by ferrikit yet.
    Sag,
    /// `"saga"`. Not supported by ferrikit yet.
    Saga,
}

impl LogisticSolver {
    /// The solvers in the order of their names.
    const SORTED: [Self; 6] = [
        Self::Lbfgs,
        Self::Liblinear,
        Self::NewtonCg,
        Self::NewtonCholesky,
        Self::Sag,
        Self::Saga,
    ];

    /// The name used by scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lbfgs => "lbfgs",
            Self::Liblinear => "liblinear",
            Self::NewtonCg => "newton-cg",
            Self::NewtonCholesky => "newton-cholesky",
            Self::Sag => "sag",
            Self::Saga => "saga",
        }
    }

    fn parse(value: &ParamValue) -> Result<Self> {
        if let ParamValue::Str(name) = value
            && let Some(solver) = Self::SORTED.into_iter().find(|s| s.as_str() == name)
        {
            return Ok(solver);
        }
        // scikit-learn prints the options of a set, whose order depends on
        // string hashing; ferrikit sorts them.
        let options = Self::SORTED
            .iter()
            .map(|s| pyfmt::format_str(s.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        Err(value.type_error(CLASSIFIER, "solver", &format!("a str among {{{options}}}")))
    }
}

/// The `class_weight` parameter of [`LogisticRegression`].
#[derive(Debug, Clone, PartialEq)]
pub enum ClassWeight {
    /// `"balanced"`: weights inversely proportional to the class
    /// frequencies, `n_samples / (n_classes * count)`.
    Balanced,
    /// A dict from class labels to weights. Keys are matched as scikit-learn
    /// does: an integer key matches a numeric class equal to it once
    /// converted with `int()`, a string key matches a string class.
    Dict(Vec<(ParamValue, f64)>),
}

impl ClassWeight {
    fn to_param(&self) -> ParamValue {
        match self {
            Self::Balanced => "balanced".into(),
            Self::Dict(items) => ParamValue::Dict(
                items
                    .iter()
                    .map(|(key, weight)| (key.clone(), ParamValue::Float(*weight)))
                    .collect(),
            ),
        }
    }

    fn from_param(value: &ParamValue) -> Result<Option<Self>> {
        let type_error = || {
            value.type_error(
                CLASSIFIER,
                "class_weight",
                "an instance of 'dict', a str among {'balanced'} or None",
            )
        };
        match value {
            ParamValue::None => Ok(None),
            ParamValue::Str(name) if name == "balanced" => Ok(Some(Self::Balanced)),
            ParamValue::Dict(items) => items
                .iter()
                .map(|(key, weight)| match weight {
                    ParamValue::Float(w) => Ok((key.clone(), *w)),
                    ParamValue::Int(w) => Ok((key.clone(), *w as f64)),
                    _ => Err(Error::invalid_input(format!(
                        "class_weight values must be numbers, got {weight}."
                    ))),
                })
                .collect::<Result<Vec<_>>>()
                .map(|items| Some(Self::Dict(items))),
            _ => Err(type_error()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct LogisticFitted<T> {
    classes: Vec<T>,
    /// `coef_`, of shape `(1, n_features)` for two classes and
    /// `(n_classes, n_features)` otherwise, with values of the fit type.
    coef: Array2<f64>,
    /// `intercept_`, one value per row of `coef`.
    intercept: Array1<f64>,
    n_iter: usize,
    n_features_in: usize,
    /// Whether the fit data was float32, the dtype of `coef_`.
    float32: bool,
}

/// Logistic regression classifier, as
/// `sklearn.linear_model.LogisticRegression`.
///
/// Two classes are fitted with the binomial loss and more with the
/// multinomial loss, both with an L2 penalty `1 / (2 C)` on the weights,
/// by the `"lbfgs"` solver: [`minimize_lbfgsb`] on
/// [`LinearModelLoss`]. The other solvers, the L1 and elastic-net
/// penalties and `dual` are not supported yet and fail with
/// [`Error::Unsupported`] or the error of scikit-learn.
///
/// `verbose` prints nothing; a boolean is kept as 0 or 1. `n_jobs` and
/// `random_state` have no effect with `"lbfgs"`, as in scikit-learn.
#[derive(Debug, Clone)]
pub struct LogisticRegression<T: Label> {
    /// Deprecated penalty; use `l1_ratio` and `C` instead.
    pub penalty: LogisticPenalty,
    /// Inverse of the regularization strength, `C`; `f64::INFINITY` means
    /// no penalty.
    pub c: f64,
    /// Elastic-net mixing parameter, `None` being deprecated.
    pub l1_ratio: Option<f64>,
    /// Dual formulation, for `"liblinear"` only.
    pub dual: bool,
    /// Tolerance on the projected gradient, the `gtol` of L-BFGS-B.
    pub tol: f64,
    /// Whether to fit an intercept.
    pub fit_intercept: bool,
    /// Scaling of the synthetic intercept feature of `"liblinear"`.
    pub intercept_scaling: f64,
    /// Weights of the classes.
    pub class_weight: Option<ClassWeight>,
    /// Source of randomness of `"liblinear"`, `"sag"` and `"saga"`.
    pub random_state: Seed,
    /// Optimization algorithm.
    pub solver: LogisticSolver,
    /// Maximum number of iterations of the solver.
    pub max_iter: i64,
    /// Verbosity of the solver.
    pub verbose: i64,
    /// Start from the coefficients of the previous fit.
    pub warm_start: bool,
    /// Deprecated, without effect.
    pub n_jobs: Option<i64>,
    /// Whether `intercept_scaling` was given as an integer, as its default
    /// `1` is, so that the parameters print as in scikit-learn.
    intercept_scaling_is_int: bool,
    fitted: Option<LogisticFitted<T>>,
}

impl<T: Label> Default for LogisticRegression<T> {
    fn default() -> Self {
        Self {
            penalty: LogisticPenalty::Deprecated,
            c: 1.0,
            l1_ratio: Some(0.0),
            dual: false,
            tol: 1e-4,
            fit_intercept: true,
            intercept_scaling: 1.0,
            class_weight: None,
            random_state: Seed::None,
            solver: LogisticSolver::Lbfgs,
            max_iter: 100,
            verbose: 0,
            warm_start: false,
            n_jobs: None,
            intercept_scaling_is_int: true,
            fitted: None,
        }
    }
}

/// `repr()` of a NumPy scalar of the label dtype.
fn numpy_scalar_repr<T: Label>(label: &T) -> String {
    match label.to_param() {
        ParamValue::Int(v) => format!("np.{}({v})", T::DTYPE),
        ParamValue::Float(v) => format!("np.{}({})", T::DTYPE, pyfmt::format_float(v)),
        ParamValue::Bool(true) => "np.True_".to_owned(),
        ParamValue::Bool(false) => "np.False_".to_owned(),
        ParamValue::Str(s) => format!("np.str_({})", pyfmt::format_str(&s)),
        other => other.to_string(),
    }
}

/// Python `str` of an optional float parameter.
fn format_option(value: Option<f64>) -> String {
    value.map_or_else(|| "None".to_owned(), pyfmt::format_float)
}

/// Key of a class in a `class_weight` dict: `int(c)` for numeric classes,
/// `str(c)` for strings, as `compute_class_weight` converts them.
fn class_key<T: Label>(class: &T) -> ParamValue {
    match class.to_param() {
        ParamValue::Float(v) => ParamValue::Int(v.trunc() as i64),
        ParamValue::Bool(b) => ParamValue::Int(i64::from(b)),
        other => other,
    }
}

/// Python equality of dict keys: `1 == 1.0 == True`.
fn key_matches(key: &ParamValue, class: &ParamValue) -> bool {
    let number = |value: &ParamValue| match value {
        ParamValue::Int(v) => Some(*v as f64),
        ParamValue::Float(v) => Some(*v),
        ParamValue::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    };
    match (key, class) {
        (ParamValue::Str(a), ParamValue::Str(b)) => a == b,
        _ => match (number(key), number(class)) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        },
    }
}

impl<T: Label> LogisticRegression<T> {
    /// A classifier with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `penalty`.
    pub fn penalty(mut self, penalty: LogisticPenalty) -> Self {
        self.penalty = penalty;
        self
    }

    /// Sets `C`.
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// Sets `l1_ratio`.
    pub fn l1_ratio(mut self, l1_ratio: Option<f64>) -> Self {
        self.l1_ratio = l1_ratio;
        self
    }

    /// Sets `tol`.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Sets `fit_intercept`.
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Sets `class_weight`.
    pub fn class_weight(mut self, class_weight: Option<ClassWeight>) -> Self {
        self.class_weight = class_weight;
        self
    }

    /// Sets `solver`.
    pub fn solver(mut self, solver: LogisticSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Sets `max_iter`.
    pub fn max_iter(mut self, max_iter: i64) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Sets `warm_start`.
    pub fn warm_start(mut self, warm_start: bool) -> Self {
        self.warm_start = warm_start;
        self
    }

    /// Builds a fitted classifier from a model file exported from
    /// scikit-learn, as described in [`ferrikit_core::model_file`].
    ///
    /// The parameters are set with [`Estimator::set_param`] and the
    /// attributes `classes_`, `coef_`, `intercept_`, `n_iter_` and
    /// `n_features_in_` are checked for consistency. Prediction does not
    /// depend on the solver, so models fitted with any solver can be loaded.
    /// The labels of the file must have the kind of `T`: integers, floats,
    /// booleans or strings.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        file.expect(
            CLASSIFIER,
            &[
                "classes_",
                "coef_",
                "intercept_",
                "n_iter_",
                "n_features_in_",
            ],
            &[],
        )?;
        let mut model = Self::new();
        file.apply_params(&mut model)?;
        let invalid =
            |message: String| Error::invalid_input(format!("Invalid model file: {message}"));
        let n_features_in = file.usize("n_features_in_")?;
        let classes: Vec<T> = file.labels("classes_")?;
        if classes.len() < 2 {
            return Err(invalid(
                "`classes_` must hold at least two classes.".to_owned(),
            ));
        }
        if classes
            .windows(2)
            .any(|pair| pair[0].label_cmp(&pair[1]) != std::cmp::Ordering::Less)
        {
            return Err(invalid("`classes_` must be sorted and unique.".to_owned()));
        }
        let n_rows = if classes.len() == 2 { 1 } else { classes.len() };
        let (coef, coef_dtype) = file.float_array("coef_")?;
        if coef.shape() != [n_rows, n_features_in] {
            return Err(invalid(format!(
                "`coef_` must have the shape ({n_rows}, {n_features_in})."
            )));
        }
        let (intercept, intercept_dtype) = file.float_array("intercept_")?;
        if intercept.shape() != [n_rows] {
            return Err(invalid(format!(
                "`intercept_` must have the shape ({n_rows},)."
            )));
        }
        if intercept_dtype != coef_dtype {
            return Err(invalid(
                "`coef_` and `intercept_` must have the same dtype.".to_owned(),
            ));
        }
        let n_iter = file.numeric("n_iter_")?;
        let n_iter = match n_iter.as_slice() {
            Some([n]) if n.fract() == 0.0 && *n >= 0.0 && n_iter.ndim() == 1 => *n as usize,
            _ => {
                return Err(invalid(
                    "`n_iter_` must hold one non-negative integer.".to_owned(),
                ));
            }
        };
        model.fitted = Some(LogisticFitted {
            classes,
            coef: coef.into_dimensionality().expect("two dimensions"),
            intercept: intercept.into_dimensionality().expect("one dimension"),
            n_iter,
            n_features_in,
            float32: coef_dtype == FloatDtype::Float32,
        });
        Ok(model)
    }

    fn fitted(&self) -> Result<&LogisticFitted<T>> {
        self.fitted
            .as_ref()
            .ok_or_else(|| Error::not_fitted(CLASSIFIER))
    }

    /// Sorted classes seen during `fit`, as `classes_`.
    pub fn classes(&self) -> Result<&[T]> {
        Ok(&self.fitted()?.classes)
    }

    /// Coefficients, as `coef_`: one row for two classes, one row per class
    /// otherwise.
    pub fn coef(&self) -> Result<&Array2<f64>> {
        Ok(&self.fitted()?.coef)
    }

    /// Intercepts, as `intercept_`: zero without `fit_intercept`.
    pub fn intercept(&self) -> Result<&Array1<f64>> {
        Ok(&self.fitted()?.intercept)
    }

    /// Iterations of the solver, as `n_iter_` (an array of one value).
    pub fn n_iter(&self) -> Result<Vec<usize>> {
        Ok(vec![self.fitted()?.n_iter])
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.n_features_in)
    }

    /// Checks the parameters as `_validate_params` does before `fit`, in
    /// the alphabetical order of their names.
    fn validate_params(&self) -> Result<()> {
        let error = |name: &str, expected: &str, got: String| {
            Err(Error::invalid_parameter(
                name,
                format!(
                    "The '{name}' parameter of {CLASSIFIER} must be {expected}. Got {got} instead."
                ),
            ))
        };
        if self.c.is_nan() || self.c <= 0.0 {
            return error(
                "C",
                "a float in the range (0.0, inf]",
                pyfmt::format_float(self.c),
            );
        }
        if self.intercept_scaling.is_nan()
            || self.intercept_scaling <= 0.0
            || self.intercept_scaling == f64::INFINITY
        {
            return error(
                "intercept_scaling",
                "a float in the range (0.0, inf)",
                pyfmt::format_float(self.intercept_scaling),
            );
        }
        if let Some(l1_ratio) = self.l1_ratio
            && !(0.0..=1.0).contains(&l1_ratio)
        {
            return error(
                "l1_ratio",
                "a float in the range [0.0, 1.0] or None",
                pyfmt::format_float(l1_ratio),
            );
        }
        if self.max_iter < 0 {
            return error(
                "max_iter",
                "an int in the range [0, inf)",
                self.max_iter.to_string(),
            );
        }
        if self.tol.is_nan() || self.tol < 0.0 {
            return error(
                "tol",
                "a float in the range [0.0, inf)",
                pyfmt::format_float(self.tol),
            );
        }
        if self.verbose < 0 {
            return error(
                "verbose",
                "an int in the range [0, inf), an instance of 'bool' or an instance of \
                 'numpy.bool'",
                self.verbose.to_string(),
            );
        }
        Ok(())
    }

    /// The penalty of `fit`, with the warnings and errors of scikit-learn
    /// before the data is validated. Returns the penalty and `C`.
    fn resolve_penalty(&self) -> Result<(Penalty, f64)> {
        let penalty = if self.penalty == LogisticPenalty::Deprecated {
            let mut penalty = match self.l1_ratio {
                None => {
                    warn(Warning::Future {
                        message: "'l1_ratio=None' was deprecated in version 1.8 and will \
                                  trigger an error in 1.10. Use 0<=l1_ratio<=1 instead."
                            .to_owned(),
                    });
                    Penalty::L2
                }
                Some(0.0) => Penalty::L2,
                Some(1.0) => Penalty::L1,
                Some(_) => Penalty::ElasticNet,
            };
            if self.c == f64::INFINITY {
                penalty = Penalty::None;
            }
            penalty
        } else {
            warn(Warning::Future {
                message: "'penalty' was deprecated in version 1.8 and will be removed in 1.10. \
                          To avoid this warning, leave 'penalty' set to its default value and \
                          use 'l1_ratio' or 'C' instead. Use l1_ratio=0 instead of \
                          penalty='l2', l1_ratio=1 instead of penalty='l1', l1_ratio set to a \
                          float between 0 and 1 instead of penalty='elasticnet', and C=np.inf \
                          instead of penalty=None."
                    .to_owned(),
            });
            match self.penalty {
                LogisticPenalty::L1 => Penalty::L1,
                LogisticPenalty::L2 => Penalty::L2,
                LogisticPenalty::ElasticNet => Penalty::ElasticNet,
                _ => Penalty::None,
            }
        };
        self.check_solver(penalty)?;
        if penalty != Penalty::ElasticNet
            && let Some(ratio) = self.l1_ratio
            && 0.0 < ratio
            && ratio < 1.0
        {
            warn(Warning::User {
                message: format!(
                    "l1_ratio parameter is only used when penalty is 'elasticnet'. Got \
                     (penalty={})",
                    penalty.as_str()
                ),
            });
        }
        let inconsistent = match self.penalty {
            LogisticPenalty::L2 => self.l1_ratio != Some(0.0),
            LogisticPenalty::L1 => self.l1_ratio != Some(1.0),
            _ => false,
        };
        if inconsistent {
            let name = if self.penalty == LogisticPenalty::L2 {
                "l2"
            } else {
                "l1"
            };
            warn(Warning::User {
                message: format!(
                    "Inconsistent values: penalty={name} with l1_ratio={}. penalty is \
                     deprecated. Please use l1_ratio only.",
                    format_option(self.l1_ratio)
                ),
            });
        }
        if penalty == Penalty::ElasticNet && self.l1_ratio.is_none() {
            return Err(Error::invalid_input(
                "l1_ratio must be specified when penalty is elasticnet.",
            ));
        }
        let (penalty, c) = if self.penalty == LogisticPenalty::None {
            if self.c != 1.0 {
                warn(Warning::User {
                    message: "Setting penalty=None will ignore the C and l1_ratio parameters"
                        .to_owned(),
                });
            }
            (Penalty::L2, f64::INFINITY)
        } else {
            (penalty, self.c)
        };
        if let Some(n_jobs) = self.n_jobs {
            warn(Warning::Future {
                message: format!(
                    "'n_jobs' has no effect since 1.8 and will be removed in 1.10. You \
                     provided 'n_jobs={n_jobs}', please leave it unspecified."
                ),
            });
        }
        Ok((penalty, c))
    }

    /// `_check_solver`.
    fn check_solver(&self, penalty: Penalty) -> Result<()> {
        let solver = self.solver.as_str();
        if !matches!(
            self.solver,
            LogisticSolver::Liblinear | LogisticSolver::Saga
        ) && !matches!(penalty, Penalty::L2 | Penalty::None)
        {
            return Err(Error::invalid_input(format!(
                "Solver {solver} supports only 'l2' or None penalties, got {} penalty.",
                penalty.as_str()
            )));
        }
        if self.solver != LogisticSolver::Liblinear && self.dual {
            return Err(Error::invalid_input(format!(
                "Solver {solver} supports only dual=False, got dual=True"
            )));
        }
        if penalty == Penalty::ElasticNet && self.solver != LogisticSolver::Saga {
            return Err(Error::invalid_input(format!(
                "Only 'saga' solver supports elasticnet penalty, got solver={solver}."
            )));
        }
        if self.solver == LogisticSolver::Liblinear && penalty == Penalty::None {
            return Err(Error::invalid_input(
                "C=np.inf as well as penalty=None is not supported for the liblinear solver",
            ));
        }
        Ok(())
    }

    /// Weight of each class, as `compute_class_weight`.
    fn class_weights<F: Float>(
        &self,
        classes: &[T],
        indices: &[usize],
        sample_weight: Option<&Array1<F>>,
    ) -> Result<Vec<f64>> {
        match &self.class_weight {
            None => Ok(vec![1.0; classes.len()]),
            Some(ClassWeight::Dict(items)) if items.is_empty() => Ok(vec![1.0; classes.len()]),
            Some(ClassWeight::Balanced) => {
                // np.bincount sums the weights in float64.
                let mut counts = vec![0.0; classes.len()];
                for (i, &index) in indices.iter().enumerate() {
                    counts[index] += sample_weight.map_or(1.0, |w| w[i].as_f64());
                }
                let total = pairwise_sum(&counts);
                Ok(counts
                    .iter()
                    .map(|&count| total / (classes.len() as f64 * count))
                    .collect())
            }
            Some(ClassWeight::Dict(items)) => {
                let mut weights = vec![1.0; classes.len()];
                let mut unweighted = Vec::new();
                for (i, class) in classes.iter().enumerate() {
                    let key = class_key(class);
                    match items.iter().find(|(k, _)| key_matches(k, &key)) {
                        Some((_, weight)) => weights[i] = *weight,
                        None => unweighted.push(key),
                    }
                }
                let n_weighted = classes.len() - unweighted.len();
                if !unweighted.is_empty() && n_weighted != items.len() {
                    return Err(Error::invalid_input(format!(
                        "The classes, {}, are not in class_weight",
                        ParamValue::List(unweighted)
                    )));
                }
                Ok(weights)
            }
        }
    }

    /// Fits with sample weights, as `fit(X, y, sample_weight=...)`.
    pub fn fit_with_sample_weight<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let previous = self.fitted.take();
        self.validate_params()?;
        let (_, c) = self.resolve_penalty()?;
        check_x_y(x, y.view(), false, &CheckOptions::for_estimator(CLASSIFIER))?;
        let y = column_or_1d(y.view(), true)?;
        let target_type = type_of_target(y.view(), "y", false)?;
        if !matches!(
            target_type,
            TargetType::Binary
                | TargetType::Multiclass
                | TargetType::MulticlassMultioutput
                | TargetType::MultilabelIndicator
        ) {
            return Err(Error::invalid_input(format!(
                "Unknown label type: {}. Maybe you are trying to fit a classifier, which expects \
                 discrete classes on a regression target with continuous values.",
                target_type.as_str()
            )));
        }
        let classes = ferrikit_core::data::unique_sorted(y.iter());
        let n_samples = x.nrows();
        if target_type == TargetType::Multiclass
            && n_samples > 20
            && classes.len() as f64 > (0.5 * n_samples as f64).round_ties_even()
        {
            warn(Warning::User {
                message: "The number of unique classes is greater than 50% of the number of \
                          samples. `y` could represent a regression problem, not a \
                          classification problem."
                    .to_owned(),
            });
        }
        if self.solver != LogisticSolver::Lbfgs {
            return Err(Error::unsupported(format!(
                "LogisticRegression(solver=\"{}\")",
                self.solver.as_str()
            )));
        }
        if classes.len() < 2 {
            return Err(Error::invalid_input(format!(
                "This solver needs samples of at least 2 classes in the data, but the data \
                 contains only one class: {}",
                numpy_scalar_repr(&classes[0])
            )));
        }
        let warm_start = if self.warm_start {
            previous.as_ref().map(|fitted| {
                let mut coef = fitted.coef.clone();
                if self.fit_intercept {
                    let mut with_intercept = Array2::<f64>::zeros((coef.nrows(), coef.ncols() + 1));
                    for ((k, j), value) in coef.indexed_iter() {
                        with_intercept[[k, j]] = *value;
                    }
                    for k in 0..coef.nrows() {
                        with_intercept[[k, coef.ncols()]] = fitted.intercept[k];
                    }
                    coef = with_intercept;
                }
                coef
            })
        } else {
            None
        };
        let indices: Vec<usize> = y
            .iter()
            .map(|label| {
                classes
                    .binary_search_by(|class| class.label_cmp(label))
                    .expect("every label is a class")
            })
            .collect();
        let result = self.solve(x, &classes, &indices, sample_weight, c, warm_start);
        match result {
            Ok((coef, intercept, n_iter)) => {
                self.fitted = Some(LogisticFitted {
                    classes,
                    coef,
                    intercept,
                    n_iter,
                    n_features_in: x.ncols(),
                    float32: F::DTYPE == "float32",
                });
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    /// `_logistic_regression_path` for one `C` with the `"lbfgs"` solver.
    fn solve<F: Float>(
        &self,
        x: ArrayView2<'_, F>,
        classes: &[T],
        indices: &[usize],
        sample_weight: Option<ArrayView1<'_, f64>>,
        c: f64,
        warm_start: Option<Array2<f64>>,
    ) -> Result<(Array2<f64>, Array1<f64>, usize)> {
        let (n_samples, n_features) = x.dim();
        let n_classes = classes.len();
        let is_binary = n_classes == 2;
        // _check_sample_weight(dtype=X.dtype) when there are sample or
        // class weights.
        let mut sample_weight = if sample_weight.is_some() || self.class_weight.is_some() {
            let weights = check_sample_weight(sample_weight, n_samples)?;
            Some(weights.mapv(F::from_f64))
        } else {
            None
        };
        if self.class_weight.is_some() {
            let class_weight = self.class_weights(classes, indices, sample_weight.as_ref())?;
            if let Some(weights) = sample_weight.as_mut() {
                for (weight, &index) in weights.iter_mut().zip(indices) {
                    *weight = *weight * F::from_f64(class_weight[index]);
                }
            }
        }
        let n_dof = n_features + usize::from(self.fit_intercept);
        let rows = if is_binary { 1 } else { n_classes };
        let mut w0 = vec![F::zero(); rows * n_dof];
        if let Some(coef) = warm_start {
            let expected = if is_binary {
                format!("(1, {n_dof})")
            } else {
                format!("({n_classes}, {n_dof})")
            };
            if coef.nrows() != rows || coef.ncols() != n_dof {
                let shape = pyfmt::format_shape(&[coef.nrows(), coef.ncols()]);
                let w0_shape = if is_binary {
                    pyfmt::format_shape(&[n_dof])
                } else {
                    expected.clone()
                };
                let message = if is_binary {
                    format!(
                        "Initialization coef is of shape {shape}, expected shape {w0_shape} or \
                         {expected}"
                    )
                } else {
                    format!("Initialization coef is of shape {shape}, expected shape {w0_shape}")
                };
                return Err(Error::invalid_input(message));
            }
            // Fortran order: the coefficient of class k and column j is at
            // k + rows * j.
            for ((k, j), value) in coef.indexed_iter() {
                w0[k + rows * j] = F::from_f64(*value);
            }
        }
        let target: Array1<F> = if is_binary {
            indices
                .iter()
                .map(|&index| if index == 1 { F::one() } else { F::zero() })
                .collect()
        } else {
            indices
                .iter()
                .map(|&index| F::from_f64(index as f64))
                .collect()
        };
        let base_loss = if is_binary {
            BaseLoss::HalfBinomial(HalfBinomialLoss)
        } else {
            BaseLoss::HalfMultinomial(HalfMultinomialLoss::new(n_classes))
        };
        let loss = LinearModelLoss::new(base_loss, self.fit_intercept);
        let sw_sum = match &sample_weight {
            None => n_samples as f64,
            Some(weights) => pairwise_sum(&weights.to_vec()).as_f64(),
        };
        let l2_reg_strength = 1.0 / (c * sw_sum);
        let weights_view = sample_weight.as_ref().map(|w| w.view());
        let max_iter = self.max_iter as usize;
        let options = LbfgsbOptions {
            maxiter: max_iter,
            maxls: 50,
            gtol: self.tol,
            ftol: 64.0 * f64::EPSILON,
            ..LbfgsbOptions::default()
        };
        let result = minimize_lbfgsb(
            |w: &[f64]| {
                let coef: Vec<F> = w.iter().map(|&v| F::from_f64(v)).collect();
                let (value, grad) =
                    loss.loss_gradient(&coef, x, target.view(), weights_view, l2_reg_strength)?;
                Ok((value, grad.iter().map(|g| g.as_f64()).collect()))
            },
            &w0,
            None,
            &options,
        )?;
        let n_iter = result.nit.min(max_iter);
        if result.status != 0 {
            let mut message = format!(
                "lbfgs failed to converge after {n_iter} iteration(s) (status={}):\n{}\n",
                result.status, result.message
            );
            if n_iter == max_iter {
                message.push_str(&format!(
                    "\nIncrease the number of iterations to improve the convergence \
                     (max_iter={max_iter})."
                ));
            }
            message.push_str(
                "\nYou might also want to scale the data as shown in:\n    \
                 https://scikit-learn.org/stable/modules/preprocessing.html\n\
                 Please also refer to the documentation for alternative solver options:\n    \
                 https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression",
            );
            warn(Warning::Convergence { message });
        }
        // The solution is cast to the dtype of X.
        let w: Vec<f64> = result.x.iter().map(|&v| F::from_f64(v).as_f64()).collect();
        let coef = Array2::from_shape_fn((rows, n_features), |(k, j)| w[k + rows * j]);
        let intercept = Array1::from_shape_fn(rows, |k| {
            if self.fit_intercept {
                w[k + rows * n_features]
            } else {
                0.0
            }
        });
        Ok((coef, intercept, n_iter))
    }

    /// Scores of each class, as `decision_function`: one value per sample
    /// for two classes, one column per class otherwise. They are computed in
    /// float32 when both the fit data and `X` are float32, as NumPy does.
    pub fn decision_function<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<f64>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        check_array(x, &CheckOptions::for_estimator(CLASSIFIER))?;
        check_n_features(CLASSIFIER, fitted.n_features_in, x.ncols())?;
        let scores = if fitted.float32 && F::DTYPE == "float32" {
            let coef = fitted.coef.mapv(|v| v as f32);
            let mut scores = x.mapv(|v| v.as_f64() as f32).dot(&coef.t());
            for mut row in scores.rows_mut() {
                for (value, b) in row.iter_mut().zip(&fitted.intercept) {
                    *value += *b as f32;
                }
            }
            scores.mapv(f64::from)
        } else {
            let mut scores = x.mapv(Float::as_f64).dot(&fitted.coef.t());
            for mut row in scores.rows_mut() {
                for (value, b) in row.iter_mut().zip(&fitted.intercept) {
                    *value += *b;
                }
            }
            scores
        };
        Ok(if scores.ncols() == 1 {
            scores.column(0).to_owned().into_dyn()
        } else {
            scores.into_dyn()
        })
    }

    fn compute_in_f32<F: Float>(&self) -> Result<bool> {
        Ok(self.fitted()?.float32 && F::DTYPE == "float32")
    }

    /// Logarithm of the class probabilities, as `predict_log_proba`. NumPy
    /// warns when a probability is zero.
    pub fn predict_log_proba<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<Array2<f64>> {
        let Probabilities::Single(proba) = PredictProba::<F>::predict_proba(self, x)? else {
            unreachable!("one output");
        };
        if proba.iter().any(|p| *p == 0.0) {
            warn(Warning::Runtime {
                message: "divide by zero encountered in log".to_owned(),
            });
        }
        let f32_output = self.compute_in_f32::<F>()?;
        Ok(proba.mapv(|p| {
            if f32_output {
                f64::from((p as f32).ln())
            } else {
                p.ln()
            }
        }))
    }
}

impl<T: Label> Estimator for LogisticRegression<T> {
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            let dtype = if fitted.float32 {
                FloatDtype::Float32
            } else {
                FloatDtype::Float64
            };
            ModelFile::of_estimator(
                self,
                vec![
                    ("classes_", Attribute::labels(&fitted.classes)),
                    (
                        "coef_",
                        Attribute::Floats(fitted.coef.clone().into_dyn(), dtype),
                    ),
                    (
                        "intercept_",
                        Attribute::Floats(fitted.intercept.clone().into_dyn(), dtype),
                    ),
                    (
                        "n_iter_",
                        Attribute::Ints(
                            ndarray::Array1::from_elem(1, fitted.n_iter as i64).into_dyn(),
                            "int32",
                        ),
                    ),
                    (
                        "n_features_in_",
                        Attribute::Int(fitted.n_features_in as i64),
                    ),
                ],
            )
        }))
    }

    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.linear_model._logistic")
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
            Param::new("penalty", self.penalty.to_param(), "deprecated"),
            Param::new("C", self.c, 1.0),
            Param::new(
                "l1_ratio",
                self.l1_ratio.map_or(ParamValue::None, ParamValue::Float),
                0.0,
            ),
            Param::new("dual", self.dual, false),
            Param::new("tol", self.tol, 1e-4),
            Param::new("fit_intercept", self.fit_intercept, true),
            Param::new(
                "intercept_scaling",
                if self.intercept_scaling_is_int && self.intercept_scaling.fract() == 0.0 {
                    ParamValue::Int(self.intercept_scaling as i64)
                } else {
                    ParamValue::Float(self.intercept_scaling)
                },
                ParamValue::Int(1),
            ),
            Param::new(
                "class_weight",
                self.class_weight
                    .as_ref()
                    .map_or(ParamValue::None, ClassWeight::to_param),
                ParamValue::None,
            ),
            Param::new(
                "random_state",
                self.random_state.to_param(),
                ParamValue::None,
            ),
            Param::new("solver", self.solver.as_str(), "lbfgs"),
            Param::new("max_iter", self.max_iter, 100),
            Param::new("verbose", self.verbose, 0),
            Param::new("warm_start", self.warm_start, false),
            Param::new(
                "n_jobs",
                self.n_jobs.map_or(ParamValue::None, ParamValue::Int),
                ParamValue::None,
            ),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let boolean = |value: &ParamValue| match value {
            ParamValue::Bool(b) => Ok(*b),
            other => Err(other.type_error(CLASSIFIER, name, BOOL)),
        };
        let real = |value: &ParamValue, expected: &str| match value {
            ParamValue::Float(v) => Ok(*v),
            ParamValue::Int(v) => Ok(*v as f64),
            other => Err(other.type_error(CLASSIFIER, name, expected)),
        };
        match name {
            "penalty" => self.penalty = LogisticPenalty::parse(&value)?,
            "C" => self.c = real(&value, "a float in the range (0.0, inf]")?,
            "l1_ratio" => {
                self.l1_ratio = match value {
                    ParamValue::None => None,
                    other => Some(real(&other, "a float in the range [0.0, 1.0] or None")?),
                }
            }
            "dual" => self.dual = boolean(&value)?,
            "tol" => self.tol = real(&value, "a float in the range [0.0, inf)")?,
            "fit_intercept" => self.fit_intercept = boolean(&value)?,
            "intercept_scaling" => {
                self.intercept_scaling = real(&value, "a float in the range (0.0, inf)")?;
                self.intercept_scaling_is_int = matches!(value, ParamValue::Int(_));
            }
            "class_weight" => self.class_weight = ClassWeight::from_param(&value)?,
            "random_state" => self.random_state = Seed::from_param(&value, CLASSIFIER)?,
            "solver" => self.solver = LogisticSolver::parse(&value)?,
            "max_iter" => {
                self.max_iter = match value {
                    ParamValue::Int(v) => v,
                    other => {
                        return Err(other.type_error(
                            CLASSIFIER,
                            name,
                            "an int in the range [0, inf)",
                        ));
                    }
                }
            }
            "verbose" => {
                self.verbose = match value {
                    ParamValue::Int(v) => v,
                    ParamValue::Bool(b) => i64::from(b),
                    other => {
                        return Err(other.type_error(
                            CLASSIFIER,
                            name,
                            "an int in the range [0, inf), an instance of 'bool' or an \
                             instance of 'numpy.bool'",
                        ));
                    }
                }
            }
            "warm_start" => self.warm_start = boolean(&value)?,
            "n_jobs" => {
                self.n_jobs = match value {
                    ParamValue::None => None,
                    ParamValue::Int(v) => Some(v),
                    other => {
                        return Err(other.type_error(
                            CLASSIFIER,
                            name,
                            "None or an instance of 'int'",
                        ));
                    }
                }
            }
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        // clone deep-copies a RandomState instance, as sklearn.base.clone does.
        let random_state =
            Seed::from_param(&self.random_state.to_param().clone(), CLASSIFIER).unwrap_or_default();
        Box::new(Self {
            random_state,
            fitted: None,
            ..self.clone()
        })
    }

    /// Tags of scikit-learn 1.9.1, except `input_tags.sparse`, which is
    /// `false` because ferrikit does not support sparse input, and
    /// `array_api_support`, which is `false` because ferrikit works on
    /// ndarray only.
    fn tags(&self) -> Tags {
        let mut tags = Tags::base().classifier_mixin();
        if self.solver == LogisticSolver::Liblinear
            && let Some(classifier_tags) = tags.classifier_tags.as_mut()
        {
            classifier_tags.multi_class = false;
        }
        tags
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float, T: Label> FitSupervised<F, T> for LogisticRegression<T> {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_with_sample_weight(x, y, None)
    }
}

impl<F: Float, T: Label> PredictProba<F> for LogisticRegression<T> {
    /// `expit` of the scores for two classes, their softmax otherwise.
    fn predict_proba(&self, x: ArrayView2<'_, F>) -> Result<Probabilities> {
        let scores = self.decision_function(x)?;
        let f32_output = self.compute_in_f32::<F>()?;
        let n_samples = x.nrows();
        let proba = if scores.ndim() == 1 {
            let mut proba = Array2::<f64>::zeros((n_samples, 2));
            for (i, &score) in scores.iter().enumerate() {
                if f32_output {
                    let p = 1.0_f32 / (1.0 + (-(score as f32)).exp());
                    proba[[i, 1]] = f64::from(p);
                    proba[[i, 0]] = f64::from(1.0 - p);
                } else {
                    let p = 1.0 / (1.0 + (-score).exp());
                    proba[[i, 1]] = p;
                    proba[[i, 0]] = 1.0 - p;
                }
            }
            proba
        } else {
            let scores = scores
                .into_dimensionality::<ndarray::Ix2>()
                .expect("two-dimensional scores");
            if f32_output {
                let scores = scores.mapv(|v| v as f32);
                HalfMultinomialLoss::new(scores.ncols())
                    .predict_proba(scores.view())
                    .mapv(f64::from)
            } else {
                HalfMultinomialLoss::new(scores.ncols()).predict_proba(scores.view())
            }
        };
        Ok(Probabilities::Single(proba))
    }
}

impl<F: Float, T: Label> Predict<F, T> for LogisticRegression<T> {
    /// The class with the highest score: `classes_[1]` when the score is
    /// positive for two classes.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        let scores = self.decision_function(x)?;
        let classes = &self.fitted()?.classes;
        let predictions: Vec<T> = if scores.ndim() == 1 {
            scores
                .iter()
                .map(|&score| classes[usize::from(score > 0.0)].clone())
                .collect()
        } else {
            scores
                .rows()
                .into_iter()
                .map(|row| {
                    // numpy.argmax: the first maximum; NaN wins.
                    let mut best = 0;
                    for (index, &value) in row.iter().enumerate() {
                        if value.is_nan() {
                            best = index;
                            break;
                        }
                        if value > row[best] {
                            best = index;
                        }
                    }
                    classes[best].clone()
                })
                .collect()
        };
        let n = predictions.len();
        Ok(ArrayD::from_shape_vec(IxDyn(&[n]), predictions).expect("one per sample"))
    }
}

impl<F: Float, T: Label> Score<F, T> for LogisticRegression<T> {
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

impl<T: Label> DynEstimator for LogisticRegression<T> {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let y = y.ok_or_else(|| requires_y(CLASSIFIER))?;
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
        Some(with_features!(x, |x| self
            .predict_log_proba(x)
            .map(Probabilities::Single)))
    }

    fn dyn_decision_function(&self, x: Features<'_>) -> Option<Result<ArrayD<f64>>> {
        Some(with_features!(x, |x| self.decision_function(x)))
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
            let classes = ndarray::Array1::from(self.classes()?.to_vec()).into_dyn();
            output.put(classes, CLASSIFIER)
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
    fn intercept_scaling_prints_as_given() {
        let repr = |model: &LogisticRegression<i64>| {
            model
                .params()
                .into_iter()
                .find(|p| p.name == "intercept_scaling")
                .unwrap()
                .value
                .to_string()
        };
        let mut model = LogisticRegression::<i64>::new();
        assert_eq!(repr(&model), "1");
        model
            .set_param("intercept_scaling", ParamValue::Float(2.0))
            .unwrap();
        assert_eq!(repr(&model), "2.0");
        assert_eq!(model.repr(), "LogisticRegression(intercept_scaling=2.0)");
        model
            .set_param("intercept_scaling", ParamValue::Int(3))
            .unwrap();
        assert_eq!(repr(&model), "3");
        model.intercept_scaling = 0.5;
        assert_eq!(repr(&model), "0.5");
    }

    #[test]
    fn separates_two_classes() {
        let x = array![[0.0, 1.0], [1.0, 0.0], [3.0, 3.0], [4.0, 3.5]];
        let y = array![0_i64, 0, 1, 1].into_dyn();
        let mut model = LogisticRegression::<i64>::new();
        FitSupervised::<f64, i64>::fit(&mut model, x.view(), y.view()).unwrap();
        let predicted = Predict::<f64, i64>::predict(&model, x.view()).unwrap();
        assert_eq!(predicted, y);
        assert_eq!(model.coef().unwrap().dim(), (1, 2));
    }

    #[test]
    fn other_solvers_are_unsupported() {
        let x = array![[0.0], [1.0]];
        let y = array![0_i64, 1].into_dyn();
        let mut model = LogisticRegression::<i64>::new().solver(LogisticSolver::Sag);
        let error = model
            .fit_with_sample_weight(x.view(), y.view(), None)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "LogisticRegression(solver=\"sag\") is not supported by ferrikit"
        );
    }

    #[test]
    fn class_weight_keys_follow_python_equality() {
        assert!(key_matches(&ParamValue::Int(1), &ParamValue::Float(1.0)));
        assert!(key_matches(&ParamValue::Bool(true), &ParamValue::Int(1)));
        assert!(!key_matches(
            &ParamValue::Str("1".into()),
            &ParamValue::Int(1)
        ));
        assert_eq!(class_key(&1.7_f64), ParamValue::Int(1));
    }

    #[test]
    fn repr_lists_changed_parameters() {
        let model = LogisticRegression::<i64>::new()
            .c(0.5)
            .class_weight(Some(ClassWeight::Dict(vec![(ParamValue::Int(0), 2.0)])));
        assert_eq!(
            model.repr(),
            "LogisticRegression(C=0.5, class_weight={0: 2.0})"
        );
    }
}
