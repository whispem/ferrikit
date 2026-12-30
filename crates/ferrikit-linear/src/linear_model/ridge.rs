//! `sklearn.linear_model.Ridge`.

use ferrikit_core::dynamic::{
    DynEstimator, Features, FitParams, FloatTarget, Output, Target, put_float_predictions,
    requires_y,
};
use ferrikit_core::model_file::{Attribute, ModelFile};
use ferrikit_core::validation::{CheckOptions, check_is_fitted, check_sample_weight, check_x_y};
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Param, ParamValue, Predict, Result, Score, Seed, Tags,
    Warning, pyfmt, warn,
};
use ferrikit_core::{with_features, with_float_target};
use ferrikit_metrics::regressor_score;
use ferrikit_numeric::linalg::{lstsq, solve_positive_definite, svd};
use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, Axis};

use super::base::{LinearState, Preprocessed, preprocess, rescale};

const REGRESSOR: &str = "Ridge";
const BOOL: &str = "an instance of 'bool' or an instance of 'numpy.bool'";
const ALPHA: &str = "a float in the range [0.0, inf) or an array-like";

/// The `solver` parameter of [`Ridge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RidgeSolver {
    /// `"auto"`: `"cholesky"` for dense input, `"lbfgs"` with `positive`.
    #[default]
    Auto,
    /// `"svd"`: singular value decomposition of the features.
    Svd,
    /// `"cholesky"`: Cholesky factorization of the normal equations, or of
    /// the kernel when there are more features than samples.
    Cholesky,
    /// `"lsqr"`. Not supported by ferrikit yet.
    Lsqr,
    /// `"sparse_cg"`. Not supported by ferrikit yet.
    SparseCg,
    /// `"sag"`. Not supported by ferrikit yet.
    Sag,
    /// `"saga"`. Not supported by ferrikit yet.
    Saga,
    /// `"lbfgs"`, only with `positive`. Not supported by ferrikit yet.
    Lbfgs,
}

impl RidgeSolver {
    /// The solvers in the order of their names.
    const SORTED: [Self; 8] = [
        Self::Auto,
        Self::Cholesky,
        Self::Lbfgs,
        Self::Lsqr,
        Self::Sag,
        Self::Saga,
        Self::SparseCg,
        Self::Svd,
    ];

    /// The name used by scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Svd => "svd",
            Self::Cholesky => "cholesky",
            Self::Lsqr => "lsqr",
            Self::SparseCg => "sparse_cg",
            Self::Sag => "sag",
            Self::Saga => "saga",
            Self::Lbfgs => "lbfgs",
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
        Err(Error::invalid_parameter(
            "solver",
            format!(
                "The 'solver' parameter of {REGRESSOR} must be a str among {{{options}}}. \
                 Got {value} instead."
            ),
        ))
    }
}

/// The `alpha` parameter of [`Ridge`]: one penalty, or one per target.
#[derive(Debug, Clone, PartialEq)]
pub enum RidgeAlpha {
    /// The same penalty for every target.
    Scalar(f64),
    /// One penalty per target, given as a list.
    PerTarget(Vec<f64>),
}

impl Default for RidgeAlpha {
    fn default() -> Self {
        Self::Scalar(1.0)
    }
}

impl RidgeAlpha {
    fn to_param(&self) -> ParamValue {
        match self {
            Self::Scalar(alpha) => ParamValue::Float(*alpha),
            Self::PerTarget(alphas) => {
                ParamValue::List(alphas.iter().map(|a| ParamValue::Float(*a)).collect())
            }
        }
    }

    fn from_param(value: &ParamValue) -> Result<Self> {
        let number = |value: &ParamValue| match value {
            ParamValue::Float(v) => Some(*v),
            ParamValue::Int(v) => Some(*v as f64),
            _ => None,
        };
        match value {
            ParamValue::List(items) => items
                .iter()
                .map(number)
                .collect::<Option<Vec<f64>>>()
                .map(Self::PerTarget)
                .ok_or_else(|| value.type_error(REGRESSOR, "alpha", ALPHA)),
            other => number(other)
                .map(Self::Scalar)
                .ok_or_else(|| other.type_error(REGRESSOR, "alpha", ALPHA)),
        }
    }

    /// One penalty per target, as `_ridge_regression` broadcasts them.
    fn per_target(&self, n_targets: usize) -> Result<Vec<f64>> {
        let alphas = match self {
            Self::Scalar(alpha) => vec![*alpha],
            Self::PerTarget(alphas) => alphas.clone(),
        };
        if alphas.len() == 1 {
            return Ok(vec![alphas[0]; n_targets]);
        }
        if alphas.len() != n_targets {
            return Err(Error::invalid_input(format!(
                "Number of targets and number of penalties do not correspond: {} != {n_targets}",
                alphas.len()
            )));
        }
        Ok(alphas)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct RidgeFitted {
    state: LinearState,
    solver: RidgeSolver,
    /// Iterations per target of the iterative solvers, `None` for the
    /// others. Only a loaded model has one: ferrikit fits with the
    /// `"cholesky"` and `"svd"` solvers.
    n_iter: Option<Vec<usize>>,
}

/// Linear least squares with an L2 penalty, as
/// `sklearn.linear_model.Ridge`.
///
/// ferrikit implements the `"auto"`, `"cholesky"` and `"svd"` solvers for
/// dense input. The other solvers and `positive` return
/// [`Error::Unsupported`] from `fit`.
#[derive(Debug, Clone)]
pub struct Ridge {
    /// Penalty strength, one value or one per target.
    pub alpha: RidgeAlpha,
    /// Whether to fit an intercept.
    pub fit_intercept: bool,
    /// `copy_X`. ferrikit never modifies its inputs, so the value has no
    /// effect; it is kept for parameter compatibility.
    pub copy_x: bool,
    /// Maximum number of iterations of the iterative solvers. Unused by the
    /// `"cholesky"` and `"svd"` solvers, as in scikit-learn.
    pub max_iter: Option<i64>,
    /// Tolerance of the iterative solvers. Unused by the `"cholesky"` and
    /// `"svd"` solvers, as in scikit-learn.
    pub tol: f64,
    /// Solver.
    pub solver: RidgeSolver,
    /// Constrain the coefficients to be non-negative.
    pub positive: bool,
    /// Seed of the `"sag"` and `"saga"` solvers.
    pub random_state: Seed,
    fitted: Option<RidgeFitted>,
}

impl Default for Ridge {
    fn default() -> Self {
        Self {
            alpha: RidgeAlpha::default(),
            fit_intercept: true,
            copy_x: true,
            max_iter: None,
            tol: 1e-4,
            solver: RidgeSolver::Auto,
            positive: false,
            random_state: Seed::None,
            fitted: None,
        }
    }
}

impl Ridge {
    /// A regressor with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `alpha`.
    pub fn alpha(mut self, alpha: RidgeAlpha) -> Self {
        self.alpha = alpha;
        self
    }

    /// Sets `fit_intercept`.
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Sets `copy_X`.
    pub fn copy_x(mut self, copy_x: bool) -> Self {
        self.copy_x = copy_x;
        self
    }

    /// Sets `max_iter`.
    pub fn max_iter(mut self, max_iter: Option<i64>) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Sets `tol`.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Sets `solver`.
    pub fn solver(mut self, solver: RidgeSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Sets `positive`.
    pub fn positive(mut self, positive: bool) -> Self {
        self.positive = positive;
        self
    }

    /// Sets `random_state`.
    pub fn random_state(mut self, random_state: Seed) -> Self {
        self.random_state = random_state;
        self
    }

    /// Builds a fitted regressor from a model file exported from
    /// scikit-learn, as described in [`ferrikit_core::model_file`].
    ///
    /// The parameters are set with [`Estimator::set_param`] and the
    /// attributes `coef_`, `intercept_`, `n_iter_`, `solver_` and
    /// `n_features_in_` are checked. Prediction does not depend on the
    /// solver, so models fitted with any solver can be loaded.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        file.expect(
            REGRESSOR,
            &[
                "coef_",
                "intercept_",
                "n_iter_",
                "solver_",
                "n_features_in_",
            ],
            &[],
        )?;
        let mut model = Self::new();
        file.apply_params(&mut model)?;
        let invalid =
            |message: String| Error::invalid_input(format!("Invalid model file: {message}"));
        let state = LinearState::from_model_file(file, model.fit_intercept, true)?;
        let solver = match RidgeSolver::parse(&ParamValue::Str(file.string("solver_")?)) {
            Ok(RidgeSolver::Auto) | Err(_) => {
                return Err(invalid(
                    "`solver_` must name a solver other than \"auto\".".to_owned(),
                ));
            }
            Ok(solver) => solver,
        };
        let n_iter = if file.is_none("n_iter_")? {
            None
        } else {
            let counts = file.numeric("n_iter_")?;
            let n_targets = state.coef.nrows();
            let valid = counts.shape() == [n_targets]
                && counts.iter().all(|n| n.fract() == 0.0 && *n >= 0.0);
            if !valid {
                return Err(invalid(format!(
                    "`n_iter_` must be None or hold {n_targets} non-negative integers."
                )));
            }
            Some(counts.iter().map(|n| *n as usize).collect())
        };
        model.fitted = Some(RidgeFitted {
            state,
            solver,
            n_iter,
        });
        Ok(model)
    }

    fn fitted(&self) -> Result<&RidgeFitted> {
        self.fitted
            .as_ref()
            .ok_or_else(|| Error::not_fitted(REGRESSOR))
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.state.n_features_in)
    }

    /// Coefficients, as `coef_`: of shape `(n_features,)` for a single
    /// target, even given as a column, `(n_targets, n_features)` otherwise.
    pub fn coef(&self) -> Result<ArrayD<f64>> {
        Ok(self.fitted()?.state.coef())
    }

    /// Intercept, as `intercept_`: zero without `fit_intercept`, a scalar
    /// for a one-dimensional target, `(n_targets,)` otherwise.
    pub fn intercept(&self) -> Result<ArrayD<f64>> {
        Ok(self.fitted()?.state.intercept())
    }

    /// Solver used by the last fit, as `solver_`: `"cholesky"`, or `"svd"`
    /// when the Cholesky factorization failed. A loaded model has the solver
    /// that fitted it in scikit-learn.
    pub fn solver_used(&self) -> Result<RidgeSolver> {
        Ok(self.fitted()?.solver)
    }

    /// Number of iterations per target, as `n_iter_`: `None` for the
    /// `"cholesky"` and `"svd"` solvers.
    pub fn n_iter(&self) -> Result<Option<Vec<usize>>> {
        Ok(self.fitted()?.n_iter.clone())
    }

    /// Checks the parameters as `_validate_params` does before `fit`.
    fn validate_params(&self) -> Result<()> {
        if let RidgeAlpha::Scalar(alpha) = self.alpha
            && (alpha.is_nan() || alpha < 0.0)
        {
            return Err(Error::invalid_parameter(
                "alpha",
                format!(
                    "The 'alpha' parameter of {REGRESSOR} must be {ALPHA}. Got {} instead.",
                    pyfmt::format_float(alpha)
                ),
            ));
        }
        if let Some(max_iter) = self.max_iter
            && max_iter < 1
        {
            return Err(Error::invalid_parameter(
                "max_iter",
                format!(
                    "The 'max_iter' parameter of {REGRESSOR} must be an int in the range \
                     [1, inf) or None. Got {max_iter} instead."
                ),
            ));
        }
        if self.tol.is_nan() || self.tol < 0.0 {
            return Err(Error::invalid_parameter(
                "tol",
                format!(
                    "The 'tol' parameter of {REGRESSOR} must be a float in the range \
                     [0.0, inf). Got {} instead.",
                    pyfmt::format_float(self.tol)
                ),
            ));
        }
        Ok(())
    }

    /// Fits with sample weights, as `fit(X, y, sample_weight=...)`.
    pub fn fit_with_sample_weight<F: Float, T: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.fitted = None;
        self.validate_params()?;
        check_x_y(x, y.view(), true, &CheckOptions::for_estimator(REGRESSOR))?;
        if self.solver == RidgeSolver::Lbfgs && !self.positive {
            return Err(Error::invalid_input(
                "'lbfgs' solver can be used only when positive=True. Please use another solver.",
            ));
        }
        if self.positive && !matches!(self.solver, RidgeSolver::Auto | RidgeSolver::Lbfgs) {
            return Err(Error::invalid_input(format!(
                "solver='{}' does not support positive fitting. Please set the solver to \
                 'auto' or 'lbfgs', or set `positive=False`",
                self.solver.as_str()
            )));
        }
        let (n_samples, n_features) = x.dim();
        let y_ndim = y.ndim();
        let sample_weight = match sample_weight {
            Some(weights) => Some(check_sample_weight(Some(weights), n_samples)?),
            None => None,
        };
        let Preprocessed {
            mut x,
            mut y,
            offsets,
        } = preprocess(x, y, self.fit_intercept, sample_weight.as_ref())?;
        if let Some(weights) = &sample_weight {
            rescale(&mut x, &mut y, weights);
        }
        let alphas = self.alpha.per_target(y.ncols())?;
        let solver = match self.solver {
            RidgeSolver::Auto if self.positive => RidgeSolver::Lbfgs,
            RidgeSolver::Auto => RidgeSolver::Cholesky,
            solver => solver,
        };
        if self.positive {
            return Err(Error::unsupported("Ridge(positive=True)"));
        }
        let (coef, solver) = match solver {
            RidgeSolver::Cholesky => match solve_cholesky(&x, &y, &alphas)? {
                Some(coef) => (coef, RidgeSolver::Cholesky),
                None => (solve_svd(&x, &y, &alphas)?, RidgeSolver::Svd),
            },
            RidgeSolver::Svd => (solve_svd(&x, &y, &alphas)?, RidgeSolver::Svd),
            other => {
                return Err(Error::unsupported(format!(
                    "Ridge(solver=\"{}\")",
                    other.as_str()
                )));
            }
        };
        self.fitted = Some(RidgeFitted {
            state: LinearState::new(n_features, y_ndim, coef, offsets, true),
            solver,
            n_iter: None,
        });
        Ok(())
    }
}

/// `"cholesky"` solver: coefficients of shape `(n_targets, n_features)`, or
/// `None` when the factorization fails and scikit-learn falls back to
/// `"svd"`.
fn solve_cholesky(x: &Array2<f64>, y: &Array2<f64>, alphas: &[f64]) -> Result<Option<Array2<f64>>> {
    let (n_samples, n_features) = x.dim();
    let one_alpha = alphas.iter().all(|a| *a == alphas[0]);
    if n_features > n_samples {
        // Kernel form: coef = X^T (X X^T + alpha I)^-1 y.
        let kernel = x.dot(&x.t());
        let dual = if one_alpha {
            let shifted = add_to_diagonal(&kernel, alphas[0]);
            match solve_positive_definite(shifted.view(), y.view())? {
                Some(dual) => dual,
                None => {
                    warn(Warning::User {
                        message: "Singular matrix in solving dual problem. Using \
                                  least-squares solution instead."
                            .to_owned(),
                    });
                    lstsq(shifted.view(), y.view(), None)?.solution
                }
            }
        } else {
            let mut dual = Array2::<f64>::zeros((n_samples, y.ncols()));
            for (target, alpha) in alphas.iter().enumerate() {
                let shifted = add_to_diagonal(&kernel, *alpha);
                let column = y.column(target).insert_axis(Axis(1));
                let Some(solution) = solve_positive_definite(shifted.view(), column)? else {
                    return Ok(None);
                };
                dual.column_mut(target).assign(&solution.column(0));
            }
            dual
        };
        return Ok(Some(x.t().dot(&dual).reversed_axes()));
    }
    let gram = x.t().dot(x);
    let xy = x.t().dot(y);
    if one_alpha {
        let shifted = add_to_diagonal(&gram, alphas[0]);
        return Ok(solve_positive_definite(shifted.view(), xy.view())?.map(|c| c.reversed_axes()));
    }
    let mut coef = Array2::<f64>::zeros((y.ncols(), n_features));
    for (target, alpha) in alphas.iter().enumerate() {
        let shifted = add_to_diagonal(&gram, *alpha);
        let column = xy.column(target).insert_axis(Axis(1));
        let Some(solution) = solve_positive_definite(shifted.view(), column)? else {
            return Ok(None);
        };
        coef.row_mut(target).assign(&solution.column(0));
    }
    Ok(Some(coef))
}

fn add_to_diagonal(a: &Array2<f64>, value: f64) -> Array2<f64> {
    let mut shifted = a.clone();
    shifted.diag_mut().mapv_inplace(|d| d + value);
    shifted
}

/// `"svd"` solver: `V diag(s / (s^2 + alpha)) U^T y` over the singular
/// values above 1e-15, as `_solve_svd`.
fn solve_svd(x: &Array2<f64>, y: &Array2<f64>, alphas: &[f64]) -> Result<Array2<f64>> {
    if x.iter().any(|v| !v.is_finite()) {
        // numpy.linalg.svd fails to converge on non-finite input.
        return Err(Error::lin_alg("SVD did not converge"));
    }
    let decomposition = svd(x.view())?;
    let uty = decomposition.u.t().dot(y);
    let mut d_uty = Array2::<f64>::zeros(uty.dim());
    for (i, &s) in decomposition.s.iter().enumerate() {
        if s > 1e-15 {
            for (target, alpha) in alphas.iter().enumerate() {
                d_uty[[i, target]] = s / (s * s + alpha) * uty[[i, target]];
            }
        }
    }
    Ok(decomposition.vt.t().dot(&d_uty).reversed_axes())
}

impl Estimator for Ridge {
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            let mut attributes = fitted.state.model_attributes();
            let n_iter = fitted.n_iter.as_ref().map_or(Attribute::None, |counts| {
                Attribute::Ints(
                    ndarray::Array1::from_iter(counts.iter().map(|n| *n as i64)).into_dyn(),
                    "int32",
                )
            });
            attributes.push(("n_iter_", n_iter));
            attributes.push(("solver_", Attribute::Str(fitted.solver.as_str().to_owned())));
            attributes.push((
                "n_features_in_",
                Attribute::Int(fitted.state.n_features_in as i64),
            ));
            ModelFile::of_estimator(self, attributes)
        }))
    }

    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.linear_model._ridge")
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
        REGRESSOR
    }

    fn params(&self) -> Vec<Param> {
        vec![
            Param::new("alpha", self.alpha.to_param(), 1.0),
            Param::new("fit_intercept", self.fit_intercept, true),
            Param::new("copy_X", self.copy_x, true),
            Param::new("max_iter", self.max_iter, ParamValue::None),
            Param::new("tol", self.tol, 1e-4),
            Param::new("solver", self.solver.as_str(), "auto"),
            Param::new("positive", self.positive, false),
            Param::new(
                "random_state",
                self.random_state.to_param(),
                ParamValue::None,
            ),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let boolean = |value: &ParamValue| match value {
            ParamValue::Bool(b) => Ok(*b),
            other => Err(other.type_error(REGRESSOR, name, BOOL)),
        };
        match name {
            "alpha" => self.alpha = RidgeAlpha::from_param(&value)?,
            "fit_intercept" => self.fit_intercept = boolean(&value)?,
            "copy_X" => self.copy_x = boolean(&value)?,
            "positive" => self.positive = boolean(&value)?,
            "max_iter" => {
                self.max_iter = match value {
                    ParamValue::None => None,
                    ParamValue::Int(max_iter) => Some(max_iter),
                    other => {
                        return Err(other.type_error(
                            REGRESSOR,
                            name,
                            "an int in the range [1, inf) or None",
                        ));
                    }
                }
            }
            "tol" => {
                self.tol = match value {
                    ParamValue::Float(_) | ParamValue::Int(_) => {
                        value.expect_float(REGRESSOR, name)?
                    }
                    other => {
                        return Err(other.type_error(
                            REGRESSOR,
                            name,
                            "a float in the range [0.0, inf)",
                        ));
                    }
                }
            }
            "solver" => self.solver = RidgeSolver::parse(&value)?,
            "random_state" => self.random_state = Seed::from_param(&value, REGRESSOR)?,
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        // clone deep-copies a RandomState instance, as sklearn.base.clone does.
        let random_state =
            Seed::from_param(&self.random_state.to_param().clone(), REGRESSOR).unwrap_or_default();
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
        Tags::base().regressor_mixin().multi_output_mixin()
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float, T: Float> FitSupervised<F, T> for Ridge {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_with_sample_weight(x, y, None)
    }
}

impl<F: Float, T: Float> Predict<F, T> for Ridge {
    /// `X @ coef_.T + intercept_`, one-dimensional when `coef_` is.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        check_is_fitted(self, None)?;
        self.fitted()?.state.predict(REGRESSOR, x)
    }
}

impl<F: Float, T: Float> Score<F, T> for Ridge {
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

impl DynEstimator for Ridge {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let y = y.ok_or_else(|| requires_y(REGRESSOR))?;
        let y = FloatTarget::of(y, REGRESSOR)?;
        with_features!(x, |x| with_float_target!(y, |y| {
            self.fit_with_sample_weight(x, y, params.sample_weight)
        }))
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
    use ndarray::{Array1, array};

    use super::*;

    #[test]
    fn zero_penalty_matches_least_squares() {
        let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 1.0]];
        let y: Array1<f64> = x.column(0).mapv(|v| 2.0 * v) - x.column(1) + 0.5;
        for solver in [RidgeSolver::Cholesky, RidgeSolver::Svd] {
            let mut ridge = Ridge::new().alpha(RidgeAlpha::Scalar(0.0)).solver(solver);
            FitSupervised::<f64, f64>::fit(&mut ridge, x.view(), y.view().into_dyn()).unwrap();
            let coef = ridge.coef().unwrap();
            assert!((coef[[0]] - 2.0).abs() < 1e-12 && (coef[[1]] + 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn indefinite_systems_fall_back_to_svd() {
        let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 1.0]];
        let y = array![1.0, 2.0, 0.0, 1.0];
        let mut ridge = Ridge::new().alpha(RidgeAlpha::PerTarget(vec![-100.0]));
        FitSupervised::<f64, f64>::fit(&mut ridge, x.view(), y.view().into_dyn()).unwrap();
        assert_eq!(ridge.solver_used(), Ok(RidgeSolver::Svd));
    }

    #[test]
    fn iterative_solvers_are_unsupported() {
        let mut ridge = Ridge::new().solver(RidgeSolver::Sag);
        let error = ridge
            .fit_with_sample_weight(
                array![[1.0], [2.0]].view(),
                array![1.0, 2.0].view().into_dyn(),
                None,
            )
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Ridge(solver=\"sag\") is not supported by ferrikit"
        );
        assert!(!ridge.is_fitted());
    }

    #[test]
    fn positive_is_unsupported() {
        let mut ridge = Ridge::new().positive(true);
        let error = ridge
            .fit_with_sample_weight(
                array![[1.0], [2.0]].view(),
                array![1.0, 2.0].view().into_dyn(),
                None,
            )
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Ridge(positive=True) is not supported by ferrikit"
        );
    }

    #[test]
    fn repr_lists_changed_parameters() {
        let ridge = Ridge::new()
            .alpha(RidgeAlpha::PerTarget(vec![1.0, 2.0]))
            .solver(RidgeSolver::Svd)
            .max_iter(Some(5));
        assert_eq!(
            ridge.repr(),
            "Ridge(alpha=[1.0, 2.0], max_iter=5, solver='svd')"
        );
    }
}
