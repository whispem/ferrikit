//! `sklearn.linear_model.ElasticNet` and `Lasso`, fitted by coordinate
//! descent.
//!
//! The fit follows `ElasticNet.fit` of scikit-learn 1.9.1 for dense input:
//! the data are centered and scaled by the sample weights in the precision
//! of `X`, and each target is fitted by
//! [`ferrikit_numeric::optimize::enet_coordinate_descent`], which takes the
//! same iterations as the Cython code. `precompute=True` and a precomputed
//! Gram matrix are not supported.

use ferrikit_core::dynamic::{
    DynEstimator, Features, FitParams, FloatTarget, Output, Target, put_float_predictions,
    requires_y,
};
use ferrikit_core::model_file::{Attribute, ModelFile};
use ferrikit_core::validation::{CheckOptions, check_is_fitted, check_sample_weight, check_x_y};
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Param, ParamValue, Predict, Result, Score, Seed, Tags,
    Warning, check_random_state, pyfmt, warn,
};
use ferrikit_core::{with_features, with_float_target};
use ferrikit_metrics::regressor_score;
use ferrikit_numeric::optimize::{EnetOptions, RAND_R_MAX, enet_coordinate_descent};
use ferrikit_numeric::reduce::pairwise_sum;
use ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, IxDyn};

use super::base::LinearState;

const BOOL: &str = "an instance of 'bool' or an instance of 'numpy.bool'";
const MODULE: &str = "sklearn.linear_model._coordinate_descent";

/// The `selection` parameter: the order in which coordinates are updated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Selection {
    /// `"cyclic"`: in order.
    #[default]
    Cyclic,
    /// `"random"`: a random coordinate at each step.
    Random,
}

impl Selection {
    /// The name of the option in scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cyclic => "cyclic",
            Self::Random => "random",
        }
    }

    fn parse(value: &ParamValue, estimator: &str) -> Result<Self> {
        match value {
            ParamValue::Str(s) if s == "cyclic" => Ok(Self::Cyclic),
            ParamValue::Str(s) if s == "random" => Ok(Self::Random),
            other => Err(Error::invalid_parameter(
                "selection",
                format!(
                    "The 'selection' parameter of {estimator} must be a str among {{'cyclic', \
                     'random'}}. Got {other} instead."
                ),
            )),
        }
    }
}

/// The parameters shared by [`ElasticNet`] and [`Lasso`].
#[derive(Debug, Clone)]
struct Settings {
    alpha: f64,
    l1_ratio: f64,
    fit_intercept: bool,
    precompute: bool,
    max_iter: Option<i64>,
    tol: f64,
    warm_start: bool,
    positive: bool,
    random_state: Seed,
    selection: Selection,
}

/// The fitted state of [`ElasticNet`] and [`Lasso`].
#[derive(Debug, Clone)]
struct EnetFitted {
    state: LinearState,
    /// Iterations of each target.
    n_iter: Vec<usize>,
    /// Duality gap of each target, divided by the number of samples, in the
    /// precision of `X`.
    dual_gap: Vec<f64>,
    /// Whether `n_iter_` and `dual_gap_` are lists, for several targets.
    per_target: bool,
}

impl EnetFitted {
    fn n_iter(&self) -> ArrayD<usize> {
        if self.per_target {
            Array1::from(self.n_iter.clone()).into_dyn()
        } else {
            ArrayD::from_elem(IxDyn(&[]), self.n_iter[0])
        }
    }

    fn dual_gap(&self) -> ArrayD<f64> {
        if self.per_target {
            Array1::from(self.dual_gap.clone()).into_dyn()
        } else {
            ArrayD::from_elem(IxDyn(&[]), self.dual_gap[0])
        }
    }
}

/// `numpy.average(column, weights=weights)` of a contiguous column, in the
/// precision of the data: pairwise sums, as NumPy computes them.
fn average<F: Float>(column: &[F], weights: Option<&[F]>) -> F {
    match weights {
        None => pairwise_sum(column) / F::from_f64(column.len() as f64),
        Some(weights) => {
            let products: Vec<F> = column.iter().zip(weights).map(|(x, w)| *x * *w).collect();
            pairwise_sum(&products) / pairwise_sum(weights)
        }
    }
}

fn dot<F: Float>(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::zero(), |sum, (x, y)| sum + *x * *y)
}

impl Settings {
    fn validate(&self, estimator: &str, has_l1_ratio: bool) -> Result<()> {
        let range = |name: &'static str, value: f64, interval: &str| {
            Error::invalid_parameter(
                name,
                format!(
                    "The '{name}' parameter of {estimator} must be a float in the range \
                     {interval}. Got {} instead.",
                    pyfmt::format_float(value)
                ),
            )
        };
        if self.alpha.is_nan() || self.alpha < 0.0 {
            return Err(range("alpha", self.alpha, "[0.0, inf)"));
        }
        if has_l1_ratio && !(0.0..=1.0).contains(&self.l1_ratio) {
            return Err(range("l1_ratio", self.l1_ratio, "[0.0, 1.0]"));
        }
        if let Some(max_iter) = self.max_iter
            && max_iter < 1
        {
            return Err(Error::invalid_parameter(
                "max_iter",
                format!(
                    "The 'max_iter' parameter of {estimator} must be an int in the range \
                     [1, inf) or None. Got {max_iter} instead."
                ),
            ));
        }
        if self.tol.is_nan() || self.tol < 0.0 {
            return Err(range("tol", self.tol, "[0.0, inf)"));
        }
        Ok(())
    }

    /// `ElasticNet.fit` for dense input.
    fn fit<F: Float, T: Float>(
        &self,
        estimator: &str,
        has_l1_ratio: bool,
        previous: Option<&EnetFitted>,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<EnetFitted> {
        self.validate(estimator, has_l1_ratio)?;
        if self.alpha == 0.0 {
            warn(Warning::User {
                message: "With alpha=0, this algorithm does not converge well. You are advised \
                          to use the LinearRegression estimator"
                    .to_owned(),
            });
        }
        check_x_y(x, y.view(), true, &CheckOptions::for_estimator(estimator))?;
        if self.precompute {
            return Err(Error::unsupported(format!("{estimator}(precompute=True)")));
        }
        let (n_samples, n_features) = x.dim();
        let y_ndim = y.ndim();
        let mut x: Array2<F> = x.to_owned();
        let mut y: Array2<F> = if y_ndim == 1 {
            y.mapv(|v| F::from_f64(v.as_f64()))
                .into_shape_with_order((n_samples, 1))
                .expect("one column")
        } else {
            y.mapv(|v| F::from_f64(v.as_f64()))
                .into_dimensionality()
                .expect("two-dimensional target")
        };
        let n_targets = y.ncols();
        // sample_weight * (n_samples / np.sum(sample_weight)), in the dtype
        // of X.
        let weights: Option<Vec<F>> = match sample_weight {
            Some(weights) => {
                let weights: Vec<F> = check_sample_weight(Some(weights), n_samples)?
                    .iter()
                    .map(|w| F::from_f64(*w))
                    .collect();
                let factor = F::from_f64(n_samples as f64) / pairwise_sum(&weights);
                Some(weights.iter().map(|w| *w * factor).collect())
            }
            None => None,
        };
        let weights = weights.as_deref();
        // _preprocess_data
        let mut x_offset = vec![F::zero(); n_features];
        let mut y_offset = vec![F::zero(); n_targets];
        if self.fit_intercept {
            for (j, offset) in x_offset.iter_mut().enumerate() {
                let column = x.column(j).to_vec();
                *offset = average(&column, weights);
                x.column_mut(j).mapv_inplace(|v| v - *offset);
            }
            for (k, offset) in y_offset.iter_mut().enumerate() {
                let column = y.column(k).to_vec();
                *offset = average(&column, weights);
                y.column_mut(k).mapv_inplace(|v| v - *offset);
            }
        }
        // _rescale_data
        if let Some(weights) = weights {
            for (i, w) in weights.iter().enumerate() {
                let root = w.sqrt();
                x.row_mut(i).mapv_inplace(|v| v * root);
                y.row_mut(i).mapv_inplace(|v| v * root);
            }
        }
        let Some(max_iter) = self.max_iter else {
            return Err(Error::invalid_type("an integer is required"));
        };
        let mut coef: Array2<F> = match previous {
            Some(previous) if self.warm_start => {
                let coef = &previous.state.coef;
                if coef.dim() != (n_targets, n_features) {
                    return Err(Error::invalid_input(format!(
                        "The coefficients of the previous fit have the shape {}, which does not \
                         match {n_targets} targets and {n_features} features.",
                        pyfmt::format_shape(&[coef.nrows(), coef.ncols()])
                    )));
                }
                coef.mapv(F::from_f64)
            }
            _ => Array2::zeros((n_targets, n_features)),
        };
        let l1_reg = F::from_f64(self.alpha * self.l1_ratio * n_samples as f64);
        let l2_reg = F::from_f64(self.alpha * (1.0 - self.l1_ratio) * n_samples as f64);
        let mut n_iter = Vec::with_capacity(n_targets);
        let mut dual_gap = Vec::with_capacity(n_targets);
        for k in 0..n_targets {
            // enet_path calls check_random_state for each target.
            let rng = check_random_state(&self.random_state)?;
            let seed = rng
                .lock()
                .expect("random state lock")
                .randint(0, i64::from(RAND_R_MAX))? as u32;
            let options = EnetOptions {
                max_iter: max_iter as usize,
                random: self.selection == Selection::Random,
                positive: self.positive,
                do_screening: true,
                seed,
            };
            let target = y.column(k).to_vec();
            let mut w = coef.row(k).to_vec();
            let result = enet_coordinate_descent(
                &mut w,
                l1_reg,
                l2_reg,
                x.view(),
                &target,
                F::from_f64(self.tol),
                &options,
            );
            coef.row_mut(k).assign(&Array1::from(w));
            n_iter.push(result.n_iter);
            // dual_gap_ / n_samples in float64, stored in the dtype of X.
            dual_gap.push(F::from_f64(result.gap.as_f64() / n_samples as f64).as_f64());
        }
        // _set_intercept: y_offset - X_offset @ coef_.T, in the dtype of X.
        let intercept: Option<Array1<f64>> = self.fit_intercept.then(|| {
            (0..n_targets)
                .map(|k| (y_offset[k] - dot(&x_offset, &coef.row(k).to_vec())).as_f64())
                .collect()
        });
        let finite =
            coef.iter().all(|v| v.is_finite()) && intercept.iter().flatten().all(|v| v.is_finite());
        if !finite {
            return Err(Error::invalid_input(
                "Coordinate descent iterations resulted in non-finite parameter values. The \
                 input data may contain large values and need to be preprocessed.",
            ));
        }
        Ok(EnetFitted {
            state: LinearState {
                n_features_in: n_features,
                y_ndim,
                coef: coef.mapv(Float::as_f64),
                intercept,
                ravel_single_target: true,
            },
            n_iter,
            dual_gap,
            per_target: n_targets > 1,
        })
    }

    fn set_param(&mut self, estimator: &str, name: &str, value: ParamValue) -> Result<()> {
        let boolean = |value: &ParamValue| match value {
            ParamValue::Bool(b) => Ok(*b),
            other => Err(other.type_error(estimator, name, BOOL)),
        };
        let float = |value: ParamValue, expected: &str| match value {
            ParamValue::Float(_) | ParamValue::Int(_) => value.expect_float(estimator, name),
            other => Err(other.type_error(estimator, name, expected)),
        };
        match name {
            "alpha" => self.alpha = float(value, "a float in the range [0.0, inf)")?,
            "l1_ratio" => self.l1_ratio = float(value, "a float in the range [0.0, 1.0]")?,
            "fit_intercept" => self.fit_intercept = boolean(&value)?,
            "precompute" => {
                self.precompute = match value {
                    ParamValue::Bool(b) => b,
                    ParamValue::List(_) | ParamValue::Tuple(_) => {
                        return Err(Error::unsupported(format!(
                            "{estimator}(precompute=<Gram matrix>)"
                        )));
                    }
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "an instance of 'bool' or an instance of 'numpy.bool' or an \
                             array-like",
                        ));
                    }
                }
            }
            "max_iter" => {
                self.max_iter = match value {
                    ParamValue::None => None,
                    ParamValue::Int(max_iter) => Some(max_iter),
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "an int in the range [1, inf) or None",
                        ));
                    }
                }
            }
            "tol" => self.tol = float(value, "a float in the range [0.0, inf)")?,
            "warm_start" => self.warm_start = boolean(&value)?,
            "positive" => self.positive = boolean(&value)?,
            "random_state" => self.random_state = Seed::from_param(&value, estimator)?,
            "selection" => self.selection = Selection::parse(&value, estimator)?,
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }
}

/// The fitted attributes of a model file of [`ElasticNet`] or [`Lasso`].
fn fitted_from_model_file(file: &ModelFile, fit_intercept: bool) -> Result<EnetFitted> {
    let invalid = |message: String| Error::invalid_input(format!("Invalid model file: {message}"));
    let state = LinearState::from_model_file(file, fit_intercept, true)?;
    let n_targets = state.coef.nrows();
    let n_iter = file.numeric("n_iter_")?;
    let dual_gap = file.numeric("dual_gap_")?;
    let per_target = n_targets > 1;
    let expected: &[usize] = if per_target { &[n_targets] } else { &[] };
    if n_iter.shape() != expected || n_iter.iter().any(|n| n.fract() != 0.0 || *n < 0.0) {
        return Err(invalid(format!(
            "`n_iter_` must hold one non-negative integer per target, {n_targets}."
        )));
    }
    if dual_gap.shape() != expected {
        return Err(invalid(format!(
            "`dual_gap_` must hold one value per target, {n_targets}."
        )));
    }
    Ok(EnetFitted {
        state,
        n_iter: n_iter.iter().map(|n| *n as usize).collect(),
        dual_gap: dual_gap.iter().copied().collect(),
        per_target,
    })
}

const ATTRIBUTES: [&str; 5] = [
    "coef_",
    "intercept_",
    "n_iter_",
    "dual_gap_",
    "n_features_in_",
];

macro_rules! coordinate_descent_estimator {
    (
        $(#[$doc:meta])*
        $name:ident, $estimator:literal, has_l1_ratio = $has_l1_ratio:literal,
        { $($(#[$field_doc:meta])* $field:ident),* $(,)? }
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $name {
            /// Strength of the penalty.
            pub alpha: f64,
            $($(#[$field_doc])* pub $field: f64,)*
            /// Whether to fit an intercept.
            pub fit_intercept: bool,
            /// `precompute`. Only `false` is supported: `true` returns
            /// [`Error::Unsupported`] from `fit`.
            pub precompute: bool,
            /// Maximum number of passes over the coordinates. `None` fails in
            /// `fit`, as in scikit-learn.
            pub max_iter: Option<i64>,
            /// `copy_X`. ferrikit never modifies its inputs, so the value has
            /// no effect; it is kept for parameter compatibility.
            pub copy_x: bool,
            /// Tolerance on the duality gap, relative to `y @ y`.
            pub tol: f64,
            /// Start from the coefficients of the previous fit.
            pub warm_start: bool,
            /// Constrain the coefficients to be non-negative.
            pub positive: bool,
            /// Seed of the random coordinate order.
            pub random_state: Seed,
            /// Order of the coordinate updates.
            pub selection: Selection,
            fitted: Option<EnetFitted>,
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    alpha: 1.0,
                    $($field: 0.5,)*
                    fit_intercept: true,
                    precompute: false,
                    max_iter: Some(1000),
                    copy_x: true,
                    tol: 1e-4,
                    warm_start: false,
                    positive: false,
                    random_state: Seed::None,
                    selection: Selection::Cyclic,
                    fitted: None,
                }
            }
        }

        impl $name {
            /// The estimator with the defaults of scikit-learn.
            pub fn new() -> Self {
                Self::default()
            }

            /// Sets `alpha`.
            pub fn alpha(mut self, alpha: f64) -> Self {
                self.alpha = alpha;
                self
            }

            fn settings(&self) -> Settings {
                #[allow(unused_mut, unused_assignments)]
                let mut l1_ratio = 1.0;
                $(l1_ratio = self.$field;)*
                Settings {
                    alpha: self.alpha,
                    l1_ratio,
                    fit_intercept: self.fit_intercept,
                    precompute: self.precompute,
                    max_iter: self.max_iter,
                    tol: self.tol,
                    warm_start: self.warm_start,
                    positive: self.positive,
                    random_state: self.random_state.clone(),
                    selection: self.selection,
                }
            }

            fn store(&mut self, settings: Settings) {
                $(self.$field = settings.l1_ratio;)*
                self.alpha = settings.alpha;
                self.fit_intercept = settings.fit_intercept;
                self.precompute = settings.precompute;
                self.max_iter = settings.max_iter;
                self.tol = settings.tol;
                self.warm_start = settings.warm_start;
                self.positive = settings.positive;
                self.random_state = settings.random_state;
                self.selection = settings.selection;
            }

            fn fitted(&self) -> Result<&EnetFitted> {
                self.fitted.as_ref().ok_or_else(|| Error::not_fitted($estimator))
            }

            /// Number of features seen in `fit`, as `n_features_in_`.
            pub fn n_features_in(&self) -> Result<usize> {
                Ok(self.fitted()?.state.n_features_in)
            }

            /// `coef_`: one-dimensional for a single target.
            pub fn coef(&self) -> Result<ArrayD<f64>> {
                Ok(self.fitted()?.state.coef())
            }

            /// `intercept_`: zero without `fit_intercept`.
            pub fn intercept(&self) -> Result<ArrayD<f64>> {
                Ok(self.fitted()?.state.intercept())
            }

            /// `n_iter_`: a number for a single target, one per target
            /// otherwise.
            pub fn n_iter(&self) -> Result<ArrayD<usize>> {
                Ok(self.fitted()?.n_iter())
            }

            /// `dual_gap_`: the duality gap divided by the number of samples, a
            /// number for a single target, one per target otherwise.
            pub fn dual_gap(&self) -> Result<ArrayD<f64>> {
                Ok(self.fitted()?.dual_gap())
            }

            /// Fits with sample weights, as `fit(X, y, sample_weight=...)`.
            pub fn fit_with_sample_weight<F: Float, T: Float>(
                &mut self,
                x: ArrayView2<'_, F>,
                y: ArrayViewD<'_, T>,
                sample_weight: Option<ArrayView1<'_, f64>>,
            ) -> Result<()> {
                let previous = self.fitted.take();
                let fitted = self.settings().fit(
                    $estimator,
                    $has_l1_ratio,
                    previous.as_ref(),
                    x,
                    y,
                    sample_weight,
                );
                self.fitted = Some(fitted?);
                Ok(())
            }

            /// Builds a fitted regressor from a model file exported from
            /// scikit-learn, as described in [`ferrikit_core::model_file`].
            ///
            /// The parameters are set with [`Estimator::set_param`] and the
            /// attributes `coef_`, `intercept_`, `n_iter_`, `dual_gap_` and
            /// `n_features_in_` are checked.
            pub fn from_model_file(file: &ModelFile) -> Result<Self> {
                file.expect($estimator, &ATTRIBUTES, &[])?;
                let mut model = Self::new();
                file.apply_params(&mut model)?;
                model.fitted = Some(fitted_from_model_file(file, model.fit_intercept)?);
                Ok(model)
            }
        }

        impl Estimator for $name {
            fn model_file(&self) -> Option<Result<ModelFile>> {
                Some(self.fitted().and_then(|fitted| {
                    let mut attributes = fitted.state.model_attributes();
                    let (n_iter, dual_gap) = if fitted.per_target {
                        (
                            Attribute::Ints(
                                ndarray::Array1::from_iter(fitted.n_iter.iter().map(|n| *n as i64))
                                    .into_dyn(),
                                "int64",
                            ),
                            Attribute::floats(
                                ndarray::Array1::from(fitted.dual_gap.clone()).into_dyn(),
                            ),
                        )
                    } else {
                        (
                            Attribute::Int(fitted.n_iter[0] as i64),
                            Attribute::Float(fitted.dual_gap[0]),
                        )
                    };
                    attributes.push(("n_iter_", n_iter));
                    attributes.push(("dual_gap_", dual_gap));
                    attributes.push((
                        "n_features_in_",
                        Attribute::Int(fitted.state.n_features_in as i64),
                    ));
                    ModelFile::of_estimator(self, attributes)
                }))
            }

            fn estimator_name(&self) -> &'static str {
                $estimator
            }

            fn python_module(&self) -> Option<&'static str> {
                Some(MODULE)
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
                let mut params = vec![Param::new("alpha", self.alpha, 1.0)];
                $(params.push(Param::new(stringify!($field), self.$field, 0.5));)*
                params.extend([
                    Param::new("fit_intercept", self.fit_intercept, true),
                    Param::new("precompute", self.precompute, false),
                    Param::new("max_iter", self.max_iter, ParamValue::Int(1000)),
                    Param::new("copy_X", self.copy_x, true),
                    Param::new("tol", self.tol, 1e-4),
                    Param::new("warm_start", self.warm_start, false),
                    Param::new("positive", self.positive, false),
                    Param::new("random_state", self.random_state.to_param(), ParamValue::None),
                    Param::new("selection", self.selection.as_str(), "cyclic"),
                ]);
                params
            }

            fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
                if name == "copy_X" {
                    self.copy_x = match value {
                        ParamValue::Bool(b) => b,
                        other => return Err(other.type_error($estimator, name, BOOL)),
                    };
                    return Ok(());
                }
                let mut settings = self.settings();
                settings.set_param($estimator, name, value)?;
                self.store(settings);
                Ok(())
            }

            fn clone_unfitted(&self) -> Box<dyn Estimator> {
                // clone deep-copies a RandomState instance, as sklearn.base.clone does.
                let random_state = Seed::from_param(&self.random_state.to_param(), $estimator)
                    .unwrap_or_default();
                Box::new(Self {
                    random_state,
                    fitted: None,
                    ..self.clone()
                })
            }

            /// Tags of scikit-learn 1.9.1, except `input_tags.sparse`, which
            /// is `false` because ferrikit does not support sparse input.
            fn tags(&self) -> Tags {
                Tags::base().regressor_mixin().multi_output_mixin()
            }

            fn is_fitted(&self) -> bool {
                self.fitted.is_some()
            }
        }

        impl<F: Float, T: Float> FitSupervised<F, T> for $name {
            fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
                self.fit_with_sample_weight(x, y, None)
            }
        }

        impl<F: Float, T: Float> Predict<F, T> for $name {
            /// `X @ coef_.T + intercept_`, one-dimensional when `coef_` is.
            fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
                check_is_fitted(self, None)?;
                self.fitted()?.state.predict($estimator, x)
            }
        }

        impl<F: Float, T: Float> Score<F, T> for $name {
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

        impl DynEstimator for $name {
            fn dyn_fit(
                &mut self,
                x: Features<'_>,
                y: Option<Target<'_>>,
                params: &FitParams<'_>,
            ) -> Result<()> {
                let y = y.ok_or_else(|| requires_y($estimator))?;
                let y = FloatTarget::of(y, $estimator)?;
                with_features!(x, |x| with_float_target!(y, |y| {
                    self.fit_with_sample_weight(x, y, params.sample_weight)
                }))
            }

            fn dyn_predict(&self, x: Features<'_>, mut output: Output<'_>) -> Option<Result<()>> {
                Some(with_features!(x, |x| put_float_predictions(
                    &mut output,
                    $estimator,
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
                    let y = FloatTarget::of(y, $estimator)?;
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
    };
}

coordinate_descent_estimator!(
    /// Linear regression with combined L1 and L2 penalties, as
    /// `sklearn.linear_model.ElasticNet`, fitted by coordinate descent.
    ///
    /// It minimizes `1 / (2 * n_samples) * ||y - Xw||^2_2 + alpha * l1_ratio
    /// * ||w||_1 + 0.5 * alpha * (1 - l1_ratio) * ||w||^2_2`, for each target.
    ElasticNet, "ElasticNet", has_l1_ratio = true,
    {
        /// Share of the L1 penalty, between 0 and 1.
        l1_ratio,
    }
);

coordinate_descent_estimator!(
    /// Linear regression with an L1 penalty, as `sklearn.linear_model.Lasso`,
    /// fitted by coordinate descent: an [`ElasticNet`] with `l1_ratio=1.0`.
    Lasso, "Lasso", has_l1_ratio = false,
    {}
);
