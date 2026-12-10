//! `sklearn.linear_model.LinearRegression`.

use ferrikit_core::validation::{
    CheckOptions, SampleWeightOptions, check_array, check_is_fitted, check_n_features,
    check_sample_weight_with, check_x_y,
};
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Param, ParamValue, Predict, Result, Score, Tags, pyfmt,
};
use ferrikit_metrics::regressor_score;
use ferrikit_numeric::linalg::lstsq;
use ferrikit_numeric::optimize::nnls;
use ferrikit_numeric::stats::average;
use ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, Axis, IxDyn};

const REGRESSOR: &str = "LinearRegression";
const BOOL: &str = "an instance of 'bool' or an instance of 'numpy.bool'";

#[derive(Debug, Clone, PartialEq)]
struct LinearFitted {
    n_features_in: usize,
    /// Whether `y` was one-dimensional.
    single_output: bool,
    /// Coefficients, of shape `(n_targets, n_features)`.
    coef: Array2<f64>,
    /// Intercept of each target. Empty when `fit_intercept` is false.
    intercept: Option<Array1<f64>>,
    /// Rank and singular values of the centered features. `positive=True`
    /// solves with non-negative least squares, which computes neither.
    decomposition: Option<(usize, Array1<f64>)>,
}

/// Ordinary least squares, as `sklearn.linear_model.LinearRegression`.
///
/// The coefficients minimize the residual sum of squares, with the
/// minimum-norm solution of [`ferrikit_numeric::linalg::lstsq`] when the
/// centered features are rank deficient. With `positive`, each target is
/// solved by [`ferrikit_numeric::optimize::nnls`].
#[derive(Debug, Clone, PartialEq)]
pub struct LinearRegression {
    /// Whether to fit an intercept. Without it, the data is expected to be
    /// centered.
    pub fit_intercept: bool,
    /// `copy_X`. ferrikit never modifies its inputs, so the value has no
    /// effect; it is kept for parameter compatibility.
    pub copy_x: bool,
    /// Relative cutoff on the singular values: singular values at most
    /// `tol` times the largest are treated as zero.
    pub tol: f64,
    /// `n_jobs`. ferrikit computes on one thread, so the value has no
    /// effect; it is kept for parameter compatibility.
    pub n_jobs: Option<i64>,
    /// Constrain the coefficients to be non-negative.
    pub positive: bool,
    fitted: Option<LinearFitted>,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            copy_x: true,
            tol: 1e-6,
            n_jobs: None,
            positive: false,
            fitted: None,
        }
    }
}

impl LinearRegression {
    /// A regressor with the default parameters.
    pub fn new() -> Self {
        Self::default()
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

    /// Sets `tol`.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Sets `n_jobs`.
    pub fn n_jobs(mut self, n_jobs: Option<i64>) -> Self {
        self.n_jobs = n_jobs;
        self
    }

    /// Sets `positive`.
    pub fn positive(mut self, positive: bool) -> Self {
        self.positive = positive;
        self
    }

    fn fitted(&self) -> Result<&LinearFitted> {
        self.fitted
            .as_ref()
            .ok_or_else(|| Error::not_fitted(REGRESSOR))
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.n_features_in)
    }

    /// Coefficients, as `coef_`: of shape `(n_features,)` for a
    /// one-dimensional target, `(n_targets, n_features)` otherwise.
    pub fn coef(&self) -> Result<ArrayD<f64>> {
        let fitted = self.fitted()?;
        Ok(if fitted.single_output {
            fitted.coef.row(0).to_owned().into_dyn()
        } else {
            fitted.coef.clone().into_dyn()
        })
    }

    /// Intercept, as `intercept_`: a scalar (zero-dimensional array) for a
    /// one-dimensional target or without `fit_intercept`, `(n_targets,)`
    /// otherwise.
    pub fn intercept(&self) -> Result<ArrayD<f64>> {
        let fitted = self.fitted()?;
        Ok(match &fitted.intercept {
            None => ArrayD::zeros(IxDyn(&[])),
            Some(intercept) if fitted.single_output => ArrayD::from_elem(IxDyn(&[]), intercept[0]),
            Some(intercept) => intercept.clone().into_dyn(),
        })
    }

    /// Rank of the centered features, as `rank_`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Attribute`] after a fit with `positive=True`, where
    /// scikit-learn does not set the attribute.
    pub fn rank(&self) -> Result<usize> {
        Ok(self.decomposition("rank_")?.0)
    }

    /// Singular values of the centered features, as `singular_`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Attribute`] after a fit with `positive=True`, where
    /// scikit-learn does not set the attribute.
    pub fn singular(&self) -> Result<Array1<f64>> {
        Ok(self.decomposition("singular_")?.1.clone())
    }

    fn decomposition(&self, attribute: &str) -> Result<&(usize, Array1<f64>)> {
        self.fitted()?.decomposition.as_ref().ok_or_else(|| {
            Error::attribute(format!(
                "'{REGRESSOR}' object has no attribute '{attribute}'"
            ))
        })
    }

    /// Checks the parameters as `_validate_params` does before `fit`.
    fn validate_params(&self) -> Result<()> {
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
        let (n_samples, n_features) = x.dim();
        let single_output = y.ndim() == 1;
        let n_targets = if single_output { 1 } else { y.shape()[1] };
        let sample_weight = match sample_weight {
            Some(weights) => Some(check_sample_weight_with(
                Some(weights),
                n_samples,
                &SampleWeightOptions {
                    ensure_non_negative: true,
                },
            )?),
            None => None,
        };
        let mut x = x.mapv(Float::as_f64);
        let mut y = if single_output {
            y.mapv(Float::as_f64)
                .into_shape_with_order((n_samples, 1))
                .expect("one column")
        } else {
            y.mapv(Float::as_f64)
                .into_dimensionality()
                .expect("two-dimensional target")
        };

        let offsets = if self.fit_intercept {
            let weights = sample_weight.as_ref().map(|w| w.as_slice().expect("owned"));
            let x_offset = column_averages(&x, weights)?;
            let y_offset = column_averages(&y, weights)?;
            x -= &x_offset;
            y -= &y_offset;
            Some((x_offset, y_offset))
        } else {
            None
        };
        if let Some(weights) = &sample_weight {
            let sqrt = weights.mapv(f64::sqrt).insert_axis(Axis(1));
            x *= &sqrt;
            y *= &sqrt;
        }

        let (coef, decomposition) = if self.positive {
            let mut coef = Array2::<f64>::zeros((n_targets, n_features));
            for (target, mut row) in coef.axis_iter_mut(Axis(0)).enumerate() {
                row.assign(&nnls(x.view(), y.column(target), None)?.x);
            }
            (coef, None)
        } else {
            let solution = lstsq(x.view(), y.view(), Some(self.tol))?;
            (
                solution.solution.reversed_axes(),
                Some((solution.rank, solution.singular_values)),
            )
        };
        let intercept = offsets.map(|(x_offset, y_offset)| y_offset - coef.dot(&x_offset));
        debug_assert_eq!(coef.dim(), (n_targets, n_features));
        self.fitted = Some(LinearFitted {
            n_features_in: n_features,
            single_output,
            coef,
            intercept,
            decomposition,
        });
        Ok(())
    }
}

/// Weighted mean of each column, as `numpy.average(a, axis=0, weights=w)`.
fn column_averages(a: &Array2<f64>, weights: Option<&[f64]>) -> Result<Array1<f64>> {
    a.columns()
        .into_iter()
        .map(|column| average(&column.to_vec(), weights))
        .collect::<Result<Vec<f64>>>()
        .map(Array1::from)
}

impl Estimator for LinearRegression {
    fn estimator_name(&self) -> &'static str {
        REGRESSOR
    }

    fn params(&self) -> Vec<Param> {
        vec![
            Param::new("fit_intercept", self.fit_intercept, true),
            Param::new("copy_X", self.copy_x, true),
            Param::new("tol", self.tol, 1e-6),
            Param::new("n_jobs", self.n_jobs, ParamValue::None),
            Param::new("positive", self.positive, false),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let boolean = |value: &ParamValue| match value {
            ParamValue::Bool(b) => Ok(*b),
            other => Err(other.type_error(REGRESSOR, name, BOOL)),
        };
        match name {
            "fit_intercept" => self.fit_intercept = boolean(&value)?,
            "copy_X" => self.copy_x = boolean(&value)?,
            "positive" => self.positive = boolean(&value)?,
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
            "n_jobs" => {
                self.n_jobs = match value {
                    ParamValue::None => None,
                    ParamValue::Int(n_jobs) => Some(n_jobs),
                    other => {
                        return Err(other.type_error(
                            REGRESSOR,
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
        Box::new(Self {
            fitted: None,
            ..self.clone()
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

impl<F: Float, T: Float> FitSupervised<F, T> for LinearRegression {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_with_sample_weight(x, y, None)
    }
}

impl<F: Float, T: Float> Predict<F, T> for LinearRegression {
    /// `X @ coef_.T + intercept_`, of shape `(n_samples,)` for a
    /// one-dimensional training target, `(n_samples, n_targets)` otherwise.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        check_array(x, &CheckOptions::for_estimator(REGRESSOR))?;
        check_n_features(REGRESSOR, fitted.n_features_in, x.ncols())?;
        let mut prediction = x.mapv(Float::as_f64).dot(&fitted.coef.t());
        if let Some(intercept) = &fitted.intercept {
            prediction += intercept;
        }
        let prediction = prediction.mapv(T::from_f64);
        Ok(if fitted.single_output {
            prediction.column(0).to_owned().into_dyn()
        } else {
            prediction.into_dyn()
        })
    }
}

impl<F: Float, T: Float> Score<F, T> for LinearRegression {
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

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn recovers_an_exact_linear_relation() {
        let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 1.0]];
        let y: Array1<f64> = x.column(0).mapv(|v| 2.0 * v) - x.column(1).mapv(|v| 3.0 * v) + 1.5;
        let mut regressor = LinearRegression::new();
        FitSupervised::<f64, f64>::fit(&mut regressor, x.view(), y.view().into_dyn()).unwrap();
        let coef = regressor.coef().unwrap();
        assert!((coef[[0]] - 2.0).abs() < 1e-12 && (coef[[1]] + 3.0).abs() < 1e-12);
        assert!((regressor.intercept().unwrap()[[]] - 1.5).abs() < 1e-12);
        assert_eq!(regressor.rank(), Ok(2));
    }

    #[test]
    fn positive_clamps_negative_coefficients() {
        let x = array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]];
        let y: Array1<f64> = x.column(0).mapv(|v| 2.0 * v) - x.column(1);
        let mut regressor = LinearRegression::new().positive(true).fit_intercept(false);
        FitSupervised::<f64, f64>::fit(&mut regressor, x.view(), y.view().into_dyn()).unwrap();
        let coef = regressor.coef().unwrap();
        assert!(coef[[0]] > 0.0);
        assert_eq!(coef[[1]], 0.0);
        assert_eq!(
            regressor.rank().unwrap_err().to_string(),
            "'LinearRegression' object has no attribute 'rank_'"
        );
    }

    #[test]
    fn repr_uses_the_python_parameter_names() {
        let regressor = LinearRegression::new().copy_x(false).n_jobs(Some(2));
        assert_eq!(regressor.repr(), "LinearRegression(copy_X=False, n_jobs=2)");
    }
}
