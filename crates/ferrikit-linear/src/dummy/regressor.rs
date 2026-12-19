//! `sklearn.dummy.DummyRegressor`.

use ferrikit_core::dynamic::{
    DynEstimator, Features, FitParams, FloatTarget, Output, Target, put_float_predictions,
};
use ferrikit_core::validation::{
    CheckOptions, check_array_1d_or_2d, check_consistent_length, check_is_fitted,
    check_sample_weight,
};
use ferrikit_core::{
    Error, Estimator, FitSupervised, Float, Param, ParamValue, Predict, Result, Score, Tags, pyfmt,
};
use ferrikit_core::{with_features, with_float_target};
use ferrikit_metrics::regressor_score;
use ferrikit_numeric::stats::{average, median, percentile, weighted_percentile};
use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, IxDyn};

const REGRESSOR: &str = "DummyRegressor";

/// Strategy of [`DummyRegressor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegressorStrategy {
    /// `"mean"`: the (weighted) mean of the training target.
    #[default]
    Mean,
    /// `"median"`: the (weighted) median of the training target.
    Median,
    /// `"quantile"`: a (weighted) quantile of the training target.
    Quantile,
    /// `"constant"`: a value given by the user.
    Constant,
}

impl RegressorStrategy {
    const ALL: [Self; 4] = [Self::Constant, Self::Mean, Self::Median, Self::Quantile];

    /// Name used by scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Median => "median",
            Self::Quantile => "quantile",
            Self::Constant => "constant",
        }
    }

    fn parse(value: &ParamValue) -> Result<Self> {
        if let ParamValue::Str(name) = value
            && let Some(strategy) = Self::ALL.into_iter().find(|s| s.as_str() == name)
        {
            return Ok(strategy);
        }
        let options = Self::ALL
            .iter()
            .map(|s| pyfmt::format_str(s.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        Err(Error::invalid_parameter(
            "strategy",
            format!(
                "The 'strategy' parameter of {REGRESSOR} must be a str among {{{options}}}. \
                 Got {value} instead."
            ),
        ))
    }
}

/// The `constant` parameter of [`DummyRegressor`]: one value, or one value
/// per output.
#[derive(Debug, Clone, PartialEq)]
pub enum RegressorConstant {
    /// A Python `float`.
    Scalar(f64),
    /// A Python list of floats.
    Values(Vec<f64>),
}

impl RegressorConstant {
    fn to_param(&self) -> ParamValue {
        match self {
            Self::Scalar(value) => ParamValue::Float(*value),
            Self::Values(values) => {
                ParamValue::List(values.iter().map(|v| ParamValue::Float(*v)).collect())
            }
        }
    }

    fn from_param(value: &ParamValue) -> Result<Option<Self>> {
        let type_error = || {
            value.type_error(
                REGRESSOR,
                "constant",
                "a float in the range (-inf, inf), an array-like or None",
            )
        };
        match value {
            ParamValue::None => Ok(None),
            ParamValue::Float(_) | ParamValue::Int(_) => Ok(Some(Self::Scalar(
                value.expect_float(REGRESSOR, "constant")?,
            ))),
            ParamValue::List(items) | ParamValue::Tuple(items) => items
                .iter()
                .map(|item| item.expect_float(REGRESSOR, "constant"))
                .collect::<Result<Vec<_>>>()
                .map(|values| Some(Self::Values(values)))
                .map_err(|_| type_error()),
            _ => Err(type_error()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct RegressorFitted {
    n_features_in: usize,
    n_outputs: usize,
    constant: Vec<f64>,
}

/// Regressor that predicts a constant, as `sklearn.dummy.DummyRegressor`.
///
/// The features are not used, only their number of rows. The prediction is
/// computed from the training target by the [`RegressorStrategy`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DummyRegressor {
    /// Strategy used to compute the prediction.
    pub strategy: RegressorStrategy,
    /// Value predicted by [`RegressorStrategy::Constant`].
    pub constant: Option<RegressorConstant>,
    /// Quantile, in `[0, 1]`, predicted by [`RegressorStrategy::Quantile`].
    pub quantile: Option<f64>,
    fitted: Option<RegressorFitted>,
}

impl DummyRegressor {
    /// A regressor with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `strategy`.
    pub fn strategy(mut self, strategy: RegressorStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Sets `constant`.
    pub fn constant(mut self, constant: Option<RegressorConstant>) -> Self {
        self.constant = constant;
        self
    }

    /// Sets `quantile`.
    pub fn quantile(mut self, quantile: Option<f64>) -> Self {
        self.quantile = quantile;
        self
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

    /// Number of outputs of the training target, as `n_outputs_`.
    pub fn n_outputs(&self) -> Result<usize> {
        Ok(self.fitted()?.n_outputs)
    }

    /// Predicted value of each output, as `constant_`, of shape
    /// `(1, n_outputs)`.
    pub fn constant_values(&self) -> Result<Array2<f64>> {
        let constant = &self.fitted()?.constant;
        Ok(
            Array2::from_shape_vec((1, constant.len()), constant.clone())
                .expect("one row of constants"),
        )
    }

    /// Checks the parameters as `_validate_params` does before `fit`.
    fn validate_params(&self) -> Result<()> {
        if let Some(quantile) = self.quantile
            && !(0.0..=1.0).contains(&quantile)
        {
            return Err(Error::invalid_parameter(
                "quantile",
                format!(
                    "The 'quantile' parameter of {REGRESSOR} must be a float in the range \
                     [0.0, 1.0] or None. Got {} instead.",
                    pyfmt::format_float(quantile)
                ),
            ));
        }
        if let Some(RegressorConstant::Scalar(value)) = self.constant
            && !value.is_finite()
        {
            return Err(Error::invalid_parameter(
                "constant",
                format!(
                    "The 'constant' parameter of {REGRESSOR} must be a float in the range \
                     (-inf, inf), an array-like or None. Got {} instead.",
                    pyfmt::format_float(value)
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
        let y_options = CheckOptions {
            input_name: "y".to_owned(),
            ..CheckOptions::default()
        };
        check_array_1d_or_2d(y.view(), &y_options)?;
        let n_samples = y.shape()[0];
        let n_outputs = y.shape().get(1).copied().unwrap_or(1);
        let mut lengths = vec![x.nrows(), n_samples];
        if let Some(weights) = &sample_weight {
            lengths.push(weights.len());
        }
        check_consistent_length(&lengths)?;
        let sample_weight = match sample_weight {
            Some(weights) => Some(check_sample_weight(Some(weights), x.nrows())?.to_vec()),
            None => None,
        };
        let columns: Vec<Vec<f64>> = (0..n_outputs)
            .map(|j| {
                (0..n_samples)
                    .map(|i| {
                        let index = if y.ndim() == 1 { vec![i] } else { vec![i, j] };
                        y[IxDyn(&index)].as_f64()
                    })
                    .collect()
            })
            .collect();
        let constant: Vec<f64> = match self.strategy {
            RegressorStrategy::Mean => columns
                .iter()
                .map(|column| average(column, sample_weight.as_deref()))
                .collect::<Result<_>>()?,
            RegressorStrategy::Median => columns
                .iter()
                .map(|column| match &sample_weight {
                    None => median(column),
                    Some(weights) => weighted_percentile(column, weights, 50.0),
                })
                .collect(),
            RegressorStrategy::Quantile => {
                let quantile = self.quantile.ok_or_else(|| {
                    Error::invalid_input(
                        "When using `strategy='quantile', you have to specify the desired \
                         quantile in the range [0, 1].",
                    )
                })?;
                let rank = quantile * 100.0;
                columns
                    .iter()
                    .map(|column| match &sample_weight {
                        None => percentile(column, rank),
                        Some(weights) => weighted_percentile(column, weights, rank),
                    })
                    .collect()
            }
            RegressorStrategy::Constant => {
                let constant = self.constant.as_ref().ok_or_else(|| {
                    Error::invalid_type(
                        "Constant target value has to be specified when the constant strategy \
                         is used.",
                    )
                })?;
                match constant {
                    RegressorConstant::Scalar(value) if n_outputs == 1 => vec![*value],
                    // scikit-learn indexes the shape of a zero-dimensional array.
                    RegressorConstant::Scalar(_) => {
                        return Err(Error::index("tuple index out of range"));
                    }
                    RegressorConstant::Values(values) => {
                        check_array_1d_or_2d(
                            ArrayView1::from(values.as_slice()),
                            &CheckOptions {
                                ensure_min_samples: 0,
                                ..CheckOptions::default()
                            },
                        )?;
                        if n_outputs != 1 && values.len() != n_outputs {
                            return Err(Error::invalid_input(format!(
                                "Constant target value should have shape ({n_outputs}, 1)."
                            )));
                        }
                        values.clone()
                    }
                }
            }
        };
        self.fitted = Some(RegressorFitted {
            n_features_in: x.ncols(),
            n_outputs,
            constant,
        });
        Ok(())
    }

    /// Predictions and their standard deviations, as
    /// `predict(X, return_std=True)`. The standard deviations are zero.
    pub fn predict_with_std<F: Float, T: Float>(
        &self,
        x: ArrayView2<'_, F>,
    ) -> Result<(ArrayD<T>, ArrayD<f64>)> {
        let predictions = Predict::<F, T>::predict(self, x)?;
        let std = ArrayD::zeros(predictions.raw_dim());
        Ok((predictions, std))
    }
}

impl Estimator for DummyRegressor {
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
        REGRESSOR
    }

    fn params(&self) -> Vec<Param> {
        vec![
            Param::new("strategy", self.strategy.as_str(), "mean"),
            Param::new(
                "constant",
                self.constant
                    .as_ref()
                    .map_or(ParamValue::None, RegressorConstant::to_param),
                ParamValue::None,
            ),
            Param::new("quantile", self.quantile, ParamValue::None),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "strategy" => self.strategy = RegressorStrategy::parse(&value)?,
            "constant" => self.constant = RegressorConstant::from_param(&value)?,
            "quantile" => {
                self.quantile = match value {
                    ParamValue::None => None,
                    other => Some(other.expect_float(REGRESSOR, name)?),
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
        let mut tags = Tags::base().regressor_mixin().multi_output_mixin();
        if let Some(regressor_tags) = tags.regressor_tags.as_mut() {
            regressor_tags.poor_score = true;
        }
        tags.no_validation = true;
        tags
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float, T: Float> FitSupervised<F, T> for DummyRegressor {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_with_sample_weight(x, y, None)
    }
}

impl<F: Float, T: Float> Predict<F, T> for DummyRegressor {
    /// As in scikit-learn, the features are not validated: only their
    /// number of rows is used.
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let n_samples = x.nrows();
        if fitted.n_outputs == 1 {
            if fitted.constant.len() != 1 {
                return Err(Error::invalid_input(format!(
                    "could not broadcast input array from shape (1,{}) into shape ({n_samples},1)",
                    fitted.constant.len()
                )));
            }
            return Ok(ArrayD::from_elem(
                IxDyn(&[n_samples]),
                T::from_f64(fitted.constant[0]),
            ));
        }
        let values: Vec<T> = (0..n_samples)
            .flat_map(|_| fitted.constant.iter().map(|v| T::from_f64(*v)))
            .collect();
        Ok(
            ArrayD::from_shape_vec(IxDyn(&[n_samples, fitted.n_outputs]), values)
                .expect("one row of constants per sample"),
        )
    }
}

impl<F: Float, T: Float> Score<F, T> for DummyRegressor {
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

impl DynEstimator for DummyRegressor {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let y = y.ok_or_else(|| {
            Error::invalid_type(
                "Input should have at least 1 dimension i.e. satisfy `len(x.shape) > 0`, got \
                 scalar `array(None, dtype=object)` instead.",
            )
        })?;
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
    use ndarray::array;

    use super::*;

    #[test]
    fn predicts_the_training_mean() {
        let x = Array2::<f64>::zeros((3, 1));
        let y = array![1.0, 2.0, 6.0].into_dyn();
        let mut regressor = DummyRegressor::new();
        FitSupervised::<f64, f64>::fit(&mut regressor, x.view(), y.view()).unwrap();
        let predicted: ArrayD<f64> = regressor.predict(x.view()).unwrap();
        assert_eq!(predicted, array![3.0, 3.0, 3.0].into_dyn());
    }

    #[test]
    fn unknown_strategies_are_rejected() {
        let mut regressor = DummyRegressor::new();
        let error = regressor
            .set_params(&[("strategy", "foo".into())])
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "The 'strategy' parameter of DummyRegressor must be a str among \
             {'constant', 'mean', 'median', 'quantile'}. Got 'foo' instead."
        );
    }

    #[test]
    fn repr_shows_changed_parameters() {
        let regressor = DummyRegressor::new()
            .strategy(RegressorStrategy::Constant)
            .constant(Some(RegressorConstant::Values(vec![1.0, 2.0])));
        assert_eq!(
            regressor.repr(),
            "DummyRegressor(constant=[1.0, 2.0], strategy='constant')"
        );
    }
}
