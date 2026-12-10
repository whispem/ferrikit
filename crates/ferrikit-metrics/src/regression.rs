//! Regression metrics, as `sklearn.metrics._regression`.

use ferrikit_core::validation::{
    CheckOptions, check_array_1d_or_2d, check_consistent_length, check_sample_weight,
};
use ferrikit_core::{Error, Float, Result, Warning, warn};
use ndarray::{Array1, Array2, ArrayView, ArrayView1, Dimension};

use ferrikit_numeric::stats::{average, median, weighted_percentile_average};

/// How scores of several outputs are combined, as the `multioutput`
/// parameter.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Multioutput {
    /// `"raw_values"`: one score per output.
    RawValues,
    /// `"uniform_average"`: mean of the output scores.
    #[default]
    UniformAverage,
    /// `"variance_weighted"`: mean weighted by the variance of each output.
    VarianceWeighted,
    /// Mean weighted by the given values, one per output.
    Weights(Vec<f64>),
}

/// Value of a metric: one number, or one number per output with
/// [`Multioutput::RawValues`].
#[derive(Debug, Clone, PartialEq)]
pub enum MetricValue {
    /// A single value, the Python `float` of scikit-learn.
    Scalar(f64),
    /// One value per output.
    PerOutput(Array1<f64>),
}

impl MetricValue {
    /// The value when it is a scalar.
    pub fn as_scalar(&self) -> Option<f64> {
        match self {
            Self::Scalar(value) => Some(*value),
            Self::PerOutput(_) => None,
        }
    }
}

/// Validated regression targets, as returned by `_check_reg_targets`.
pub(crate) struct RegressionTargets {
    pub(crate) y_true: Array2<f64>,
    pub(crate) y_pred: Array2<f64>,
    pub(crate) sample_weight: Option<Array1<f64>>,
}

fn as_columns<F: Float, D: Dimension>(y: ArrayView<'_, F, D>) -> Array2<f64> {
    let shape = y.shape();
    let (rows, columns) = match shape {
        [rows] => (*rows, 1),
        [rows, columns] => (*rows, *columns),
        _ => unreachable!("checked to have one or two dimensions"),
    };
    let values: Vec<f64> = y.iter().map(|v| v.as_f64()).collect();
    Array2::from_shape_vec((rows, columns), values).expect("row-major values")
}

/// Checks regression targets, as
/// `sklearn.metrics._regression._check_reg_targets`.
pub(crate) fn check_reg_targets<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
    sample_weight: Option<ArrayView1<'_, F>>,
    multioutput: &Multioutput,
) -> Result<RegressionTargets> {
    let first = |shape: &[usize]| shape.first().copied().unwrap_or(0);
    let mut lengths = vec![first(y_true.shape()), first(y_pred.shape())];
    if let Some(weights) = &sample_weight {
        lengths.push(weights.len());
    }
    check_consistent_length(&lengths)?;
    let options = CheckOptions::default();
    check_array_1d_or_2d(y_true.view(), &options)?;
    check_array_1d_or_2d(y_pred.view(), &options)?;
    let sample_weight = match sample_weight {
        Some(weights) => Some(check_sample_weight(Some(weights), lengths[0])?.mapv(|w| w.as_f64())),
        None => None,
    };
    let y_true = as_columns(y_true);
    let y_pred = as_columns(y_pred);
    if y_true.ncols() != y_pred.ncols() {
        return Err(Error::invalid_input(format!(
            "y_true and y_pred have different number of output ({}!={})",
            y_true.ncols(),
            y_pred.ncols()
        )));
    }
    if let Multioutput::Weights(weights) = multioutput {
        check_array_1d_or_2d(ArrayView1::from(weights.as_slice()), &options)?;
        let n_outputs = y_true.ncols();
        if n_outputs == 1 {
            return Err(Error::invalid_input(
                "Custom weights are useful only in multi-output cases.",
            ));
        }
        if n_outputs != weights.len() {
            return Err(Error::invalid_input(format!(
                "There must be equally many custom weights ({}) as outputs ({n_outputs}).",
                weights.len()
            )));
        }
    }
    Ok(RegressionTargets {
        y_true,
        y_pred,
        sample_weight,
    })
}

/// Divides element-wise and emits the warnings NumPy emits for `x / 0`
/// and `0 / 0`.
fn divide_with_numpy_warnings(numerator: &Array1<f64>, denominator: &Array1<f64>) -> Array1<f64> {
    let pairs = || numerator.iter().zip(denominator);
    if pairs().any(|(n, d)| *d == 0.0 && *n != 0.0 && !n.is_nan()) {
        warn(Warning::Runtime {
            message: "divide by zero encountered in divide".to_owned(),
        });
    }
    if pairs().any(|(n, d)| *d == 0.0 && *n == 0.0) {
        warn(Warning::Runtime {
            message: "invalid value encountered in divide".to_owned(),
        });
    }
    numerator / denominator
}

/// Combines per-output numerators and denominators into fractions of
/// explained deviance, as `_assemble_fraction_of_explained_deviance`.
pub(crate) fn assemble_fraction_of_explained_deviance(
    numerator: &Array1<f64>,
    denominator: &Array1<f64>,
    multioutput: &Multioutput,
    force_finite: bool,
) -> Result<MetricValue> {
    let scores: Array1<f64> = if force_finite {
        numerator
            .iter()
            .zip(denominator)
            .map(|(&n, &d)| match (n != 0.0, d != 0.0) {
                (true, true) => 1.0 - n / d,
                (true, false) => 0.0,
                (false, _) => 1.0,
            })
            .collect()
    } else {
        1.0 - divide_with_numpy_warnings(numerator, denominator)
    };
    let weights: Option<Vec<f64>> = match multioutput {
        Multioutput::RawValues => return Ok(MetricValue::PerOutput(scores)),
        Multioutput::UniformAverage => None,
        Multioutput::VarianceWeighted => denominator
            .iter()
            .any(|d| *d != 0.0)
            .then(|| denominator.to_vec()),
        Multioutput::Weights(weights) => Some(weights.clone()),
    };
    Ok(MetricValue::Scalar(average(
        scores.as_slice().expect("contiguous scores"),
        weights.as_deref(),
    )?))
}

/// Coefficient of determination, as `sklearn.metrics.r2_score`.
///
/// Values are converted to `f64` before computing, also for `f32` input,
/// where scikit-learn computes in `float32`. With fewer than two samples,
/// an `UndefinedMetricWarning` is emitted and NaN is returned, as in
/// scikit-learn. With `force_finite`, constant targets score 1 when
/// perfectly predicted and 0 otherwise, instead of NaN and negative
/// infinity.
pub fn r2_score<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
    sample_weight: Option<ArrayView1<'_, F>>,
    multioutput: &Multioutput,
    force_finite: bool,
) -> Result<MetricValue> {
    let targets = check_reg_targets(y_true, y_pred, sample_weight, multioutput)?;
    let n_samples = targets.y_pred.nrows();
    if n_samples < 2 {
        warn(Warning::UndefinedMetric {
            message: "R^2 score is not well-defined with less than two samples.".to_owned(),
        });
        return Ok(MetricValue::Scalar(f64::NAN));
    }
    let weight = |i: usize| targets.sample_weight.as_ref().map_or(1.0, |w| w[i]);
    let n_outputs = targets.y_true.ncols();
    let mut numerator = Array1::<f64>::zeros(n_outputs);
    let mut denominator = Array1::<f64>::zeros(n_outputs);
    for j in 0..n_outputs {
        let column = targets.y_true.column(j).to_vec();
        let weights = targets.sample_weight.as_ref().map(|w| w.to_vec());
        let mean = average(&column, weights.as_deref())?;
        for i in 0..n_samples {
            let residual = targets.y_true[[i, j]] - targets.y_pred[[i, j]];
            numerator[j] += weight(i) * residual * residual;
            let deviation = targets.y_true[[i, j]] - mean;
            denominator[j] += weight(i) * deviation * deviation;
        }
    }
    assemble_fraction_of_explained_deviance(&numerator, &denominator, multioutput, force_finite)
}

/// Rejects `"variance_weighted"` for the metrics whose `multioutput`
/// accepts `"raw_values"`, `"uniform_average"` or weights only.
fn check_error_multioutput(metric: &str, multioutput: &Multioutput) -> Result<()> {
    if *multioutput == Multioutput::VarianceWeighted {
        // scikit-learn prints the options of a set, in a hash-dependent
        // order; ferrikit sorts them.
        return Err(Error::invalid_parameter(
            "multioutput",
            format!(
                "The 'multioutput' parameter of {metric} must be a str among \
                 {{'raw_values', 'uniform_average'}} or an array-like. Got \
                 'variance_weighted' instead."
            ),
        ));
    }
    Ok(())
}

/// Weighted mean of each column, as `_average(a, weights=w, axis=0)`.
fn column_averages(values: &Array2<f64>, weights: Option<&Array1<f64>>) -> Result<Array1<f64>> {
    let weights = weights.map(|w| w.to_vec());
    values
        .columns()
        .into_iter()
        .map(|column| average(&column.to_vec(), weights.as_deref()))
        .collect::<Result<Vec<f64>>>()
        .map(Array1::from)
}

/// Combines per-output errors as the `multioutput` parameter asks.
fn combine_errors(errors: Array1<f64>, multioutput: &Multioutput) -> Result<MetricValue> {
    let weights = match multioutput {
        Multioutput::RawValues => return Ok(MetricValue::PerOutput(errors)),
        Multioutput::UniformAverage => None,
        Multioutput::Weights(weights) => Some(weights.as_slice()),
        Multioutput::VarianceWeighted => unreachable!("rejected before"),
    };
    Ok(MetricValue::Scalar(average(
        errors.as_slice().expect("contiguous errors"),
        weights,
    )?))
}

/// Element-wise error of each sample and output.
fn elementwise(targets: &RegressionTargets, error: impl Fn(f64, f64) -> f64) -> Array2<f64> {
    let mut values = targets.y_true.clone();
    values.zip_mut_with(&targets.y_pred, |t, p| *t = error(*t, *p));
    values
}

/// Mean absolute error, as `sklearn.metrics.mean_absolute_error`.
///
/// Values are converted to `f64` before computing, also for `f32` input.
pub fn mean_absolute_error<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
    sample_weight: Option<ArrayView1<'_, F>>,
    multioutput: &Multioutput,
) -> Result<MetricValue> {
    check_error_multioutput("mean_absolute_error", multioutput)?;
    let targets = check_reg_targets(y_true, y_pred, sample_weight, multioutput)?;
    let errors = elementwise(&targets, |t, p| (p - t).abs());
    combine_errors(
        column_averages(&errors, targets.sample_weight.as_ref())?,
        multioutput,
    )
}

/// Mean squared error, as `sklearn.metrics.mean_squared_error`.
///
/// Values are converted to `f64` before computing, also for `f32` input.
pub fn mean_squared_error<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
    sample_weight: Option<ArrayView1<'_, F>>,
    multioutput: &Multioutput,
) -> Result<MetricValue> {
    check_error_multioutput("mean_squared_error", multioutput)?;
    let targets = check_reg_targets(y_true, y_pred, sample_weight, multioutput)?;
    combine_errors(squared_errors(&targets)?, multioutput)
}

fn squared_errors(targets: &RegressionTargets) -> Result<Array1<f64>> {
    let errors = elementwise(targets, |t, p| (t - p) * (t - p));
    column_averages(&errors, targets.sample_weight.as_ref())
}

/// Root mean squared error, as `sklearn.metrics.root_mean_squared_error`:
/// the square root of the mean squared error of each output, then
/// combined.
///
/// Values are converted to `f64` before computing, also for `f32` input.
pub fn root_mean_squared_error<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
    sample_weight: Option<ArrayView1<'_, F>>,
    multioutput: &Multioutput,
) -> Result<MetricValue> {
    check_error_multioutput("root_mean_squared_error", multioutput)?;
    // mean_squared_error with multioutput="raw_values" checks the targets
    // first, then the given multioutput is checked by _average.
    let targets = check_reg_targets(y_true, y_pred, sample_weight, &Multioutput::RawValues)?;
    let errors = squared_errors(&targets)?.mapv(f64::sqrt);
    if let Multioutput::Weights(weights) = multioutput
        && weights.len() != errors.len()
    {
        // numpy.average rejects weights of another length.
        return Err(Error::invalid_type(
            "Axis must be specified when shapes of a and weights differ.",
        ));
    }
    combine_errors(errors, multioutput)
}

/// Mean absolute percentage error, as
/// `sklearn.metrics.mean_absolute_percentage_error`: relative errors with
/// the true values bounded below by the machine precision.
///
/// Values are converted to `f64` before computing, also for `f32` input.
pub fn mean_absolute_percentage_error<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
    sample_weight: Option<ArrayView1<'_, F>>,
    multioutput: &Multioutput,
) -> Result<MetricValue> {
    check_error_multioutput("mean_absolute_percentage_error", multioutput)?;
    let targets = check_reg_targets(y_true, y_pred, sample_weight, multioutput)?;
    let errors = elementwise(&targets, |t, p| (p - t).abs() / t.abs().max(f64::EPSILON));
    combine_errors(
        column_averages(&errors, targets.sample_weight.as_ref())?,
        multioutput,
    )
}

/// Median absolute error, as `sklearn.metrics.median_absolute_error`; with
/// sample weights, the weighted median with averaging of
/// `_weighted_percentile`.
pub fn median_absolute_error<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
    sample_weight: Option<ArrayView1<'_, F>>,
    multioutput: &Multioutput,
) -> Result<MetricValue> {
    check_error_multioutput("median_absolute_error", multioutput)?;
    let targets = check_reg_targets(y_true, y_pred, sample_weight, multioutput)?;
    let errors = elementwise(&targets, |t, p| (p - t).abs());
    let weights = targets.sample_weight.as_ref().map(|w| w.to_vec());
    let per_output: Array1<f64> = errors
        .columns()
        .into_iter()
        .map(|column| {
            let column = column.to_vec();
            match &weights {
                None => median(&column),
                Some(weights) => weighted_percentile_average(&column, weights, 50.0),
            }
        })
        .collect();
    combine_errors(per_output, multioutput)
}

/// Maximum absolute error, as `sklearn.metrics.max_error`. Only single
/// output targets are accepted.
pub fn max_error<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
) -> Result<f64> {
    let targets = check_reg_targets(y_true, y_pred, None, &Multioutput::UniformAverage)?;
    if targets.y_true.ncols() != 1 {
        return Err(Error::invalid_input(
            "Multioutput not supported in max_error",
        ));
    }
    Ok(elementwise(&targets, |t, p| (t - p).abs())
        .iter()
        .fold(f64::NEG_INFINITY, |m, v| m.max(*v)))
}

/// Explained variance, as `sklearn.metrics.explained_variance_score`.
///
/// Values are converted to `f64` before computing, also for `f32` input.
/// With `force_finite`, constant targets score 1 when the residuals are
/// constant and 0 otherwise, instead of NaN and negative infinity.
pub fn explained_variance_score<F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, F, D1>,
    y_pred: ArrayView<'_, F, D2>,
    sample_weight: Option<ArrayView1<'_, F>>,
    multioutput: &Multioutput,
    force_finite: bool,
) -> Result<MetricValue> {
    let targets = check_reg_targets(y_true, y_pred, sample_weight, multioutput)?;
    let weights = targets.sample_weight.as_ref();
    let difference = &targets.y_true - &targets.y_pred;
    let difference_mean = column_averages(&difference, weights)?;
    let numerator = column_averages(&(difference - &difference_mean).mapv(|d| d * d), weights)?;
    let true_mean = column_averages(&targets.y_true, weights)?;
    let denominator = column_averages(&(&targets.y_true - &true_mean).mapv(|d| d * d), weights)?;
    assemble_fraction_of_explained_deviance(&numerator, &denominator, multioutput, force_finite)
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn perfect_prediction_scores_one() {
        let y = array![1.0, 2.0, 3.0];
        let score = r2_score(y.view(), y.view(), None, &Multioutput::default(), true).unwrap();
        assert_eq!(score, MetricValue::Scalar(1.0));
    }

    #[test]
    fn errors_of_a_simple_prediction() {
        let y_true = array![3.0, -0.5, 2.0, 7.0];
        let y_pred = array![2.5, 0.0, 2.0, 8.0];
        let uniform = Multioutput::default();
        let value = |v: Result<MetricValue>| v.unwrap().as_scalar().unwrap();
        assert_eq!(
            value(mean_absolute_error(
                y_true.view(),
                y_pred.view(),
                None,
                &uniform
            )),
            0.5
        );
        assert_eq!(
            value(mean_squared_error(
                y_true.view(),
                y_pred.view(),
                None,
                &uniform
            )),
            0.375
        );
        assert_eq!(
            value(median_absolute_error(
                y_true.view(),
                y_pred.view(),
                None,
                &uniform
            )),
            0.5
        );
        assert_eq!(max_error(y_true.view(), y_pred.view()), Ok(1.0));
    }

    #[test]
    fn variance_weighted_is_rejected_for_errors() {
        let y = array![1.0, 2.0];
        let error = mean_squared_error(y.view(), y.view(), None, &Multioutput::VarianceWeighted)
            .unwrap_err();
        assert_eq!(error.sklearn_exception(), Some("InvalidParameterError"));
    }

    #[test]
    fn mean_prediction_scores_zero() {
        let y_true = array![1.0, 2.0, 3.0];
        let y_pred = array![2.0, 2.0, 2.0];
        let score = r2_score(
            y_true.view(),
            y_pred.view(),
            None,
            &Multioutput::default(),
            true,
        )
        .unwrap();
        assert_eq!(score.as_scalar(), Some(0.0));
    }
}
