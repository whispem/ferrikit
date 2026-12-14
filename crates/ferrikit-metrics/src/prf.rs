//! Precision, recall and F-scores, as `precision_recall_fscore_support` and
//! the functions built on it in `sklearn.metrics._classification`.

use ferrikit_core::multiclass::{TargetType, UniqueLabels, unique_labels};
use ferrikit_core::{Error, Label, ParamValue, Result, Warning, pyfmt, warn};
use ndarray::{Array1, ArrayView, ArrayView1, Axis, Dimension};

use crate::classification::{Targets, check_targets};
use crate::confusion::multilabel_confusion_matrix;
use crate::regression::MetricValue;
use ferrikit_numeric::stats::average as weighted_average;

/// The `average` parameter of the precision, recall and F-score functions.
/// `None` in the options asks for one value per label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Average {
    /// `"binary"`: the class `pos_label` of binary targets.
    Binary,
    /// `"micro"`: global counts of true positives, false negatives and false
    /// positives.
    Micro,
    /// `"macro"`: unweighted mean over labels.
    Macro,
    /// `"weighted"`: mean over labels weighted by their support.
    Weighted,
    /// `"samples"`: mean over samples of multilabel targets.
    Samples,
}

impl Average {
    fn as_str(self) -> &'static str {
        match self {
            Self::Binary => "binary",
            Self::Micro => "micro",
            Self::Macro => "macro",
            Self::Weighted => "weighted",
            Self::Samples => "samples",
        }
    }
}

/// The `zero_division` parameter: the value of a ratio whose denominator is
/// zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZeroDivision {
    /// `"warn"`: 0, with an `UndefinedMetricWarning`.
    #[default]
    Warn,
    /// `0.0`.
    Zero,
    /// `1.0`.
    One,
    /// `numpy.nan`.
    Nan,
}

impl ZeroDivision {
    fn value(self) -> f64 {
        match self {
            Self::Warn | Self::Zero => 0.0,
            Self::One => 1.0,
            Self::Nan => f64::NAN,
        }
    }
}

/// Parameters shared by [`precision_recall_fscore_support`],
/// [`precision_score`], [`recall_score`], [`f1_score`] and [`fbeta_score`].
///
/// The default is the default of `precision_score`: `average="binary"` and
/// `pos_label=1`. `precision_recall_fscore_support` defaults to
/// `average=None` in scikit-learn: set `average` to `None` for it.
#[derive(Debug, Clone)]
pub struct PrfOptions<'a, T> {
    /// Labels to include, in order. `None` uses the sorted labels present.
    pub labels: Option<&'a [T]>,
    /// Positive class with `average="binary"`, as the Python value given to
    /// scikit-learn: an `int`, `float`, `str`, `bool` or `None`.
    pub pos_label: ParamValue,
    /// Averaging, or `None` for one value per label.
    pub average: Option<Average>,
    /// Sample weights.
    pub sample_weight: Option<ArrayView1<'a, f64>>,
    /// Value of undefined ratios.
    pub zero_division: ZeroDivision,
}

impl<T> Default for PrfOptions<'_, T> {
    fn default() -> Self {
        Self {
            labels: None,
            pos_label: ParamValue::Int(1),
            average: Some(Average::Binary),
            sample_weight: None,
            zero_division: ZeroDivision::Warn,
        }
    }
}

/// Result of [`precision_recall_fscore_support`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrecisionRecallFscoreSupport {
    /// Precision: one value per label, or their average.
    pub precision: MetricValue,
    /// Recall: one value per label, or their average.
    pub recall: MetricValue,
    /// F-score: one value per label, or their average.
    pub fscore: MetricValue,
    /// Number of (weighted) true samples of each label, `None` when
    /// averaging.
    pub support: Option<Array1<f64>>,
}

/// Which metrics warn about undefined ratios, as `warn_for`.
#[derive(Debug, Clone, Copy)]
struct WarnFor {
    precision: bool,
    recall: bool,
    fscore: bool,
}

const WARN_FOR_ALL: WarnFor = WarnFor {
    precision: true,
    recall: true,
    fscore: true,
};

/// Python equality of two parameter values: `1 == 1.0 == True`.
fn py_eq(a: &ParamValue, b: &ParamValue) -> bool {
    let number = |v: &ParamValue| match v {
        ParamValue::Int(i) => Some(*i as f64),
        ParamValue::Float(f) => Some(*f),
        ParamValue::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    };
    match (a, b) {
        (ParamValue::Str(x), ParamValue::Str(y)) => x == y,
        (ParamValue::None, ParamValue::None) => true,
        _ => match (number(a), number(b)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

/// `str()` of a Python value, as in f-strings.
fn py_str(value: &ParamValue) -> String {
    match value {
        ParamValue::Str(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `str()` of a one-dimensional NumPy array of labels.
pub(crate) fn numpy_str<T: Label>(labels: &[T]) -> String {
    let items: Vec<String> = labels
        .iter()
        .map(|label| match label.to_param() {
            ParamValue::Float(v) if v.fract() == 0.0 && v.abs() < 1e16 => format!("{v:.0}."),
            other => other.to_string(),
        })
        .collect();
    let strings = labels
        .first()
        .is_some_and(|l| matches!(l.to_param(), ParamValue::Str(_)));
    if strings {
        return format!("[{}]", items.join(" "));
    }
    // NumPy right-aligns numbers and booleans to a common width.
    let width = items.iter().map(String::len).max().unwrap_or(0);
    let padded: Vec<String> = items.iter().map(|s| format!("{s:>width$}")).collect();
    format!("[{}]", padded.join(" "))
}

/// `_check_set_wise_labels`: the labels to compute, with the checks of
/// `average` and `pos_label`.
fn check_set_wise_labels<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    options: &PrfOptions<'_, T>,
) -> Result<Option<Vec<T>>> {
    let (y_type, targets, _) = check_targets(y_true.view(), y_pred.view(), None)?;
    let average = options.average;
    if average == Some(Average::Binary) {
        if y_type != TargetType::Binary {
            let choices = if y_type == TargetType::Multiclass {
                "[None, 'micro', 'macro', 'weighted']"
            } else {
                "[None, 'micro', 'macro', 'weighted', 'samples']"
            };
            return Err(Error::invalid_input(format!(
                "Target is {} but average='binary'. Please choose another average setting, \
                 one of {choices}.",
                y_type.as_str()
            )));
        }
        let Targets::Labels(y_true, y_pred) = targets else {
            unreachable!("binary targets are labels");
        };
        let present = match unique_labels(&[y_true.view().into_dyn(), y_pred.view().into_dyn()])? {
            UniqueLabels::Labels(labels) => labels,
            UniqueLabels::IndicatorColumns(_) => unreachable!("binary targets are labels"),
        };
        let pos_label = &options.pos_label;
        if let Some(label) = present.iter().find(|l| py_eq(&l.to_param(), pos_label)) {
            return Ok(Some(vec![label.clone()]));
        }
        if present.len() >= 2 {
            return Err(Error::invalid_input(format!(
                "pos_label={} is not a valid label. It should be one of {}",
                py_str(pos_label),
                numpy_str(&present)
            )));
        }
        return match T::from_param(pos_label) {
            Some(label) => Ok(Some(vec![label])),
            None => Err(Error::unsupported(format!(
                "pos_label={pos_label} of another type than the labels"
            ))),
        };
    }
    let is_one = py_eq(&options.pos_label, &ParamValue::Int(1));
    if options.pos_label != ParamValue::None && !is_one {
        let got = average.map_or("None".to_owned(), |a| pyfmt::format_str(a.as_str()));
        warn(Warning::User {
            message: format!(
                "Note that pos_label (set to {}) is ignored when average != 'binary' (got \
                 {got}). You may use labels=[pos_label] to specify a single positive class.",
                options.pos_label
            ),
        });
    }
    Ok(options.labels.map(<[T]>::to_vec))
}

/// `_prf_divide`: element-wise ratio, with `zero_division` where the
/// denominator is zero and the warning of `_warn_prf`.
fn prf_divide(
    numerator: &Array1<f64>,
    denominator: &Array1<f64>,
    metric: &str,
    modifier: &str,
    average: Option<Average>,
    warn: bool,
    zero_division: ZeroDivision,
) -> Array1<f64> {
    let mut any_zero = false;
    let result: Array1<f64> = numerator
        .iter()
        .zip(denominator)
        .map(|(n, d)| {
            if *d == 0.0 {
                any_zero = true;
                zero_division.value()
            } else {
                n / d
            }
        })
        .collect();
    if any_zero && zero_division == ZeroDivision::Warn && warn {
        let (axis0, axis1) = if average == Some(Average::Samples) {
            ("label", "sample")
        } else {
            ("sample", "label")
        };
        let place = if result.len() == 1 {
            "due to".to_owned()
        } else {
            format!("in {axis1}s with")
        };
        let mut start = metric.to_owned();
        start[..1].make_ascii_uppercase();
        ferrikit_core::warn(Warning::UndefinedMetric {
            message: format!(
                "{start} is ill-defined and being set to 0.0 {place} no {modifier} {axis0}s. \
                 Use `zero_division` parameter to control this behavior."
            ),
        });
    }
    result
}

/// `_nanaverage`: the (weighted) mean of the values that are not NaN.
fn nan_average(values: &Array1<f64>, weights: Option<&Array1<f64>>) -> f64 {
    let kept: Vec<usize> = (0..values.len()).filter(|&i| !values[i].is_nan()).collect();
    if kept.is_empty() {
        return f64::NAN;
    }
    let present: Vec<f64> = kept.iter().map(|&i| values[i]).collect();
    match weights {
        None => present.iter().sum::<f64>() / present.len() as f64,
        Some(weights) => {
            let kept_weights: Vec<f64> = kept.iter().map(|&i| weights[i]).collect();
            // Weights that sum to zero are ignored, as the ZeroDivisionError
            // fallback of _nanaverage.
            weighted_average(&present, Some(&kept_weights))
                .unwrap_or_else(|_| present.iter().sum::<f64>() / present.len() as f64)
        }
    }
}

fn check_beta(beta: f64, function: &str) -> Result<()> {
    if beta.is_nan() || beta < 0.0 {
        return Err(Error::invalid_parameter(
            "beta",
            format!(
                "The 'beta' parameter of {function} must be a float in the range [0.0, inf]. \
                 Got {} instead.",
                pyfmt::format_float(beta)
            ),
        ));
    }
    Ok(())
}

fn compute<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    beta: f64,
    options: &PrfOptions<'_, T>,
    warn_for: WarnFor,
) -> Result<PrecisionRecallFscoreSupport> {
    let labels = check_set_wise_labels(y_true.view(), y_pred.view(), options)?;
    let average = options.average;
    let samplewise = average == Some(Average::Samples);
    let mcm = multilabel_confusion_matrix(
        y_true,
        y_pred,
        options.sample_weight,
        labels.as_deref(),
        samplewise,
    )?;
    let mut tp_sum: Array1<f64> = mcm.index_axis(Axis(1), 1).index_axis(Axis(1), 1).to_owned();
    let mut pred_sum = &tp_sum + &mcm.index_axis(Axis(1), 0).index_axis(Axis(1), 1);
    let mut true_sum = &tp_sum + &mcm.index_axis(Axis(1), 1).index_axis(Axis(1), 0);
    if average == Some(Average::Micro) {
        tp_sum = Array1::from_elem(1, tp_sum.sum());
        pred_sum = Array1::from_elem(1, pred_sum.sum());
        true_sum = Array1::from_elem(1, true_sum.sum());
    }
    let zero_division = options.zero_division;
    let precision = prf_divide(
        &tp_sum,
        &pred_sum,
        "precision",
        "predicted",
        average,
        warn_for.precision,
        zero_division,
    );
    let recall = prf_divide(
        &tp_sum,
        &true_sum,
        "recall",
        "true",
        average,
        warn_for.recall,
        zero_division,
    );
    let fscore = if beta.is_infinite() {
        recall.clone()
    } else if beta == 0.0 {
        precision.clone()
    } else {
        let beta2 = beta * beta;
        let denominator = beta2 * &true_sum + &pred_sum;
        prf_divide(
            &((1.0 + beta2) * &tp_sum),
            &denominator,
            "f-score",
            "true nor predicted",
            average,
            warn_for.fscore,
            zero_division,
        )
    };
    let Some(average) = average else {
        return Ok(PrecisionRecallFscoreSupport {
            precision: MetricValue::PerOutput(precision),
            recall: MetricValue::PerOutput(recall),
            fscore: MetricValue::PerOutput(fscore),
            support: Some(true_sum),
        });
    };
    let sample_weight = options.sample_weight.map(|w| w.to_owned());
    let weights = match average {
        Average::Weighted => Some(&true_sum),
        Average::Samples => sample_weight.as_ref(),
        _ => None,
    };
    Ok(PrecisionRecallFscoreSupport {
        precision: MetricValue::Scalar(nan_average(&precision, weights)),
        recall: MetricValue::Scalar(nan_average(&recall, weights)),
        fscore: MetricValue::Scalar(nan_average(&fscore, weights)),
        support: None,
    })
}

/// Precision, recall, F-score and support, as
/// `sklearn.metrics.precision_recall_fscore_support`.
///
/// `beta` weighs recall against precision; infinity gives the recall, 0
/// the precision.
pub fn precision_recall_fscore_support<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    beta: f64,
    options: &PrfOptions<'_, T>,
) -> Result<PrecisionRecallFscoreSupport> {
    check_beta(beta, "precision_recall_fscore_support")?;
    compute(y_true, y_pred, beta, options, WARN_FOR_ALL)
}

/// Precision `tp / (tp + fp)`, as `sklearn.metrics.precision_score`.
pub fn precision_score<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    options: &PrfOptions<'_, T>,
) -> Result<MetricValue> {
    let warn_for = WarnFor {
        precision: true,
        recall: false,
        fscore: false,
    };
    Ok(compute(y_true, y_pred, 1.0, options, warn_for)?.precision)
}

/// Recall `tp / (tp + fn)`, as `sklearn.metrics.recall_score`.
pub fn recall_score<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    options: &PrfOptions<'_, T>,
) -> Result<MetricValue> {
    let warn_for = WarnFor {
        precision: false,
        recall: true,
        fscore: false,
    };
    Ok(compute(y_true, y_pred, 1.0, options, warn_for)?.recall)
}

/// F-beta score, as `sklearn.metrics.fbeta_score`.
pub fn fbeta_score<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    beta: f64,
    options: &PrfOptions<'_, T>,
) -> Result<MetricValue> {
    check_beta(beta, "fbeta_score")?;
    let warn_for = WarnFor {
        precision: false,
        recall: false,
        fscore: true,
    };
    Ok(compute(y_true, y_pred, beta, options, warn_for)?.fscore)
}

/// F1 score, the harmonic mean of precision and recall, as
/// `sklearn.metrics.f1_score`.
pub fn f1_score<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    options: &PrfOptions<'_, T>,
) -> Result<MetricValue> {
    fbeta_score(y_true, y_pred, 1.0, options)
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn binary_scores() {
        let y_true = array![0, 1, 1, 0, 1];
        let y_pred = array![0, 1, 0, 1, 1];
        let options = PrfOptions::default();
        let p = precision_score(y_true.view(), y_pred.view(), &options).unwrap();
        let r = recall_score(y_true.view(), y_pred.view(), &options).unwrap();
        assert_eq!(p.as_scalar(), Some(2.0 / 3.0));
        assert_eq!(r.as_scalar(), Some(2.0 / 3.0));
    }

    #[test]
    fn numpy_formats_label_arrays() {
        assert_eq!(numpy_str(&[1_i64, 10]), "[ 1 10]");
        assert_eq!(numpy_str(&[false, true]), "[False  True]");
        assert_eq!(numpy_str(&["a".to_owned(), "bb".to_owned()]), "['a' 'bb']");
        assert_eq!(numpy_str(&[0.0, 1.0]), "[0. 1.]");
    }
}
