//! Confusion matrices, as `confusion_matrix`, `multilabel_confusion_matrix`
//! and `balanced_accuracy_score` of `sklearn.metrics._classification`.

use std::cmp::Ordering;

use ferrikit_core::multiclass::{TargetType, UniqueLabels, unique_labels};
use ferrikit_core::{Error, Label, ParamValue, Result, Warning, warn};
use ndarray::{Array1, Array2, Array3, ArrayView, ArrayView1, Axis, Dimension};

use crate::classification::{Targets, check_targets};

/// The `normalize` parameter of [`confusion_matrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalize {
    /// `"true"`: each row sums to 1.
    True,
    /// `"pred"`: each column sums to 1.
    Pred,
    /// `"all"`: the whole matrix sums to 1.
    All,
}

/// `check_array(y, ensure_2d=False, ...)`: at most two dimensions.
fn check_at_most_two_dimensions(shape: &[usize]) -> Result<()> {
    if shape.len() > 2 {
        return Err(Error::invalid_input(format!(
            "Found array with dim {}, while dim <= 2 is required.",
            shape.len()
        )));
    }
    Ok(())
}

fn same<T: Label>(a: &T, b: &T) -> bool {
    a.label_cmp(b) == Ordering::Equal
}

/// Index of the last occurrence of `label`, as the dictionary that
/// `confusion_matrix` builds from `labels`.
fn last_index<T: Label>(labels: &[T], label: &T) -> Option<usize> {
    labels.iter().rposition(|l| same(l, label))
}

/// Confusion matrix, as `sklearn.metrics.confusion_matrix`: entry `(i, j)`
/// is the (weighted) number of samples of true class `i` predicted as class
/// `j`, with classes in the order of `labels` or sorted.
///
/// scikit-learn returns integers without sample weights; ferrikit returns
/// `f64` values, which are exact for counts below 2^53.
pub fn confusion_matrix<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    labels: Option<&[T]>,
    sample_weight: Option<ArrayView1<'_, f64>>,
    normalize: Option<Normalize>,
) -> Result<Array2<f64>> {
    check_at_most_two_dimensions(y_true.shape())?;
    check_at_most_two_dimensions(y_pred.shape())?;
    // Without weights, scikit-learn uses unit weights of the length of
    // y_true, which take part in the length check when not empty.
    let unit_weights = Array1::<f64>::ones(y_true.shape().first().copied().unwrap_or(0));
    let sample_weight = match sample_weight {
        Some(weights) => Some(weights),
        None if !unit_weights.is_empty() => Some(unit_weights.view()),
        None => None,
    };
    let (y_type, targets, sample_weight) = check_targets(y_true, y_pred, sample_weight)?;
    let (Targets::Labels(y_true, y_pred), TargetType::Binary | TargetType::Multiclass) =
        (targets, y_type)
    else {
        return Err(Error::invalid_input(format!(
            "{} is not supported",
            y_type.as_str()
        )));
    };
    let labels: Vec<T> = match labels {
        None => match unique_labels(&[y_true.view().into_dyn(), y_pred.view().into_dyn()])? {
            UniqueLabels::Labels(labels) => labels,
            UniqueLabels::IndicatorColumns(_) => unreachable!("labels are one-dimensional"),
        },
        Some(labels) => {
            if labels.is_empty() {
                return Err(Error::invalid_input(
                    "'labels' should contain at least one label.",
                ));
            }
            if !y_true.iter().any(|y| labels.iter().any(|l| same(l, y))) {
                return Err(Error::invalid_input(
                    "At least one label specified must be in y_true",
                ));
            }
            labels.to_vec()
        }
    };
    let n_labels = labels.len();
    let mut cm = Array2::<f64>::zeros((n_labels, n_labels));
    for (i, (t, p)) in y_true.iter().zip(&y_pred).enumerate() {
        if let (Some(row), Some(column)) = (last_index(&labels, t), last_index(&labels, p)) {
            cm[[row, column]] += sample_weight.as_ref().map_or(1.0, |w| w[i]);
        }
    }
    // Divisions by zero give 0, as numpy.nan_to_num after errstate(ignore).
    let divide = |value: f64, total: f64| {
        let ratio = value / total;
        if ratio.is_nan() { 0.0 } else { ratio }
    };
    match normalize {
        None => {}
        Some(Normalize::True) => {
            for mut row in cm.rows_mut() {
                let total = row.sum();
                row.mapv_inplace(|v| divide(v, total));
            }
        }
        Some(Normalize::Pred) => {
            for mut column in cm.columns_mut() {
                let total = column.sum();
                column.mapv_inplace(|v| divide(v, total));
            }
        }
        Some(Normalize::All) => {
            let total = cm.sum();
            cm.mapv_inplace(|v| divide(v, total));
        }
    }
    if cm.dim() == (1, 1) {
        warn(Warning::User {
            message: "A single label was found in 'y_true' and 'y_pred'. For the confusion \
                      matrix to have the correct shape, use the 'labels' parameter to pass all \
                      known labels."
                .to_owned(),
        });
    }
    Ok(cm)
}

/// The value of a label as a column index of multilabel targets.
fn column_index<T: Label>(label: &T) -> Option<i64> {
    match label.to_param() {
        ParamValue::Int(v) => Some(v),
        ParamValue::Bool(v) => Some(i64::from(v)),
        ParamValue::Float(v) if v.fract() == 0.0 => Some(v as i64),
        _ => None,
    }
}

fn is_nonzero<T: Label>(value: &T) -> bool {
    match value.to_param() {
        ParamValue::Int(v) => v != 0,
        ParamValue::Bool(v) => v,
        ParamValue::Float(v) => v != 0.0,
        _ => true,
    }
}

/// One confusion matrix per class, as
/// `sklearn.metrics.multilabel_confusion_matrix`: an array of shape
/// `(n_outputs, 2, 2)` holding `[[tn, fp], [fn, tp]]` for each class or, with
/// `samplewise`, for each sample of multilabel targets.
///
/// Classes come in the order of `labels`, or sorted. For multilabel
/// indicator targets, labels are column indices.
pub fn multilabel_confusion_matrix<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    sample_weight: Option<ArrayView1<'_, f64>>,
    labels: Option<&[T]>,
    samplewise: bool,
) -> Result<Array3<f64>> {
    let (y_type, targets, sample_weight) = check_targets(y_true, y_pred, sample_weight)?;
    if !matches!(
        y_type,
        TargetType::Binary | TargetType::Multiclass | TargetType::MultilabelIndicator
    ) {
        return Err(Error::invalid_input(format!(
            "{} is not supported",
            y_type.as_str()
        )));
    }
    let weight = |i: usize| sample_weight.as_ref().map_or(1.0, |w| w[i]);
    let total_weight: f64 = match &sample_weight {
        Some(w) => w.sum(),
        None => 0.0,
    };
    let (tp, fp, fn_, tn): (Array1<f64>, Array1<f64>, Array1<f64>, Array1<f64>) = match targets {
        Targets::Labels(y_true, y_pred) => {
            if samplewise {
                return Err(Error::invalid_input(
                    "Samplewise metrics are not available outside of multilabel classification.",
                ));
            }
            let present =
                match unique_labels(&[y_true.view().into_dyn(), y_pred.view().into_dyn()])? {
                    UniqueLabels::Labels(labels) => labels,
                    UniqueLabels::IndicatorColumns(_) => unreachable!("labels are one-dimensional"),
                };
            // The given labels, then the present labels missing from them.
            let selected: Vec<T> = match labels {
                None => present.clone(),
                Some(labels) => labels.to_vec(),
            };
            let index = |label: &T| selected.iter().position(|l| same(l, label));
            let mut extended = selected.clone();
            extended.extend(present.into_iter().filter(|l| index(l).is_none()));
            let position = |label: &T| extended.iter().position(|l| same(l, label));
            let n = extended.len();
            let (mut tp, mut pred, mut true_) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            for (i, (t, p)) in y_true.iter().zip(&y_pred).enumerate() {
                let (ti, pi) = (position(t).expect("present"), position(p).expect("present"));
                if ti == pi {
                    tp[ti] += weight(i);
                }
                pred[pi] += weight(i);
                true_[ti] += weight(i);
            }
            let n_samples = if sample_weight.is_some() {
                total_weight
            } else {
                y_true.len() as f64
            };
            let pick = |values: &[f64]| -> Array1<f64> {
                selected
                    .iter()
                    .map(|l| values[position(l).expect("listed")])
                    .collect()
            };
            let (tp, pred, true_) = (pick(&tp), pick(&pred), pick(&true_));
            let fp = &pred - &tp;
            let fn_ = &true_ - &tp;
            let tn = n_samples - &tp - &fp - &fn_;
            (tp, fp, fn_, tn)
        }
        Targets::Multilabel(y_true, y_pred) => {
            let n_columns = y_true.ncols();
            let columns: Vec<usize> = match labels {
                None => (0..n_columns).collect(),
                Some(labels) => {
                    let indices: Vec<i64> = labels
                        .iter()
                        .map(|l| {
                            column_index(l).ok_or_else(|| {
                                Error::invalid_input(format!(
                                    "Labels of multilabel targets must be column indices, \
                                     got {l:?}"
                                ))
                            })
                        })
                        .collect::<Result<_>>()?;
                    let max_present = n_columns as i64 - 1;
                    let differs = indices.len() != n_columns
                        || indices.iter().enumerate().any(|(i, v)| *v != i as i64);
                    if differs {
                        let max = indices.iter().copied().max().expect("labels");
                        if max > max_present {
                            return Err(Error::invalid_input(format!(
                                "All labels must be in [0, n labels) for multilabel targets. \
                                 Got {max} > {max_present}"
                            )));
                        }
                        let min = indices.iter().copied().min().expect("labels");
                        if min < 0 {
                            return Err(Error::invalid_input(format!(
                                "All labels must be in [0, n labels) for multilabel targets. \
                                 Got {min} < 0"
                            )));
                        }
                    }
                    indices.into_iter().map(|v| v as usize).collect()
                }
            };
            let selected_true = y_true.select(Axis(1), &columns);
            let selected_pred = y_pred.select(Axis(1), &columns);
            let (n_rows, n_cols) = selected_true.dim();
            let outputs = if samplewise { n_rows } else { n_cols };
            let (mut tp, mut pred, mut true_) =
                (vec![0.0; outputs], vec![0.0; outputs], vec![0.0; outputs]);
            for i in 0..n_rows {
                for j in 0..n_cols {
                    let k = if samplewise { i } else { j };
                    let (t, p) = (
                        is_nonzero(&selected_true[[i, j]]),
                        is_nonzero(&selected_pred[[i, j]]),
                    );
                    if t && p {
                        tp[k] += weight(i);
                    }
                    if p {
                        pred[k] += weight(i);
                    }
                    if t {
                        true_[k] += weight(i);
                    }
                }
            }
            let (tp, pred, true_) = (Array1::from(tp), Array1::from(pred), Array1::from(true_));
            let fp = &pred - &tp;
            let fn_ = &true_ - &tp;
            let tn: Array1<f64> = match (&sample_weight, samplewise) {
                (Some(w), true) => w.mapv(|v| v * n_cols as f64) - &tp - &fp - &fn_,
                (Some(_), false) => total_weight - &tp - &fp - &fn_,
                (None, true) => n_cols as f64 - &tp - &fp - &fn_,
                (None, false) => n_rows as f64 - &tp - &fp - &fn_,
            };
            (tp, fp, fn_, tn)
        }
    };
    let mut result = Array3::<f64>::zeros((tp.len(), 2, 2));
    for k in 0..tp.len() {
        result[[k, 0, 0]] = tn[k];
        result[[k, 0, 1]] = fp[k];
        result[[k, 1, 0]] = fn_[k];
        result[[k, 1, 1]] = tp[k];
    }
    Ok(result)
}

/// Balanced accuracy, as `sklearn.metrics.balanced_accuracy_score`: the
/// mean recall over the classes of `y_true`. With `adjusted`, chance
/// performance scores 0.
pub fn balanced_accuracy_score<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    sample_weight: Option<ArrayView1<'_, f64>>,
    adjusted: bool,
) -> Result<f64> {
    let cm = confusion_matrix(y_true, y_pred, None, sample_weight, None)?;
    let per_class: Vec<f64> = cm
        .rows()
        .into_iter()
        .enumerate()
        .map(|(i, row)| row[i] / row.sum())
        .collect();
    let defined: Vec<f64> = per_class.iter().copied().filter(|v| !v.is_nan()).collect();
    if defined.len() < per_class.len() {
        warn(Warning::User {
            message: "y_pred contains classes not in y_true".to_owned(),
        });
    }
    let mut score = defined.iter().sum::<f64>() / defined.len() as f64;
    if adjusted {
        let chance = 1.0 / defined.len() as f64;
        score -= chance;
        score /= 1.0 - chance;
    }
    Ok(score)
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn counts_true_classes_by_row() {
        let y_true = array![2, 0, 2, 2, 0, 1];
        let y_pred = array![0, 0, 2, 2, 0, 2];
        let cm = confusion_matrix(y_true.view(), y_pred.view(), None, None, None).unwrap();
        assert_eq!(
            cm,
            array![[2.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 2.0]]
        );
    }

    #[test]
    fn per_class_matrices_hold_tn_fp_fn_tp() {
        let y_true = array![1, 0, 1];
        let y_pred = array![1, 1, 0];
        let mcm =
            multilabel_confusion_matrix(y_true.view(), y_pred.view(), None, None, false).unwrap();
        // Class 1: tn 0, fp 1, fn 1, tp 1.
        assert_eq!(mcm.index_axis(Axis(0), 1), array![[0.0, 1.0], [1.0, 1.0]]);
    }

    #[test]
    fn balanced_accuracy_averages_recalls() {
        let y_true = array![0, 1, 0, 0, 1, 0];
        let y_pred = array![0, 1, 0, 0, 0, 1];
        let score = balanced_accuracy_score(y_true.view(), y_pred.view(), None, false).unwrap();
        assert!((score - 0.625).abs() < 1e-15);
    }
}
