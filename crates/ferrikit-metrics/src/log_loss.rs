//! Logistic loss, as `sklearn.metrics.log_loss`.

use std::cmp::Ordering;

use ferrikit_core::multiclass::{TargetType, UniqueLabels, type_of_target, unique_labels};
use ferrikit_core::validation::{
    CheckOptions, check_array_1d_or_2d, check_consistent_length, check_sample_weight,
};
use ferrikit_core::{Error, Float, Label, ParamValue, Result, Warning, pyfmt, warn};
use ferrikit_numeric::stats::average;
use ndarray::{Array2, ArrayView, ArrayView1, Dimension, Ix1, Ix2};


use crate::prf::numpy_str;

fn same<T: Label>(a: &T, b: &T) -> bool {
    a.label_cmp(b) == Ordering::Equal
}

/// `str()` of a NumPy scalar label.
fn numpy_scalar_str<T: Label>(label: &T) -> String {
    match label.to_param() {
        ParamValue::Str(s) => s,
        other => other.to_string(),
    }
}

/// `repr()` of a NumPy scalar label, as in a Python set.
fn numpy_scalar_repr<T: Label>(label: &T) -> String {
    match label.to_param() {
        ParamValue::Int(v) => format!("np.int64({v})"),
        ParamValue::Float(v) => format!("np.float64({})", pyfmt::format_float(v)),
        ParamValue::Bool(true) => "np.True_".to_owned(),
        ParamValue::Bool(false) => "np.False_".to_owned(),
        ParamValue::Str(s) => format!("np.str_({})", pyfmt::format_str(&s)),
        other => other.to_string(),
    }
}

/// `LabelBinarizer` fitted on `labels` or `y_true`, then `transform`:
/// one column per class, two for binary targets.
fn one_hot_targets<T: Label, D: Dimension>(
    y_true: ArrayView<'_, T, D>,
    labels: Option<&[T]>,
) -> Result<(Array2<f64>, Vec<T>)> {
    let classes: Vec<T> = match labels {
        Some(labels) => {
            let given = ndarray::ArrayView1::from(labels);
            let classes = match unique_labels(&[given.into_dyn()])? {
                UniqueLabels::Labels(classes) => classes,
                UniqueLabels::IndicatorColumns(_) => unreachable!("labels are one-dimensional"),
            };
            let ordered = classes.len() == labels.len()
                && classes.iter().zip(labels).all(|(a, b)| same(a, b));
            if !ordered {
                let sorted: Vec<ParamValue> = classes.iter().map(Label::to_param).collect();
                warn(Warning::User {
                    message: format!(
                        "Labels passed were {}. But this function assumes labels are ordered \
                         lexicographically. Pass the ordered labels={} and ensure that the \
                         columns of y_prob correspond to this ordering.",
                        numpy_str(labels),
                        ParamValue::List(sorted)
                    ),
                });
            }
            let mut undeclared: Vec<T> = Vec::new();
            for y in y_true.iter() {
                if !labels.iter().any(|l| same(l, y)) && !undeclared.iter().any(|u| same(u, y)) {
                    undeclared.push(y.clone());
                }
            }
            if !undeclared.is_empty() {
                // Python prints a set, in a hash-dependent order; ferrikit
                // sorts it.
                undeclared.sort_by(|a, b| a.label_cmp(b));
                let items: Vec<String> = undeclared.iter().map(numpy_scalar_repr).collect();
                return Err(Error::invalid_input(format!(
                    "y_true contains values {{{}}} not belonging to the passed labels {}.",
                    items.join(", "),
                    numpy_str(labels)
                )));
            }
            classes
        }
        None => {
            let target = type_of_target(y_true.view(), "y", false)?;
            if matches!(
                target,
                TargetType::MulticlassMultioutput | TargetType::ContinuousMultioutput
            ) {
                return Err(Error::invalid_input(
                    "Multioutput target data is not supported with label binarization",
                ));
            }
            match unique_labels(&[y_true.view().into_dyn()])? {
                UniqueLabels::Labels(classes) => classes,
                UniqueLabels::IndicatorColumns(n) => {
                    return indicator_targets(y_true, n);
                }
            }
        }
    };
    if classes.len() == 1 {
        return Err(Error::invalid_input(match labels {
            None => format!(
                "y_true contains only one label ({}). Please provide the list of all expected \
                 class labels explicitly through the labels argument.",
                numpy_scalar_str(&classes[0])
            ),
            Some(_) => format!(
                "The labels array needs to contain at least two labels, got {}.",
                numpy_str(&classes)
            ),
        }));
    }
    let y_true = y_true
        .view()
        .into_dimensionality::<Ix1>()
        .map_err(|_| Error::invalid_input("y_true must be one-dimensional"))?;
    let n_classes = classes.len();
    let mut transformed = Array2::<f64>::zeros((y_true.len(), n_classes.max(2)));
    for (i, y) in y_true.iter().enumerate() {
        let column = classes.iter().position(|c| same(c, y)).expect("checked");
        if n_classes == 2 {
            transformed[[i, 0]] = f64::from(u8::from(column == 0));
            transformed[[i, 1]] = f64::from(u8::from(column == 1));
        } else {
            transformed[[i, column]] = 1.0;
        }
    }
    Ok((transformed, classes))
}

fn indicator_targets<T: Label, D: Dimension>(
    y_true: ArrayView<'_, T, D>,
    n_columns: usize,
) -> Result<(Array2<f64>, Vec<T>)> {
    let y_true = y_true
        .into_dimensionality::<Ix2>()
        .map_err(|_| Error::invalid_input("indicator targets are two-dimensional"))?;
    let transformed = y_true.mapv(|v| match v.to_param() {
        ParamValue::Int(i) => i as f64,
        ParamValue::Float(f) => f,
        ParamValue::Bool(b) => f64::from(u8::from(b)),
        _ => f64::NAN,
    });
    let classes = (0..n_columns)
        .map(|i| T::from_param(&ParamValue::Int(i as i64)).expect("integer label"))
        .collect();
    Ok((transformed, classes))
}

/// Logistic loss, as `sklearn.metrics.log_loss`: the negative
/// log-likelihood of the true labels under the predicted probabilities.
///
/// `y_proba` has one column per class, in the sorted order of the labels,
/// or one value per sample for the probability of the positive class.
/// Probabilities are clipped to `[eps, 1 - eps]` of their dtype. With
/// `normalize`, the (weighted) mean over samples; otherwise the sum.
///
/// The deprecated `y_pred` argument of scikit-learn has no equivalent.
pub fn log_loss<T: Label, F: Float, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_proba: ArrayView<'_, F, D2>,
    normalize: bool,
    sample_weight: Option<ArrayView1<'_, f64>>,
    labels: Option<&[T]>,
) -> Result<f64> {
    check_array_1d_or_2d(y_proba.view(), &CheckOptions::default())?;
    let max = y_proba.iter().copied().fold(F::neg_infinity(), F::max);
    if max > F::one() {
        return Err(Error::invalid_input(format!(
            "y_prob contains values greater than 1: {}",
            pyfmt::format_float(max.as_f64())
        )));
    }
    let min = y_proba.iter().copied().fold(F::infinity(), F::min);
    if min < F::zero() {
        return Err(Error::invalid_input(format!(
            "y_prob contains values lower than 0: {}",
            pyfmt::format_float(min.as_f64())
        )));
    }
    let first = |shape: &[usize]| shape.first().copied().unwrap_or(0);
    let mut lengths = vec![first(y_proba.shape()), first(y_true.shape())];
    if let Some(weights) = &sample_weight {
        lengths.push(weights.len());
    }
    check_consistent_length(&lengths)?;
    let sample_weight = match sample_weight {
        Some(weights) => Some(check_sample_weight(Some(weights), lengths[0])?),
        None => None,
    };
    let (transformed, classes) = one_hot_targets(y_true.view(), labels)?;

    let n_samples = first(y_proba.shape());
    let mut proba: Array2<f64> = if y_proba.ndim() == 1 {
        y_proba
            .mapv(Float::as_f64)
            .into_shape_with_order((n_samples, 1))
            .expect("one column")
    } else {
        y_proba
            .mapv(Float::as_f64)
            .into_dimensionality()
            .expect("two dimensions")
    };
    if proba.ncols() == 1 {
        let positive = proba.column(0).to_owned();
        proba = Array2::from_shape_fn((n_samples, 2), |(i, j)| {
            if j == 0 {
                1.0 - positive[i]
            } else {
                positive[i]
            }
        });
    }
    let eps = F::epsilon().as_f64();
    let tolerance = 1e-8 + eps.sqrt();
    if proba
        .rows()
        .into_iter()
        .any(|row| (row.sum() - 1.0).abs() > tolerance)
    {
        warn(Warning::User {
            message: "The y_prob values do not sum to one. Make sure to pass probabilities."
                .to_owned(),
        });
    }
    if classes.len() != proba.ncols() {
        return Err(Error::invalid_input(match labels {
            None => format!(
                "y_true and y_prob contain different number of classes: {} vs {}. Please \
                 provide the true labels explicitly through the labels argument. Classes found \
                 in y_true: {}",
                transformed.ncols(),
                proba.ncols(),
                numpy_str(&classes)
            ),
            Some(_) => format!(
                "The number of classes in labels is different from that in y_prob. Classes \
                 found in labels: {}",
                numpy_str(&classes)
            ),
        }));
    }
    let losses: Vec<f64> = transformed
        .rows()
        .into_iter()
        .zip(proba.rows())
        .map(|(t, p)| {
            -t.iter()
                .zip(p)
                .map(|(t, p)| {
                    if *t == 0.0 {
                        0.0
                    } else {
                        t * p.clamp(eps, 1.0 - eps).ln()
                    }
                })
                .sum::<f64>()
        })
        .collect();
    Ok(match (&sample_weight, normalize) {
        (None, true) => losses.iter().sum::<f64>() / losses.len() as f64,
        (None, false) => losses.iter().sum(),
        (Some(w), true) => average(&losses, Some(&w.to_vec()))?,
        (Some(w), false) => losses.iter().zip(w).map(|(l, w)| l * w).sum(),
    })
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn zero_sum_weights_only_fail_when_normalized() {
        let y_true = array![0, 1];
        let proba = array![0.5, 0.5];
        let weights = array![1.0, -1.0];
        let loss = |normalize| {
            log_loss(
                y_true.view(),
                proba.view(),
                normalize,
                Some(weights.view()),
                None,
            )
        };
        assert!(matches!(loss(true), Err(Error::ZeroDivision { .. })));
        assert_eq!(loss(false), Ok(0.0));
    }

    #[test]
    fn loss_of_binary_probabilities() {
        let y_true = array![0, 1, 1];
        let proba = array![0.2, 0.7, 0.9];
        let loss = log_loss(y_true.view(), proba.view(), true, None, None).unwrap();
        let expected = -(0.8_f64.ln() + 0.7_f64.ln() + 0.9_f64.ln()) / 3.0;
        assert!((loss - expected).abs() < 1e-15);
    }
}
