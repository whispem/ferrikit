//! Classification metrics, as `sklearn.metrics._classification`.

use std::cmp::Ordering;

use ferrikit_core::multiclass::{TargetType, type_of_target, unique_labels};
use ferrikit_core::validation::{check_consistent_length, check_sample_weight, column_or_1d};
use ferrikit_core::{Error, Label, Result};
use ndarray::{Array1, Array2, ArrayView, ArrayView1, Dimension, Ix2};

use ferrikit_numeric::stats::{average, weighted_sum};

/// Validated classification targets.
pub(crate) enum Targets<T> {
    /// Binary or multiclass targets, flattened to one dimension.
    Labels(Array1<T>, Array1<T>),
    /// Multilabel indicator matrices.
    Multilabel(Array2<T>, Array2<T>),
}

fn n_samples(shape: &[usize]) -> usize {
    shape.first().copied().unwrap_or(0)
}

/// Checks that `y_true` and `y_pred` are classification targets of the same
/// kind, as `sklearn.metrics._classification._check_targets`.
pub(crate) fn check_targets<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    sample_weight: Option<ArrayView1<'_, f64>>,
) -> Result<(TargetType, Targets<T>, Option<Array1<f64>>)> {
    let mut lengths = vec![n_samples(y_true.shape()), n_samples(y_pred.shape())];
    if let Some(weights) = &sample_weight {
        lengths.push(weights.len());
    }
    check_consistent_length(&lengths)?;
    let type_true = type_of_target(y_true.view(), "y_true", false)?;
    let type_pred = type_of_target(y_pred.view(), "y_pred", false)?;
    if lengths[0] < 1 || lengths[1] < 1 {
        return Err(Error::invalid_input(
            "Found empty input array (e.g., `y_true` or `y_pred`) while a minimum of 1 sample \
             is required.",
        ));
    }
    let sample_weight = match sample_weight {
        Some(weights) => Some(check_sample_weight(Some(weights), lengths[0])?),
        None => None,
    };
    let merged = |t: TargetType| match t {
        TargetType::Binary => TargetType::Multiclass,
        other => other,
    };
    let y_type = if type_true == type_pred {
        type_true
    } else if merged(type_true) == merged(type_pred) {
        TargetType::Multiclass
    } else {
        return Err(Error::invalid_input(format!(
            "Classification metrics can't handle a mix of {} and {} targets",
            type_true.as_str(),
            type_pred.as_str()
        )));
    };
    let targets = match y_type {
        TargetType::Binary | TargetType::Multiclass => Targets::Labels(
            column_or_1d(y_true.view(), false)?,
            column_or_1d(y_pred.view(), false)?,
        ),
        TargetType::MultilabelIndicator => {
            unique_labels(&[y_true.view().into_dyn(), y_pred.view().into_dyn()])?;
            let as_matrix = |view: ndarray::ArrayViewD<'_, T>| {
                view.into_dimensionality::<Ix2>()
                    .expect("multilabel targets are two-dimensional")
                    .to_owned()
            };
            Targets::Multilabel(
                as_matrix(y_true.view().into_dyn()),
                as_matrix(y_pred.view().into_dyn()),
            )
        }
        other => {
            return Err(Error::invalid_input(format!(
                "{} is not supported",
                other.as_str()
            )));
        }
    };
    Ok((y_type, targets, sample_weight))
}

fn same<T: Label>(a: &T, b: &T) -> bool {
    a.label_cmp(b) == Ordering::Equal
}

/// Accuracy classification score, as `sklearn.metrics.accuracy_score`.
///
/// For multilabel indicator targets, this is the subset accuracy: a sample
/// counts as correct only when all its labels match. With `normalize`, the
/// result is the (weighted) fraction of correct samples, otherwise their
/// (weighted) number.
pub fn accuracy_score<T: Label, D1: Dimension, D2: Dimension>(
    y_true: ArrayView<'_, T, D1>,
    y_pred: ArrayView<'_, T, D2>,
    normalize: bool,
    sample_weight: Option<ArrayView1<'_, f64>>,
) -> Result<f64> {
    let (_, targets, sample_weight) = check_targets(y_true, y_pred, sample_weight)?;
    let correct: Vec<f64> = match targets {
        Targets::Labels(y_true, y_pred) => y_true
            .iter()
            .zip(&y_pred)
            .map(|(a, b)| f64::from(u8::from(same(a, b))))
            .collect(),
        Targets::Multilabel(y_true, y_pred) => y_true
            .rows()
            .into_iter()
            .zip(y_pred.rows())
            .map(|(a, b)| f64::from(u8::from(a.iter().zip(b.iter()).all(|(x, y)| same(x, y)))))
            .collect(),
    };
    let weights = sample_weight.as_ref().map(|w| w.to_vec());
    if normalize {
        average(&correct, weights.as_deref())
    } else {
        Ok(match &weights {
            Some(weights) => weighted_sum(&correct, weights),
            None => correct.iter().sum(),
        })
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn counts_matching_labels() {
        let y_true = array![1, 2, 3, 4];
        let y_pred = array![1, 2, 0, 4];
        assert_eq!(
            accuracy_score(y_true.view(), y_pred.view(), true, None),
            Ok(0.75)
        );
        assert_eq!(
            accuracy_score(y_true.view(), y_pred.view(), false, None),
            Ok(3.0)
        );
    }

    #[test]
    fn multilabel_uses_subset_accuracy() {
        let y_true = array![[0, 1], [1, 1]];
        let y_pred = array![[0, 1], [1, 0]];
        assert_eq!(
            accuracy_score(y_true.view(), y_pred.view(), true, None),
            Ok(0.5)
        );
    }
}
