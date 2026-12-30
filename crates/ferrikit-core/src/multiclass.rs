//! Target types and class labels, as `sklearn.utils.multiclass`.

use std::collections::BTreeSet;

use ndarray::{ArrayView, ArrayViewD, Dimension};

use crate::data::{Label, LabelKind, unique_sorted};
use crate::error::{Error, Result};
use crate::pyfmt;
use crate::validation::assert_all_finite;
use crate::warning::{Warning, warn};

/// Type of a target, as returned by `type_of_target`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetType {
    /// `"continuous"`.
    Continuous,
    /// `"continuous-multioutput"`.
    ContinuousMultioutput,
    /// `"binary"`.
    Binary,
    /// `"multiclass"`.
    Multiclass,
    /// `"multiclass-multioutput"`.
    MulticlassMultioutput,
    /// `"multilabel-indicator"`.
    MultilabelIndicator,
    /// `"unknown"`.
    Unknown,
}

impl TargetType {
    /// Name used by scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Continuous => "continuous",
            Self::ContinuousMultioutput => "continuous-multioutput",
            Self::Binary => "binary",
            Self::Multiclass => "multiclass",
            Self::MulticlassMultioutput => "multiclass-multioutput",
            Self::MultilabelIndicator => "multilabel-indicator",
            Self::Unknown => "unknown",
        }
    }
}

const INT64_LIMIT: f64 = 9_223_372_036_854_775_808.0;

fn fits_int64(value: f64) -> bool {
    (-INT64_LIMIT..INT64_LIMIT).contains(&value)
}

fn is_integral_float(value: f64) -> bool {
    // NumPy casts to int64 and back: values outside the int64 range do not
    // round-trip, and -2^63 is the only bound that does.
    value.is_finite() && value.fract() == 0.0 && fits_int64(value)
}

/// Casts float values to int64 as scikit-learn does with NumPy, which emits
/// a `RuntimeWarning` when a value is NaN, infinite or out of range.
fn warn_on_invalid_int64_cast(values: impl IntoIterator<Item = f64>) {
    if values.into_iter().any(|value| !fits_int64(value)) {
        warn(Warning::Runtime {
            message: "invalid value encountered in cast".to_owned(),
        });
    }
}

/// Whether `y` is in multilabel indicator format, as
/// `sklearn.utils.multiclass.is_multilabel`.
///
/// As in scikit-learn, a two-dimensional array with more than one column and
/// at most two distinct boolean, integer or integral float values qualifies,
/// whatever these values are.
pub fn is_multilabel<T: Label, D: Dimension>(y: ArrayView<'_, T, D>) -> bool {
    let [_, n_columns] = y.shape() else {
        return false;
    };
    if *n_columns <= 1 {
        return false;
    }
    let labels = unique_sorted(y.iter());
    labels.len() < 3
        && match T::KIND {
            LabelKind::Bool | LabelKind::Integer => true,
            LabelKind::Float => {
                warn_on_invalid_int64_cast(labels.iter().filter_map(Label::float_value));
                labels
                    .iter()
                    .filter_map(Label::float_value)
                    .all(is_integral_float)
            }
            LabelKind::Str => false,
        }
}

/// Type of a target, as `sklearn.utils.multiclass.type_of_target`.
///
/// Float targets with non-integral values must be finite. With
/// `raise_unknown`, an unknown type is an error. Float values that NumPy
/// cannot cast to int64 emit the `RuntimeWarning` that NumPy emits in
/// scikit-learn.
pub fn type_of_target<T: Label, D: Dimension>(
    y: ArrayView<'_, T, D>,
    input_name: &str,
    raise_unknown: bool,
) -> Result<TargetType> {
    let unknown = || {
        if raise_unknown {
            let input = if input_name.is_empty() {
                "data"
            } else {
                input_name
            };
            Err(Error::invalid_input(format!(
                "Unknown label type for {input}: array of shape {}",
                pyfmt::format_shape(y.shape())
            )))
        } else {
            Ok(TargetType::Unknown)
        }
    };

    if is_multilabel(y.view()) {
        return Ok(TargetType::MultilabelIndicator);
    }
    if !matches!(y.ndim(), 1 | 2) {
        return unknown();
    }
    if y.shape().contains(&0) {
        return if y.ndim() == 1 {
            Ok(TargetType::Binary)
        } else {
            unknown()
        };
    }
    let multioutput = y.ndim() == 2 && y.shape()[1] > 1;
    if T::KIND == LabelKind::Float {
        warn_on_invalid_int64_cast(y.iter().filter_map(Label::float_value));
    }
    if T::KIND == LabelKind::Float
        && y.iter()
            .filter_map(Label::float_value)
            .any(|value| !is_integral_float(value))
    {
        assert_all_finite(y.view(), false, None, input_name)?;
        return Ok(if multioutput {
            TargetType::ContinuousMultioutput
        } else {
            TargetType::Continuous
        });
    }
    if multioutput {
        return Ok(TargetType::MulticlassMultioutput);
    }
    Ok(if unique_sorted(y.iter()).len() > 2 {
        TargetType::Multiclass
    } else {
        TargetType::Binary
    })
}

/// Classes found by [`unique_labels`].
#[derive(Debug, Clone, PartialEq)]
pub enum UniqueLabels<T> {
    /// Sorted distinct labels of binary or multiclass targets.
    Labels(Vec<T>),
    /// Number of columns of multilabel indicator targets. The classes are
    /// `0..n`.
    IndicatorColumns(usize),
}

/// Sorted union of the labels of several targets, as
/// `sklearn.utils.multiclass.unique_labels`.
pub fn unique_labels<T: Label>(ys: &[ArrayViewD<'_, T>]) -> Result<UniqueLabels<T>> {
    if ys.is_empty() {
        return Err(Error::invalid_input("No argument has been passed."));
    }
    let mut types = BTreeSet::new();
    for y in ys {
        types.insert(type_of_target(y.view(), "", false)?);
    }
    if types == BTreeSet::from([TargetType::Binary, TargetType::Multiclass]) {
        types = BTreeSet::from([TargetType::Multiclass]);
    }
    if types.len() > 1 {
        // Python prints a set in an order that depends on string hashing;
        // ferrikit sorts the names.
        let mut names: Vec<String> = types
            .iter()
            .map(|t| pyfmt::format_str(t.as_str()))
            .collect();
        names.sort();
        let names = names.join(", ");
        return Err(Error::invalid_input(format!(
            "Mix type of y not allowed, got types {{{names}}}"
        )));
    }
    let label_type = types.pop_first().expect("one type per input");
    match label_type {
        TargetType::MultilabelIndicator => {
            let widths: BTreeSet<usize> = ys.iter().map(|y| y.shape()[1]).collect();
            if widths.len() > 1 {
                return Err(Error::invalid_input(
                    "Multi-label binary indicator input with different numbers of labels",
                ));
            }
            Ok(UniqueLabels::IndicatorColumns(
                widths.into_iter().next().expect("one width"),
            ))
        }
        TargetType::Binary | TargetType::Multiclass => Ok(UniqueLabels::Labels(unique_sorted(
            ys.iter().flat_map(|y| y.iter()),
        ))),
        other => Err(Error::invalid_input(format!(
            "Unknown label type: {}",
            other.as_str()
        ))),
    }
}

/// Checks that a target holds classes, as
/// `sklearn.utils.multiclass.check_classification_targets`.
///
/// Binary, multiclass, multiclass-multioutput and multilabel-indicator
/// targets pass; multiclass targets of more than 20 samples warn when more
/// than half of their values are distinct.
pub fn check_classification_targets<T: Label, D: Dimension>(
    y: ArrayView<'_, T, D>,
) -> Result<TargetType> {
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
    if matches!(
        target_type,
        TargetType::Multiclass | TargetType::MulticlassMultioutput
    ) {
        let n_samples = y.shape().first().copied().unwrap_or(0);
        if n_samples > 20
            && unique_sorted(y.iter()).len() as f64 > (0.5 * n_samples as f64).round_ties_even()
        {
            warn(Warning::User {
                message: "The number of unique classes is greater than 50% of the number of \
                          samples. `y` could represent a regression problem, not a \
                          classification problem."
                    .to_owned(),
            });
        }
    }
    Ok(target_type)
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn integral_float_limits_follow_the_int64_round_trip() {
        assert!(is_integral_float(-9_223_372_036_854_775_808.0));
        assert!(!is_integral_float(9_223_372_036_854_775_808.0));
        assert!(!is_integral_float(f64::NAN));
        assert!(!is_integral_float(0.5));
    }

    #[test]
    fn empty_one_dimensional_target_is_binary() {
        let y = ndarray::Array1::<i64>::zeros(0);
        assert_eq!(type_of_target(y.view(), "", false), Ok(TargetType::Binary));
    }

    #[test]
    fn mixed_binary_and_multiclass_targets_are_multiclass() {
        let a = array![1_i64, 2].into_dyn();
        let b = array![2_i64, 3, 4].into_dyn();
        assert_eq!(
            unique_labels(&[a.view(), b.view()]),
            Ok(UniqueLabels::Labels(vec![1, 2, 3, 4]))
        );
    }

    #[test]
    fn classification_targets_reject_continuous_values() {
        let error = check_classification_targets(array![0.5, 1.5].view()).unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("Unknown label type: continuous.")
        );
        let y = ndarray::Array1::from_iter(0..21_i64);
        let (result, warnings) =
            crate::warning::capture_warnings(|| check_classification_targets(y.view()));
        assert_eq!(result.unwrap(), TargetType::Multiclass);
        assert_eq!(warnings.len(), 1);
        let y = ndarray::Array1::from_iter((0..21_i64).map(|i| i % 10));
        let (_, warnings) =
            crate::warning::capture_warnings(|| check_classification_targets(y.view()));
        assert!(warnings.is_empty());
    }
}
