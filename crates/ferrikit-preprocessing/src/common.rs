//! Parts shared by the scalers.

use ferrikit_core::{Error, Float, ParamValue, Result, Warning, warn};
use ndarray::{Array1, Array2, ArrayView2};

/// Applies a per-feature operation in place with the broadcasting rules
/// NumPy uses for `X op= vector`, including its errors.
pub(crate) fn apply_per_feature<F: Float>(
    x: &mut Array2<F>,
    vector: &Array1<f64>,
    operation: impl Fn(F, F) -> F,
) -> Result<()> {
    let (rows, columns) = x.dim();
    let length = vector.len();
    if length != columns && length != 1 {
        let message = if columns == 1 {
            format!(
                "non-broadcastable output operand with shape ({rows},1) doesn't match the \
                 broadcast shape ({rows},{length})"
            )
        } else {
            format!(
                "operands could not be broadcast together with shapes ({rows},{columns}) \
                 ({length},) ({rows},{columns}) "
            )
        };
        return Err(Error::invalid_input(message));
    }
    let factors: Vec<F> = (0..columns)
        .map(|j| F::from_f64(vector[if length == 1 { 0 } else { j }]))
        .collect();
    let apply = |row: &mut [F]| {
        for (value, factor) in row.iter_mut().zip(&factors) {
            *value = operation(*value, *factor);
        }
    };
    match x.as_slice_mut() {
        Some(data) if columns > 0 => data.chunks_exact_mut(columns).for_each(apply),
        _ => {
            for mut row in x.rows_mut() {
                for (value, factor) in row.iter_mut().zip(&factors) {
                    *value = operation(*value, *factor);
                }
            }
        }
    }
    Ok(())
}

/// `_handle_zeros_in_scale`: scales below ten times the machine precision of
/// the input dtype are replaced by 1, so that constant features are left
/// unscaled. NaN scales stay NaN.
pub(crate) fn handle_zeros_in_scale<F: Float>(scale: &mut Array1<f64>) {
    let threshold = 10.0 * F::epsilon().as_f64();
    scale.mapv_inplace(|s| if s < threshold { 1.0 } else { s });
}

/// How often a NaN function of NumPy warns about columns of NaN values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllNanWarning {
    /// Once for the call, as `numpy.nanmin` and `numpy.nanmax`.
    OncePerCall,
    /// Once per column, as `numpy.nanmedian` and `numpy.nanpercentile`.
    PerColumn,
}

/// Applies a reduction to the non-NaN values of each column, as the NaN
/// functions of NumPy along `axis=0`. Columns with only NaN values give NaN
/// with the warning of NumPy.
pub(crate) fn nan_reduce_columns<F: Float>(
    x: ArrayView2<'_, F>,
    warning: AllNanWarning,
    reduce: impl Fn(&[f64]) -> f64,
) -> Array1<f64> {
    let mut all_nan = 0;
    let values = x
        .columns()
        .into_iter()
        .map(|column| {
            let present: Vec<f64> = column
                .iter()
                .map(|v| v.as_f64())
                .filter(|v| !v.is_nan())
                .collect();
            if present.is_empty() {
                all_nan += 1;
                f64::NAN
            } else {
                reduce(&present)
            }
        })
        .collect();
    let warnings = match warning {
        AllNanWarning::OncePerCall => all_nan.min(1),
        AllNanWarning::PerColumn => all_nan,
    };
    for _ in 0..warnings {
        warn_all_nan();
    }
    values
}

/// Folds the non-NaN values of each column from `init`, over its values in
/// row order, with the rows read one after the other. Also tells, for each
/// column, whether it had a non-NaN value.
///
/// `step` is given NaN values too, and must then return the accumulator
/// unchanged, as `f64::min` and `f64::max` do: the loop has no branch and
/// can be vectorized.
pub(crate) fn fold_present_columns<F: Float, A: Copy>(
    x: ArrayView2<'_, F>,
    init: A,
    step: impl Fn(A, f64) -> A,
) -> (Vec<A>, Vec<bool>) {
    let n_features = x.ncols();
    let mut values = vec![init; n_features];
    let mut present = vec![false; n_features];
    let mut visit = |row: &[F]| {
        let (values, present) = (&mut values[..n_features], &mut present[..n_features]);
        for (j, v) in row[..n_features].iter().enumerate() {
            let v = v.as_f64();
            values[j] = step(values[j], v);
            present[j] |= !v.is_nan();
        }
    };
    match x.as_slice() {
        Some(data) if n_features > 0 => data.chunks_exact(n_features).for_each(&mut visit),
        _ => {
            for row in x.rows() {
                visit(&row.to_vec());
            }
        }
    }
    (values, present)
}

/// `numpy.nanmin` and `numpy.nanmax` along `axis=0` in one pass, without
/// the warnings: the smallest and largest non-NaN value of each column,
/// infinite for a column of NaN values, and whether each column had a
/// non-NaN value. The minimum and maximum of a set of values do not depend
/// on the order in which they are read.
pub(crate) fn min_max_columns<F: Float>(x: ArrayView2<'_, F>) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let n = x.ncols();
    let mut low = vec![f64::INFINITY; n];
    let mut high = vec![f64::NEG_INFINITY; n];
    let mut nan = vec![true; n];
    let mut visit = |row: &[F]| {
        let (low, high, nan) = (&mut low[..n], &mut high[..n], &mut nan[..n]);
        for (j, v) in row[..n].iter().enumerate() {
            let v = v.as_f64();
            low[j] = low[j].min(v);
            high[j] = high[j].max(v);
            nan[j] &= v.is_nan();
        }
    };
    match x.as_slice() {
        Some(data) if n > 0 => data.chunks_exact(n).for_each(&mut visit),
        _ => {
            for row in x.rows() {
                visit(&row.to_vec());
            }
        }
    }
    let present = nan.iter().map(|all_nan| !all_nan).collect();
    (low, high, present)
}

/// Folds the non-NaN values of each column, as `numpy.nanmax` and similar
/// reductions along `axis=0`, with [`fold_present_columns`] and the same
/// requirement on `step`. Columns with
/// only NaN values give NaN with the warning of NumPy, as
/// [`nan_reduce_columns`].
pub(crate) fn nan_fold_columns<F: Float>(
    x: ArrayView2<'_, F>,
    warning: AllNanWarning,
    init: f64,
    step: impl Fn(f64, f64) -> f64,
) -> Array1<f64> {
    let (mut values, present) = fold_present_columns(x, init, step);
    let mut all_nan = 0;
    for (value, seen) in values.iter_mut().zip(&present) {
        if !seen {
            all_nan += 1;
            *value = f64::NAN;
        }
    }
    let warnings = match warning {
        AllNanWarning::OncePerCall => all_nan.min(1),
        AllNanWarning::PerColumn => all_nan,
    };
    for _ in 0..warnings {
        warn_all_nan();
    }
    Array1::from(values)
}

/// The warning of the NaN functions of NumPy for a slice of NaN values.
pub(crate) fn warn_all_nan() {
    warn(Warning::Runtime {
        message: "All-NaN slice encountered".to_owned(),
    });
}

/// `numpy.clip`: NaN values stay NaN.
pub(crate) fn clip<F: Float>(x: &mut Array2<F>, low: f64, high: f64) {
    let (low, high) = (F::from_f64(low), F::from_f64(high));
    x.mapv_inplace(|v| {
        if v.is_nan() {
            v
        } else if v < low {
            low
        } else if v > high {
            high
        } else {
            v
        }
    });
}

/// `numpy.minimum` and `numpy.maximum` combine two arrays and propagate NaN.
pub(crate) fn combine_nan_propagating(
    previous: &Array1<f64>,
    current: &Array1<f64>,
    pick: impl Fn(f64, f64) -> f64,
) -> Array1<f64> {
    previous
        .iter()
        .zip(current)
        .map(|(a, b)| {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                pick(*a, *b)
            }
        })
        .collect()
}

/// A pair of numbers given as a tuple, as `feature_range` and
/// `quantile_range`. scikit-learn only checks that the value is a tuple and
/// reads its first two items; ferrikit requires exactly two numbers.
pub(crate) fn parse_range(value: &ParamValue, estimator: &str, name: &str) -> Result<(f64, f64)> {
    let ParamValue::Tuple(items) = value else {
        return Err(value.type_error(estimator, name, "an instance of 'tuple'"));
    };
    let number = |item: &ParamValue| match item {
        ParamValue::Float(v) => Some(*v),
        ParamValue::Int(v) => Some(*v as f64),
        _ => None,
    };
    match items.as_slice() {
        [low, high] => match (number(low), number(high)) {
            (Some(low), Some(high)) => Ok((low, high)),
            _ => Err(Error::unsupported(format!(
                "{estimator}({name}={value}) with items that are not numbers"
            ))),
        },
        _ => Err(Error::unsupported(format!(
            "{estimator}({name}={value}) with other than two items"
        ))),
    }
}

/// The tuple of a range, as scikit-learn prints it.
pub(crate) fn range_param((low, high): (f64, f64)) -> ParamValue {
    ParamValue::Tuple(vec![ParamValue::Float(low), ParamValue::Float(high)])
}

/// `str` of a range tuple, as in scikit-learn error messages.
pub(crate) fn format_range(range: (f64, f64)) -> String {
    range_param(range).to_string()
}

/// The per-feature attribute `name` of a model file: `None` when `present`
/// is false, which the file must then hold as `null`, and an array of
/// shape `(n_features,)` otherwise.
pub(crate) fn model_vector(
    file: &ferrikit_core::model_file::ModelFile,
    name: &str,
    n_features: usize,
    present: bool,
) -> ferrikit_core::Result<Option<Array1<f64>>> {
    let invalid = |message: String| {
        ferrikit_core::Error::invalid_input(format!("Invalid model file: {message}"))
    };
    if file.is_none(name)? {
        if present {
            return Err(invalid(format!("`{name}` must not be None.")));
        }
        return Ok(None);
    }
    if !present {
        return Err(invalid(format!("`{name}` must be None.")));
    }
    let (values, _) = file.float_array(name)?;
    if values.shape() != [n_features] {
        return Err(invalid(format!(
            "`{name}` must have the shape ({n_features},)."
        )));
    }
    Ok(Some(values.into_dimensionality().expect("one dimension")))
}

/// The attribute `name` of a model file that is always present, such as
/// `scale_`.
pub(crate) fn model_required_vector(
    file: &ferrikit_core::model_file::ModelFile,
    name: &str,
    n_features: usize,
) -> ferrikit_core::Result<Array1<f64>> {
    Ok(model_vector(file, name, n_features, true)?.expect("present"))
}

/// A vector attribute of a model file, or `None`.
pub(crate) fn vector_attribute(
    values: Option<&ndarray::Array1<f64>>,
) -> ferrikit_core::model_file::Attribute {
    values.map_or(ferrikit_core::model_file::Attribute::None, |v| {
        ferrikit_core::model_file::Attribute::floats(v.clone().into_dyn())
    })
}

/// A count of a model file: an `int` when integral, as scikit-learn counts
/// samples, and a `float` for sums of sample weights.
pub(crate) fn count_attribute(count: f64) -> ferrikit_core::model_file::Attribute {
    if count.fract() == 0.0 && count.abs() < 9.0e15 {
        ferrikit_core::model_file::Attribute::Int(count as i64)
    } else {
        ferrikit_core::model_file::Attribute::Float(count)
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn column_passes_agree_for_any_layout() {
        let x = array![
            [1.0, f64::NAN, -2.0],
            [-3.0, f64::NAN, 5.0],
            [0.5, f64::NAN, f64::NAN]
        ];
        let transposed = x.t().to_owned();
        for view in [x.view(), transposed.t()] {
            let (low, high, present) = min_max_columns(view);
            assert_eq!(low[0], -3.0);
            assert_eq!(high[2], 5.0);
            assert_eq!(present, vec![true, false, true]);
            let max_abs =
                nan_fold_columns(view, AllNanWarning::OncePerCall, 0.0, |m, v| m.max(v.abs()));
            assert_eq!(max_abs[0], 3.0);
            assert!(max_abs[1].is_nan());
        }
        let mut y = x.clone();
        let mut z = transposed.t().to_owned();
        let factors = array![2.0, 1.0, -1.0];
        apply_per_feature(&mut y, &factors, |v, f| v * f).unwrap();
        apply_per_feature(&mut z, &factors, |v, f| v * f).unwrap();
        assert_eq!(y[[1, 0]], -6.0);
        assert_eq!(y[[1, 2]], -5.0);
        assert!(
            y.iter()
                .zip(&z)
                .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
        );
    }

    #[test]
    fn near_zero_scales_use_the_precision_of_the_dtype() {
        let mut scale = array![1e-15, 1e-6, 0.0, f64::NAN, 2.0];
        handle_zeros_in_scale::<f64>(&mut scale);
        assert_eq!(
            scale.iter().take(3).copied().collect::<Vec<_>>(),
            vec![1.0, 1e-6, 1.0]
        );
        assert!(scale[3].is_nan());
        let mut scale = array![1e-6];
        handle_zeros_in_scale::<f32>(&mut scale);
        assert_eq!(scale[0], 1.0);
    }

    #[test]
    fn clip_keeps_nan() {
        let mut x = array![[f64::NAN, -2.0, 0.5, 3.0]];
        clip(&mut x, -1.0, 1.0);
        assert!(x[[0, 0]].is_nan());
        assert_eq!(
            x.iter().skip(1).copied().collect::<Vec<_>>(),
            vec![-1.0, 0.5, 1.0]
        );
    }

    #[test]
    fn combination_propagates_nan() {
        let combined = combine_nan_propagating(&array![1.0, f64::NAN], &array![0.0, 3.0], f64::min);
        assert_eq!(combined[0], 0.0);
        assert!(combined[1].is_nan());
    }

    #[test]
    fn all_nan_columns_warn_once() {
        let x = array![[f64::NAN, f64::NAN, 1.0], [f64::NAN, f64::NAN, 3.0]];
        let (values, warnings) = ferrikit_core::capture_warnings(|| {
            nan_reduce_columns(x.view(), AllNanWarning::OncePerCall, |v| v[0])
        });
        assert!(values[0].is_nan() && values[1].is_nan());
        assert_eq!(values[2], 1.0);
        assert_eq!(warnings.len(), 1);
        let (_, warnings) = ferrikit_core::capture_warnings(|| {
            nan_reduce_columns(x.view(), AllNanWarning::PerColumn, |v| v[0])
        });
        assert_eq!(warnings.len(), 2);
    }
}
