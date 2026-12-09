//! Incremental per-feature mean and variance, as
//! `sklearn.utils.extmath._incremental_mean_and_var`.
//!
//! Computations are done in `f64` whatever the input type, as scikit-learn
//! accumulates in the highest available precision. The divisions that NumPy
//! evaluates outside `numpy.errstate` emit its `RuntimeWarning` when they
//! compute 0/0, so that warnings match the reference.

use ferrikit_core::{Float, Warning, warn};
use ndarray::{Array1, ArrayView1, ArrayView2, Zip};

pub(crate) struct Moments {
    pub(crate) mean: Array1<f64>,
    pub(crate) var: Option<Array1<f64>>,
    pub(crate) count: Array1<f64>,
}

/// Divides element-wise and emits NumPy's warning if one quotient is 0/0.
pub(crate) fn divide_warning_on_invalid(
    numerator: &Array1<f64>,
    denominator: &Array1<f64>,
) -> Array1<f64> {
    if Zip::from(numerator)
        .and(denominator)
        .any(|&n, &d| n == 0.0 && d == 0.0)
    {
        warn(Warning::Runtime {
            message: "invalid value encountered in divide".to_owned(),
        });
    }
    numerator / denominator
}

/// Square root element-wise, with NumPy's warning on negative values.
pub(crate) fn sqrt_warning_on_invalid(values: &Array1<f64>) -> Array1<f64> {
    if values.iter().any(|v| *v < 0.0) {
        warn(Warning::Runtime {
            message: "invalid value encountered in sqrt".to_owned(),
        });
    }
    values.mapv(f64::sqrt)
}

/// Updates the mean, variance and sample count of each feature with a new
/// batch. `last_var` is `None` when the variance is not tracked. NaN values
/// are ignored. With `sample_weight`, each sample counts for its weight.
pub(crate) fn incremental_mean_and_var<F: Float>(
    x: ArrayView2<'_, F>,
    last_mean: &Array1<f64>,
    last_var: Option<&Array1<f64>>,
    last_count: &Array1<f64>,
    sample_weight: Option<ArrayView1<'_, F>>,
) -> Moments {
    let n_features = x.ncols();
    let weight = |i: usize| sample_weight.map_or(1.0, |w| w[i].as_f64());
    let value = |i: usize, j: usize| x[[i, j]].as_f64();

    let mut new_sum = Array1::<f64>::zeros(n_features);
    let mut new_count = Array1::<f64>::zeros(n_features);
    for i in 0..x.nrows() {
        for j in 0..n_features {
            let v = value(i, j);
            if !v.is_nan() {
                new_sum[j] += weight(i) * v;
                new_count[j] += weight(i);
            }
        }
    }

    let last_sum = last_mean * last_count;
    let updated_count = last_count + &new_count;
    let updated_mean = divide_warning_on_invalid(&(&last_sum + &new_sum), &updated_count);

    let var = last_var.map(|last_var| {
        let t = divide_warning_on_invalid(&new_sum, &new_count);
        let mut correction = Array1::<f64>::zeros(n_features);
        let mut new_unnormalized = Array1::<f64>::zeros(n_features);
        let x_has_nan = x.iter().any(|v| v.is_nan());
        for i in 0..x.nrows() {
            for j in 0..n_features {
                let v = value(i, j);
                let temp = v - t[j];
                if sample_weight.is_some() {
                    // Weighted sums use numpy.where(isnan(X), 0, temp): a NaN
                    // temp from a NaN mean still propagates.
                    let (masked, squared) = if v.is_nan() {
                        (0.0, 0.0)
                    } else {
                        (temp, temp * temp)
                    };
                    correction[j] += weight(i) * masked;
                    new_unnormalized[j] += weight(i) * squared;
                } else if !(x_has_nan && temp.is_nan()) {
                    // numpy.nansum is used only when X contains NaN.
                    correction[j] += temp;
                    new_unnormalized[j] += temp * temp;
                }
            }
        }
        new_unnormalized =
            new_unnormalized - divide_warning_on_invalid(&correction.mapv(|c| c * c), &new_count);

        let last_unnormalized = last_var * last_count;
        let mut updated_unnormalized = Array1::<f64>::zeros(n_features);
        for j in 0..n_features {
            updated_unnormalized[j] = if last_count[j] == 0.0 {
                new_unnormalized[j]
            } else {
                let last_over_new = last_count[j] / new_count[j];
                let gap = last_sum[j] / last_over_new - new_sum[j];
                last_unnormalized[j]
                    + new_unnormalized[j]
                    + last_over_new / updated_count[j] * gap * gap
            };
        }
        divide_warning_on_invalid(&updated_unnormalized, &updated_count)
    });

    Moments {
        mean: updated_mean,
        var,
        count: updated_count,
    }
}

#[cfg(test)]
mod tests {
    use ferrikit_core::capture_warnings;
    use ndarray::{Axis, Slice, array};

    use super::*;

    #[test]
    fn two_batches_match_one_batch() {
        let all = array![[1.0, 2.0], [3.0, 5.0], [6.0, 7.0], [10.0, -1.0]];
        let zeros = Array1::zeros(2);
        let whole = incremental_mean_and_var(all.view(), &zeros, Some(&zeros), &zeros, None);
        let first = incremental_mean_and_var(
            all.slice_axis(Axis(0), Slice::from(..2)),
            &zeros,
            Some(&zeros),
            &zeros,
            None,
        );
        let second = incremental_mean_and_var(
            all.slice_axis(Axis(0), Slice::from(2..)),
            &first.mean,
            first.var.as_ref(),
            &first.count,
            None,
        );
        for (a, b) in whole.mean.iter().zip(&second.mean) {
            assert!((a - b).abs() < 1e-12);
        }
        let (whole_var, second_var) = (whole.var.unwrap(), second.var.unwrap());
        for (a, b) in whole_var.iter().zip(&second_var) {
            assert!((a - b).abs() < 1e-12);
        }
        assert_eq!(second.count, array![4.0, 4.0]);
    }

    #[test]
    fn zero_over_zero_warns_once_per_operation() {
        let numerator = array![0.0, 1.0, 0.0];
        let denominator = array![0.0, 2.0, 0.0];
        let (quotient, warnings) =
            capture_warnings(|| divide_warning_on_invalid(&numerator, &denominator));
        assert!(quotient[0].is_nan());
        assert_eq!(quotient[1], 0.5);
        assert_eq!(warnings.len(), 1);
    }
}
