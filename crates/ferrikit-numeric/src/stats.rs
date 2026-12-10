//! Statistics with the semantics of NumPy and of the statistics helpers of
//! scikit-learn.

use ferrikit_core::{Error, Result};

/// Mean of `values`, weighted when `weights` is given, as `numpy.average`.
pub fn average(values: &[f64], weights: Option<&[f64]>) -> Result<f64> {
    match weights {
        None => Ok(values.iter().sum::<f64>() / values.len() as f64),
        Some(weights) => {
            let scale: f64 = weights.iter().sum();
            if scale == 0.0 {
                return Err(Error::zero_division(
                    "Weights sum to zero, can't be normalized",
                ));
            }
            Ok(weighted_sum(values, weights) / scale)
        }
    }
}

/// Sum of `values` times `weights`, as `numpy.dot`.
pub fn weighted_sum(values: &[f64], weights: &[f64]) -> f64 {
    values.iter().zip(weights).map(|(v, w)| v * w).sum()
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted
}

/// Median of finite values, as `numpy.median`: the middle value, or the
/// mean of the two middle values.
pub fn median(values: &[f64]) -> f64 {
    let sorted = sorted(values);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    }
}

/// Percentile of finite values with linear interpolation, as
/// `numpy.percentile(values, q)` with the default `method="linear"`.
/// `q` is in `[0, 100]`.
pub fn percentile(values: &[f64], q: f64) -> f64 {
    let sorted = sorted(values);
    let n = sorted.len();
    let quantile = q / 100.0;
    let virtual_index = (n - 1) as f64 * quantile;
    if virtual_index >= (n - 1) as f64 {
        return sorted[n - 1];
    }
    let previous = virtual_index.floor();
    let gamma = virtual_index - previous;
    let (a, b) = (sorted[previous as usize], sorted[previous as usize + 1]);
    // NumPy's _lerp computes from the nearer end for numerical stability.
    let difference = b - a;
    if gamma >= 0.5 {
        b - difference * (1.0 - gamma)
    } else {
        a + difference * gamma
    }
}

/// Weighted percentile of finite values, as
/// `sklearn.utils.stats._weighted_percentile` with `average=False`: the
/// smallest value whose cumulative weight reaches `percentile_rank` percent
/// of the total weight. Returns NaN when all weights are zero.
pub fn weighted_percentile(values: &[f64], weights: &[f64], percentile_rank: f64) -> f64 {
    if weights.iter().all(|w| *w == 0.0) {
        return f64::NAN;
    }
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut cdf = Vec::with_capacity(order.len());
    let mut total = 0.0;
    for &i in &order {
        total += weights[i];
        cdf.push(total);
    }
    let mut adjusted = percentile_rank / 100.0 * total;
    if adjusted == 0.0 {
        adjusted = f64::from_bits(1);
    }
    let index = cdf
        .partition_point(|value| *value < adjusted)
        .min(order.len() - 1);
    values[order[index]]
}

/// Weighted percentile with `average=True`, as
/// `sklearn.utils.stats._weighted_percentile`: the "inverted CDF with
/// averaging" definition of Hyndman and Fan, which averages two values when
/// the rank falls exactly on a cumulative weight. Values must be finite.
/// Returns NaN when all weights are zero.
pub fn weighted_percentile_average(values: &[f64], weights: &[f64], percentile_rank: f64) -> f64 {
    if weights.iter().all(|w| *w == 0.0) {
        return f64::NAN;
    }
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut cdf = Vec::with_capacity(n);
    let mut total = 0.0;
    for &i in &order {
        total += weights[i];
        cdf.push(total);
    }
    let mut adjusted = percentile_rank / 100.0 * total;
    if adjusted == 0.0 {
        // Ignore leading zero weights for the 0th percentile.
        adjusted = f64::from_bits(1);
    }
    let max_index = n - 1;
    let index = cdf
        .partition_point(|value| *value < adjusted)
        .min(max_index);
    let fraction_above = cdf[index] - adjusted;
    let mut next = order[(index + 1).min(max_index)];
    if weights[next] == 0.0 {
        // Skip the samples of zero weight that follow.
        let after = cdf.partition_point(|value| *value <= cdf[index]);
        next = order[if after > max_index { index } else { after }];
    }
    let value = values[order[index]];
    if fraction_above > f64::EPSILON {
        value
    } else {
        (value + values[next]) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_odd_and_even_counts() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    #[test]
    fn linear_percentile() {
        let values = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&values, 0.0), 1.0);
        assert_eq!(percentile(&values, 100.0), 4.0);
        assert_eq!(percentile(&values, 50.0), 2.5);
        assert_eq!(percentile(&values, 25.0), 1.75);
    }

    #[test]
    fn weighted_percentile_picks_the_first_value_reaching_the_rank() {
        let values = [1.0, 2.0, 3.0];
        assert_eq!(weighted_percentile(&values, &[1.0, 1.0, 1.0], 50.0), 2.0);
        assert_eq!(weighted_percentile(&values, &[3.0, 1.0, 1.0], 50.0), 1.0);
        assert_eq!(weighted_percentile(&values, &[1.0, 1.0, 1.0], 0.0), 1.0);
        assert!(weighted_percentile(&values, &[0.0, 0.0, 0.0], 50.0).is_nan());
    }

    #[test]
    fn averaged_weighted_percentile_splits_exact_ranks() {
        let values = [1.0, 2.0, 3.0, 4.0];
        // The median rank falls on the cumulative weight of 2: average 2 and 3.
        assert_eq!(weighted_percentile_average(&values, &[1.0; 4], 50.0), 2.5);
        // The rank 3 falls exactly on the first cumulative weight.
        assert_eq!(
            weighted_percentile_average(&values, &[3.0, 1.0, 1.0, 1.0], 50.0),
            1.5
        );
        // A zero weight after the rank is skipped.
        assert_eq!(
            weighted_percentile_average(&values, &[1.0, 1.0, 0.0, 2.0], 50.0),
            3.0
        );
        // Trailing zero weights at the 100th percentile: the value is not
        // averaged with a sample of zero weight.
        assert_eq!(
            weighted_percentile_average(&values, &[1.0, 1.0, 0.0, 0.0], 100.0),
            2.0
        );
        assert!(weighted_percentile_average(&values, &[0.0; 4], 50.0).is_nan());
    }

    #[test]
    fn zero_weights_cannot_be_normalised() {
        assert!(matches!(
            average(&[1.0, 2.0], Some(&[1.0, -1.0])),
            Err(Error::ZeroDivision { .. })
        ));
    }
}
