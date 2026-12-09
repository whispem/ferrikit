//! Averages with the behaviour of `numpy.average`.

use ferrikit_core::{Error, Result};

/// Mean of `values`, weighted when `weights` is given, as `numpy.average`.
pub(crate) fn average(values: &[f64], weights: Option<&[f64]>) -> Result<f64> {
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
pub(crate) fn weighted_sum(values: &[f64], weights: &[f64]) -> f64 {
    values.iter().zip(weights).map(|(v, w)| v * w).sum()
}
