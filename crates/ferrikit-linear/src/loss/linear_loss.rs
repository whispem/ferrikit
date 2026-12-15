//! Losses of linear models, as `sklearn.linear_model._linear_loss`.

use ferrikit_core::{Error, Float, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use ferrikit_numeric::reduce::pairwise_sum;

use super::{HalfBinomialLoss, HalfMultinomialLoss};

/// Pointwise loss of a [`LinearModelLoss`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaseLoss {
    /// Binary logistic loss: one coefficient per feature.
    HalfBinomial(HalfBinomialLoss),
    /// Multinomial logistic loss: one coefficient per class and feature.
    HalfMultinomial(HalfMultinomialLoss),
}

impl BaseLoss {
    /// Number of coefficient rows: 1, or the number of classes.
    fn n_rows(&self) -> usize {
        match self {
            Self::HalfBinomial(_) => 1,
            Self::HalfMultinomial(loss) => loss.n_classes,
        }
    }
}

/// Loss of a linear model `raw = X @ w.T + intercept`, averaged over the
/// samples and with an L2 penalty, as
/// `sklearn.linear_model._linear_loss.LinearModelLoss`.
///
/// Coefficients are a flat `f64` slice, as `scipy.optimize.minimize` passes
/// them. For the binomial loss it holds the `n_features` weights and then
/// the intercept when fitted. For the multinomial loss it is the array of
/// shape `(n_classes, n_features + fit_intercept)` raveled in Fortran
/// order, so the coefficient of class `k` and column `j` is at
/// `k + n_classes * j`.
///
/// As in scikit-learn, the weights are cast to the type of `X` before the
/// raw predictions are computed, and the penalty is computed in `f64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearModelLoss {
    /// Pointwise loss.
    pub base_loss: BaseLoss,
    /// Whether the last coefficient column is an intercept.
    pub fit_intercept: bool,
}

/// Weights and intercepts of a coefficient slice, as `weight_intercept`.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightIntercept {
    /// Weights, of shape `(1, n_features)` for the binomial loss and
    /// `(n_classes, n_features)` for the multinomial loss.
    pub weights: Array2<f64>,
    /// One intercept per row of `weights`, zero when not fitted.
    pub intercept: Array1<f64>,
}

impl LinearModelLoss {
    /// Loss for `base_loss`, with an intercept when `fit_intercept` is true.
    pub fn new(base_loss: BaseLoss, fit_intercept: bool) -> Self {
        Self {
            base_loss,
            fit_intercept,
        }
    }

    fn n_dof(&self, n_features: usize) -> usize {
        n_features + usize::from(self.fit_intercept)
    }

    /// Zero coefficients for `n_features` features, as `init_zero_coef`.
    pub fn init_zero_coef(&self, n_features: usize) -> Vec<f64> {
        vec![0.0; self.base_loss.n_rows() * self.n_dof(n_features)]
    }

    /// Splits `coef` into weights and intercepts, as `weight_intercept`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when `coef` does not have
    /// `n_rows * (n_features + fit_intercept)` values.
    pub fn weight_intercept(&self, coef: &[f64], n_features: usize) -> Result<WeightIntercept> {
        let n_rows = self.base_loss.n_rows();
        let n_dof = self.n_dof(n_features);
        if coef.len() != n_rows * n_dof {
            return Err(Error::invalid_input(format!(
                "coef has {} values, expected {}.",
                coef.len(),
                n_rows * n_dof
            )));
        }
        let weights = Array2::from_shape_fn((n_rows, n_features), |(k, j)| coef[k + n_rows * j]);
        let intercept = Array1::from_shape_fn(n_rows, |k| {
            if self.fit_intercept {
                coef[k + n_rows * n_features]
            } else {
                0.0
            }
        });
        Ok(WeightIntercept { weights, intercept })
    }

    /// Raw predictions `X @ w.T + intercept` in the type of `X`, of shape
    /// `(n_samples, n_rows)`, as `weight_intercept_raw`.
    fn raw_prediction<F: Float>(&self, parts: &WeightIntercept, x: ArrayView2<'_, F>) -> Array2<F> {
        let weights = parts.weights.mapv(F::from_f64);
        let intercept = parts.intercept.mapv(F::from_f64);
        let mut raw = x.dot(&weights.t());
        for mut row in raw.rows_mut() {
            for (value, &b) in row.iter_mut().zip(&intercept) {
                *value = *value + b;
            }
        }
        raw
    }

    fn check<F: Float>(&self, x: ArrayView2<'_, F>, y: ArrayView1<'_, F>) -> Result<()> {
        if y.len() != x.nrows() {
            return Err(Error::invalid_input(format!(
                "y has {} values, expected {}.",
                y.len(),
                x.nrows()
            )));
        }
        Ok(())
    }

    /// `sw_sum`: the number of samples, or the sum of the sample weights.
    fn sample_weight_sum<F: Float>(
        n_samples: usize,
        sample_weight: Option<ArrayView1<'_, F>>,
    ) -> F {
        match sample_weight {
            Some(weights) => pairwise_sum(&weights.to_vec()),
            None => F::from_f64(n_samples as f64),
        }
    }

    /// `l2_penalty`: `0.5 * l2_reg_strength * ||w||^2`.
    fn l2_penalty(weights: &Array2<f64>, l2_reg_strength: f64) -> f64 {
        let norm2: f64 = weights.iter().map(|w| w * w).sum();
        0.5 * l2_reg_strength * norm2
    }

    /// Pointwise losses and gradients of the base loss.
    fn pointwise<F: Float>(
        &self,
        raw: &Array2<F>,
        y: ArrayView1<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
        with_gradient: bool,
    ) -> Result<(Array1<F>, Option<Array2<F>>)> {
        match self.base_loss {
            BaseLoss::HalfBinomial(loss) => {
                let raw = raw.column(0);
                if with_gradient {
                    let (values, gradient) = loss.loss_gradient(y, raw, sample_weight)?;
                    Ok((values, Some(gradient.insert_axis(Axis(1)))))
                } else {
                    Ok((loss.loss(y, raw, sample_weight)?, None))
                }
            }
            BaseLoss::HalfMultinomial(loss) => {
                if with_gradient {
                    let (values, gradient) = loss.loss_gradient(y, raw.view(), sample_weight)?;
                    Ok((values, Some(gradient)))
                } else {
                    Ok((loss.loss(y, raw.view(), sample_weight)?, None))
                }
            }
        }
    }

    /// Mean loss plus the L2 penalty, as `loss`. The penalty is added when
    /// `l2_reg_strength` is positive.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] for inconsistent shapes or targets
    /// that the base loss does not accept.
    pub fn loss<F: Float>(
        &self,
        coef: &[f64],
        x: ArrayView2<'_, F>,
        y: ArrayView1<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
        l2_reg_strength: f64,
    ) -> Result<f64> {
        self.check(x, y)?;
        let parts = self.weight_intercept(coef, x.ncols())?;
        let raw = self.raw_prediction(&parts, x);
        let (values, _) = self.pointwise(&raw, y, sample_weight, false)?;
        let sw_sum = Self::sample_weight_sum(x.nrows(), sample_weight);
        let mut loss = (pairwise_sum(&values.to_vec()) / sw_sum).as_f64();
        if l2_reg_strength > 0.0 {
            loss += Self::l2_penalty(&parts.weights, l2_reg_strength);
        }
        Ok(loss)
    }

    /// Mean loss plus the L2 penalty, and its gradient with respect to
    /// `coef` in the same layout, as `loss_gradient`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] for inconsistent shapes or targets
    /// that the base loss does not accept.
    pub fn loss_gradient<F: Float>(
        &self,
        coef: &[f64],
        x: ArrayView2<'_, F>,
        y: ArrayView1<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
        l2_reg_strength: f64,
    ) -> Result<(f64, Vec<f64>)> {
        self.check(x, y)?;
        let n_features = x.ncols();
        let parts = self.weight_intercept(coef, n_features)?;
        let raw = self.raw_prediction(&parts, x);
        let (values, gradient) = self.pointwise(&raw, y, sample_weight, true)?;
        let mut gradient = gradient.expect("gradient requested");
        let sw_sum = Self::sample_weight_sum(x.nrows(), sample_weight);
        let mut loss = (pairwise_sum(&values.to_vec()) / sw_sum).as_f64();
        loss += Self::l2_penalty(&parts.weights, l2_reg_strength);
        gradient.mapv_inplace(|g| g / sw_sum);

        let n_rows = self.base_loss.n_rows();
        let mut grad = vec![0.0; n_rows * self.n_dof(n_features)];
        // X.T @ grad_pointwise in the type of X, then the penalty in f64.
        let grad_x = gradient.t().dot(&x);
        for k in 0..n_rows {
            for j in 0..n_features {
                grad[k + n_rows * j] =
                    grad_x[[k, j]].as_f64() + l2_reg_strength * parts.weights[[k, j]];
            }
        }
        if self.fit_intercept {
            for k in 0..n_rows {
                let column = gradient.column(k);
                grad[k + n_rows * n_features] = match self.base_loss {
                    // numpy.sum of a contiguous array is pairwise.
                    BaseLoss::HalfBinomial(_) => pairwise_sum(&column.to_vec()),
                    // numpy.sum(axis=0) of a C-ordered array adds row by row.
                    BaseLoss::HalfMultinomial(_) => {
                        column.iter().fold(F::zero(), |sum, &g| sum + g)
                    }
                }
                .as_f64();
            }
        }
        Ok((loss, grad))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn coefficients_are_raveled_in_fortran_order() {
        let loss =
            LinearModelLoss::new(BaseLoss::HalfMultinomial(HalfMultinomialLoss::new(2)), true);
        let parts = loss
            .weight_intercept(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2)
            .unwrap();
        assert_eq!(parts.weights, array![[1.0, 3.0], [2.0, 4.0]]);
        assert_eq!(parts.intercept, array![5.0, 6.0]);
        assert!(loss.weight_intercept(&[0.0; 5], 2).is_err());
        assert_eq!(loss.init_zero_coef(2).len(), 6);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let loss = LinearModelLoss::new(BaseLoss::HalfBinomial(HalfBinomialLoss), true);
        let x = array![[1.0, 2.0], [-1.0, 0.5], [0.3, -2.0]];
        let y = array![1.0, 0.0, 1.0];
        let coef = [0.2, -0.4, 0.1];
        let (value, grad) = loss
            .loss_gradient(&coef, x.view(), y.view(), None, 0.5)
            .unwrap();
        for i in 0..3 {
            let mut shifted = coef;
            shifted[i] += 1e-7;
            let higher = loss.loss(&shifted, x.view(), y.view(), None, 0.5).unwrap();
            assert!(((higher - value) / 1e-7 - grad[i]).abs() < 1e-5);
        }
    }
}
