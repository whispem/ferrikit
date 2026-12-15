//! Pointwise losses, as `sklearn._loss.loss`.

use ferrikit_core::{Error, Float, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use ferrikit_numeric::reduce::pairwise_sum;

/// `log(1 + exp(x))` as `log1pexp` of `sklearn/_loss/_loss.pyx.tp`.
fn log1pexp(x: f64) -> f64 {
    if x <= -37.0 {
        x.exp()
    } else if x <= -2.0 {
        x.exp().ln_1p()
    } else if x <= 18.0 {
        (1.0 + x.exp()).ln()
    } else if x <= 33.3 {
        x + (-x).exp()
    } else {
        x
    }
}

/// `closs_half_binomial`.
fn closs_half_binomial(y_true: f64, raw_prediction: f64) -> f64 {
    log1pexp(raw_prediction) - y_true * raw_prediction
}

/// `closs_grad_half_binomial`: loss and gradient.
fn closs_grad_half_binomial(y_true: f64, raw_prediction: f64) -> (f64, f64) {
    if raw_prediction <= -37.0 {
        let temp = raw_prediction.exp();
        (temp - y_true * raw_prediction, temp - y_true)
    } else if raw_prediction <= -2.0 {
        let temp = raw_prediction.exp();
        (
            temp.ln_1p() - y_true * raw_prediction,
            ((1.0 - y_true) * temp - y_true) / (1.0 + temp),
        )
    } else if raw_prediction <= 18.0 {
        let temp = (-raw_prediction).exp();
        (
            temp.ln_1p() + (1.0 - y_true) * raw_prediction,
            ((1.0 - y_true) - y_true * temp) / (1.0 + temp),
        )
    } else {
        let temp = (-raw_prediction).exp();
        (
            temp + (1.0 - y_true) * raw_prediction,
            ((1.0 - y_true) - y_true * temp) / (1.0 + temp),
        )
    }
}

fn check_length(name: &str, length: usize, n_samples: usize) -> Result<()> {
    if length == n_samples {
        Ok(())
    } else {
        Err(Error::invalid_input(format!(
            "{name} has {length} values, expected {n_samples}."
        )))
    }
}

fn check_sample_weight<F: Float>(
    sample_weight: Option<ArrayView1<'_, F>>,
    n_samples: usize,
) -> Result<()> {
    match sample_weight {
        Some(weights) => check_length("sample_weight", weights.len(), n_samples),
        None => Ok(()),
    }
}

/// Half binomial deviance with the logit link, as
/// `sklearn._loss.loss.HalfBinomialLoss`: for a target `y` in `[0, 1]` and
/// a raw prediction `r`, `log(1 + exp(r)) - y * r`.
///
/// Values are computed in `f64` and stored in the type of the inputs, as
/// the Cython code of scikit-learn does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HalfBinomialLoss;

impl HalfBinomialLoss {
    /// Pointwise losses, multiplied by the sample weights when given.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when the lengths differ.
    pub fn loss<F: Float>(
        &self,
        y_true: ArrayView1<'_, F>,
        raw_prediction: ArrayView1<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
    ) -> Result<Array1<F>> {
        let n_samples = y_true.len();
        check_length("raw_prediction", raw_prediction.len(), n_samples)?;
        check_sample_weight(sample_weight, n_samples)?;
        Ok(Array1::from_shape_fn(n_samples, |i| {
            let loss = closs_half_binomial(y_true[i].as_f64(), raw_prediction[i].as_f64());
            match sample_weight {
                Some(weights) => F::from_f64(weights[i].as_f64() * loss),
                None => F::from_f64(loss),
            }
        }))
    }

    /// Pointwise losses and gradients with respect to the raw prediction,
    /// multiplied by the sample weights when given.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when the lengths differ.
    pub fn loss_gradient<F: Float>(
        &self,
        y_true: ArrayView1<'_, F>,
        raw_prediction: ArrayView1<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
    ) -> Result<(Array1<F>, Array1<F>)> {
        let n_samples = y_true.len();
        check_length("raw_prediction", raw_prediction.len(), n_samples)?;
        check_sample_weight(sample_weight, n_samples)?;
        let mut loss = Array1::zeros(n_samples);
        let mut gradient = Array1::zeros(n_samples);
        for i in 0..n_samples {
            let (value, slope) =
                closs_grad_half_binomial(y_true[i].as_f64(), raw_prediction[i].as_f64());
            let weight = sample_weight.map_or(1.0, |weights| weights[i].as_f64());
            if sample_weight.is_some() {
                loss[i] = F::from_f64(weight * value);
                gradient[i] = F::from_f64(weight * slope);
            } else {
                loss[i] = F::from_f64(value);
                gradient[i] = F::from_f64(slope);
            }
        }
        Ok((loss, gradient))
    }

    /// Probabilities of the classes 0 and 1, as `predict_proba`: the
    /// second column is `expit(r)` and the first is one minus it.
    pub fn predict_proba<F: Float>(&self, raw_prediction: ArrayView1<'_, F>) -> Array2<F> {
        let mut proba = Array2::zeros((raw_prediction.len(), 2));
        for (i, &raw) in raw_prediction.iter().enumerate() {
            // scipy.special.expit: 1 / (1 + exp(-x)) in the input precision.
            let positive = F::one() / (F::one() + (-raw).exp());
            proba[[i, 1]] = positive;
            proba[[i, 0]] = F::one() - positive;
        }
        proba
    }
}

/// Half multinomial deviance with the softmax link, as
/// `sklearn._loss.loss.HalfMultinomialLoss`: for a class index `y` and raw
/// predictions `r`, `logsumexp(r) - r[y]`.
///
/// The arithmetic follows the Cython code: the exponentials, their sum and
/// the probabilities are stored in the type of the inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfMultinomialLoss {
    /// Number of classes.
    pub n_classes: usize,
}

impl HalfMultinomialLoss {
    /// Loss for `n_classes` classes.
    pub fn new(n_classes: usize) -> Self {
        Self { n_classes }
    }

    fn check<F: Float>(
        &self,
        y_true: ArrayView1<'_, F>,
        raw_prediction: ArrayView2<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
    ) -> Result<()> {
        let n_samples = y_true.len();
        check_length("raw_prediction", raw_prediction.nrows(), n_samples)?;
        if raw_prediction.ncols() != self.n_classes {
            return Err(Error::invalid_input(format!(
                "raw_prediction has {} columns, expected {}.",
                raw_prediction.ncols(),
                self.n_classes
            )));
        }
        check_sample_weight(sample_weight, n_samples)?;
        for &value in y_true {
            let value = value.as_f64();
            if !(value >= 0.0 && value < self.n_classes as f64 && value.fract() == 0.0) {
                return Err(Error::invalid_input(format!(
                    "y_true values must be class indices in [0, {}), got {value}.",
                    self.n_classes
                )));
            }
        }
        Ok(())
    }

    /// `sum_exp_minus_max`: writes `exp(r_k - max(r))` to `p` and returns
    /// the maximum and the sum of the exponentials, rounded to `F`.
    fn sum_exp_minus_max<F: Float>(row: ArrayView1<'_, F>, p: &mut [F]) -> (F, F) {
        let mut max_value = row[0].as_f64();
        for k in 1..row.len() {
            if max_value < row[k].as_f64() {
                max_value = row[k].as_f64();
            }
        }
        // The maximum is kept in f64, so the differences are taken in f64.
        let mut sum_exps = 0.0;
        for (k, value) in p.iter_mut().enumerate() {
            *value = F::from_f64((row[k].as_f64() - max_value).exp());
            sum_exps += value.as_f64();
        }
        (F::from_f64(max_value), F::from_f64(sum_exps))
    }

    /// Pointwise losses, multiplied by the sample weights when given.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when the shapes differ or a target is
    /// not a class index.
    pub fn loss<F: Float>(
        &self,
        y_true: ArrayView1<'_, F>,
        raw_prediction: ArrayView2<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
    ) -> Result<Array1<F>> {
        self.check(y_true, raw_prediction, sample_weight)?;
        let mut p = vec![F::zero(); self.n_classes];
        Ok(Array1::from_shape_fn(y_true.len(), |i| {
            let (max_value, sum_exps) = Self::sum_exp_minus_max(raw_prediction.row(i), &mut p);
            let mut loss = F::from_f64(sum_exps.as_f64().ln() + max_value.as_f64());
            let k = y_true[i].as_f64() as usize;
            loss = loss - raw_prediction[[i, k]];
            if let Some(weights) = sample_weight {
                loss = loss * weights[i];
            }
            loss
        }))
    }

    /// Pointwise losses and gradients with respect to the raw predictions,
    /// `softmax(r) - onehot(y)`, multiplied by the sample weights when given.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when the shapes differ or a target is
    /// not a class index.
    pub fn loss_gradient<F: Float>(
        &self,
        y_true: ArrayView1<'_, F>,
        raw_prediction: ArrayView2<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
    ) -> Result<(Array1<F>, Array2<F>)> {
        self.check(y_true, raw_prediction, sample_weight)?;
        let n_samples = y_true.len();
        let mut loss = Array1::zeros(n_samples);
        let mut gradient = Array2::zeros((n_samples, self.n_classes));
        let mut p = vec![F::zero(); self.n_classes];
        for i in 0..n_samples {
            let (max_value, sum_exps) = Self::sum_exp_minus_max(raw_prediction.row(i), &mut p);
            let mut value = F::from_f64(sum_exps.as_f64().ln() + max_value.as_f64());
            let target = y_true[i].as_f64();
            for k in 0..self.n_classes {
                let indicator = if target == k as f64 {
                    F::one()
                } else {
                    F::zero()
                };
                if target == k as f64 {
                    value = value - raw_prediction[[i, k]];
                }
                p[k] = p[k] / sum_exps;
                gradient[[i, k]] = match sample_weight {
                    Some(weights) => (p[k] - indicator) * weights[i],
                    None => p[k] - indicator,
                };
            }
            if let Some(weights) = sample_weight {
                value = value * weights[i];
            }
            loss[i] = value;
        }
        Ok((loss, gradient))
    }

    /// Class probabilities `softmax(r)`, as `predict_proba`.
    pub fn predict_proba<F: Float>(&self, raw_prediction: ArrayView2<'_, F>) -> Array2<F> {
        // sklearn.utils.extmath.softmax: subtract the row maximum,
        // exponentiate and divide by the row sum.
        let mut proba = raw_prediction.to_owned();
        for mut row in proba.axis_iter_mut(Axis(0)) {
            let max_value = row
                .iter()
                .fold(F::neg_infinity(), |m, &v| if v > m { v } else { m });
            row.mapv_inplace(|v| (v - max_value).exp());
            let sum = pairwise_sum(row.as_slice().expect("contiguous row"));
            row.mapv_inplace(|v| v / sum);
        }
        proba
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn binomial_branches_agree_with_the_definition() {
        for raw in [-40.0, -10.0, -1.0, 0.5, 10.0, 25.0, 40.0] {
            for y in [0.0, 0.3, 1.0] {
                let (loss, gradient) = closs_grad_half_binomial(y, raw);
                let expected = (1.0 + f64::exp(raw)).ln() - y * raw;
                assert!((loss - expected).abs() <= 1e-12 * expected.abs().max(1.0));
                let expected = 1.0 / (1.0 + f64::exp(-raw)) - y;
                assert!((gradient - expected).abs() <= 1e-12);
                assert!((closs_half_binomial(y, raw) - loss).abs() <= 1e-12 * loss.abs().max(1.0));
            }
        }
    }

    #[test]
    fn multinomial_gradient_sums_to_zero() {
        let loss = HalfMultinomialLoss::new(3);
        let y = array![0.0_f64, 2.0];
        let raw = array![[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]];
        let (_, gradient) = loss.loss_gradient(y.view(), raw.view(), None).unwrap();
        for row in gradient.rows() {
            assert!(row.sum().abs() < 1e-15_f64);
        }
        assert!(
            loss.loss(array![3.0].view(), array![[0.0, 0.0, 0.0]].view(), None)
                .is_err()
        );
    }
}
