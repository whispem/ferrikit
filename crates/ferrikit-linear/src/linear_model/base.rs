//! Shared parts of the linear models, as `sklearn.linear_model._base`.

use ferrikit_core::model_file::ModelFile;
use ferrikit_core::validation::{CheckOptions, check_array, check_n_features};
use ferrikit_core::{Error, Float, Result, Warning, warn};
use ferrikit_numeric::stats::average;
use ndarray::{Array1, Array2, ArrayD, ArrayView2, ArrayViewD, Axis, IxDyn};

/// Features and targets after `_preprocess_data`, in f64.
pub(crate) struct Preprocessed {
    /// Features, centered when an intercept is fitted.
    pub x: Array2<f64>,
    /// Targets as a `(n_samples, n_targets)` matrix, centered when an
    /// intercept is fitted.
    pub y: Array2<f64>,
    /// Weighted means of the features and targets, when an intercept is
    /// fitted.
    pub offsets: Option<(Array1<f64>, Array1<f64>)>,
}

/// `_preprocess_data` for dense input: converts to f64 and, with
/// `fit_intercept`, centers the features and targets on their weighted
/// means.
pub(crate) fn preprocess<F: Float, T: Float>(
    x: ArrayView2<'_, F>,
    y: ArrayViewD<'_, T>,
    fit_intercept: bool,
    sample_weight: Option<&Array1<f64>>,
) -> Result<Preprocessed> {
    let n_samples = x.nrows();
    let mut x = x.mapv(Float::as_f64);
    let mut y: Array2<f64> = if y.ndim() == 1 {
        y.mapv(Float::as_f64)
            .into_shape_with_order((n_samples, 1))
            .expect("one column")
    } else {
        y.mapv(Float::as_f64)
            .into_dimensionality()
            .expect("two-dimensional target")
    };
    let offsets = if fit_intercept {
        let weights = sample_weight.map(|w| w.as_slice().expect("owned weights"));
        let x_offset = column_averages(&x, weights)?;
        let y_offset = column_averages(&y, weights)?;
        x -= &x_offset;
        y -= &y_offset;
        Some((x_offset, y_offset))
    } else {
        None
    };
    Ok(Preprocessed { x, y, offsets })
}

/// Weighted mean of each column, as `numpy.average(a, axis=0, weights=w)`.
fn column_averages(a: &Array2<f64>, weights: Option<&[f64]>) -> Result<Array1<f64>> {
    a.columns()
        .into_iter()
        .map(|column| average(&column.to_vec(), weights))
        .collect::<Result<Vec<f64>>>()
        .map(Array1::from)
}

/// `_rescale_data`: multiplies each sample by the square root of its weight.
/// Negative weights give NaN with the warning of `numpy.sqrt`.
pub(crate) fn rescale(x: &mut Array2<f64>, y: &mut Array2<f64>, sample_weight: &Array1<f64>) {
    if sample_weight.iter().any(|w| *w < 0.0) {
        warn(Warning::Runtime {
            message: "invalid value encountered in sqrt".to_owned(),
        });
    }
    let sqrt = sample_weight.mapv(f64::sqrt).insert_axis(Axis(1));
    *x *= &sqrt;
    *y *= &sqrt;
}

/// Fitted coefficients and intercept of a linear model.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LinearState {
    pub n_features_in: usize,
    /// Number of dimensions of the training target, 1 or 2.
    pub y_ndim: usize,
    /// Coefficients, of shape `(n_targets, n_features)`.
    pub coef: Array2<f64>,
    /// Intercept of each target, `None` without `fit_intercept`.
    pub intercept: Option<Array1<f64>>,
    /// Whether `coef_` is one-dimensional for a single target even when the
    /// target is a column, as `Ridge` does.
    pub ravel_single_target: bool,
}

impl LinearState {
    /// `_set_intercept`: `y_offset - X_offset @ coef_.T`.
    pub fn new(
        n_features_in: usize,
        y_ndim: usize,
        coef: Array2<f64>,
        offsets: Option<(Array1<f64>, Array1<f64>)>,
        ravel_single_target: bool,
    ) -> Self {
        let intercept = offsets.map(|(x_offset, y_offset)| y_offset - coef.dot(&x_offset));
        Self {
            n_features_in,
            y_ndim,
            coef,
            intercept,
            ravel_single_target,
        }
    }

    /// The state described by `coef_`, `intercept_` and `n_features_in_` of
    /// a model file. The dimension of the training target is read from the
    /// shapes: `coef_` is two-dimensional for a two-dimensional target,
    /// except for a single target with `ravel_single_target`, where
    /// `intercept_` has one value instead of being a scalar. Without
    /// `fit_intercept`, `intercept_` must be zero and the target is taken as
    /// one-dimensional when nothing tells, which predicts the same.
    pub fn from_model_file(
        file: &ModelFile,
        fit_intercept: bool,
        ravel_single_target: bool,
    ) -> Result<Self> {
        let invalid =
            |message: String| Error::invalid_input(format!("Invalid model file: {message}"));
        let n_features_in = file.usize("n_features_in_")?;
        let (coef, _) = file.float_array("coef_")?;
        let intercept = file.numeric("intercept_")?;
        let shape = coef.shape().to_vec();
        let (coef, mut y_ndim) = match shape.as_slice() {
            [n] if *n == n_features_in => {
                (coef.into_shape_with_order((1, *n)).expect("one row"), 1)
            }
            [k, n] if *n == n_features_in && (*k >= 2 || (*k == 1 && !ravel_single_target)) => {
                (coef.into_dimensionality().expect("two dimensions"), 2)
            }
            _ => {
                return Err(invalid(format!(
                    "`coef_` has the shape {shape:?}, which does not match {n_features_in} \
                     features."
                )));
            }
        };
        let n_targets = coef.nrows();
        let intercept = if !fit_intercept {
            if intercept.shape() != [] as [usize; 0] || intercept[[]] != 0.0 {
                return Err(invalid(
                    "`intercept_` must be 0.0 without fit_intercept.".to_owned(),
                ));
            }
            None
        } else {
            match intercept.shape() {
                [] if y_ndim == 1 => Some(Array1::from_elem(1, intercept[[]])),
                [k] if *k == n_targets && (y_ndim == 2 || ravel_single_target) => {
                    y_ndim = 2;
                    Some(intercept.into_dimensionality().expect("one dimension"))
                }
                _ => {
                    return Err(invalid(format!(
                        "`intercept_` has the shape {:?}, which does not match `coef_`.",
                        intercept.shape()
                    )));
                }
            }
        };
        Ok(Self {
            n_features_in,
            y_ndim,
            coef,
            intercept,
            ravel_single_target,
        })
    }

    /// `coef_` and `intercept_` as attributes of a model file.
    pub fn model_attributes(&self) -> Vec<(&'static str, ferrikit_core::model_file::Attribute)> {
        use ferrikit_core::model_file::Attribute;
        let intercept = self.intercept();
        let intercept = if intercept.ndim() == 0 {
            Attribute::Float(intercept[[]])
        } else {
            Attribute::floats(intercept)
        };
        vec![
            ("coef_", Attribute::floats(self.coef())),
            ("intercept_", intercept),
        ]
    }

    fn coef_is_1d(&self) -> bool {
        self.y_ndim == 1 || (self.ravel_single_target && self.coef.nrows() == 1)
    }

    /// `coef_`.
    pub fn coef(&self) -> ArrayD<f64> {
        if self.coef_is_1d() {
            self.coef.row(0).to_owned().into_dyn()
        } else {
            self.coef.clone().into_dyn()
        }
    }

    /// `intercept_`: zero without `fit_intercept`, a scalar for a
    /// one-dimensional target, one value per target otherwise.
    pub fn intercept(&self) -> ArrayD<f64> {
        match &self.intercept {
            None => ArrayD::zeros(IxDyn(&[])),
            Some(intercept) if self.y_ndim == 1 => ArrayD::from_elem(IxDyn(&[]), intercept[0]),
            Some(intercept) => intercept.clone().into_dyn(),
        }
    }

    /// `X @ coef_.T + intercept_`, one-dimensional when `coef_` is.
    pub fn predict<F: Float, T: Float>(
        &self,
        estimator: &str,
        x: ArrayView2<'_, F>,
    ) -> Result<ArrayD<T>> {
        check_array(x, &CheckOptions::for_estimator(estimator))?;
        check_n_features(estimator, self.n_features_in, x.ncols())?;
        let mut prediction = x.mapv(Float::as_f64).dot(&self.coef.t());
        if let Some(intercept) = &self.intercept {
            prediction += intercept;
        }
        let prediction = prediction.mapv(T::from_f64);
        Ok(if self.coef_is_1d() {
            prediction.column(0).to_owned().into_dyn()
        } else {
            prediction.into_dyn()
        })
    }
}

/// Error of scikit-learn for an attribute that a fit did not set.
pub(crate) fn missing_attribute(estimator: &str, attribute: &str) -> Error {
    Error::attribute(format!(
        "'{estimator}' object has no attribute '{attribute}'"
    ))
}
