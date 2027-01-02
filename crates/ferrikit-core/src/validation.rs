//! Input validation, as `sklearn.utils.validation`.
//!
//! Arrays are typed, so the dtype, order, copy and dimension options of
//! scikit-learn are expressed by the argument types. The functions here
//! check values and shapes and return the errors and warnings of
//! scikit-learn 1.9.1 with the same messages. Sparse input is not supported
//! yet.

use ndarray::{Array1, Array2, ArrayView, ArrayView1, ArrayView2, Dimension};

use crate::data::{Float, Label, LabelKind};
use crate::error::{Error, Result};
use crate::estimator::Estimator;
use crate::pyfmt;
use crate::warning::{Warning, warn};

/// Value of the `ensure_all_finite` option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Finiteness {
    /// Reject NaN and infinite values (`True`).
    #[default]
    Required,
    /// Accept NaN and reject infinite values (`"allow-nan"`).
    AllowNan,
    /// Accept every value (`False`).
    NotChecked,
}

/// Options of [`check_array`] and [`check_x_y`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckOptions {
    /// `ensure_all_finite`.
    pub ensure_all_finite: Finiteness,
    /// `ensure_non_negative`. Ignored by [`check_x_y`], as in scikit-learn.
    pub ensure_non_negative: bool,
    /// `ensure_min_samples`.
    pub ensure_min_samples: usize,
    /// `ensure_min_features`.
    pub ensure_min_features: usize,
    /// Name of the estimator, used in messages.
    pub estimator: Option<String>,
    /// `input_name`, used in messages. [`check_x_y`] uses `"X"`.
    pub input_name: String,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            ensure_all_finite: Finiteness::Required,
            ensure_non_negative: false,
            ensure_min_samples: 1,
            ensure_min_features: 1,
            estimator: None,
            input_name: String::new(),
        }
    }
}

impl CheckOptions {
    /// Default options with the name of the estimator set.
    pub fn for_estimator(estimator: &str) -> Self {
        Self {
            estimator: Some(estimator.to_owned()),
            ..Self::default()
        }
    }

    fn context(&self) -> String {
        self.estimator
            .as_deref()
            .map(|name| format!(" by {name}"))
            .unwrap_or_default()
    }
}

const NAN_HELP: &str = " does not accept missing values encoded as NaN natively. \
For supervised learning, you might want to consider \
sklearn.ensemble.HistGradientBoostingClassifier and Regressor which accept missing \
values encoded as NaNs natively. Alternatively, it is possible to preprocess the \
data, for instance by using an imputer transformer in a pipeline or drop samples \
with missing values. See https://scikit-learn.org/stable/modules/impute.html You can \
find a list of all estimators that handle NaN values at the following page: \
https://scikit-learn.org/stable/modules/impute.html#estimators-that-handle-nan-values";

/// Checks that an array has no NaN or infinite values, as
/// `sklearn.utils.assert_all_finite`.
///
/// Arrays of non-float labels always pass.
pub fn assert_all_finite<T: Label, D: Dimension>(
    x: ArrayView<'_, T, D>,
    allow_nan: bool,
    estimator_name: Option<&str>,
    input_name: &str,
) -> Result<()> {
    if T::KIND != LabelKind::Float {
        return Ok(());
    }
    if all_finite(x.view()) {
        return Ok(());
    }
    let mut has_nan = false;
    let mut has_inf = false;
    for value in x.iter().filter_map(Label::float_value) {
        has_nan |= value.is_nan();
        has_inf |= value.is_infinite();
    }
    let has_nan_error = has_nan && !allow_nan;
    if !has_nan_error && !has_inf {
        return Ok(());
    }
    let error_kind = if has_nan_error {
        "NaN".to_owned()
    } else {
        format!("infinity or a value too large for dtype('{}')", T::DTYPE)
    };
    let padded_input_name = if input_name.is_empty() {
        String::new()
    } else {
        format!("{input_name} ")
    };
    let mut message = format!("Input {padded_input_name}contains {error_kind}.");
    if let Some(estimator_name) = estimator_name
        && input_name == "X"
        && has_nan_error
    {
        message.push('\n');
        message.push_str(estimator_name);
        message.push_str(NAN_HELP);
    }
    Err(Error::invalid_input(message))
}

/// Whether every value of a float array is finite: a quick pass before
/// the detailed scan of [`assert_all_finite`]. `v * 0` is zero for a finite
/// value and NaN otherwise, so sums of these products, over eight lanes
/// that the compiler can vectorize, stay zero exactly when every value is
/// finite.
fn all_finite<T: Label, D: Dimension>(x: ArrayView<'_, T, D>) -> bool {
    let zero = |v: &T| v.float_value().map_or(f64::NAN, |v| v * 0.0);
    let Some(values) = x.as_slice_memory_order() else {
        return x.iter().all(|v| zero(v) == 0.0);
    };
    let mut lanes = [0.0_f64; 8];
    let mut blocks = values.chunks_exact(8);
    for block in &mut blocks {
        for (lane, v) in lanes.iter_mut().zip(block) {
            *lane += zero(v);
        }
    }
    lanes.iter().all(|lane| *lane == 0.0) && blocks.remainder().iter().all(|v| zero(v) == 0.0)
}

/// Validates a two-dimensional feature array, as
/// `sklearn.utils.check_array` with dense input.
///
/// Checks are made in the order of scikit-learn: finiteness, number of
/// samples, number of features, non-negativity.
pub fn check_array<F: Float>(x: ArrayView2<'_, F>, options: &CheckOptions) -> Result<()> {
    check_finiteness(x, options)?;
    check_min_samples(x.shape(), options)?;
    check_min_features(x.shape(), options)?;
    if options.ensure_non_negative {
        check_non_negative(x, options)?;
    }
    Ok(())
}

/// Validates an array of one or two dimensions, as
/// `sklearn.utils.check_array` with `ensure_2d=False` and dense input.
///
/// Checks are made in the order of scikit-learn: number of dimensions,
/// finiteness, number of samples, and number of features for
/// two-dimensional input. `ensure_non_negative` is ignored.
pub fn check_array_1d_or_2d<T: Label, D: Dimension>(
    x: ArrayView<'_, T, D>,
    options: &CheckOptions,
) -> Result<()> {
    check_dim_at_most_2(x.ndim(), &options.context())?;
    check_finiteness(x.view(), options)?;
    check_min_samples(x.shape(), options)?;
    check_min_features(x.shape(), options)
}

fn check_finiteness<T: Label, D: Dimension>(
    x: ArrayView<'_, T, D>,
    options: &CheckOptions,
) -> Result<()> {
    match options.ensure_all_finite {
        Finiteness::NotChecked => Ok(()),
        finiteness => assert_all_finite(
            x,
            finiteness == Finiteness::AllowNan,
            options.estimator.as_deref(),
            &options.input_name,
        ),
    }
}

fn check_min_samples(shape: &[usize], options: &CheckOptions) -> Result<()> {
    let n_samples = shape.first().copied().unwrap_or(0);
    if options.ensure_min_samples > 0 && n_samples < options.ensure_min_samples {
        return Err(Error::invalid_input(format!(
            "Found array with {n_samples} sample(s) (shape={}) while a minimum of {} is \
             required{}.",
            pyfmt::format_shape(shape),
            options.ensure_min_samples,
            options.context()
        )));
    }
    Ok(())
}

fn check_min_features(shape: &[usize], options: &CheckOptions) -> Result<()> {
    if options.ensure_min_features > 0
        && let [_, n_features] = shape
        && *n_features < options.ensure_min_features
    {
        return Err(Error::invalid_input(format!(
            "Found array with {n_features} feature(s) (shape={}) while a minimum of {} is \
             required{}.",
            pyfmt::format_shape(shape),
            options.ensure_min_features,
            options.context()
        )));
    }
    Ok(())
}

fn check_non_negative<F: Float>(x: ArrayView2<'_, F>, options: &CheckOptions) -> Result<()> {
    // numpy.min returns NaN when a NaN is present, and NaN < 0 is false, so
    // scikit-learn accepts negative values next to a NaN.
    if x.iter().any(|v| v.is_nan()) || !x.iter().any(|v| *v < F::zero()) {
        return Ok(());
    }
    let mut whom = options.input_name.clone();
    if let Some(estimator) = &options.estimator {
        whom.push_str(&format!(" in {estimator}"));
    }
    Err(Error::invalid_input(format!(
        "Negative values in data passed to {whom}."
    )))
}

fn check_dim_at_most_2(ndim: usize, context: &str) -> Result<()> {
    if ndim >= 3 {
        return Err(Error::invalid_input(format!(
            "Found array with dim {ndim}, while dim <= 2 is required{context}."
        )));
    }
    Ok(())
}

/// Checks that inputs have the same number of samples, as
/// `sklearn.utils.check_consistent_length`. Each value is the number of
/// samples of one input.
pub fn check_consistent_length(n_samples: &[usize]) -> Result<()> {
    if n_samples.windows(2).any(|pair| pair[0] != pair[1]) {
        let list = n_samples
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Error::invalid_input(format!(
            "Found input variables with inconsistent numbers of samples: [{list}]"
        )));
    }
    Ok(())
}

/// Flattens a one-dimensional array or a column vector, as
/// `sklearn.utils.validation.column_or_1d`.
///
/// With `warn_on_column`, a column vector emits the
/// `DataConversionWarning` of scikit-learn.
pub fn column_or_1d<T: Label, D: Dimension>(
    y: ArrayView<'_, T, D>,
    warn_on_column: bool,
) -> Result<Array1<T>> {
    check_dim_at_most_2(y.ndim(), "")?;
    match y.shape() {
        [_] => Ok(y.iter().cloned().collect()),
        [_, 1] => {
            if warn_on_column {
                warn(Warning::DataConversion {
                    message: "A column-vector y was passed when a 1d array was expected. \
                              Please change the shape of y to (n_samples, ), for example \
                              using ravel()."
                        .to_owned(),
                });
            }
            Ok(y.iter().cloned().collect())
        }
        shape => Err(Error::invalid_input(format!(
            "y should be a 1d array, got an array of shape {} instead.",
            pyfmt::format_shape(shape)
        ))),
    }
}

/// Validates features and target, as `sklearn.utils.check_X_y` with dense
/// input.
///
/// `x` is checked with [`check_array`] under the name `"X"`. Without
/// `multi_output`, `y` must be one-dimensional or a column vector and finite.
/// With `multi_output`, `y` may be two-dimensional and is checked as an
/// array named `"y"`.
pub fn check_x_y<F: Float, T: Label, D: Dimension>(
    x: ArrayView2<'_, F>,
    y: ArrayView<'_, T, D>,
    multi_output: bool,
    options: &CheckOptions,
) -> Result<()> {
    let x_options = CheckOptions {
        ensure_non_negative: false,
        input_name: "X".to_owned(),
        ..options.clone()
    };
    check_array(x, &x_options)?;
    if multi_output {
        let y_options = CheckOptions {
            ensure_all_finite: Finiteness::Required,
            ensure_non_negative: false,
            ensure_min_samples: 1,
            ensure_min_features: 1,
            estimator: options.estimator.clone(),
            input_name: "y".to_owned(),
        };
        check_dim_at_most_2(y.ndim(), &y_options.context())?;
        check_finiteness(y.view(), &y_options)?;
        check_min_samples(y.shape(), &y_options)?;
        check_min_features(y.shape(), &y_options)?;
    } else {
        let flat = column_or_1d(y.view(), true)?;
        assert_all_finite(flat.view(), false, options.estimator.as_deref(), "y")?;
    }
    let n_samples_y = y.shape().first().copied().unwrap_or(0);
    check_consistent_length(&[x.nrows(), n_samples_y])
}

/// Bounds included in the valid range of [`check_scalar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IncludeBoundaries {
    /// `"left"`.
    Left,
    /// `"right"`.
    Right,
    /// `"both"`.
    #[default]
    Both,
    /// `"neither"`.
    Neither,
}

/// Numeric scalar checked by [`check_scalar`].
pub trait Scalar: Copy {
    /// Value used for comparisons.
    fn as_f64(self) -> f64;

    /// Python `str` of the value.
    fn python_str(self) -> String;
}

impl Scalar for i64 {
    fn as_f64(self) -> f64 {
        self as f64
    }

    fn python_str(self) -> String {
        self.to_string()
    }
}

impl Scalar for f64 {
    fn as_f64(self) -> f64 {
        self
    }

    fn python_str(self) -> String {
        pyfmt::format_float(self)
    }
}

/// Checks the range of a scalar parameter, as `sklearn.utils.check_scalar`.
///
/// The type check of scikit-learn is done by the argument types. Values are
/// compared as `f64`, so integers beyond 2^53 are compared approximately.
pub fn check_scalar<S: Scalar, B: Scalar>(
    x: S,
    name: &str,
    min_val: Option<B>,
    max_val: Option<B>,
    include_boundaries: IncludeBoundaries,
) -> Result<()> {
    use IncludeBoundaries::{Both, Left, Right};
    if max_val.is_none() && include_boundaries == Right {
        return Err(Error::invalid_input(
            "`include_boundaries`='right' without specifying explicitly `max_val` is \
             inconsistent.",
        ));
    }
    if min_val.is_none() && include_boundaries == Left {
        return Err(Error::invalid_input(
            "`include_boundaries`='left' without specifying explicitly `min_val` is \
             inconsistent.",
        ));
    }
    let value = x.as_f64();
    if let Some(min_val) = min_val {
        let includes_min = matches!(include_boundaries, Left | Both);
        let below = if includes_min {
            value < min_val.as_f64()
        } else {
            value <= min_val.as_f64()
        };
        if below {
            return Err(Error::invalid_input(format!(
                "{name} == {}, must be {} {}.",
                x.python_str(),
                if includes_min { ">=" } else { ">" },
                min_val.python_str()
            )));
        }
    }
    if let Some(max_val) = max_val {
        let includes_max = matches!(include_boundaries, Right | Both);
        let above = if includes_max {
            value > max_val.as_f64()
        } else {
            value >= max_val.as_f64()
        };
        if above {
            return Err(Error::invalid_input(format!(
                "{name} == {}, must be {} {}.",
                x.python_str(),
                if includes_max { "<=" } else { "<" },
                max_val.python_str()
            )));
        }
    }
    Ok(())
}

/// Makes a square matrix symmetric, as
/// `sklearn.utils.validation.check_symmetric` with dense input.
///
/// The matrix is symmetric when it is close to its transpose as
/// `numpy.allclose(array, array.T, atol=tol)` decides. Otherwise the average
/// with the transpose is returned, after a `UserWarning` if `raise_warning`,
/// or an error is returned if `raise_exception`.
pub fn check_symmetric<F: Float>(
    array: ArrayView2<'_, F>,
    tol: F,
    raise_warning: bool,
    raise_exception: bool,
) -> Result<Array2<F>> {
    let (rows, cols) = array.dim();
    if rows != cols {
        return Err(Error::invalid_input(format!(
            "array must be 2-dimensional and square. shape = {}",
            pyfmt::format_shape(array.shape())
        )));
    }
    let transpose = array.t();
    let rtol = F::from_f64(1e-5);
    let symmetric = array.iter().zip(transpose.iter()).all(|(&a, &b)| {
        if a.is_infinite() || b.is_infinite() {
            a == b
        } else {
            (a - b).abs() <= tol + rtol * b.abs()
        }
    });
    if symmetric {
        return Ok(array.to_owned());
    }
    if raise_exception {
        return Err(Error::invalid_input("Array must be symmetric"));
    }
    if raise_warning {
        warn(Warning::User {
            message: "Array is not symmetric, and will be converted to symmetric by \
                      average with its transpose."
                .to_owned(),
        });
    }
    let half = F::from_f64(0.5);
    Ok((&array + &transpose) * half)
}

/// Checks that an estimator is fitted, as
/// `sklearn.utils.validation.check_is_fitted`.
///
/// Estimators whose `requires_fit` tag is `false` always pass. `msg`
/// replaces the default message; `%(name)s` in it is replaced by the
/// estimator name, as in scikit-learn.
pub fn check_is_fitted(estimator: &dyn Estimator, msg: Option<&str>) -> Result<()> {
    if !estimator.tags().requires_fit || estimator.is_fitted() {
        return Ok(());
    }
    Err(match msg {
        None => Error::not_fitted(estimator.estimator_name()),
        Some(msg) => Error::NotFitted {
            message: msg.replace("%(name)s", estimator.estimator_name()),
        },
    })
}

/// Checks that an input has the number of features seen during `fit`, as
/// `_check_n_features` called by `validate_data` with `reset=False`.
pub fn check_n_features(
    estimator_name: &str,
    n_features_in: usize,
    n_features: usize,
) -> Result<()> {
    if n_features != n_features_in {
        return Err(Error::invalid_input(format!(
            "X has {n_features} features, but {estimator_name} is expecting {n_features_in} \
             features as input."
        )));
    }
    Ok(())
}

/// Validates sample weights, as `_check_sample_weight` with the defaults
/// used by estimators: `None` means unit weights, weights must be finite,
/// have one value per sample, and not all be zero.
pub fn check_sample_weight<F: Float>(
    sample_weight: Option<ArrayView1<'_, F>>,
    n_samples: usize,
) -> Result<Array1<F>> {
    check_sample_weight_with(sample_weight, n_samples, &SampleWeightOptions::default())
}

/// Options of [`check_sample_weight_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SampleWeightOptions {
    /// `ensure_non_negative`: reject negative weights.
    pub ensure_non_negative: bool,
}

/// Validates sample weights as [`check_sample_weight`], with the options of
/// `_check_sample_weight`.
pub fn check_sample_weight_with<F: Float>(
    sample_weight: Option<ArrayView1<'_, F>>,
    n_samples: usize,
    options: &SampleWeightOptions,
) -> Result<Array1<F>> {
    let Some(sample_weight) = sample_weight else {
        return Ok(Array1::from_elem(n_samples, F::one()));
    };
    assert_all_finite(sample_weight, false, None, "sample_weight")?;
    if sample_weight.len() != n_samples {
        return Err(Error::invalid_input(format!(
            "sample_weight.shape == {}, expected {}!",
            pyfmt::format_shape(sample_weight.shape()),
            pyfmt::format_shape(&[n_samples])
        )));
    }
    if sample_weight.iter().all(|w| *w == F::zero()) {
        return Err(Error::invalid_input(
            "Sample weights must contain at least one non-zero number.",
        ));
    }
    if options.ensure_non_negative && sample_weight.iter().any(|w| *w < F::zero()) {
        return Err(Error::invalid_input(
            "Negative values in data passed to `sample_weight`.",
        ));
    }
    Ok(sample_weight.to_owned())
}

/// Names of the input features, as `_check_feature_names_in` for an
/// estimator fitted without feature names: `input_features` when given,
/// otherwise `x0`, `x1`, and so on.
pub fn check_feature_names_in(
    n_features_in: usize,
    input_features: Option<&[String]>,
) -> Result<Vec<String>> {
    match input_features {
        Some(names) if names.len() != n_features_in => Err(Error::invalid_input(format!(
            "input_features should have length equal to number of features \
             ({n_features_in}), got {}",
            names.len()
        ))),
        Some(names) => Ok(names.to_vec()),
        None => Ok((0..n_features_in).map(|i| format!("x{i}")).collect()),
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array3, array};

    use super::*;
    use crate::warning::capture_warnings;

    #[test]
    fn the_quick_pass_sees_every_value() {
        // Nine values: eight in a block of lanes and one in the remainder.
        for position in 0..9 {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut values = vec![f64::MAX; 9];
                values[position] = bad;
                assert!(!all_finite(Array1::from(values).view()));
            }
        }
        assert!(all_finite(Array1::from(vec![f64::MAX; 9]).view()));
        let x = array![[1.0_f32, f32::INFINITY], [2.0, 3.0]];
        assert!(!all_finite(x.t()));
        assert!(all_finite(x.column(0)));
    }

    #[test]
    fn non_float_arrays_are_always_finite() {
        assert_eq!(
            assert_all_finite(array![1_i64, 2].view(), false, None, "y"),
            Ok(())
        );
    }

    #[test]
    fn nan_is_reported_before_infinity() {
        let error =
            assert_all_finite(array![f64::INFINITY, f64::NAN].view(), false, None, "").unwrap_err();
        assert_eq!(error.to_string(), "Input contains NaN.");
        let error =
            assert_all_finite(array![f64::INFINITY, f64::NAN].view(), true, None, "").unwrap_err();
        assert_eq!(
            error.to_string(),
            "Input contains infinity or a value too large for dtype('float64')."
        );
    }

    #[test]
    fn column_or_1d_accepts_vectors_and_columns() {
        assert_eq!(column_or_1d(array![1, 2].view(), true), Ok(array![1, 2]));
        let (result, warnings) = capture_warnings(|| column_or_1d(array![[1], [2]].view(), true));
        assert_eq!(result, Ok(array![1, 2]));
        assert_eq!(warnings.len(), 1);
        let (_, warnings) = capture_warnings(|| column_or_1d(array![[1], [2]].view(), false));
        assert!(warnings.is_empty());
    }

    #[test]
    fn column_or_1d_rejects_three_dimensions() {
        let y = Array3::<i64>::zeros((2, 2, 2));
        assert_eq!(
            column_or_1d(y.view(), false).unwrap_err().to_string(),
            "Found array with dim 3, while dim <= 2 is required."
        );
    }

    #[test]
    fn sample_weights_default_to_ones() {
        assert_eq!(check_sample_weight::<f64>(None, 2), Ok(array![1.0, 1.0]));
        assert_eq!(
            check_sample_weight(Some(array![0.0, 0.0].view()), 2)
                .unwrap_err()
                .to_string(),
            "Sample weights must contain at least one non-zero number."
        );
    }

    #[test]
    fn negative_sample_weights_are_rejected_on_request() {
        let weights = array![1.0, -1.0];
        assert_eq!(
            check_sample_weight(Some(weights.view()), 2),
            Ok(weights.clone())
        );
        let options = SampleWeightOptions {
            ensure_non_negative: true,
        };
        assert_eq!(
            check_sample_weight_with(Some(weights.view()), 2, &options)
                .unwrap_err()
                .to_string(),
            "Negative values in data passed to `sample_weight`."
        );
        // The all-zero check comes first, as in scikit-learn.
        assert_eq!(
            check_sample_weight_with(Some(array![0.0, 0.0].view()), 2, &options)
                .unwrap_err()
                .to_string(),
            "Sample weights must contain at least one non-zero number."
        );
    }

    #[test]
    fn generated_feature_names() {
        assert_eq!(
            check_feature_names_in(2, None),
            Ok(vec!["x0".to_owned(), "x1".to_owned()])
        );
    }

    #[test]
    fn consistent_lengths() {
        assert_eq!(check_consistent_length(&[]), Ok(()));
        assert_eq!(check_consistent_length(&[3, 3]), Ok(()));
        assert!(check_consistent_length(&[3, 4]).is_err());
    }

    #[test]
    fn symmetric_matrices_are_returned_unchanged() {
        let a = array![[1.0, 2.0], [2.0, f64::INFINITY]];
        let (result, warnings) = capture_warnings(|| check_symmetric(a.view(), 1e-10, true, false));
        assert_eq!(result, Ok(a));
        assert!(warnings.is_empty());
    }
}
