//! Estimators called through trait objects, for meta-estimators such as
//! `Pipeline`.
//!
//! The capability traits of [`crate::capability`] are generic over the
//! float type of the features and the type of the labels, so a
//! `Box<dyn Estimator>` cannot call them. [`DynEstimator`] exposes the same
//! methods with the types erased: features as [`Features`], targets as
//! [`Target`] and labels returned through an [`Output`]. A method that an
//! estimator does not have returns `None`, as `hasattr` is false in Python.
//!
//! Estimators opt in with [`Estimator::as_dyn`] and
//! [`Estimator::as_dyn_mut`].

use std::any::Any;

use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD};

use crate::capability::Probabilities;
use crate::data::{Float, Label};
use crate::error::{Error, Result};
use crate::estimator::Estimator;

/// Features of one of the float types of ferrikit.
#[derive(Debug, Clone, Copy)]
pub enum Features<'a> {
    /// `float64` features.
    F64(ArrayView2<'a, f64>),
    /// `float32` features.
    F32(ArrayView2<'a, f32>),
}

impl Features<'_> {
    /// The same features with a shorter lifetime, as `ArrayView` is not
    /// covariant.
    pub fn reborrow(&self) -> Features<'_> {
        match self {
            Self::F64(x) => Features::F64(x.view()),
            Self::F32(x) => Features::F32(x.view()),
        }
    }

    /// Number of samples.
    pub fn nrows(&self) -> usize {
        match self {
            Self::F64(x) => x.nrows(),
            Self::F32(x) => x.nrows(),
        }
    }

    /// Number of features.
    pub fn ncols(&self) -> usize {
        match self {
            Self::F64(x) => x.ncols(),
            Self::F32(x) => x.ncols(),
        }
    }
}

/// Owned features, as returned by `transform`.
#[derive(Debug, Clone, PartialEq)]
pub enum FeatureArray {
    /// `float64` features.
    F64(Array2<f64>),
    /// `float32` features.
    F32(Array2<f32>),
}

impl FeatureArray {
    /// A view of the features.
    pub fn view(&self) -> Features<'_> {
        match self {
            Self::F64(x) => Features::F64(x.view()),
            Self::F32(x) => Features::F32(x.view()),
        }
    }

    /// The features as `F`. The scalers of ferrikit keep the float type of
    /// their input, so this converts nothing for them.
    pub fn into_float<F: Float>(self) -> Array2<F> {
        F::from_feature_array(self)
    }
}

/// Calls `$body` with `$view` bound to the typed view of `$features`, for
/// either float type.
#[macro_export]
macro_rules! with_features {
    ($features:expr, |$view:ident| $body:expr) => {
        match $features {
            $crate::dynamic::Features::F64($view) => $body,
            $crate::dynamic::Features::F32($view) => $body,
        }
    };
}

/// Calls `$body` for either float type and wraps the transformed array in
/// a [`FeatureArray`] of the same type.
#[macro_export]
macro_rules! transform_features {
    ($features:expr, |$view:ident| $body:expr) => {
        match $features {
            $crate::dynamic::Features::F64($view) => {
                ($body).map($crate::dynamic::FeatureArray::F64)
            }
            $crate::dynamic::Features::F32($view) => {
                ($body).map($crate::dynamic::FeatureArray::F32)
            }
        }
    };
}

/// A target whose label type is erased: a reference to an `ArrayD<T>`.
#[derive(Clone, Copy)]
pub struct Target<'a> {
    values: &'a dyn Any,
    dtype: &'static str,
}

impl std::fmt::Debug for Target<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Target({})", self.dtype)
    }
}

impl<'a> Target<'a> {
    /// The target `y`.
    pub fn new<T: Label>(y: &'a ArrayD<T>) -> Self {
        Self {
            values: y,
            dtype: T::DTYPE,
        }
    }

    /// The dtype of the labels, such as `"int64"`.
    pub fn dtype(&self) -> &'static str {
        self.dtype
    }

    /// The target as labels of type `T`, when it holds them.
    pub fn get<T: Label>(&self) -> Option<ArrayViewD<'a, T>> {
        self.values.downcast_ref::<ArrayD<T>>().map(|y| y.view())
    }

    /// The target as labels of type `T`, or an [`Error::InvalidType`] that
    /// names `estimator`.
    pub fn labels<T: Label>(&self, estimator: &str) -> Result<ArrayViewD<'a, T>> {
        self.get().ok_or_else(|| {
            Error::invalid_type(format!(
                "This {estimator} takes labels of dtype {}, not {}.",
                T::DTYPE,
                self.dtype
            ))
        })
    }
}

/// The error of scikit-learn when a supervised estimator gets no target.
pub fn requires_y(estimator: &str) -> Error {
    Error::invalid_input(format!(
        "This {estimator} estimator requires y to be passed, but the target y is None."
    ))
}

/// A slot that receives labels of the type the caller wants: an
/// `Option<ArrayD<T>>` with its type erased.
pub struct Output<'a> {
    slot: &'a mut dyn Any,
    dtype: &'static str,
}

impl std::fmt::Debug for Output<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Output({})", self.dtype)
    }
}

impl<'a> Output<'a> {
    /// A slot for labels of type `T`.
    pub fn new<T: Label>(slot: &'a mut Option<ArrayD<T>>) -> Self {
        Self {
            slot,
            dtype: T::DTYPE,
        }
    }

    /// The dtype that the caller wants, such as `"int64"`.
    pub fn dtype(&self) -> &'static str {
        self.dtype
    }

    /// Whether the caller wants labels of type `T`.
    pub fn wants<T: Label>(&self) -> bool {
        self.slot.is::<Option<ArrayD<T>>>()
    }

    /// Stores `values` when the caller wants labels of type `T`, or returns
    /// an [`Error::InvalidType`] that names `estimator`.
    pub fn put<T: Label>(&mut self, values: ArrayD<T>, estimator: &str) -> Result<()> {
        match self.slot.downcast_mut::<Option<ArrayD<T>>>() {
            Some(slot) => {
                *slot = Some(values);
                Ok(())
            }
            None => Err(Error::invalid_type(format!(
                "This {estimator} gives labels of dtype {}, not {}.",
                T::DTYPE,
                self.dtype
            ))),
        }
    }
}

/// Parameters of `fit` other than `X` and `y`, as routed by a
/// meta-estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct FitParams<'a> {
    /// `sample_weight`.
    pub sample_weight: Option<ArrayView1<'a, f64>>,
}

impl FitParams<'_> {
    /// Fails as Python does when `estimator.fit` has no `sample_weight`
    /// parameter and one is given.
    pub fn reject_sample_weight(&self, estimator: &str) -> Result<()> {
        if self.sample_weight.is_some() {
            return Err(Error::invalid_type(format!(
                "{estimator}.fit() got an unexpected keyword argument 'sample_weight'"
            )));
        }
        Ok(())
    }
}

/// The sample weights of `params` in the float type of the features, as
/// `_check_sample_weight` converts them.
pub fn sample_weight_as<F: Float>(params: &FitParams<'_>) -> Option<ndarray::Array1<F>> {
    params.sample_weight.map(|w| w.mapv(F::from_f64))
}

/// A method that a [`DynEstimator`] may have, for [`DynEstimator::has_method`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// `transform`.
    Transform,
    /// `inverse_transform`.
    InverseTransform,
    /// `predict`.
    Predict,
    /// `predict_proba`.
    PredictProba,
    /// `predict_log_proba`.
    PredictLogProba,
    /// `decision_function`.
    DecisionFunction,
    /// `score`.
    Score,
    /// `classes_`.
    Classes,
    /// `n_features_in_`.
    NFeaturesIn,
}

impl Method {
    /// The name of the method in scikit-learn.
    pub fn name(self) -> &'static str {
        match self {
            Self::Transform => "transform",
            Self::InverseTransform => "inverse_transform",
            Self::Predict => "predict",
            Self::PredictProba => "predict_proba",
            Self::PredictLogProba => "predict_log_proba",
            Self::DecisionFunction => "decision_function",
            Self::Score => "score",
            Self::Classes => "classes_",
            Self::NFeaturesIn => "n_features_in_",
        }
    }
}

/// The methods of an estimator with erased types. Every method but
/// [`DynEstimator::dyn_fit`] returns `None` when the estimator does not
/// have it.
pub trait DynEstimator: Estimator {
    /// `fit(X, y, **params)`. Transformers ignore `y`; supervised
    /// estimators fail without it.
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()>;

    /// `transform(X)`.
    fn dyn_transform(&self, _x: Features<'_>) -> Option<Result<FeatureArray>> {
        None
    }

    /// `inverse_transform(X)`.
    fn dyn_inverse_transform(&self, _x: Features<'_>) -> Option<Result<FeatureArray>> {
        None
    }

    /// `predict(X)`, stored in `output`.
    fn dyn_predict(&self, _x: Features<'_>, _output: Output<'_>) -> Option<Result<()>> {
        None
    }

    /// `predict_proba(X)`.
    fn dyn_predict_proba(&self, _x: Features<'_>) -> Option<Result<Probabilities>> {
        None
    }

    /// `predict_log_proba(X)`.
    fn dyn_predict_log_proba(&self, _x: Features<'_>) -> Option<Result<Probabilities>> {
        None
    }

    /// `decision_function(X)`.
    fn dyn_decision_function(&self, _x: Features<'_>) -> Option<Result<ArrayD<f64>>> {
        None
    }

    /// `score(X, y, sample_weight)`.
    fn dyn_score(
        &self,
        _x: Features<'_>,
        _y: Target<'_>,
        _sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Option<Result<f64>> {
        None
    }

    /// `classes_`, stored in `output` as a one-dimensional array.
    fn dyn_classes(&self, _output: Output<'_>) -> Option<Result<()>> {
        None
    }

    /// `get_feature_names_out(input_features)`, or `None` when the
    /// estimator has no such method.
    fn dyn_get_feature_names_out(
        &self,
        _input_features: Option<&[String]>,
    ) -> Option<Result<Vec<String>>> {
        None
    }

    /// `n_features_in_`.
    fn dyn_n_features_in(&self) -> Option<Result<usize>> {
        None
    }

    /// Whether the estimator has `method`, as `hasattr` in Python.
    ///
    /// The default calls the method on empty data and checks whether it
    /// returns `Some`; the methods take `&self`, so the call changes
    /// nothing.
    fn has_method(&self, method: Method) -> bool {
        let x = Array2::<f64>::zeros((0, 0));
        let x = Features::F64(x.view());
        let y = ArrayD::<f64>::zeros(ndarray::IxDyn(&[0]));
        let mut slot: Option<ArrayD<f64>> = None;
        match method {
            Method::Transform => self.dyn_transform(x).is_some(),
            Method::InverseTransform => self.dyn_inverse_transform(x).is_some(),
            Method::Predict => self.dyn_predict(x, Output::new(&mut slot)).is_some(),
            Method::PredictProba => self.dyn_predict_proba(x).is_some(),
            Method::PredictLogProba => self.dyn_predict_log_proba(x).is_some(),
            Method::DecisionFunction => self.dyn_decision_function(x).is_some(),
            Method::Score => self.dyn_score(x, Target::new(&y), None).is_some(),
            Method::Classes => self.dyn_classes(Output::new(&mut slot)).is_some(),
            Method::NFeaturesIn => self.dyn_n_features_in().is_some(),
        }
    }
}

/// Stores float predictions in the float type that `output` wants, for
/// regressors, which predict in any float type.
pub fn put_float_predictions(
    output: &mut Output<'_>,
    estimator: &str,
    predict_f64: impl FnOnce() -> Result<ArrayD<f64>>,
    predict_f32: impl FnOnce() -> Result<ArrayD<f32>>,
) -> Result<()> {
    if output.wants::<f32>() {
        output.put(predict_f32()?, estimator)
    } else {
        output.put(predict_f64()?, estimator)
    }
}

/// A float target as `f64`, `f32` or an error, for regressors, which take
/// targets of either float type.
pub enum FloatTarget<'a> {
    /// A `float64` target.
    F64(ArrayViewD<'a, f64>),
    /// A `float32` target.
    F32(ArrayViewD<'a, f32>),
}

impl<'a> FloatTarget<'a> {
    /// The float target of `y`, or an [`Error::InvalidType`] that names
    /// `estimator`.
    pub fn of(y: Target<'a>, estimator: &str) -> Result<Self> {
        if let Some(y) = y.get::<f64>() {
            Ok(Self::F64(y))
        } else if let Some(y) = y.get::<f32>() {
            Ok(Self::F32(y))
        } else {
            Err(Error::invalid_type(format!(
                "This {estimator} takes a float target, not {}.",
                y.dtype()
            )))
        }
    }
}

/// Calls `$body` with `$view` bound to the typed view of a
/// [`FloatTarget`].
#[macro_export]
macro_rules! with_float_target {
    ($target:expr, |$view:ident| $body:expr) => {
        match $target {
            $crate::dynamic::FloatTarget::F64($view) => $body,
            $crate::dynamic::FloatTarget::F32($view) => $body,
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn targets_give_back_their_labels() {
        let y = array![1_i64, 2, 3].into_dyn();
        let target = Target::new(&y);
        assert_eq!(target.dtype(), "int64");
        assert_eq!(target.get::<i64>().unwrap(), y.view());
        assert!(target.get::<i32>().is_none());
        assert_eq!(
            target.labels::<String>("Thing").unwrap_err().to_string(),
            "This Thing takes labels of dtype str, not int64."
        );
        assert!(matches!(
            FloatTarget::of(target, "Thing"),
            Err(Error::InvalidType { .. })
        ));
        let y = array![1.0_f32].into_dyn();
        assert!(matches!(
            FloatTarget::of(Target::new(&y), "Thing"),
            Ok(FloatTarget::F32(_))
        ));
    }

    #[test]
    fn outputs_receive_the_wanted_type() {
        let mut slot: Option<ArrayD<bool>> = None;
        let mut output = Output::new(&mut slot);
        assert!(output.wants::<bool>());
        assert!(!output.wants::<i64>());
        assert_eq!(
            output
                .put(array![1_i64].into_dyn(), "Thing")
                .unwrap_err()
                .to_string(),
            "This Thing gives labels of dtype int64, not bool."
        );
        output.put(array![true].into_dyn(), "Thing").unwrap();
        assert_eq!(slot, Some(array![true].into_dyn()));
    }

    #[test]
    fn float_predictions_follow_the_output() {
        let mut slot: Option<ArrayD<f32>> = None;
        put_float_predictions(
            &mut Output::new(&mut slot),
            "Thing",
            || Ok(array![1.0_f64].into_dyn()),
            || Ok(array![2.0_f32].into_dyn()),
        )
        .unwrap();
        assert_eq!(slot, Some(array![2.0_f32].into_dyn()));
    }

    #[test]
    fn sample_weights_are_rejected_by_name() {
        let weights = array![1.0, 2.0];
        let params = FitParams {
            sample_weight: Some(weights.view()),
        };
        assert_eq!(
            params
                .reject_sample_weight("MinMaxScaler")
                .unwrap_err()
                .to_string(),
            "MinMaxScaler.fit() got an unexpected keyword argument 'sample_weight'"
        );
        assert!(
            FitParams::default()
                .reject_sample_weight("MinMaxScaler")
                .is_ok()
        );
        assert_eq!(
            sample_weight_as::<f32>(&params).unwrap(),
            array![1.0_f32, 2.0]
        );
        assert_eq!(
            requires_y("Ridge").to_string(),
            "This Ridge estimator requires y to be passed, but the target y is None."
        );
    }

    #[test]
    fn features_convert_between_float_types() {
        let x = array![[1.5_f64, -2.0]];
        let features = FeatureArray::F64(x.clone());
        assert_eq!(features.view().ncols(), 2);
        assert_eq!(features.view().nrows(), 1);
        assert_eq!(features.clone().into_float::<f64>(), x);
        assert_eq!(features.into_float::<f32>(), array![[1.5_f32, -2.0]]);
        let x32 = x.mapv(|v| v as f32);
        let typed = f32::features(x32.view());
        assert!(matches!(typed, Features::F32(_)));
    }
}
