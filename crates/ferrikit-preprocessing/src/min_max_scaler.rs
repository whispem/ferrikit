//! `sklearn.preprocessing.MinMaxScaler`.

use ferrikit_core::dynamic::{DynEstimator, FeatureArray, Features, FitParams, Target};
use ferrikit_core::model_file::{Attribute, ModelFile};
use ferrikit_core::validation::{
    CheckOptions, Finiteness, check_array, check_feature_names_in, check_is_fitted,
    check_n_features,
};
use ferrikit_core::{
    Error, Estimator, FeatureNamesOut, Fit, Float, InverseTransform, Param, ParamValue, PartialFit,
    Result, Tags, Transform,
};
use ferrikit_core::{transform_features, with_features};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::common::{
    apply_per_feature, clip, combine_nan_propagating, handle_zeros_in_scale, min_max_columns,
    model_required_vector, parse_range, range_param, warn_all_nan,
};

const NAME: &str = "MinMaxScaler";

#[derive(Debug, Clone, PartialEq)]
struct Fitted {
    n_features_in: usize,
    n_samples_seen: usize,
    data_min: Array1<f64>,
    data_max: Array1<f64>,
    data_range: Array1<f64>,
    scale: Array1<f64>,
    min: Array1<f64>,
}

/// Scales each feature to a range, as `sklearn.preprocessing.MinMaxScaler`.
///
/// Statistics are computed in `f64` and ignore NaN values, which are kept
/// as NaN by [`Transform::transform`]. Constant features are not scaled.
#[derive(Debug, Clone, PartialEq)]
pub struct MinMaxScaler {
    /// Range of the transformed data, `(min, max)`.
    pub feature_range: (f64, f64),
    /// `copy`. Kept for parameter compatibility: ferrikit transformations
    /// always return a new array.
    pub copy: bool,
    /// Clip transformed values to `feature_range`.
    pub clip: bool,
    /// `feature_range` as it was given, with integer or float items, so that
    /// it prints as in scikit-learn, whose default is `(0, 1)`.
    feature_range_given: ParamValue,
    fitted: Option<Fitted>,
}

impl Default for MinMaxScaler {
    fn default() -> Self {
        Self {
            feature_range: (0.0, 1.0),
            copy: true,
            clip: false,
            feature_range_given: default_range(),
            fitted: None,
        }
    }
}

impl MinMaxScaler {
    /// A scaler with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `feature_range`.
    pub fn feature_range(mut self, feature_range: (f64, f64)) -> Self {
        self.feature_range = feature_range;
        self
    }

    /// Sets `copy`.
    pub fn copy(mut self, copy: bool) -> Self {
        self.copy = copy;
        self
    }

    /// Sets `clip`.
    pub fn clip(mut self, clip: bool) -> Self {
        self.clip = clip;
        self
    }

    /// Builds a fitted scaler from a model file exported from scikit-learn,
    /// as described in [`ferrikit_core::model_file`].
    ///
    /// The parameters are set with [`Estimator::set_param`] and the
    /// attributes `min_`, `scale_`, `data_min_`, `data_max_`,
    /// `data_range_`, `n_samples_seen_` and `n_features_in_` are checked.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        file.expect(
            NAME,
            &[
                "min_",
                "scale_",
                "data_min_",
                "data_max_",
                "data_range_",
                "n_samples_seen_",
                "n_features_in_",
            ],
            &[],
        )?;
        let mut scaler = Self::new();
        file.apply_params(&mut scaler)?;
        let n = file.usize("n_features_in_")?;
        let vector = |name: &str| model_required_vector(file, name, n);
        scaler.fitted = Some(Fitted {
            n_features_in: n,
            n_samples_seen: file.usize("n_samples_seen_")?,
            data_min: vector("data_min_")?,
            data_max: vector("data_max_")?,
            data_range: vector("data_range_")?,
            scale: vector("scale_")?,
            min: vector("min_")?,
        });
        Ok(scaler)
    }

    fn fitted(&self) -> Result<&Fitted> {
        self.fitted.as_ref().ok_or_else(|| Error::not_fitted(NAME))
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.n_features_in)
    }

    /// Number of samples seen, as `n_samples_seen_`.
    pub fn n_samples_seen(&self) -> Result<usize> {
        Ok(self.fitted()?.n_samples_seen)
    }

    /// Minimum of each feature, ignoring NaN, as `data_min_`.
    pub fn data_min(&self) -> Result<ArrayView1<'_, f64>> {
        Ok(self.fitted()?.data_min.view())
    }

    /// Maximum of each feature, ignoring NaN, as `data_max_`.
    pub fn data_max(&self) -> Result<ArrayView1<'_, f64>> {
        Ok(self.fitted()?.data_max.view())
    }

    /// `data_max_ - data_min_`, as `data_range_`.
    pub fn data_range(&self) -> Result<ArrayView1<'_, f64>> {
        Ok(self.fitted()?.data_range.view())
    }

    /// Relative scaling of each feature, as `scale_`.
    pub fn scale(&self) -> Result<ArrayView1<'_, f64>> {
        Ok(self.fitted()?.scale.view())
    }

    /// Offset of each feature, as `min_`.
    pub fn min(&self) -> Result<ArrayView1<'_, f64>> {
        Ok(self.fitted()?.min.view())
    }

    fn check_input<F: Float>(x: ArrayView2<'_, F>, with_estimator: bool) -> Result<()> {
        let options = CheckOptions {
            ensure_all_finite: Finiteness::AllowNan,
            input_name: "X".to_owned(),
            ..if with_estimator {
                CheckOptions::for_estimator(NAME)
            } else {
                CheckOptions::default()
            }
        };
        check_array(x, &options).map(|_| ())
    }

    fn update<F: Float>(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        let (low, high) = self.feature_range;
        if low >= high {
            return Err(Error::invalid_input(format!(
                "Minimum of desired feature range must be smaller than maximum. Got {}.",
                self.feature_range_param()
            )));
        }
        Self::check_input(x, true)?;
        if let Some(previous) = &self.fitted {
            check_n_features(NAME, previous.n_features_in, x.ncols())?;
        }
        // `numpy.nanmin` and `numpy.nanmax` in one pass; each warns once
        // when a column has only NaN values.
        let (column_min, column_max, present) = min_max_columns(x);
        let keep = |values: Vec<f64>| -> Array1<f64> {
            values
                .into_iter()
                .zip(&present)
                .map(|(v, seen)| if *seen { v } else { f64::NAN })
                .collect()
        };
        let mut data_min = keep(column_min);
        let mut data_max = keep(column_max);
        if present.contains(&false) {
            warn_all_nan();
            warn_all_nan();
        }
        let mut n_samples_seen = x.nrows();
        if let Some(previous) = &self.fitted {
            data_min = combine_nan_propagating(&previous.data_min, &data_min, f64::min);
            data_max = combine_nan_propagating(&previous.data_max, &data_max, f64::max);
            n_samples_seen += previous.n_samples_seen;
        }
        let data_range = &data_max - &data_min;
        let mut divisor = data_range.clone();
        handle_zeros_in_scale::<F>(&mut divisor);
        let scale = divisor.mapv(|d| (high - low) / d);
        let min = low - &data_min * &scale;
        self.fitted = Some(Fitted {
            n_features_in: x.ncols(),
            n_samples_seen,
            data_min,
            data_max,
            data_range,
            scale,
            min,
        });
        Ok(())
    }
}

/// `(0, 1)`, the default `feature_range` of scikit-learn.
fn default_range() -> ParamValue {
    ParamValue::Tuple(vec![ParamValue::Int(0), ParamValue::Int(1)])
}

impl MinMaxScaler {
    /// `feature_range` as a parameter: as it was given when it still holds
    /// the current values, with float items otherwise.
    fn feature_range_param(&self) -> ParamValue {
        match parse_range(&self.feature_range_given, NAME, "feature_range") {
            Ok(given) if given == self.feature_range => self.feature_range_given.clone(),
            _ => range_param(self.feature_range),
        }
    }
}

impl Estimator for MinMaxScaler {
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            let vector = |v: &ndarray::Array1<f64>| Attribute::floats(v.clone().into_dyn());
            ModelFile::of_estimator(
                self,
                vec![
                    ("min_", vector(&fitted.min)),
                    ("scale_", vector(&fitted.scale)),
                    ("data_min_", vector(&fitted.data_min)),
                    ("data_max_", vector(&fitted.data_max)),
                    ("data_range_", vector(&fitted.data_range)),
                    (
                        "n_samples_seen_",
                        Attribute::Int(fitted.n_samples_seen as i64),
                    ),
                    (
                        "n_features_in_",
                        Attribute::Int(fitted.n_features_in as i64),
                    ),
                ],
            )
        }))
    }

    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.preprocessing._data")
    }

    fn clone_fitted(&self) -> Option<Box<dyn Estimator>> {
        Some(Box::new(self.clone()))
    }

    fn as_dyn(&self) -> Option<&dyn DynEstimator> {
        Some(self)
    }

    fn as_dyn_mut(&mut self) -> Option<&mut dyn DynEstimator> {
        Some(self)
    }

    fn estimator_name(&self) -> &'static str {
        NAME
    }

    fn params(&self) -> Vec<Param> {
        vec![
            Param::new("feature_range", self.feature_range_param(), default_range()),
            Param::new("copy", self.copy, true),
            Param::new("clip", self.clip, false),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "feature_range" => {
                self.feature_range = parse_range(&value, NAME, name)?;
                self.feature_range_given = value;
            }
            "copy" => self.copy = value.expect_bool(NAME, name)?,
            "clip" => self.clip = value.expect_bool(NAME, name)?,
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(Self {
            fitted: None,
            ..self.clone()
        })
    }

    /// Tags of scikit-learn 1.9.1, except `array_api_support`, which is
    /// `false` because ferrikit works on ndarray only.
    fn tags(&self) -> Tags {
        let mut tags = Tags::base().transformer_mixin();
        tags.input_tags.allow_nan = true;
        tags
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float> Fit<F> for MinMaxScaler {
    fn fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.fitted = None;
        self.update(x)
    }
}

impl<F: Float> PartialFit<F> for MinMaxScaler {
    fn partial_fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.update(x)
    }
}

impl<F: Float> Transform<F> for MinMaxScaler {
    /// `X * scale_ + min_`, clipped to `feature_range` with `clip`.
    fn transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        Self::check_input(x, true)?;
        check_n_features(NAME, fitted.n_features_in, x.ncols())?;
        let mut out = x.to_owned();
        apply_per_feature(&mut out, &fitted.scale, |v, s| v * s)?;
        apply_per_feature(&mut out, &fitted.min, |v, m| v + m)?;
        if self.clip {
            clip(&mut out, self.feature_range.0, self.feature_range.1);
        }
        Ok(out)
    }
}

impl<F: Float> InverseTransform<F> for MinMaxScaler {
    /// `(X - min_) / scale_`. As in scikit-learn, the number of features is
    /// not checked: NumPy broadcasting rules apply.
    fn inverse_transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        Self::check_input(x, false)?;
        let mut out = x.to_owned();
        apply_per_feature(&mut out, &fitted.min, |v, m| v - m)?;
        apply_per_feature(&mut out, &fitted.scale, |v, s| v / s)?;
        Ok(out)
    }
}

impl FeatureNamesOut for MinMaxScaler {
    fn get_feature_names_out(&self, input_features: Option<&[String]>) -> Result<Vec<String>> {
        check_is_fitted(self, None)?;
        check_feature_names_in(self.fitted()?.n_features_in, input_features)
    }
}

impl DynEstimator for MinMaxScaler {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let _ = y;
        params.reject_sample_weight(NAME)?;
        with_features!(x, |x| Fit::fit(self, x))
    }

    fn dyn_transform(&self, x: Features<'_>) -> Option<Result<FeatureArray>> {
        Some(transform_features!(x, |x| Transform::transform(self, x)))
    }

    fn dyn_inverse_transform(&self, x: Features<'_>) -> Option<Result<FeatureArray>> {
        Some(transform_features!(x, |x| {
            InverseTransform::inverse_transform(self, x)
        }))
    }

    fn dyn_get_feature_names_out(
        &self,
        input_features: Option<&[String]>,
    ) -> Option<Result<Vec<String>>> {
        Some(FeatureNamesOut::get_feature_names_out(self, input_features))
    }

    fn dyn_n_features_in(&self) -> Option<Result<usize>> {
        Some(self.n_features_in())
    }
}

#[cfg(test)]
mod tests {
    use ferrikit_core::FitTransform;
    use ndarray::array;

    use super::*;

    #[test]
    fn feature_range_prints_as_given() {
        let repr = |scaler: &MinMaxScaler| {
            scaler
                .params()
                .into_iter()
                .find(|p| p.name == "feature_range")
                .unwrap()
                .value
                .to_string()
        };
        let mut scaler = MinMaxScaler::new();
        assert_eq!(repr(&scaler), "(0, 1)");
        assert_eq!(scaler.repr(), "MinMaxScaler()");
        let range = ParamValue::Tuple(vec![ParamValue::Int(-1), ParamValue::Float(2.5)]);
        scaler.set_param("feature_range", range).unwrap();
        assert_eq!(repr(&scaler), "(-1, 2.5)");
        scaler.feature_range = (0.0, 3.0);
        assert_eq!(repr(&scaler), "(0.0, 3.0)");
        let mut scaler = MinMaxScaler::new();
        let reversed = ParamValue::Tuple(vec![ParamValue::Int(1), ParamValue::Int(0)]);
        scaler.set_param("feature_range", reversed).unwrap();
        let error = Fit::<f64>::fit(&mut scaler, array![[1.0]].view()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Minimum of desired feature range must be smaller than maximum. Got (1, 0)."
        );
    }

    #[test]
    fn scales_to_the_range() {
        let x = array![[1.0, 10.0], [3.0, 10.0], [2.0, 10.0]];
        let mut scaler = MinMaxScaler::new().feature_range((-1.0, 1.0));
        let out = scaler.fit_transform(x.view()).unwrap();
        assert_eq!(out, array![[-1.0, -1.0], [1.0, -1.0], [0.0, -1.0]]);
        assert_eq!(scaler.data_range().unwrap().to_vec(), vec![2.0, 0.0]);
    }

    #[test]
    fn invalid_range_is_rejected() {
        let mut scaler = MinMaxScaler::new().feature_range((1.0, 0.0));
        let error = Fit::<f64>::fit(&mut scaler, array![[1.0]].view()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Minimum of desired feature range must be smaller than maximum. Got (1.0, 0.0)."
        );
    }

    #[test]
    fn repr_prints_the_range() {
        assert_eq!(MinMaxScaler::new().repr(), "MinMaxScaler()");
        assert_eq!(
            MinMaxScaler::new().feature_range((-1.0, 1.0)).repr(),
            "MinMaxScaler(feature_range=(-1.0, 1.0))"
        );
    }
}
