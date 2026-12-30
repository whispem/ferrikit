//! `sklearn.preprocessing.MaxAbsScaler`.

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
    AllNanWarning, apply_per_feature, clip, combine_nan_propagating, handle_zeros_in_scale,
    model_required_vector, nan_reduce_columns,
};

const NAME: &str = "MaxAbsScaler";

#[derive(Debug, Clone, PartialEq)]
struct Fitted {
    n_features_in: usize,
    n_samples_seen: usize,
    max_abs: Array1<f64>,
    scale: Array1<f64>,
}

/// Scales each feature by its maximum absolute value, as
/// `sklearn.preprocessing.MaxAbsScaler`.
///
/// Statistics are computed in `f64` and ignore NaN values, which are kept
/// as NaN by [`Transform::transform`]. The data is not shifted, so sparsity
/// would be preserved; ferrikit only accepts dense input.
#[derive(Debug, Clone, PartialEq)]
pub struct MaxAbsScaler {
    /// `copy`. Kept for parameter compatibility: ferrikit transformations
    /// always return a new array.
    pub copy: bool,
    /// Clip transformed values to `[-1, 1]`.
    pub clip: bool,
    fitted: Option<Fitted>,
}

impl Default for MaxAbsScaler {
    fn default() -> Self {
        Self {
            copy: true,
            clip: false,
            fitted: None,
        }
    }
}

impl MaxAbsScaler {
    /// A scaler with the default parameters.
    pub fn new() -> Self {
        Self::default()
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
    /// attributes `max_abs_`, `scale_`, `n_samples_seen_` and
    /// `n_features_in_` are checked.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        file.expect(
            NAME,
            &["max_abs_", "scale_", "n_samples_seen_", "n_features_in_"],
            &[],
        )?;
        let mut scaler = Self::new();
        file.apply_params(&mut scaler)?;
        let n = file.usize("n_features_in_")?;
        scaler.fitted = Some(Fitted {
            n_features_in: n,
            n_samples_seen: file.usize("n_samples_seen_")?,
            max_abs: model_required_vector(file, "max_abs_", n)?,
            scale: model_required_vector(file, "scale_", n)?,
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

    /// Maximum absolute value of each feature, ignoring NaN, as `max_abs_`.
    pub fn max_abs(&self) -> Result<ArrayView1<'_, f64>> {
        Ok(self.fitted()?.max_abs.view())
    }

    /// Relative scaling of each feature, as `scale_`.
    pub fn scale(&self) -> Result<ArrayView1<'_, f64>> {
        Ok(self.fitted()?.scale.view())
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
        Self::check_input(x, true)?;
        if let Some(previous) = &self.fitted {
            check_n_features(NAME, previous.n_features_in, x.ncols())?;
        }
        let mut max_abs = nan_reduce_columns(x, AllNanWarning::OncePerCall, |v| {
            v.iter()
                .fold(f64::NEG_INFINITY, |m, value| m.max(value.abs()))
        });
        let mut n_samples_seen = x.nrows();
        if let Some(previous) = &self.fitted {
            max_abs = combine_nan_propagating(&previous.max_abs, &max_abs, f64::max);
            n_samples_seen += previous.n_samples_seen;
        }
        let mut scale = max_abs.clone();
        handle_zeros_in_scale::<F>(&mut scale);
        self.fitted = Some(Fitted {
            n_features_in: x.ncols(),
            n_samples_seen,
            max_abs,
            scale,
        });
        Ok(())
    }
}

impl Estimator for MaxAbsScaler {
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            let vector = |v: &ndarray::Array1<f64>| Attribute::floats(v.clone().into_dyn());
            ModelFile::of_estimator(
                self,
                vec![
                    ("max_abs_", vector(&fitted.max_abs)),
                    ("scale_", vector(&fitted.scale)),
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
            Param::new("copy", self.copy, true),
            Param::new("clip", self.clip, false),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let value = value.expect_bool(NAME, name)?;
        match name {
            "copy" => self.copy = value,
            "clip" => self.clip = value,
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

    /// Tags of scikit-learn 1.9.1, except `input_tags.sparse`, which is
    /// `false` because ferrikit does not support sparse input.
    fn tags(&self) -> Tags {
        let mut tags = Tags::base().transformer_mixin();
        tags.input_tags.allow_nan = true;
        tags
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float> Fit<F> for MaxAbsScaler {
    fn fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.fitted = None;
        self.update(x)
    }
}

impl<F: Float> PartialFit<F> for MaxAbsScaler {
    fn partial_fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.update(x)
    }
}

impl<F: Float> Transform<F> for MaxAbsScaler {
    /// `X / scale_`, clipped to `[-1, 1]` with `clip`.
    fn transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        Self::check_input(x, true)?;
        check_n_features(NAME, fitted.n_features_in, x.ncols())?;
        let mut out = x.to_owned();
        apply_per_feature(&mut out, &fitted.scale, |v, s| v / s)?;
        if self.clip {
            clip(&mut out, -1.0, 1.0);
        }
        Ok(out)
    }
}

impl<F: Float> InverseTransform<F> for MaxAbsScaler {
    /// `X * scale_`. As in scikit-learn, the number of features is not
    /// checked: NumPy broadcasting rules apply.
    fn inverse_transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        Self::check_input(x, false)?;
        let mut out = x.to_owned();
        apply_per_feature(&mut out, &fitted.scale, |v, s| v * s)?;
        Ok(out)
    }
}

impl FeatureNamesOut for MaxAbsScaler {
    fn get_feature_names_out(&self, input_features: Option<&[String]>) -> Result<Vec<String>> {
        check_is_fitted(self, None)?;
        check_feature_names_in(self.fitted()?.n_features_in, input_features)
    }
}

impl DynEstimator for MaxAbsScaler {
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
    fn scales_by_the_maximum_absolute_value() {
        let x = array![[1.0, -4.0, 0.0], [-2.0, 2.0, 0.0]];
        let mut scaler = MaxAbsScaler::new();
        let out = scaler.fit_transform(x.view()).unwrap();
        assert_eq!(out, array![[0.5, -1.0, 0.0], [-1.0, 0.5, 0.0]]);
        assert_eq!(scaler.scale().unwrap().to_vec(), vec![2.0, 4.0, 1.0]);
    }
}
