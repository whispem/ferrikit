//! `sklearn.preprocessing.RobustScaler`.

use ferrikit_core::dynamic::{DynEstimator, FeatureArray, Features, FitParams, Target};
use ferrikit_core::model_file::{Attribute, ModelFile};
use ferrikit_core::validation::{
    CheckOptions, Finiteness, check_array, check_feature_names_in, check_is_fitted,
    check_n_features,
};
use ferrikit_core::{
    Error, Estimator, FeatureNamesOut, Fit, Float, InverseTransform, Param, ParamValue, Result,
    Tags, Transform,
};
use ferrikit_core::{transform_features, with_features};
use ferrikit_numeric::special::ndtri;
use ferrikit_numeric::stats::{median, percentile};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::common::{
    AllNanWarning, apply_per_feature, format_range, handle_zeros_in_scale, model_vector,
    nan_reduce_columns, parse_range, range_param, warn_all_nan,
};

const NAME: &str = "RobustScaler";

#[derive(Debug, Clone, PartialEq)]
struct Fitted {
    n_features_in: usize,
    center: Option<Array1<f64>>,
    scale: Option<Array1<f64>>,
}

/// Scales features with statistics that are robust to outliers, as
/// `sklearn.preprocessing.RobustScaler`: the median is removed and the data
/// is scaled by a quantile range.
///
/// Statistics are computed in `f64` and ignore NaN values, which are kept
/// as NaN by [`Transform::transform`].
#[derive(Debug, Clone, PartialEq)]
pub struct RobustScaler {
    /// Remove the median before scaling.
    pub with_centering: bool,
    /// Scale the data by the quantile range.
    pub with_scaling: bool,
    /// Percentiles `(q_min, q_max)` of the range, in `[0, 100]`.
    pub quantile_range: (f64, f64),
    /// `copy`. Kept for parameter compatibility: ferrikit transformations
    /// always return a new array.
    pub copy: bool,
    /// Divide the scale so that normally distributed features have unit
    /// variance.
    pub unit_variance: bool,
    fitted: Option<Fitted>,
}

impl Default for RobustScaler {
    fn default() -> Self {
        Self {
            with_centering: true,
            with_scaling: true,
            quantile_range: (25.0, 75.0),
            copy: true,
            unit_variance: false,
            fitted: None,
        }
    }
}

impl RobustScaler {
    /// A scaler with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `with_centering`.
    pub fn with_centering(mut self, with_centering: bool) -> Self {
        self.with_centering = with_centering;
        self
    }

    /// Sets `with_scaling`.
    pub fn with_scaling(mut self, with_scaling: bool) -> Self {
        self.with_scaling = with_scaling;
        self
    }

    /// Sets `quantile_range`.
    pub fn quantile_range(mut self, quantile_range: (f64, f64)) -> Self {
        self.quantile_range = quantile_range;
        self
    }

    /// Sets `copy`.
    pub fn copy(mut self, copy: bool) -> Self {
        self.copy = copy;
        self
    }

    /// Sets `unit_variance`.
    pub fn unit_variance(mut self, unit_variance: bool) -> Self {
        self.unit_variance = unit_variance;
        self
    }

    /// Builds a fitted scaler from a model file exported from scikit-learn,
    /// as described in [`ferrikit_core::model_file`].
    ///
    /// The parameters are set with [`Estimator::set_param`] and the
    /// attributes `center_`, `scale_` and `n_features_in_` are checked:
    /// `center_` is `None` without `with_centering` and `scale_` without
    /// `with_scaling`.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        file.expect(NAME, &["center_", "scale_", "n_features_in_"], &[])?;
        let mut scaler = Self::new();
        file.apply_params(&mut scaler)?;
        let n = file.usize("n_features_in_")?;
        scaler.fitted = Some(Fitted {
            n_features_in: n,
            center: model_vector(file, "center_", n, scaler.with_centering)?,
            scale: model_vector(file, "scale_", n, scaler.with_scaling)?,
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

    /// Median of each feature, ignoring NaN, as `center_`: `None` without
    /// `with_centering`.
    pub fn center(&self) -> Result<Option<ArrayView1<'_, f64>>> {
        Ok(self.fitted()?.center.as_ref().map(|c| c.view()))
    }

    /// Scale of each feature, as `scale_`: `None` without `with_scaling`.
    pub fn scale(&self) -> Result<Option<ArrayView1<'_, f64>>> {
        Ok(self.fitted()?.scale.as_ref().map(|s| s.view()))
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
}

/// `numpy.nanpercentile(column, (q_min, q_max))`, which warns once per
/// column of NaN values.
fn quantile_range_of<F: Float>(x: ArrayView2<'_, F>, (q_min, q_max): (f64, f64)) -> Array1<f64> {
    x.columns()
        .into_iter()
        .map(|column| {
            let present: Vec<f64> = column
                .iter()
                .map(|v| v.as_f64())
                .filter(|v| !v.is_nan())
                .collect();
            if present.is_empty() {
                warn_all_nan();
                f64::NAN
            } else {
                percentile(&present, q_max) - percentile(&present, q_min)
            }
        })
        .collect()
}

fn require<'a>(value: &'a Option<Array1<f64>>, attribute: &str) -> Result<&'a Array1<f64>> {
    value.as_ref().ok_or_else(|| {
        Error::unsupported(format!(
            "RobustScaler using {attribute} after fitting without it"
        ))
    })
}

impl Estimator for RobustScaler {
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            ModelFile::of_estimator(
                self,
                vec![
                    (
                        "center_",
                        crate::common::vector_attribute(fitted.center.as_ref()),
                    ),
                    (
                        "scale_",
                        crate::common::vector_attribute(fitted.scale.as_ref()),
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
            Param::new("with_centering", self.with_centering, true),
            Param::new("with_scaling", self.with_scaling, true),
            Param::new(
                "quantile_range",
                range_param(self.quantile_range),
                range_param((25.0, 75.0)),
            ),
            Param::new("copy", self.copy, true),
            Param::new("unit_variance", self.unit_variance, false),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "quantile_range" => self.quantile_range = parse_range(&value, NAME, name)?,
            "with_centering" => self.with_centering = value.expect_bool(NAME, name)?,
            "with_scaling" => self.with_scaling = value.expect_bool(NAME, name)?,
            "copy" => self.copy = value.expect_bool(NAME, name)?,
            "unit_variance" => self.unit_variance = value.expect_bool(NAME, name)?,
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

impl<F: Float> Fit<F> for RobustScaler {
    fn fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.fitted = None;
        Self::check_input(x, true)?;
        let (q_min, q_max) = self.quantile_range;
        if !(0.0 <= q_min && q_min <= q_max && q_max <= 100.0) {
            return Err(Error::invalid_input(format!(
                "Invalid quantile range: {}",
                format_range(self.quantile_range)
            )));
        }
        let center = self
            .with_centering
            .then(|| nan_reduce_columns(x, AllNanWarning::PerColumn, median));
        let scale = self.with_scaling.then(|| {
            let mut scale = quantile_range_of(x, self.quantile_range);
            // numpy.nanpercentile returns float64 for a tuple of quantiles,
            // even for float32 input, so the threshold is the float64 one.
            handle_zeros_in_scale::<f64>(&mut scale);
            if self.unit_variance {
                let adjust = ndtri(q_max / 100.0) - ndtri(q_min / 100.0);
                scale.mapv_inplace(|s| s / adjust);
            }
            scale
        });
        self.fitted = Some(Fitted {
            n_features_in: x.ncols(),
            center,
            scale,
        });
        Ok(())
    }
}

impl<F: Float> Transform<F> for RobustScaler {
    /// `(X - center_) / scale_`, each step only when enabled.
    fn transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        Self::check_input(x, true)?;
        check_n_features(NAME, fitted.n_features_in, x.ncols())?;
        let mut out = x.to_owned();
        if self.with_centering {
            apply_per_feature(&mut out, require(&fitted.center, "center_")?, |v, c| v - c)?;
        }
        if self.with_scaling {
            apply_per_feature(&mut out, require(&fitted.scale, "scale_")?, |v, s| v / s)?;
        }
        Ok(out)
    }
}

impl<F: Float> InverseTransform<F> for RobustScaler {
    /// `X * scale_ + center_`, each step only when enabled. As in
    /// scikit-learn, the number of features is not checked: NumPy
    /// broadcasting rules apply.
    fn inverse_transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        Self::check_input(x, false)?;
        let mut out = x.to_owned();
        if self.with_scaling {
            apply_per_feature(&mut out, require(&fitted.scale, "scale_")?, |v, s| v * s)?;
        }
        if self.with_centering {
            apply_per_feature(&mut out, require(&fitted.center, "center_")?, |v, c| v + c)?;
        }
        Ok(out)
    }
}

impl FeatureNamesOut for RobustScaler {
    fn get_feature_names_out(&self, input_features: Option<&[String]>) -> Result<Vec<String>> {
        check_is_fitted(self, None)?;
        check_feature_names_in(self.fitted()?.n_features_in, input_features)
    }
}

impl DynEstimator for RobustScaler {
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
    fn centers_on_the_median_and_scales_by_the_interquartile_range() {
        let x = array![[1.0], [2.0], [3.0], [4.0], [100.0]];
        let mut scaler = RobustScaler::new();
        let out = scaler.fit_transform(x.view()).unwrap();
        assert_eq!(scaler.center().unwrap().unwrap().to_vec(), vec![3.0]);
        assert_eq!(scaler.scale().unwrap().unwrap().to_vec(), vec![2.0]);
        assert_eq!(out.column(0).to_vec(), vec![-1.0, -0.5, 0.0, 0.5, 48.5]);
    }

    #[test]
    fn invalid_quantile_range_is_rejected() {
        let mut scaler = RobustScaler::new().quantile_range((80.0, 20.0));
        let error = Fit::<f64>::fit(&mut scaler, array![[1.0]].view()).unwrap_err();
        assert_eq!(error.to_string(), "Invalid quantile range: (80.0, 20.0)");
    }
}
