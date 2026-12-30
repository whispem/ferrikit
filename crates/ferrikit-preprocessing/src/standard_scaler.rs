//! `sklearn.preprocessing.StandardScaler`.

use ferrikit_core::dynamic::{
    DynEstimator, FeatureArray, Features, FitParams, Target, sample_weight_as,
};
use ferrikit_core::model_file::{Attribute, ModelFile};
use ferrikit_core::validation::{
    CheckOptions, Finiteness, check_array, check_feature_names_in, check_is_fitted,
    check_n_features, check_sample_weight,
};
use ferrikit_core::{
    Error, Estimator, FeatureNamesOut, Fit, Float, InverseTransform, Param, ParamValue, PartialFit,
    Result, Tags, Transform,
};
use ferrikit_core::{transform_features, with_features};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::common::{apply_per_feature, model_vector};
use crate::moments::{incremental_mean_and_var, sqrt_warning_on_invalid};

const NAME: &str = "StandardScaler";

/// Number of samples seen by a fitted [`StandardScaler`], as
/// `n_samples_seen_`.
///
/// scikit-learn stores one value when every feature has seen the same number
/// of samples, and one value per feature otherwise. With sample weights the
/// values are sums of weights.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplesSeen {
    /// Same count for every feature.
    Uniform(f64),
    /// Count per feature, when missing values differ between features.
    PerFeature(Array1<f64>),
}

#[derive(Debug, Clone, PartialEq)]
struct Fitted {
    n_features_in: usize,
    mean: Option<Array1<f64>>,
    var: Option<Array1<f64>>,
    scale: Option<Array1<f64>>,
    n_samples_seen: Array1<f64>,
}

/// Standardizes features by removing the mean and scaling to unit variance,
/// as `sklearn.preprocessing.StandardScaler`.
///
/// Statistics are computed in `f64` and ignore NaN values, which are kept
/// as NaN by [`Transform::transform`]. Features with zero or near-zero
/// variance get a scale of 1.
#[derive(Debug, Clone, PartialEq)]
pub struct StandardScaler {
    /// `copy`. Kept for parameter compatibility: ferrikit transformations
    /// always return a new array.
    pub copy: bool,
    /// Center the data before scaling.
    pub with_mean: bool,
    /// Scale the data to unit variance.
    pub with_std: bool,
    fitted: Option<Fitted>,
}

impl Default for StandardScaler {
    fn default() -> Self {
        Self {
            copy: true,
            with_mean: true,
            with_std: true,
            fitted: None,
        }
    }
}

impl StandardScaler {
    /// A scaler with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `copy`.
    pub fn copy(mut self, copy: bool) -> Self {
        self.copy = copy;
        self
    }

    /// Sets `with_mean`.
    pub fn with_mean(mut self, with_mean: bool) -> Self {
        self.with_mean = with_mean;
        self
    }

    /// Sets `with_std`.
    pub fn with_std(mut self, with_std: bool) -> Self {
        self.with_std = with_std;
        self
    }

    fn fitted(&self) -> Result<&Fitted> {
        self.fitted.as_ref().ok_or_else(|| Error::not_fitted(NAME))
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.n_features_in)
    }

    /// Per-feature mean, as `mean_`. `None` when both `with_mean` and
    /// `with_std` are `false`.
    pub fn mean(&self) -> Result<Option<ArrayView1<'_, f64>>> {
        Ok(self.fitted()?.mean.as_ref().map(|a| a.view()))
    }

    /// Per-feature variance, as `var_`. `None` when `with_std` is `false`.
    pub fn var(&self) -> Result<Option<ArrayView1<'_, f64>>> {
        Ok(self.fitted()?.var.as_ref().map(|a| a.view()))
    }

    /// Per-feature scale, as `scale_`. `None` when `with_std` is `false`.
    pub fn scale(&self) -> Result<Option<ArrayView1<'_, f64>>> {
        Ok(self.fitted()?.scale.as_ref().map(|a| a.view()))
    }

    /// Number of samples seen, as `n_samples_seen_`.
    pub fn n_samples_seen(&self) -> Result<SamplesSeen> {
        let counts = &self.fitted()?.n_samples_seen;
        Ok(match counts.first() {
            Some(first) if counts.iter().all(|c| c == first) => SamplesSeen::Uniform(*first),
            _ => SamplesSeen::PerFeature(counts.clone()),
        })
    }

    /// Builds a fitted scaler from a model file exported from scikit-learn,
    /// as described in [`ferrikit_core::model_file`].
    ///
    /// The parameters are set with [`Estimator::set_param`] and the
    /// attributes `mean_`, `var_`, `scale_`, `n_samples_seen_` and
    /// `n_features_in_` are checked for consistency with them.
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        file.expect(
            NAME,
            &[
                "mean_",
                "var_",
                "scale_",
                "n_samples_seen_",
                "n_features_in_",
            ],
            &[],
        )?;
        let mut scaler = Self::new();
        file.apply_params(&mut scaler)?;
        let n_features_in = file.usize("n_features_in_")?;
        let invalid =
            |message: String| Error::invalid_input(format!("Invalid model file: {message}"));
        let vector = |name: &str, present: bool| model_vector(file, name, n_features_in, present);
        let mean = vector("mean_", scaler.with_mean || scaler.with_std)?;
        let var = vector("var_", scaler.with_std)?;
        let scale = vector("scale_", scaler.with_std)?;
        let counts = file.numeric("n_samples_seen_")?;
        let n_samples_seen = match counts.shape() {
            [] => Array1::from_elem(n_features_in, counts[[]]),
            [n] if *n == n_features_in => counts.into_dimensionality().expect("one dimension"),
            _ => {
                return Err(invalid(format!(
                    "`n_samples_seen_` must be a number or have the shape ({n_features_in},)."
                )));
            }
        };
        scaler.fitted = Some(Fitted {
            n_features_in,
            mean,
            var,
            scale,
            n_samples_seen,
        });
        Ok(scaler)
    }

    /// Fits with sample weights, as `fit(X, sample_weight=...)`.
    pub fn fit_with_sample_weight<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
    ) -> Result<()> {
        self.fitted = None;
        self.partial_fit_with_sample_weight(x, sample_weight)
    }

    /// Updates the statistics with one batch and sample weights, as
    /// `partial_fit(X, sample_weight=...)`.
    pub fn partial_fit_with_sample_weight<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        sample_weight: Option<ArrayView1<'_, F>>,
    ) -> Result<()> {
        let options = CheckOptions {
            ensure_all_finite: Finiteness::AllowNan,
            input_name: "X".to_owned(),
            ..CheckOptions::for_estimator(NAME)
        };
        check_array(x, &options)?;
        if let Some(previous) = &self.fitted {
            check_n_features(NAME, previous.n_features_in, x.ncols())?;
        }
        let sample_weight = match sample_weight {
            Some(weights) => Some(check_sample_weight(Some(weights), x.nrows())?),
            None => None,
        };
        let n_features = x.ncols();
        let zeros = Array1::<f64>::zeros(n_features);
        let (last_mean, last_var, last_count) = match &self.fitted {
            Some(previous) => (
                previous.mean.clone().unwrap_or_else(|| zeros.clone()),
                previous.var.clone(),
                continued_count(&previous.n_samples_seen, sample_weight.is_some(), F::DTYPE),
            ),
            None => (
                zeros.clone(),
                self.with_std.then(|| zeros.clone()),
                zeros.clone(),
            ),
        };

        let (mean, var, n_samples_seen) = if !self.with_mean && !self.with_std {
            // scikit-learn counts the non-missing values and ignores the
            // weights in this case.
            let non_missing = x.map_axis(Axis(0), |column| {
                column.iter().filter(|v| !v.is_nan()).count() as f64
            });
            (None, None, last_count + non_missing)
        } else {
            let moments = incremental_mean_and_var(
                x,
                &last_mean,
                last_var.as_ref(),
                &last_count,
                sample_weight.as_ref().map(|a| a.view()),
            );
            (Some(moments.mean), moments.var, moments.count)
        };

        let scale = if self.with_std {
            let var = var.as_ref().ok_or_else(|| {
                Error::unsupported("StandardScaler partial_fit enabling with_std")
            })?;
            let mean = mean.as_ref().unwrap_or(&zeros);
            let mut scale = sqrt_warning_on_invalid(var);
            for j in 0..n_features {
                if is_constant_feature(var[j], mean[j], n_samples_seen[j]) {
                    scale[j] = 1.0;
                }
            }
            Some(scale)
        } else {
            None
        };

        self.fitted = Some(Fitted {
            n_features_in: n_features,
            mean,
            var,
            scale,
            n_samples_seen,
        });
        Ok(())
    }

    fn validate_for_transform<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<&Fitted> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let options = CheckOptions {
            ensure_all_finite: Finiteness::AllowNan,
            input_name: "X".to_owned(),
            ..CheckOptions::for_estimator(NAME)
        };
        check_array(x, &options)?;
        check_n_features(NAME, fitted.n_features_in, x.ncols())?;
        Ok(fitted)
    }
}

/// Detects features whose variance is within rounding error of zero, as
/// `sklearn.preprocessing._data._is_constant_feature`.
fn is_constant_feature(var: f64, mean: f64, n_samples: f64) -> bool {
    let eps = f64::EPSILON;
    let mean_term = n_samples * mean * eps;
    var <= n_samples * eps * var + mean_term * mean_term
}

/// The count that a further `partial_fit` starts from. scikit-learn stores
/// a count shared by every feature as a scalar and, before updating it,
/// repeats it per feature with the dtype of the new counts: `int64` without
/// sample weights, which truncates a sum of weights, and the dtype of `X`
/// with them.
fn continued_count(counts: &Array1<f64>, weighted: bool, dtype: &str) -> Array1<f64> {
    let uniform = counts.iter().all(|c| Some(c) == counts.first());
    if !uniform {
        counts.clone()
    } else if !weighted {
        counts.mapv(f64::trunc)
    } else if dtype == "float32" {
        counts.mapv(|c| f64::from(c as f32))
    } else {
        counts.clone()
    }
}

fn require<'a>(value: &'a Option<Array1<f64>>, attribute: &str) -> Result<&'a Array1<f64>> {
    value.as_ref().ok_or_else(|| {
        Error::unsupported(format!(
            "StandardScaler using {attribute} after fitting without it"
        ))
    })
}

impl Estimator for StandardScaler {
    /// The model file of the fitted scaler. Integral sample counts are
    /// written as integers.
    fn model_file(&self) -> Option<Result<ModelFile>> {
        Some(self.fitted().and_then(|fitted| {
            let counts = &fitted.n_samples_seen;
            let samples_seen = match counts.first() {
                Some(first) if counts.iter().all(|c| c == first) => {
                    crate::common::count_attribute(*first)
                }
                // scikit-learn counts per feature in a float64 array.
                _ => Attribute::floats(counts.clone().into_dyn()),
            };
            ModelFile::of_estimator(
                self,
                vec![
                    (
                        "mean_",
                        crate::common::vector_attribute(fitted.mean.as_ref()),
                    ),
                    ("var_", crate::common::vector_attribute(fitted.var.as_ref())),
                    (
                        "scale_",
                        crate::common::vector_attribute(fitted.scale.as_ref()),
                    ),
                    ("n_samples_seen_", samples_seen),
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
            Param::new("with_mean", self.with_mean, true),
            Param::new("with_std", self.with_std, true),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let value = value.expect_bool(NAME, name)?;
        match name {
            "copy" => self.copy = value,
            "with_mean" => self.with_mean = value,
            "with_std" => self.with_std = value,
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

    /// Tags of scikit-learn 1.9.1, except `input_tags.sparse` and
    /// `array_api_support`, which are `false` because ferrikit does not
    /// support sparse input or the array API.
    fn tags(&self) -> Tags {
        let mut tags = Tags::base().transformer_mixin();
        tags.input_tags.allow_nan = true;
        if let Some(transformer_tags) = tags.transformer_tags.as_mut() {
            transformer_tags.preserves_dtype = vec!["float64".to_owned(), "float32".to_owned()];
        }
        tags
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }
}

impl<F: Float> Fit<F> for StandardScaler {
    fn fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.fit_with_sample_weight(x, None)
    }
}

impl<F: Float> PartialFit<F> for StandardScaler {
    fn partial_fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.partial_fit_with_sample_weight(x, None)
    }
}

impl<F: Float> Transform<F> for StandardScaler {
    fn transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        let fitted = self.validate_for_transform(x)?;
        let mut out = x.to_owned();
        if self.with_mean {
            apply_per_feature(&mut out, require(&fitted.mean, "mean_")?, |v, m| v - m)?;
        }
        if self.with_std {
            apply_per_feature(&mut out, require(&fitted.scale, "scale_")?, |v, s| v / s)?;
        }
        Ok(out)
    }
}

impl<F: Float> InverseTransform<F> for StandardScaler {
    /// As in scikit-learn, the number of features is not checked: NumPy
    /// broadcasting rules apply.
    fn inverse_transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let options = CheckOptions {
            ensure_all_finite: Finiteness::AllowNan,
            ..CheckOptions::default()
        };
        check_array(x, &options)?;
        let mut out = x.to_owned();
        if self.with_std {
            apply_per_feature(&mut out, require(&fitted.scale, "scale_")?, |v, s| v * s)?;
        }
        if self.with_mean {
            apply_per_feature(&mut out, require(&fitted.mean, "mean_")?, |v, m| v + m)?;
        }
        Ok(out)
    }
}

impl FeatureNamesOut for StandardScaler {
    fn get_feature_names_out(&self, input_features: Option<&[String]>) -> Result<Vec<String>> {
        check_is_fitted(self, None)?;
        check_feature_names_in(self.fitted()?.n_features_in, input_features)
    }
}

impl DynEstimator for StandardScaler {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let _ = y;
        with_features!(x, |x| {
            let weights = sample_weight_as(params);
            self.fit_with_sample_weight(x, weights.as_ref().map(|w| w.view()))
        })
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
    fn standardizes_columns() {
        let x = array![[1.0, 10.0], [3.0, 30.0]];
        let mut scaler = StandardScaler::new();
        let out = scaler.fit_transform(x.view()).unwrap();
        assert_eq!(out, array![[-1.0, -1.0], [1.0, 1.0]]);
        assert_eq!(scaler.inverse_transform(out.view()).unwrap(), x);
    }

    #[test]
    fn unfitted_scaler_reports_not_fitted() {
        let scaler = StandardScaler::new();
        let x = array![[1.0]];
        assert!(matches!(
            Transform::<f64>::transform(&scaler, x.view()),
            Err(Error::NotFitted { .. })
        ));
        assert!(matches!(scaler.mean(), Err(Error::NotFitted { .. })));
    }

    #[test]
    fn clone_unfitted_drops_the_state() {
        let mut scaler = StandardScaler::new().with_mean(false);
        Fit::<f64>::fit(&mut scaler, array![[1.0], [2.0]].view()).unwrap();
        let copy = scaler.clone_unfitted();
        assert!(!copy.is_fitted());
        assert_eq!(copy.repr(), "StandardScaler(with_mean=False)");
    }

    #[test]
    fn constant_feature_detection() {
        assert!(is_constant_feature(0.0, 5.0, 3.0));
        assert!(!is_constant_feature(1.0, 5.0, 3.0));
    }
}
