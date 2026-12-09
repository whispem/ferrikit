//! Estimator tags.
//!
//! Tags describe the capabilities and requirements of an estimator. They
//! mirror the dataclasses of `sklearn.utils._tags`. The mixin methods of
//! [`Tags`] reproduce the changes made by the `__sklearn_tags__` method of
//! each scikit-learn mixin, so that an estimator built from
//! `ClassifierMixin` and `BaseEstimator` in scikit-learn returns
//! `Tags::base().classifier_mixin()` in ferrikit.

/// Kind of estimator, as `Tags.estimator_type` in scikit-learn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EstimatorType {
    /// `"classifier"`.
    Classifier,
    /// `"regressor"`.
    Regressor,
    /// `"clusterer"`.
    Clusterer,
    /// `"density_estimator"`.
    DensityEstimator,
    /// `"outlier_detector"`.
    OutlierDetector,
}

impl EstimatorType {
    /// Value of `Tags.estimator_type` in scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Classifier => "classifier",
            Self::Regressor => "regressor",
            Self::Clusterer => "clusterer",
            Self::DensityEstimator => "density_estimator",
            Self::OutlierDetector => "outlier_detector",
        }
    }
}

/// Tags for the input data, as `sklearn.utils.InputTags`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct InputTags {
    /// Accepts one-dimensional input.
    pub one_d_array: bool,
    /// Accepts two-dimensional input.
    pub two_d_array: bool,
    /// Accepts three-dimensional input.
    pub three_d_array: bool,
    /// Accepts sparse input.
    pub sparse: bool,
    /// Accepts categorical input.
    pub categorical: bool,
    /// Accepts string input.
    pub string: bool,
    /// Accepts dictionaries as input.
    pub dict: bool,
    /// Requires non-negative input.
    pub positive_only: bool,
    /// Accepts missing values encoded as NaN.
    pub allow_nan: bool,
    /// Expects a pairwise matrix, such as a precomputed kernel.
    pub pairwise: bool,
}

impl Default for InputTags {
    fn default() -> Self {
        Self {
            one_d_array: false,
            two_d_array: true,
            three_d_array: false,
            sparse: false,
            categorical: false,
            string: false,
            dict: false,
            positive_only: false,
            allow_nan: false,
            pairwise: false,
        }
    }
}

/// Tags for the target, as `sklearn.utils.TargetTags`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TargetTags {
    /// `fit` requires a target.
    pub required: bool,
    /// Accepts one-dimensional labels.
    pub one_d_labels: bool,
    /// Accepts two-dimensional labels.
    pub two_d_labels: bool,
    /// Requires non-negative targets.
    pub positive_only: bool,
    /// Accepts multi-output targets.
    pub multi_output: bool,
    /// Accepts single-output targets.
    pub single_output: bool,
}

impl TargetTags {
    /// Target tags with the scikit-learn defaults. `required` has no default
    /// in scikit-learn.
    pub fn new(required: bool) -> Self {
        Self {
            required,
            one_d_labels: false,
            two_d_labels: false,
            positive_only: false,
            multi_output: false,
            single_output: true,
        }
    }
}

/// Tags for transformers, as `sklearn.utils.TransformerTags`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TransformerTags {
    /// Data types that `transform` preserves, by NumPy name.
    pub preserves_dtype: Vec<String>,
}

impl Default for TransformerTags {
    fn default() -> Self {
        Self {
            preserves_dtype: vec!["float64".to_owned()],
        }
    }
}

/// Tags for classifiers, as `sklearn.utils.ClassifierTags`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ClassifierTags {
    /// The classifier is expected to score poorly on the common test data.
    pub poor_score: bool,
    /// Supports multi-class targets.
    pub multi_class: bool,
    /// Supports multi-label targets.
    pub multi_label: bool,
}

impl Default for ClassifierTags {
    fn default() -> Self {
        Self {
            poor_score: false,
            multi_class: true,
            multi_label: false,
        }
    }
}

/// Tags for regressors, as `sklearn.utils.RegressorTags`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RegressorTags {
    /// The regressor is expected to score poorly on the common test data.
    pub poor_score: bool,
}

/// Tags of an estimator, as `sklearn.utils.Tags`.
///
/// The private `_skip_test` field of scikit-learn is not reproduced.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Tags {
    /// Kind of estimator.
    pub estimator_type: Option<EstimatorType>,
    /// Target tags.
    pub target_tags: TargetTags,
    /// Transformer tags, for transformers only.
    pub transformer_tags: Option<TransformerTags>,
    /// Classifier tags, for classifiers only.
    pub classifier_tags: Option<ClassifierTags>,
    /// Regressor tags, for regressors only.
    pub regressor_tags: Option<RegressorTags>,
    /// Supports the array API.
    pub array_api_support: bool,
    /// Skips input validation.
    pub no_validation: bool,
    /// Results are not deterministic.
    pub non_deterministic: bool,
    /// Must be fitted before use.
    pub requires_fit: bool,
    /// Input tags.
    pub input_tags: InputTags,
}

impl Tags {
    /// Tags returned by `BaseEstimator.__sklearn_tags__`.
    pub fn base() -> Self {
        Self {
            estimator_type: None,
            target_tags: TargetTags::new(false),
            transformer_tags: None,
            classifier_tags: None,
            regressor_tags: None,
            array_api_support: false,
            no_validation: false,
            non_deterministic: false,
            requires_fit: true,
            input_tags: InputTags::default(),
        }
    }

    /// Applies the changes of `ClassifierMixin.__sklearn_tags__`.
    pub fn classifier_mixin(mut self) -> Self {
        self.estimator_type = Some(EstimatorType::Classifier);
        self.classifier_tags = Some(ClassifierTags::default());
        self.target_tags.required = true;
        self
    }

    /// Applies the changes of `RegressorMixin.__sklearn_tags__`.
    pub fn regressor_mixin(mut self) -> Self {
        self.estimator_type = Some(EstimatorType::Regressor);
        self.regressor_tags = Some(RegressorTags::default());
        self.target_tags.required = true;
        self
    }

    /// Applies the changes of `ClusterMixin.__sklearn_tags__`.
    pub fn cluster_mixin(mut self) -> Self {
        self.estimator_type = Some(EstimatorType::Clusterer);
        if let Some(transformer_tags) = self.transformer_tags.as_mut() {
            transformer_tags.preserves_dtype.clear();
        }
        self
    }

    /// Applies the changes of `TransformerMixin.__sklearn_tags__`.
    pub fn transformer_mixin(mut self) -> Self {
        self.transformer_tags = Some(TransformerTags::default());
        self
    }

    /// Applies the changes of `DensityMixin.__sklearn_tags__`.
    pub fn density_mixin(mut self) -> Self {
        self.estimator_type = Some(EstimatorType::DensityEstimator);
        self
    }

    /// Applies the changes of `OutlierMixin.__sklearn_tags__`.
    pub fn outlier_mixin(mut self) -> Self {
        self.estimator_type = Some(EstimatorType::OutlierDetector);
        self
    }

    /// Applies the changes of `MultiOutputMixin.__sklearn_tags__`.
    pub fn multi_output_mixin(mut self) -> Self {
        self.target_tags.multi_output = true;
        self
    }
}

impl Default for Tags {
    fn default() -> Self {
        Self::base()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_mixin_requires_a_target() {
        let tags = Tags::base().classifier_mixin();
        assert_eq!(tags.estimator_type, Some(EstimatorType::Classifier));
        assert!(tags.target_tags.required);
        assert_eq!(tags.classifier_tags, Some(ClassifierTags::default()));
    }

    #[test]
    fn cluster_mixin_clears_preserved_dtypes_only_when_already_a_transformer() {
        let transformer_first = Tags::base().transformer_mixin().cluster_mixin();
        assert_eq!(
            transformer_first.transformer_tags,
            Some(TransformerTags {
                preserves_dtype: vec![]
            })
        );
        let cluster_first = Tags::base().cluster_mixin().transformer_mixin();
        assert_eq!(
            cluster_first.transformer_tags,
            Some(TransformerTags::default())
        );
    }

    #[test]
    fn estimator_type_names() {
        assert_eq!(
            EstimatorType::DensityEstimator.as_str(),
            "density_estimator"
        );
        assert_eq!(EstimatorType::OutlierDetector.as_str(), "outlier_detector");
    }
}
