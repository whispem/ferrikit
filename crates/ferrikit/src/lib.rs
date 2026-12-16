//! ferrikit reimplements the public API of scikit-learn in Rust.
//!
//! Modules follow the scikit-learn module names. The status of every
//! scikit-learn symbol is listed in `docs/inventory/compatibility-matrix.md`
//! in the repository.

pub use ferrikit_core::SKLEARN_REFERENCE_VERSION;

/// Estimator contract and capability traits, as `sklearn.base`.
pub mod base {
    pub use ferrikit_core::{
        Estimator, FeatureNamesOut, Fit, FitSupervised, FitTransform, InverseTransform, Param,
        ParamValue, PartialFit, Predict, PredictProba, Probabilities, Score, Transform, clone,
        is_classifier, is_clusterer, is_outlier_detector, is_regressor,
    };
}

/// Errors and warnings, as `sklearn.exceptions`.
pub mod exceptions {
    pub use ferrikit_core::{
        Error, Result, Warning, WarningHandler, capture_warnings, set_warning_handler, warn,
    };
}

/// Utilities, as `sklearn.utils`.
pub mod utils {
    pub use ferrikit_core::random::{RandomState, Seed, SharedRandomState, check_random_state};
    pub use ferrikit_core::validation::{
        assert_all_finite, check_array, check_consistent_length, check_scalar, check_x_y,
    };
    pub use ferrikit_core::{
        ClassifierTags, EstimatorType, Float, InputTags, Label, RegressorTags, Tags, TargetTags,
        TransformerTags, get_tags,
    };

    /// Input validation, as `sklearn.utils.validation`.
    pub mod validation {
        pub use ferrikit_core::validation::*;
    }

    /// Target types and class labels, as `sklearn.utils.multiclass`.
    pub mod multiclass {
        pub use ferrikit_core::multiclass::*;
    }
}

/// Preprocessing estimators, as `sklearn.preprocessing`.
pub mod preprocessing {
    pub use ferrikit_preprocessing::*;
}

/// Metrics, as `sklearn.metrics`.
pub mod metrics {
    pub use ferrikit_metrics::*;
}

/// Linear models, as `sklearn.linear_model`.
pub mod linear_model {
    pub use ferrikit_linear::linear_model::*;
}

/// Model files: estimators fitted with scikit-learn and exported with
/// `python/ferrikit_export.py`, loaded with the `from_model_file`
/// constructors of the estimators. This module is a ferrikit extension;
/// scikit-learn has no counterpart.
pub mod model_file {
    pub use ferrikit_core::model_file::*;
}

/// Baseline estimators, as `sklearn.dummy`.
pub mod dummy {
    pub use ferrikit_linear::dummy::*;
}
