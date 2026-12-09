//! ferrikit reimplements the public API of scikit-learn in Rust.
//!
//! Modules follow the scikit-learn module names. No estimator is implemented
//! yet. The status of every scikit-learn symbol is listed in
//! `docs/inventory/compatibility-matrix.md` in the repository.

pub use ferrikit_core::SKLEARN_REFERENCE_VERSION;

/// Estimator contract, as `sklearn.base`.
pub mod base {
    pub use ferrikit_core::{
        Estimator, Param, ParamValue, clone, is_classifier, is_clusterer, is_outlier_detector,
        is_regressor,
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
    pub use ferrikit_core::{
        ClassifierTags, EstimatorType, InputTags, RegressorTags, Tags, TargetTags, TransformerTags,
        get_tags,
    };
}
