//! Core abstractions of ferrikit.
//!
//! This crate holds the errors, warnings, estimator contract, parameters,
//! tags, input validation, target types, NumPy-compatible random numbers and
//! model files shared by every ferrikit crate. It will also hold
//! configuration. See `docs/architecture.md` in the repository.

pub mod capability;
pub mod data;
pub mod dynamic;
pub mod error;
pub mod estimator;
mod json;
pub mod model_file;
pub mod multiclass;
pub mod params;
pub mod pyfmt;
pub mod random;
pub mod tags;
pub mod validation;
pub mod warning;

pub use capability::{
    FeatureNamesOut, Fit, FitSupervised, FitTransform, InverseTransform, PartialFit, Predict,
    PredictProba, Probabilities, Score, Transform,
};
pub use data::{Float, Label, LabelKind};
pub use error::{Error, Result};
pub use estimator::{
    Estimator, clone, get_tags, is_classifier, is_clusterer, is_outlier_detector, is_regressor,
};
pub use params::{Param, ParamValue};
pub use random::{RandomState, Seed, SharedRandomState, check_random_state};
pub use tags::{
    ClassifierTags, EstimatorType, InputTags, RegressorTags, Tags, TargetTags, TransformerTags,
};
pub use warning::{Warning, WarningHandler, capture_warnings, set_warning_handler, warn};

/// Version of scikit-learn whose public API ferrikit reimplements.
pub const SKLEARN_REFERENCE_VERSION: &str = "1.9.1";
