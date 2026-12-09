//! Core abstractions of ferrikit.
//!
//! This crate holds the errors, warnings, estimator contract, parameters,
//! tags, input validation and target types shared by every ferrikit crate.
//! It will also hold configuration and random state. See
//! `docs/architecture.md` in the repository.

pub mod capability;
pub mod data;
pub mod error;
pub mod estimator;
pub mod multiclass;
pub mod params;
pub mod pyfmt;
pub mod tags;
pub mod validation;
pub mod warning;

pub use capability::{FeatureNamesOut, Fit, FitTransform, InverseTransform, PartialFit, Transform};
pub use data::{Float, Label, LabelKind};
pub use error::{Error, Result};
pub use estimator::{
    Estimator, clone, get_tags, is_classifier, is_clusterer, is_outlier_detector, is_regressor,
};
pub use params::{Param, ParamValue};
pub use tags::{
    ClassifierTags, EstimatorType, InputTags, RegressorTags, Tags, TargetTags, TransformerTags,
};
pub use warning::{Warning, WarningHandler, capture_warnings, set_warning_handler, warn};

/// Version of scikit-learn whose public API ferrikit reimplements.
pub const SKLEARN_REFERENCE_VERSION: &str = "1.9.1";
