//! Core abstractions of ferrikit.
//!
//! This crate holds the errors and warnings shared by every ferrikit crate.
//! It will also hold the estimator traits, parameters, input validation,
//! configuration and random state. See `docs/architecture.md` in the
//! repository.

pub mod error;
pub mod pyfmt;
pub mod tags;
pub mod warning;

pub use error::{Error, Result};
pub use tags::{
    ClassifierTags, EstimatorType, InputTags, RegressorTags, Tags, TargetTags, TransformerTags,
};
pub use warning::{Warning, WarningHandler, capture_warnings, set_warning_handler, warn};

/// Version of scikit-learn whose public API ferrikit reimplements.
pub const SKLEARN_REFERENCE_VERSION: &str = "1.9.1";
