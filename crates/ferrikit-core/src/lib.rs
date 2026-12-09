//! Core abstractions of ferrikit.
//!
//! This crate holds the errors shared by every ferrikit crate. It will also
//! hold the warnings, estimator traits, parameters, input validation,
//! configuration and random state. See `docs/architecture.md` in the
//! repository.

pub mod error;

pub use error::{Error, Result};

/// Version of scikit-learn whose public API ferrikit reimplements.
pub const SKLEARN_REFERENCE_VERSION: &str = "1.9.1";
