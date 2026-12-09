//! Core abstractions of ferrikit.
//!
//! This crate will hold the estimator traits, parameters, errors, input
//! validation, configuration and random state shared by every ferrikit crate.
//! See `docs/architecture.md` in the repository.

/// Version of scikit-learn whose public API ferrikit reimplements.
pub const SKLEARN_REFERENCE_VERSION: &str = "1.9.1";
