//! Linear and baseline estimators of ferrikit.
//!
//! The crate groups `sklearn.linear_model`, `sklearn.svm`,
//! `sklearn.kernel_ridge`, `sklearn.discriminant_analysis`,
//! `sklearn.isotonic`, `sklearn.dummy` and `sklearn.calibration`. Only
//! `sklearn.dummy` and part of `sklearn.linear_model` have content yet.

pub mod dummy;
pub mod linear_model;
