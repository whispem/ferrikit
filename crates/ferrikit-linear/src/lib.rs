//! Linear and baseline estimators of ferrikit.
//!
//! The crate groups `sklearn.linear_model`, `sklearn.svm`,
//! `sklearn.kernel_ridge`, `sklearn.discriminant_analysis`,
//! `sklearn.naive_bayes`, `sklearn.isotonic`, `sklearn.dummy` and
//! `sklearn.calibration`. Only `sklearn.dummy`, `GaussianNB` of
//! `sklearn.naive_bayes` and part of `sklearn.linear_model` have content
//! yet; [`loss`] holds the losses the linear models are fitted with.

pub mod dummy;
pub mod linear_model;
pub mod loss;
pub mod naive_bayes;
