//! Metrics, as `sklearn.metrics`.

mod classification;
mod regression;
mod scoring;

pub use classification::accuracy_score;
pub use regression::{MetricValue, Multioutput, r2_score};
pub use scoring::{classifier_score, regressor_score};
