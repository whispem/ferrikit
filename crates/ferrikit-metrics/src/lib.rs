//! Metrics, as `sklearn.metrics`.

mod classification;
mod regression;

pub use classification::accuracy_score;
pub use regression::{MetricValue, Multioutput, r2_score};
