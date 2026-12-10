//! Metrics, as `sklearn.metrics`.

mod classification;
mod regression;
mod scoring;

pub use classification::accuracy_score;
pub use regression::{
    MetricValue, Multioutput, explained_variance_score, max_error, mean_absolute_error,
    mean_absolute_percentage_error, mean_squared_error, median_absolute_error, r2_score,
    root_mean_squared_error,
};
pub use scoring::{classifier_score, regressor_score};
