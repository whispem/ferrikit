//! Metrics, as `sklearn.metrics`.

mod classification;
mod confusion;
mod log_loss;
mod prf;
mod regression;
mod scoring;

pub use classification::accuracy_score;
pub use confusion::{
    Normalize, balanced_accuracy_score, confusion_matrix, multilabel_confusion_matrix,
};
pub use log_loss::log_loss;
pub use prf::{
    Average, PrecisionRecallFscoreSupport, PrfOptions, ZeroDivision, f1_score, fbeta_score,
    precision_recall_fscore_support, precision_score, recall_score,
};
pub use regression::{
    MetricValue, Multioutput, explained_variance_score, max_error, mean_absolute_error,
    mean_absolute_percentage_error, mean_squared_error, median_absolute_error, r2_score,
    root_mean_squared_error,
};
pub use scoring::{classifier_score, regressor_score};
