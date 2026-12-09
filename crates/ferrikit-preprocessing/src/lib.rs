//! Preprocessing estimators, as `sklearn.preprocessing`.

mod moments;
mod standard_scaler;

pub use standard_scaler::{SamplesSeen, StandardScaler};
