//! Preprocessing estimators, as `sklearn.preprocessing`.

mod common;
mod max_abs_scaler;
mod min_max_scaler;
mod moments;
mod robust_scaler;
mod standard_scaler;

pub use max_abs_scaler::MaxAbsScaler;
pub use min_max_scaler::MinMaxScaler;
pub use robust_scaler::RobustScaler;
pub use standard_scaler::{SamplesSeen, StandardScaler};
