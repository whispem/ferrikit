//! Baseline estimators, as `sklearn.dummy`.

mod regressor;

pub use regressor::{DummyRegressor, RegressorConstant, RegressorStrategy};
