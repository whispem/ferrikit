//! Baseline estimators, as `sklearn.dummy`.

mod classifier;
mod regressor;

pub use classifier::{ClassifierConstant, ClassifierStrategy, DummyClassifier};
pub use regressor::{DummyRegressor, RegressorConstant, RegressorStrategy};
