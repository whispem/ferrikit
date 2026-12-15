//! Linear models, as `sklearn.linear_model`.

mod base;
mod linear_regression;
mod logistic;
mod ridge;

pub use linear_regression::LinearRegression;
pub use logistic::{ClassWeight, LogisticPenalty, LogisticRegression, LogisticSolver};
pub use ridge::{Ridge, RidgeAlpha, RidgeSolver};
