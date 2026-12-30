//! Linear models, as `sklearn.linear_model`.

mod base;
mod coordinate_descent;
mod linear_regression;
mod logistic;
mod ridge;

pub use coordinate_descent::{ElasticNet, Lasso, Selection};
pub use linear_regression::LinearRegression;
pub use logistic::{ClassWeight, LogisticPenalty, LogisticRegression, LogisticSolver};
pub use ridge::{Ridge, RidgeAlpha, RidgeSolver};
