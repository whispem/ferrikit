//! Linear models, as `sklearn.linear_model`.

mod base;
mod linear_regression;
mod ridge;

pub use linear_regression::LinearRegression;
pub use ridge::{Ridge, RidgeAlpha, RidgeSolver};
