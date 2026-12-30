//! Optimization routines: those of `scipy.optimize` that scikit-learn
//! calls, and the coordinate descent of `sklearn.linear_model._cd_fast`.

mod lbfgsb;
mod nnls;

mod coordinate_descent;

pub use coordinate_descent::{EnetOptions, EnetResult, RAND_R_MAX, enet_coordinate_descent};
pub use lbfgsb::{LbfgsbOptions, LbfgsbResult, minimize_lbfgsb};
pub use nnls::{Nnls, nnls};
