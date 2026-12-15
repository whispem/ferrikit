//! Losses for fitting linear models.
//!
//! These are the counterparts of the private modules `sklearn._loss.loss`
//! and `sklearn.linear_model._linear_loss` of scikit-learn 1.9.1, on which
//! `LogisticRegression` is built. They are not part of the scikit-learn
//! API, so only the parts the estimators use are ported: the binomial and
//! multinomial logistic losses with their gradients.
//!
//! The license of scikit-learn is reproduced in `THIRD_PARTY_LICENSES` at
//! the root of the repository.

mod linear_loss;
mod losses;

pub use linear_loss::{BaseLoss, LinearModelLoss, WeightIntercept};
pub use losses::{HalfBinomialLoss, HalfMultinomialLoss};
