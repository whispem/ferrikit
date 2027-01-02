//! `sklearn.naive_bayes`: classifiers that apply Bayes' theorem with
//! features assumed independent within each class.
//!
//! [`GaussianNB`] computes in the precision of the data. The discrete
//! classifiers, [`MultinomialNB`], [`ComplementNB`], [`BernoulliNB`] and
//! [`CategoricalNB`], share `_BaseDiscreteNB` of scikit-learn: class and
//! feature counts, weighted by the sample weights, updated by `fit` and
//! `partial_fit`, then smoothed by `alpha`. Their counts and probabilities
//! are `float64` whatever the type of the data, as in scikit-learn. Sums
//! follow the order of NumPy; the matrix products, which scikit-learn hands
//! to BLAS, are matrix products of ndarray, so their last bits may differ.
//!
//! ```
//! use ferrikit_core::{FitSupervised, Predict};
//! use ferrikit_linear::naive_bayes::GaussianNB;
//! use ndarray::array;
//!
//! let x = array![[-1.0, -1.0], [-2.0, -1.0], [-3.0, -2.0], [1.0, 1.0], [2.0, 1.0], [3.0, 2.0]];
//! let y = array![1_i64, 1, 1, 2, 2, 2].into_dyn();
//! let mut model = GaussianNB::new();
//! model.fit(x.view(), y.view())?;
//! assert_eq!(model.predict(array![[-0.8, -1.0]].view())?, array![1].into_dyn());
//!
//! // Word counts of four documents, in two classes.
//! let counts = array![[3.0, 0.0, 1.0], [2.0, 1.0, 0.0], [0.0, 4.0, 2.0], [1.0, 3.0, 3.0]];
//! let topics = array![0_i64, 0, 1, 1].into_dyn();
//! let mut text = ferrikit_linear::naive_bayes::MultinomialNB::new();
//! text.fit(counts.view(), topics.view())?;
//! assert_eq!(text.predict(array![[0.0, 2.0, 1.0]].view())?, array![1].into_dyn());
//! # Ok::<(), ferrikit_core::Error>(())
//! ```

mod common;
mod discrete;
mod gaussian;

pub use discrete::{Alpha, BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB};
pub use gaussian::GaussianNB;
