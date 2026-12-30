//! `sklearn.naive_bayes`: classifiers that apply Bayes' theorem with
//! features assumed independent within each class.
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
//! # Ok::<(), ferrikit_core::Error>(())
//! ```

mod gaussian;

pub use gaussian::GaussianNB;
