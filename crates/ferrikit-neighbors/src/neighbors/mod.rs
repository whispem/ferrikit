//! `sklearn.neighbors`: estimators based on the nearest training samples:
//! [`NearestNeighbors`], [`KNeighborsClassifier`] and
//! [`KNeighborsRegressor`].
//!
//! Neighbors are found by an exact brute force search for every value of
//! `algorithm`. `algorithm` still decides the warnings and errors of
//! scikit-learn and the value of `fit_method`. The trees of scikit-learn
//! return the same neighbors, except that the order of neighbors at equal
//! distances may differ.
//!
//! ```
//! use ferrikit_core::{FitSupervised, Predict};
//! use ferrikit_neighbors::neighbors::{KNeighborsClassifier, Weights};
//! use ndarray::array;
//!
//! let x = array![[0.0, 0.0], [0.0, 1.0], [5.0, 5.0], [5.0, 6.0]];
//! let y = array![0_i64, 0, 1, 1].into_dyn();
//! let mut model = KNeighborsClassifier::new()
//!     .n_neighbors(3)
//!     .weights(Weights::Distance);
//! model.fit(x.view(), y.view())?;
//! let labels = model.predict(array![[4.0, 4.5]].view())?;
//! assert_eq!(labels, array![1].into_dyn());
//! let (distances, indices) = model.kneighbors(Some(array![[4.0, 4.5]].view()), Some(1))?;
//! assert_eq!(indices, array![[2]]);
//! assert!((distances[[0, 0]] - 1.118033988749895).abs() < 1e-15);
//! # Ok::<(), ferrikit_core::Error>(())
//! ```

mod base;
mod classification;
mod regression;
mod unsupervised;

pub use base::{Algorithm, RadiusNeighbors, Weights};
pub use classification::KNeighborsClassifier;
pub use regression::KNeighborsRegressor;
pub use unsupervised::NearestNeighbors;
