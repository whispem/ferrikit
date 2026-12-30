//! ferrikit reimplements the public API of scikit-learn in Rust, with every
//! result checked against scikit-learn 1.9.1.
//!
//! Modules follow the scikit-learn module names: [`linear_model`],
//! [`preprocessing`], [`metrics`] and so on. The project is at an early
//! stage; the status of every scikit-learn symbol is listed in the
//! [compatibility matrix](https://github.com/whispem/ferrikit/blob/main/docs/inventory/compatibility-matrix.md).
//!
//! # Fitting and predicting
//!
//! Estimators have the parameters, defaults, errors and warnings of
//! scikit-learn. Fitting and prediction are traits of [`base`].
//!
//! ```
//! use ferrikit::base::{FitSupervised, Predict, PredictProba, Probabilities};
//! use ferrikit::linear_model::LogisticRegression;
//! use ndarray::array;
//!
//! # fn main() -> ferrikit::exceptions::Result<()> {
//! let x = array![[0.0, 1.0], [1.0, 0.5], [2.0, 1.5], [3.0, 0.0], [4.0, 1.0]];
//! let y = array![0_i64, 0, 1, 1, 1];
//!
//! let mut model = LogisticRegression::new().c(10.0);
//! model.fit(x.view(), y.view().into_dyn())?;
//!
//! let labels = model.predict(x.view())?;
//! assert_eq!(labels.iter().copied().collect::<Vec<i64>>(), vec![0, 0, 1, 1, 1]);
//! let Probabilities::Single(proba) = model.predict_proba(x.view())? else {
//!     unreachable!("one output");
//! };
//! assert_eq!(proba.shape(), &[5, 2]);
//! # Ok(())
//! # }
//! ```
//!
//! # Pipelines
//!
//! [`pipeline::Pipeline`] chains transformers and a final estimator, as
//! `sklearn.pipeline.Pipeline`.
//!
//! ```
//! use ferrikit::base::{Estimator, FitSupervised, ParamValue, Predict};
//! use ferrikit::linear_model::LogisticRegression;
//! use ferrikit::pipeline::{Step, make_pipeline};
//! use ferrikit::preprocessing::StandardScaler;
//! use ndarray::{ArrayD, array};
//!
//! # fn main() -> ferrikit::exceptions::Result<()> {
//! let x = array![[0.0, 10.0], [1.0, 20.0], [2.0, 15.0], [3.0, 30.0], [4.0, 25.0]];
//! let y = array![0_i64, 0, 1, 1, 1];
//!
//! let mut model = make_pipeline(vec![
//!     Step::estimator(StandardScaler::new()),
//!     Step::estimator(LogisticRegression::<i64>::new()),
//! ]);
//! model.set_params(&[("logisticregression__C", ParamValue::Float(10.0))])?;
//! model.fit(x.view(), y.view().into_dyn())?;
//! let labels: ArrayD<i64> = model.predict(x.view())?;
//! assert_eq!(labels.len(), 5);
//! assert_eq!(model.classes::<i64>()?, vec![0, 1]);
//! # Ok(())
//! # }
//! ```
//!
//! # Models fitted with scikit-learn
//!
//! A model fitted in Python and exported with `python/ferrikit_export.py`
//! from the repository is loaded with the `from_model_file` constructor of
//! its estimator; see [`model_file`]. The file is JSON and holds no code.
//!
//! ```
//! use ferrikit::base::Transform;
//! use ferrikit::model_file::ModelFile;
//! use ferrikit::preprocessing::StandardScaler;
//! use ndarray::array;
//!
//! # fn main() -> ferrikit::exceptions::Result<()> {
//! // In Python: export(StandardScaler().fit([[1.0], [3.0]]), "scaler.json")
//! let file = ModelFile::from_json(
//!     r#"{"format": "ferrikit-sklearn-model", "format_version": 1,
//!         "estimator": "StandardScaler", "sklearn_version": "1.9.1",
//!         "params": {"copy": true, "with_mean": true, "with_std": true},
//!         "attributes": {
//!             "mean_": {"shape": [1], "dtype": "float64", "data": [2.0]},
//!             "var_": {"shape": [1], "dtype": "float64", "data": [1.0]},
//!             "scale_": {"shape": [1], "dtype": "float64", "data": [1.0]},
//!             "n_samples_seen_": 2, "n_features_in_": 1}}"#,
//! )?;
//! let scaler = StandardScaler::from_model_file(&file)?;
//! assert_eq!(scaler.transform(array![[1.0], [3.0]].view())?, array![[-1.0], [1.0]]);
//! # Ok(())
//! # }
//! ```
//!
//! With a file on disk, use [`model_file::ModelFile::read`].

pub use ferrikit_core::SKLEARN_REFERENCE_VERSION;

/// Estimator contract and capability traits, as `sklearn.base`.
pub mod base {
    pub use ferrikit_core::{
        Estimator, FeatureNamesOut, Fit, FitSupervised, FitTransform, InverseTransform, Param,
        ParamValue, PartialFit, Predict, PredictProba, Probabilities, Score, Transform, clone,
        is_classifier, is_clusterer, is_outlier_detector, is_regressor,
    };

    /// Estimators called through trait objects, for meta-estimators. This
    /// module is a ferrikit extension; scikit-learn needs no counterpart, as
    /// Python is dynamically typed.
    pub use ferrikit_core::dynamic;
}

/// Errors and warnings, as `sklearn.exceptions`.
pub mod exceptions {
    pub use ferrikit_core::{
        Error, Result, Warning, WarningHandler, capture_warnings, set_warning_handler, warn,
    };
}

/// Utilities, as `sklearn.utils`.
pub mod utils {
    pub use ferrikit_core::random::{RandomState, Seed, SharedRandomState, check_random_state};
    pub use ferrikit_core::validation::{
        assert_all_finite, check_array, check_consistent_length, check_scalar, check_x_y,
    };
    pub use ferrikit_core::{
        ClassifierTags, EstimatorType, Float, InputTags, Label, RegressorTags, Tags, TargetTags,
        TransformerTags, get_tags,
    };

    /// Input validation, as `sklearn.utils.validation`.
    pub mod validation {
        pub use ferrikit_core::validation::*;
    }

    /// Target types and class labels, as `sklearn.utils.multiclass`.
    pub mod multiclass {
        pub use ferrikit_core::multiclass::*;
    }
}

/// Column transformers, as `sklearn.compose`.
pub mod compose {
    pub use ferrikit_compose::compose::*;
}

/// Pipelines, as `sklearn.pipeline`.
pub mod pipeline {
    pub use ferrikit_compose::pipeline::*;
}

/// Preprocessing estimators, as `sklearn.preprocessing`.
pub mod preprocessing {
    pub use ferrikit_preprocessing::*;
}

/// Metrics, as `sklearn.metrics`.
pub mod metrics {
    pub use ferrikit_metrics::*;
}

/// Linear models, as `sklearn.linear_model`.
pub mod linear_model {
    pub use ferrikit_linear::linear_model::*;
}

/// Naive Bayes classifiers, as `sklearn.naive_bayes`.
pub mod naive_bayes {
    pub use ferrikit_linear::naive_bayes::*;
}

/// Nearest neighbors estimators, as `sklearn.neighbors`.
pub mod neighbors {
    pub use ferrikit_neighbors::neighbors::*;
}

pub mod model_file;

/// Baseline estimators, as `sklearn.dummy`.
pub mod dummy {
    pub use ferrikit_linear::dummy::*;
}
