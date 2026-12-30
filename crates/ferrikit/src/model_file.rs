//! Model files: estimators fitted with scikit-learn and exported with
//! `python/ferrikit_export.py`, loaded with the `from_model_file`
//! constructors of the estimators, or with [`load`] and [`load_pipeline`]
//! for any of them. Estimators fitted by ferrikit write their file with
//! [`Estimator::model_file`], which `ferrikit_export.load` reads into
//! scikit-learn. This module is a ferrikit extension; scikit-learn has no
//! counterpart.
//!
//! ```
//! use ferrikit::base::{Estimator, FitSupervised, Predict};
//! use ferrikit::linear_model::LinearRegression;
//! use ferrikit::model_file::{ModelFile, load};
//! use ndarray::array;
//!
//! let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
//! let y = array![1.0, 2.0, 5.0, 6.0].into_dyn();
//! let mut model = LinearRegression::new();
//! model.fit(x.view(), y.view())?;
//! let text = model.model_file().expect("a supported estimator")?.to_json();
//! let loaded = LinearRegression::from_model_file(&ModelFile::from_json(&text)?)?;
//! let predicted: ndarray::ArrayD<f64> = loaded.predict(x.view())?;
//! assert_eq!(predicted, model.predict(x.view())?);
//! assert_eq!(load::<i64>(&ModelFile::from_json(&text)?)?.estimator_name(), "LinearRegression");
//! # Ok::<(), ferrikit::exceptions::Error>(())
//! ```

pub use ferrikit_core::model_file::*;

use ferrikit_compose::pipeline::{Pipeline, Step};
use ferrikit_core::{Error, Estimator, Label, Result};
use ferrikit_linear::linear_model::{
    ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge,
};
use ferrikit_neighbors::neighbors::{KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors};
use ferrikit_preprocessing::{MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler};

/// Loads the estimator of a model file, whatever its class: a scaler, a
/// linear model, `GaussianNB`, a nearest neighbors estimator or a
/// `Pipeline` of them. Classifiers take labels of type
/// `T`, which must have the kind of the labels of the file; regressors and
/// transformers ignore it.
pub fn load<T: Label>(file: &ModelFile) -> Result<Box<dyn Estimator>> {
    Ok(match file.estimator() {
        "StandardScaler" => Box::new(StandardScaler::from_model_file(file)?),
        "MinMaxScaler" => Box::new(MinMaxScaler::from_model_file(file)?),
        "MaxAbsScaler" => Box::new(MaxAbsScaler::from_model_file(file)?),
        "RobustScaler" => Box::new(RobustScaler::from_model_file(file)?),
        "LinearRegression" => Box::new(LinearRegression::from_model_file(file)?),
        "Ridge" => Box::new(Ridge::from_model_file(file)?),
        "ElasticNet" => Box::new(ElasticNet::from_model_file(file)?),
        "Lasso" => Box::new(Lasso::from_model_file(file)?),
        "LogisticRegression" => Box::new(LogisticRegression::<T>::from_model_file(file)?),
        "GaussianNB" => {
            Box::new(ferrikit_linear::naive_bayes::GaussianNB::<T>::from_model_file(file)?)
        }
        "NearestNeighbors" => Box::new(NearestNeighbors::from_model_file(file)?),
        "KNeighborsClassifier" => Box::new(KNeighborsClassifier::<T>::from_model_file(file)?),
        "KNeighborsRegressor" => Box::new(KNeighborsRegressor::from_model_file(file)?),
        "Pipeline" => Box::new(load_pipeline::<T>(file)?),
        other => {
            return Err(Error::unsupported(format!(
                "loading a {other} from a model file"
            )));
        }
    })
}

/// Loads a fitted `Pipeline`: each step is loaded with [`load`], and the
/// other parameters are set with `set_param`. The classifiers of the
/// pipeline, including those of nested pipelines, take labels of type `T`.
pub fn load_pipeline<T: Label>(file: &ModelFile) -> Result<Pipeline> {
    file.expect("Pipeline", &[], &[])?;
    let steps = file
        .steps("steps")?
        .into_iter()
        .map(|(name, step)| {
            let step = match step {
                StepFile::Model(model) => Step::Estimator(load::<T>(&model)?),
                StepFile::Passthrough => Step::Passthrough,
                StepFile::None => Step::None,
            };
            Ok((name, step))
        })
        .collect::<Result<_>>()?;
    let mut pipeline = Pipeline::new(steps);
    file.apply_params_except(&mut pipeline, &["steps"])?;
    Ok(pipeline)
}
