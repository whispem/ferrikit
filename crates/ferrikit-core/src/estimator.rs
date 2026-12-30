//! The estimator contract of `sklearn.base`.

use std::fmt;

use crate::dynamic::DynEstimator;
use crate::error::{Error, Result};
use crate::params::{Param, ParamValue};
use crate::pyfmt;
use crate::tags::{EstimatorType, Tags};

/// Base trait of every ferrikit estimator, as `sklearn.base.BaseEstimator`.
///
/// An implementor holds its parameters and, once fitted, its fitted state.
/// It lists its parameters with [`Estimator::params`] and updates one of them
/// with [`Estimator::set_param`]. The provided methods build the scikit-learn
/// behaviour on top of these: nested parameter access, cloning and the
/// representation.
///
/// The trait is object safe, so that meta-estimators can hold estimators of
/// types known only at runtime.
pub trait Estimator: fmt::Debug + Send + Sync + 'static {
    /// Name of the estimator class, as `type(estimator).__name__`.
    fn estimator_name(&self) -> &'static str;

    /// Parameters with their current and default values, in any order.
    fn params(&self) -> Vec<Param>;

    /// Sets one parameter. `name` is one of the names returned by
    /// [`Estimator::params`].
    ///
    /// Returns an [`Error::InvalidParameter`] when the value has a type that
    /// the parameter does not accept. scikit-learn checks types when `fit` is
    /// called; ferrikit checks them here because parameters are typed fields.
    /// Value ranges are checked by `fit`, as in scikit-learn.
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()>;

    /// Mutable access to a parameter that holds an estimator, used to set
    /// nested parameters such as `estimator__alpha`. Returns `None` when the
    /// parameter does not hold an estimator.
    fn nested_estimator_mut(&mut self, name: &str) -> Option<&mut dyn Estimator> {
        let _ = name;
        None
    }

    /// Returns a new estimator with the same parameters and no fitted state,
    /// as `sklearn.base.clone`. Nested estimators are cloned too.
    fn clone_unfitted(&self) -> Box<dyn Estimator>;

    /// The methods of the estimator with erased types, for meta-estimators
    /// such as `Pipeline`. `None` for estimators that do not provide them.
    fn as_dyn(&self) -> Option<&dyn DynEstimator> {
        None
    }

    /// Mutable access to the methods of [`Estimator::as_dyn`].
    fn as_dyn_mut(&mut self) -> Option<&mut dyn DynEstimator> {
        None
    }

    /// Module of the scikit-learn class, such as
    /// `"sklearn.preprocessing._data"`, for the messages that print
    /// `type(estimator)`. `None` for estimators without a scikit-learn
    /// counterpart.
    fn python_module(&self) -> Option<&'static str> {
        None
    }

    /// `type(estimator)` as Python prints it, such as
    /// `<class 'sklearn.preprocessing._data.StandardScaler'>`.
    fn python_type(&self) -> String {
        match self.python_module() {
            Some(module) => format!("<class '{module}.{}'>", self.estimator_name()),
            None => format!("<class '{}'>", self.estimator_name()),
        }
    }

    /// A copy of the estimator with its fitted state, or `None` when the
    /// estimator does not provide one. [`Estimator::clone_unfitted`] is the
    /// counterpart of `sklearn.base.clone`; this one is for meta-estimators
    /// that copy fitted steps, such as a slice of a `Pipeline`.
    fn clone_fitted(&self) -> Option<Box<dyn Estimator>> {
        None
    }

    /// The model file of the fitted estimator, which
    /// `python/ferrikit_export.py` loads into scikit-learn, or `None` when
    /// the estimator cannot be written. A ferrikit extension.
    fn model_file(&self) -> Option<Result<crate::model_file::ModelFile>> {
        None
    }

    /// Tags of the estimator, as `__sklearn_tags__`.
    fn tags(&self) -> Tags {
        Tags::base()
    }

    /// Whether the estimator holds a fitted state, as
    /// `__sklearn_is_fitted__`. Estimators without fitted state keep the
    /// default and set the `requires_fit` tag to `false`.
    fn is_fitted(&self) -> bool {
        false
    }

    /// Parameters by name, as `BaseEstimator.get_params`.
    ///
    /// Names are sorted. With `deep`, the parameters of nested estimators
    /// are included as `<name>__<parameter>`, listed before `<name>` itself,
    /// in the order of scikit-learn.
    fn get_params(&self, deep: bool) -> Vec<(String, ParamValue)> {
        let mut params = self.params();
        params.sort_by(|a, b| a.name.cmp(b.name));
        let mut out = Vec::with_capacity(params.len());
        for param in params {
            if deep && let ParamValue::Estimator(nested) = &param.value {
                out.extend(
                    nested
                        .get_params(true)
                        .into_iter()
                        .map(|(key, value)| (format!("{}__{key}", param.name), value)),
                );
            }
            out.push((param.name.to_owned(), param.value));
        }
        out
    }

    /// Sets parameters by name, as `BaseEstimator.set_params`.
    ///
    /// Names of the form `<name>__<parameter>` set a parameter of the nested
    /// estimator held by `<name>`. Parameters are applied in order and nested
    /// parameters after the others, as in scikit-learn. When an error is
    /// returned, the parameters applied before it remain set, as in
    /// scikit-learn.
    fn set_params(&mut self, params: &[(&str, ParamValue)]) -> Result<()> {
        if params.is_empty() {
            return Ok(());
        }
        let mut names: Vec<&'static str> = self.params().iter().map(|p| p.name).collect();
        names.sort_unstable();
        let mut nested: Vec<(String, Vec<(String, ParamValue)>)> = Vec::new();
        for (key, value) in params {
            let (name, sub_key) = match key.split_once("__") {
                Some((name, sub_key)) => (name, Some(sub_key)),
                None => (*key, None),
            };
            if !names.contains(&name) {
                let valid = names
                    .iter()
                    .map(|name| pyfmt::format_str(name))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(Error::invalid_input(format!(
                    "Invalid parameter {} for estimator {}. Valid parameters are: [{valid}].",
                    pyfmt::format_str(name),
                    self.repr()
                )));
            }
            match sub_key {
                Some(sub_key) => {
                    let entry = match nested.iter_mut().position(|(n, _)| n == name) {
                        Some(index) => &mut nested[index].1,
                        None => {
                            nested.push((name.to_owned(), Vec::new()));
                            &mut nested.last_mut().expect("just pushed").1
                        }
                    };
                    match entry.iter_mut().find(|(k, _)| k == sub_key) {
                        Some((_, existing)) => *existing = value.clone(),
                        None => entry.push((sub_key.to_owned(), value.clone())),
                    }
                }
                None => self.set_param(name, value.clone())?,
            }
        }
        for (name, sub_params) in nested {
            let borrowed: Vec<(&str, ParamValue)> = sub_params
                .iter()
                .map(|(key, value)| (key.as_str(), value.clone()))
                .collect();
            match self.nested_estimator_mut(&name) {
                Some(estimator) => estimator.set_params(&borrowed)?,
                None => {
                    let type_name = self
                        .params()
                        .into_iter()
                        .find(|param| param.name == name)
                        .map(|param| param.value.python_type_name().to_owned())
                        .unwrap_or_default();
                    return Err(Error::attribute(format!(
                        "'{type_name}' object has no attribute 'set_params'"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Representation of the estimator, as `repr(estimator)` with the default
    /// `print_changed_only=True`: the class name followed by the parameters
    /// that differ from their defaults, sorted by name.
    ///
    /// scikit-learn wraps representations longer than 80 characters over
    /// several lines and shortens those longer than 700 non-blank
    /// characters. ferrikit always returns one line.
    fn repr(&self) -> String {
        let mut params = self.params();
        params.sort_by(|a, b| a.name.cmp(b.name));
        let shown = params
            .iter()
            .filter(|param| param.has_changed())
            .map(|param| format!("{}={}", param.name, param.value))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{}({shown})", self.estimator_name())
    }
}

impl fmt::Display for dyn Estimator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

/// Returns a new unfitted estimator with the same parameters, as
/// `sklearn.base.clone`.
pub fn clone(estimator: &dyn Estimator) -> Box<dyn Estimator> {
    estimator.clone_unfitted()
}

/// Tags of an estimator, as `sklearn.utils.get_tags`.
pub fn get_tags(estimator: &dyn Estimator) -> Tags {
    estimator.tags()
}

/// Whether the estimator is a classifier, as `sklearn.base.is_classifier`.
pub fn is_classifier(estimator: &dyn Estimator) -> bool {
    estimator.tags().estimator_type == Some(EstimatorType::Classifier)
}

/// Whether the estimator is a regressor, as `sklearn.base.is_regressor`.
pub fn is_regressor(estimator: &dyn Estimator) -> bool {
    estimator.tags().estimator_type == Some(EstimatorType::Regressor)
}

/// Whether the estimator is a clusterer, as `sklearn.base.is_clusterer`.
pub fn is_clusterer(estimator: &dyn Estimator) -> bool {
    estimator.tags().estimator_type == Some(EstimatorType::Clusterer)
}

/// Whether the estimator is an outlier detector, as
/// `sklearn.base.is_outlier_detector`.
pub fn is_outlier_detector(estimator: &dyn Estimator) -> bool {
    estimator.tags().estimator_type == Some(EstimatorType::OutlierDetector)
}
