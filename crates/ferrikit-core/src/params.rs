//! Estimator parameters accessed by name.

use std::fmt;

use crate::error::{Error, Result};
use crate::estimator::Estimator;
use crate::pyfmt;
use crate::random::SharedRandomState;

/// Value of an estimator parameter.
///
/// Parameters are reachable by name through [`Estimator::get_params`] and
/// [`Estimator::set_params`], which grid search and meta-estimators need.
/// The [`fmt::Display`] output is the Python `repr` of the value, as used in
/// scikit-learn representations and messages.
#[derive(Debug)]
#[non_exhaustive]
pub enum ParamValue {
    /// Python `None`.
    None,
    /// Python `bool`.
    Bool(bool),
    /// Python `int`.
    Int(i64),
    /// Python `float`.
    Float(f64),
    /// Python `str`.
    Str(String),
    /// Python `tuple`.
    Tuple(Vec<ParamValue>),
    /// Python `list`.
    List(Vec<ParamValue>),
    /// Python `dict`, as its items in insertion order.
    Dict(Vec<(ParamValue, ParamValue)>),
    /// A nested estimator.
    ///
    /// Copying a parameter value copies the estimator without its fitted
    /// state, as `sklearn.base.clone` does.
    Estimator(Box<dyn Estimator>),
    /// Python `slice(start, stop, step)`, as the columns of a
    /// `ColumnTransformer`.
    Slice(Option<i64>, Option<i64>, Option<i64>),
    /// A `RandomState` instance passed as `random_state`.
    ///
    /// Copying a parameter value copies the generator state into a new
    /// generator, as `sklearn.base.clone` deep-copies it.
    RandomState(SharedRandomState),
}

impl ParamValue {
    /// Name of the corresponding Python type, as `type(value).__name__`.
    pub fn python_type_name(&self) -> &str {
        match self {
            Self::None => "NoneType",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::Tuple(_) => "tuple",
            Self::List(_) => "list",
            Self::Dict(_) => "dict",
            Self::Estimator(estimator) => estimator.estimator_name(),
            Self::Slice(..) => "slice",
            Self::RandomState(_) => "RandomState",
        }
    }

    /// Returns the boolean, or an [`Error::InvalidParameter`] naming
    /// `parameter` of `estimator`.
    pub fn expect_bool(&self, estimator: &str, parameter: &str) -> Result<bool> {
        match self {
            Self::Bool(value) => Ok(*value),
            // The "boolean" constraint of scikit-learn accepts both types.
            _ => Err(self.type_error(
                estimator,
                parameter,
                "an instance of 'bool' or an instance of 'numpy.bool'",
            )),
        }
    }

    /// Returns the integer, or an [`Error::InvalidParameter`].
    pub fn expect_int(&self, estimator: &str, parameter: &str) -> Result<i64> {
        match self {
            Self::Int(value) => Ok(*value),
            _ => Err(self.type_error(estimator, parameter, "an int")),
        }
    }

    /// Returns the float, or an [`Error::InvalidParameter`]. Integers are
    /// accepted and converted, as scikit-learn accepts them for float
    /// parameters.
    pub fn expect_float(&self, estimator: &str, parameter: &str) -> Result<f64> {
        match self {
            Self::Float(value) => Ok(*value),
            Self::Int(value) => Ok(*value as f64),
            _ => Err(self.type_error(estimator, parameter, "a float")),
        }
    }

    /// Returns the string, or an [`Error::InvalidParameter`].
    pub fn expect_str(&self, estimator: &str, parameter: &str) -> Result<String> {
        match self {
            Self::Str(value) => Ok(value.clone()),
            _ => Err(self.type_error(estimator, parameter, "a str")),
        }
    }

    /// Builds the [`Error::InvalidParameter`] returned when the value has the
    /// wrong type. `expected` describes the accepted values, as in the
    /// messages of scikit-learn parameter validation.
    pub fn type_error(&self, estimator: &str, parameter: &str, expected: &str) -> Error {
        Error::invalid_parameter(
            parameter,
            format!(
                "The {} parameter of {estimator} must be {expected}. Got {self} instead.",
                pyfmt::format_str(parameter)
            ),
        )
    }
}

impl Clone for ParamValue {
    fn clone(&self) -> Self {
        match self {
            Self::None => Self::None,
            Self::Bool(value) => Self::Bool(*value),
            Self::Int(value) => Self::Int(*value),
            Self::Float(value) => Self::Float(*value),
            Self::Str(value) => Self::Str(value.clone()),
            Self::Tuple(items) => Self::Tuple(items.clone()),
            Self::List(items) => Self::List(items.clone()),
            Self::Dict(items) => Self::Dict(items.clone()),
            Self::Estimator(estimator) => Self::Estimator(estimator.clone_unfitted()),
            Self::Slice(start, stop, step) => Self::Slice(*start, *stop, *step),
            Self::RandomState(state) => {
                let copy = state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clone();
                Self::RandomState(std::sync::Arc::new(std::sync::Mutex::new(copy)))
            }
        }
    }
}

/// Values are equal when they have the same variant and content. Floats
/// compare with `==`, so NaN differs from NaN as in Python. Dicts are equal
/// when they have the same items in any order, as in Python. Estimators are
/// equal when they have the same name and the same parameters, and random
/// generators when they are the same instance or have the same state.
impl PartialEq for ParamValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::None) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Slice(a, b, c), Self::Slice(d, e, g)) => (a, b, c) == (d, e, g),
            (Self::Tuple(a), Self::Tuple(b)) | (Self::List(a), Self::List(b)) => a == b,
            (Self::Dict(a), Self::Dict(b)) => {
                a.len() == b.len() && a.iter().all(|item| b.contains(item))
            }
            (Self::Estimator(a), Self::Estimator(b)) => {
                a.estimator_name() == b.estimator_name()
                    && a.get_params(false) == b.get_params(false)
            }
            (Self::RandomState(a), Self::RandomState(b)) => {
                std::sync::Arc::ptr_eq(a, b) || {
                    let a = a.lock().unwrap_or_else(|p| p.into_inner()).clone();
                    let b = b.lock().unwrap_or_else(|p| p.into_inner()).clone();
                    a == b
                }
            }
            _ => false,
        }
    }
}

impl fmt::Display for ParamValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn sequence(items: &[ParamValue]) -> String {
            items
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        }
        match self {
            Self::None => f.write_str("None"),
            Self::Bool(value) => f.write_str(pyfmt::format_bool(*value)),
            Self::Int(value) => write!(f, "{value}"),
            Self::Float(value) => f.write_str(&pyfmt::format_float(*value)),
            Self::Str(value) => f.write_str(&pyfmt::format_str(value)),
            Self::Tuple(items) if items.len() == 1 => write!(f, "({},)", items[0]),
            Self::Tuple(items) => write!(f, "({})", sequence(items)),
            Self::List(items) => write!(f, "[{}]", sequence(items)),
            Self::Dict(items) => {
                let items = items
                    .iter()
                    .map(|(key, value)| format!("{key}: {value}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(f, "{{{items}}}")
            }
            Self::Estimator(estimator) => f.write_str(&estimator.repr()),
            Self::Slice(start, stop, step) => {
                let part = |v: &Option<i64>| v.map_or("None".to_owned(), |v| v.to_string());
                write!(f, "slice({}, {}, {})", part(start), part(stop), part(step))
            }
            Self::RandomState(_) => f.write_str("RandomState(MT19937)"),
        }
    }
}

impl From<bool> for ParamValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for ParamValue {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<i32> for ParamValue {
    fn from(value: i32) -> Self {
        Self::Int(i64::from(value))
    }
}

impl From<f64> for ParamValue {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<&str> for ParamValue {
    fn from(value: &str) -> Self {
        Self::Str(value.to_owned())
    }
}

impl From<String> for ParamValue {
    fn from(value: String) -> Self {
        Self::Str(value)
    }
}

impl From<Box<dyn Estimator>> for ParamValue {
    fn from(value: Box<dyn Estimator>) -> Self {
        Self::Estimator(value)
    }
}

impl<T: Into<ParamValue>> From<Option<T>> for ParamValue {
    fn from(value: Option<T>) -> Self {
        value.map_or(Self::None, Into::into)
    }
}

/// A parameter of an estimator with its current and default values.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    /// Name of the parameter.
    pub name: &'static str,
    /// Current value.
    pub value: ParamValue,
    /// Default value, or `None` when the parameter has no default and must
    /// be given.
    pub default: Option<ParamValue>,
}

impl Param {
    /// A parameter with a default value.
    pub fn new(
        name: &'static str,
        value: impl Into<ParamValue>,
        default: impl Into<ParamValue>,
    ) -> Self {
        Self {
            name,
            value: value.into(),
            default: Some(default.into()),
        }
    }

    /// A parameter without a default value.
    pub fn required(name: &'static str, value: impl Into<ParamValue>) -> Self {
        Self {
            name,
            value: value.into(),
            default: None,
        }
    }

    /// Whether the value differs from the default, with the rule of
    /// `sklearn.utils._pprint._changed_params`: a parameter without default
    /// has always changed; otherwise the Python representations are
    /// compared.
    pub fn has_changed(&self) -> bool {
        match &self.default {
            None => true,
            Some(default) => self.value.to_string() != default.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_follows_python_repr() {
        assert_eq!(ParamValue::None.to_string(), "None");
        assert_eq!(ParamValue::from(true).to_string(), "True");
        assert_eq!(ParamValue::from(3).to_string(), "3");
        assert_eq!(ParamValue::from(1e-4).to_string(), "0.0001");
        assert_eq!(ParamValue::from("lbfgs").to_string(), "'lbfgs'");
        assert_eq!(
            ParamValue::Tuple(vec![ParamValue::from(100)]).to_string(),
            "(100,)"
        );
        assert_eq!(
            ParamValue::Tuple(vec![ParamValue::from(50), ParamValue::from(20)]).to_string(),
            "(50, 20)"
        );
        assert_eq!(ParamValue::Tuple(vec![]).to_string(), "()");
        let dict = ParamValue::Dict(vec![
            (ParamValue::from(0), ParamValue::from(1.0)),
            (ParamValue::from("b"), ParamValue::from(2)),
        ]);
        assert_eq!(dict.to_string(), "{0: 1.0, 'b': 2}");
        assert_eq!(ParamValue::Dict(vec![]).to_string(), "{}");
        let reordered = ParamValue::Dict(vec![
            (ParamValue::from("b"), ParamValue::from(2)),
            (ParamValue::from(0), ParamValue::from(1.0)),
        ]);
        assert_eq!(dict, reordered);
        assert_eq!(ParamValue::List(vec![]).to_string(), "[]");
    }

    #[test]
    fn option_converts_to_none() {
        assert_eq!(ParamValue::from(None::<i64>), ParamValue::None);
        assert_eq!(ParamValue::from(Some(5)), ParamValue::Int(5));
    }

    #[test]
    fn expect_accessors_check_the_type() {
        assert_eq!(ParamValue::from(2).expect_float("Ridge", "alpha"), Ok(2.0));
        assert_eq!(
            ParamValue::from(true).expect_bool("Ridge", "copy_X"),
            Ok(true)
        );
        let error = ParamValue::from("a")
            .expect_float("Ridge", "alpha")
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "The 'alpha' parameter of Ridge must be a float. Got 'a' instead."
        );
        assert!(matches!(error, Error::InvalidParameter { .. }));
    }

    #[test]
    fn nan_parameters_differ_from_each_other_but_not_by_repr() {
        let param = Param::new("alpha", f64::NAN, f64::NAN);
        assert_ne!(param.value, param.default.clone().unwrap());
        assert!(!param.has_changed());
    }

    #[test]
    fn required_parameters_have_always_changed() {
        assert!(Param::required("steps", ParamValue::List(vec![])).has_changed());
        assert!(!Param::new("tol", 1e-4, 1e-4).has_changed());
    }
}
