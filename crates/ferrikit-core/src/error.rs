//! Errors returned by ferrikit.

use thiserror::Error as ThisError;

/// Result type used across ferrikit.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors returned by ferrikit.
///
/// Each variant corresponds to an exception class raised by scikit-learn,
/// returned by [`Error::sklearn_exception`]. Messages follow scikit-learn
/// where scikit-learn defines a fixed text.
#[derive(Debug, Clone, PartialEq, Eq, ThisError)]
#[non_exhaustive]
pub enum Error {
    /// An estimator was used before being fitted.
    ///
    /// Corresponds to `sklearn.exceptions.NotFittedError`.
    #[error("{message}")]
    NotFitted {
        /// Full error message.
        message: String,
    },

    /// A parameter of an estimator or function has an invalid type or value.
    ///
    /// Corresponds to `InvalidParameterError` from
    /// `sklearn.utils._param_validation`, a subclass of `ValueError` and
    /// `TypeError`.
    #[error("{message}")]
    InvalidParameter {
        /// Name of the parameter.
        parameter: String,
        /// Full error message.
        message: String,
    },

    /// Input data or an argument has an invalid value or shape.
    ///
    /// Corresponds to `ValueError`.
    #[error("{message}")]
    InvalidInput {
        /// Full error message.
        message: String,
    },

    /// Input data or an argument has an invalid type.
    ///
    /// Corresponds to `TypeError`.
    #[error("{message}")]
    InvalidType {
        /// Full error message.
        message: String,
    },

    /// An attribute or method is not available on the object.
    ///
    /// Corresponds to `AttributeError`.
    #[error("{message}")]
    Attribute {
        /// Full error message.
        message: String,
    },

    /// A numeric value is out of the representable range.
    ///
    /// Corresponds to `OverflowError`.
    #[error("{message}")]
    Overflow {
        /// Full error message.
        message: String,
    },

    /// An index is out of range.
    ///
    /// Corresponds to `IndexError`.
    #[error("{message}")]
    Index {
        /// Full error message.
        message: String,
    },

    /// A key is missing, such as the name of a step of a pipeline.
    ///
    /// Corresponds to `KeyError`, whose message is the quoted key.
    #[error("{message}")]
    Key {
        /// Full error message.
        message: String,
    },

    /// A division by zero in a normalisation, such as weights that sum to
    /// zero.
    ///
    /// Corresponds to `ZeroDivisionError`.
    #[error("{message}")]
    ZeroDivision {
        /// Full error message.
        message: String,
    },

    /// An operation that scikit-learn itself does not implement.
    ///
    /// Corresponds to `NotImplementedError`.
    #[error("{message}")]
    NotImplemented {
        /// Full error message.
        message: String,
    },

    /// A failure of a linear algebra routine, such as a decomposition that
    /// does not converge or a matrix that is singular.
    ///
    /// Corresponds to `numpy.linalg.LinAlgError`, a subclass of `ValueError`
    /// that SciPy also raises.
    #[error("{message}")]
    LinAlg {
        /// Full error message.
        message: String,
    },

    /// A failure detected at run time that fits no other category, such as
    /// an iterative solver reaching its iteration limit.
    ///
    /// Corresponds to `RuntimeError`.
    #[error("{message}")]
    Runtime {
        /// Full error message.
        message: String,
    },

    /// A feature of scikit-learn that ferrikit does not implement.
    ///
    /// scikit-learn has no corresponding exception: the feature works there.
    #[error("{feature} is not supported by ferrikit")]
    Unsupported {
        /// Symbol and option that is not supported, for example
        /// `"LogisticRegression(solver=\"sag\")"`.
        feature: String,
    },
}

impl Error {
    /// Builds a [`Error::NotFitted`] error with the default message of
    /// `sklearn.utils.validation.check_is_fitted`.
    pub fn not_fitted(estimator_name: &str) -> Self {
        Self::NotFitted {
            message: format!(
                "This {estimator_name} instance is not fitted yet. Call 'fit' with \
                 appropriate arguments before using this estimator."
            ),
        }
    }

    /// Builds a [`Error::InvalidParameter`] error.
    pub fn invalid_parameter(parameter: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidParameter {
            parameter: parameter.into(),
            message: message.into(),
        }
    }

    /// Builds a [`Error::InvalidInput`] error.
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::InvalidInput {
            message: message.into(),
        }
    }

    /// Builds a [`Error::InvalidType`] error.
    pub fn invalid_type(message: impl Into<String>) -> Self {
        Self::InvalidType {
            message: message.into(),
        }
    }

    /// Builds a [`Error::Attribute`] error.
    pub fn attribute(message: impl Into<String>) -> Self {
        Self::Attribute {
            message: message.into(),
        }
    }

    /// Builds a [`Error::Overflow`] error.
    pub fn overflow(message: impl Into<String>) -> Self {
        Self::Overflow {
            message: message.into(),
        }
    }

    /// Builds a [`Error::Index`] error.
    pub fn index(message: impl Into<String>) -> Self {
        Self::Index {
            message: message.into(),
        }
    }

    /// Builds a [`Error::Key`] error.
    pub fn key(message: impl Into<String>) -> Self {
        Self::Key {
            message: message.into(),
        }
    }

    /// Builds a [`Error::ZeroDivision`] error.
    pub fn zero_division(message: impl Into<String>) -> Self {
        Self::ZeroDivision {
            message: message.into(),
        }
    }

    /// Builds a [`Error::NotImplemented`] error.
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self::NotImplemented {
            message: message.into(),
        }
    }

    /// Builds a [`Error::LinAlg`] error.
    pub fn lin_alg(message: impl Into<String>) -> Self {
        Self::LinAlg {
            message: message.into(),
        }
    }

    /// Builds a [`Error::Runtime`] error.
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::Runtime {
            message: message.into(),
        }
    }

    /// Builds a [`Error::Unsupported`] error.
    pub fn unsupported(feature: impl Into<String>) -> Self {
        Self::Unsupported {
            feature: feature.into(),
        }
    }

    /// Name of the scikit-learn exception class that corresponds to this
    /// error, or `None` for [`Error::Unsupported`].
    ///
    /// Differential tests use it to check that ferrikit fails where
    /// scikit-learn fails, with the same kind of error.
    pub fn sklearn_exception(&self) -> Option<&'static str> {
        match self {
            Self::NotFitted { .. } => Some("NotFittedError"),
            Self::InvalidParameter { .. } => Some("InvalidParameterError"),
            Self::InvalidInput { .. } => Some("ValueError"),
            Self::InvalidType { .. } => Some("TypeError"),
            Self::Attribute { .. } => Some("AttributeError"),
            Self::Overflow { .. } => Some("OverflowError"),
            Self::Index { .. } => Some("IndexError"),
            Self::Key { .. } => Some("KeyError"),
            Self::ZeroDivision { .. } => Some("ZeroDivisionError"),
            Self::NotImplemented { .. } => Some("NotImplementedError"),
            Self::LinAlg { .. } => Some("LinAlgError"),
            Self::Runtime { .. } => Some("RuntimeError"),
            Self::Unsupported { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn not_fitted_uses_the_check_is_fitted_message() {
        let error = Error::not_fitted("LinearSVC");
        assert_eq!(
            error.to_string(),
            "This LinearSVC instance is not fitted yet. Call 'fit' with appropriate \
             arguments before using this estimator."
        );
    }

    #[test]
    fn messages_are_displayed_unchanged() {
        assert_eq!(Error::invalid_input("bad shape").to_string(), "bad shape");
        assert_eq!(
            Error::invalid_type("not a float").to_string(),
            "not a float"
        );
        assert_eq!(
            Error::not_implemented("no inverse").to_string(),
            "no inverse"
        );
        assert_eq!(
            Error::invalid_parameter("C", "C must be positive").to_string(),
            "C must be positive"
        );
    }

    #[test]
    fn invalid_parameter_keeps_the_parameter_name() {
        let error = Error::invalid_parameter("alpha", "alpha must be positive");
        assert!(matches!(
            error,
            Error::InvalidParameter { ref parameter, .. } if parameter == "alpha"
        ));
    }

    #[test]
    fn unsupported_names_the_feature() {
        let error = Error::unsupported("LogisticRegression(solver=\"sag\")");
        assert_eq!(
            error.to_string(),
            "LogisticRegression(solver=\"sag\") is not supported by ferrikit"
        );
        assert_eq!(error.sklearn_exception(), None);
    }

    #[test]
    fn each_variant_maps_to_its_sklearn_exception() {
        let cases = [
            (Error::not_fitted("X"), "NotFittedError"),
            (Error::invalid_parameter("p", "m"), "InvalidParameterError"),
            (Error::invalid_input("m"), "ValueError"),
            (Error::invalid_type("m"), "TypeError"),
            (Error::attribute("m"), "AttributeError"),
            (Error::overflow("m"), "OverflowError"),
            (Error::index("m"), "IndexError"),
            (Error::key("m"), "KeyError"),
            (Error::zero_division("m"), "ZeroDivisionError"),
            (Error::not_implemented("m"), "NotImplementedError"),
            (Error::lin_alg("m"), "LinAlgError"),
            (Error::runtime("m"), "RuntimeError"),
        ];
        for (error, expected) in cases {
            assert_eq!(error.sklearn_exception(), Some(expected), "{error:?}");
        }
    }

    #[test]
    fn errors_implement_std_error() {
        fn assert_error<E: std::error::Error + Send + Sync + 'static>() {}
        assert_error::<Error>();
    }
}
