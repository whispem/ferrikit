//! Warnings emitted by ferrikit.
//!
//! scikit-learn reports non-fatal problems with the Python `warnings`
//! module. ferrikit sends them to [`warn`], which either records them in the
//! innermost active [`capture_warnings`] scope of the current thread, or
//! passes them to the handler set with [`set_warning_handler`]. Without a
//! handler, warnings are written to standard error.

use std::cell::RefCell;
use std::fmt;
use std::sync::{Arc, RwLock};

/// A warning emitted by ferrikit.
///
/// Each variant corresponds to a scikit-learn warning class, returned by
/// [`Warning::sklearn_category`]. The [`fmt::Display`] output is the text
/// of `str(warning)` in scikit-learn.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Warning {
    /// Corresponds to `sklearn.exceptions.ConvergenceWarning`.
    Convergence {
        /// Warning message.
        message: String,
    },
    /// Corresponds to `sklearn.exceptions.DataConversionWarning`.
    DataConversion {
        /// Warning message.
        message: String,
    },
    /// Corresponds to `sklearn.exceptions.DataDimensionalityWarning`.
    DataDimensionality {
        /// Warning message.
        message: String,
    },
    /// Corresponds to `sklearn.exceptions.EfficiencyWarning`.
    Efficiency {
        /// Warning message.
        message: String,
    },
    /// Corresponds to `sklearn.exceptions.FitFailedWarning`.
    FitFailed {
        /// Warning message.
        message: String,
    },
    /// Corresponds to `sklearn.exceptions.UndefinedMetricWarning`.
    UndefinedMetric {
        /// Warning message.
        message: String,
    },
    /// Corresponds to `sklearn.exceptions.PositiveSpectrumWarning`.
    PositiveSpectrum {
        /// Warning message.
        message: String,
    },
    /// Corresponds to `sklearn.exceptions.InconsistentVersionWarning`.
    InconsistentVersion {
        /// Estimator name.
        estimator_name: String,
        /// Version of the running library.
        current_version: String,
        /// Version that produced the saved estimator.
        original_version: String,
    },
    /// Corresponds to `sklearn.exceptions.EstimatorCheckFailedWarning`.
    EstimatorCheckFailed {
        /// Representation of the estimator, as `repr(estimator)`.
        estimator: String,
        /// Name of the check that failed.
        check_name: String,
        /// Message of the error raised by the check.
        exception: String,
        /// Status of the check.
        status: String,
        /// Whether the check was expected to fail.
        expected_to_fail: bool,
        /// Reason for the expected failure.
        expected_to_fail_reason: String,
    },
    /// Corresponds to the built-in `UserWarning`.
    User {
        /// Warning message.
        message: String,
    },
    /// Corresponds to the built-in `RuntimeWarning`.
    Runtime {
        /// Warning message.
        message: String,
    },
    /// Corresponds to the built-in `FutureWarning`.
    Future {
        /// Warning message.
        message: String,
    },
    /// Corresponds to the built-in `SyntaxWarning`, which scikit-learn
    /// emits for some conflicting parameters.
    Syntax {
        /// Warning message.
        message: String,
    },
    /// Corresponds to `scipy.linalg.LinAlgWarning`, a subclass of
    /// `RuntimeWarning` emitted by the solvers of SciPy.
    LinAlg {
        /// Warning message.
        message: String,
    },
}

impl Warning {
    /// Name of the corresponding scikit-learn or Python warning class.
    pub fn sklearn_category(&self) -> &'static str {
        match self {
            Self::Convergence { .. } => "ConvergenceWarning",
            Self::DataConversion { .. } => "DataConversionWarning",
            Self::DataDimensionality { .. } => "DataDimensionalityWarning",
            Self::Efficiency { .. } => "EfficiencyWarning",
            Self::FitFailed { .. } => "FitFailedWarning",
            Self::UndefinedMetric { .. } => "UndefinedMetricWarning",
            Self::PositiveSpectrum { .. } => "PositiveSpectrumWarning",
            Self::InconsistentVersion { .. } => "InconsistentVersionWarning",
            Self::EstimatorCheckFailed { .. } => "EstimatorCheckFailedWarning",
            Self::User { .. } => "UserWarning",
            Self::Runtime { .. } => "RuntimeWarning",
            Self::Future { .. } => "FutureWarning",
            Self::Syntax { .. } => "SyntaxWarning",
            Self::LinAlg { .. } => "LinAlgWarning",
        }
    }
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Convergence { message }
            | Self::DataConversion { message }
            | Self::DataDimensionality { message }
            | Self::Efficiency { message }
            | Self::FitFailed { message }
            | Self::UndefinedMetric { message }
            | Self::PositiveSpectrum { message }
            | Self::User { message }
            | Self::Runtime { message }
            | Self::Future { message }
            | Self::Syntax { message }
            | Self::LinAlg { message } => f.write_str(message),
            Self::InconsistentVersion {
                estimator_name,
                current_version,
                original_version,
            } => write!(
                f,
                "Trying to unpickle estimator {estimator_name} from version \
                 {original_version} when using version {current_version}. This might \
                 lead to breaking code or invalid results. Use at your own risk. For \
                 more info please refer to:\n\
                 https://scikit-learn.org/stable/model_persistence.html\
                 #security-maintainability-limitations"
            ),
            Self::EstimatorCheckFailed {
                estimator,
                check_name,
                exception,
                expected_to_fail,
                expected_to_fail_reason,
                ..
            } => {
                // The repeated "Expected to fail" wording reproduces the text of
                // scikit-learn 1.9.1.
                let expected = if *expected_to_fail {
                    format!("Expected to fail: {expected_to_fail_reason}")
                } else {
                    "Not expected to fail".to_owned()
                };
                write!(
                    f,
                    "Test {check_name} failed for estimator {estimator}.\n\
                     Expected to fail reason: {expected}\n\
                     Exception: {exception}"
                )
            }
        }
    }
}

/// Function that receives warnings that are not captured.
pub type WarningHandler = Arc<dyn Fn(&Warning) + Send + Sync>;

static HANDLER: RwLock<Option<WarningHandler>> = RwLock::new(None);

thread_local! {
    static CAPTURE_STACK: RefCell<Vec<Vec<Warning>>> = const { RefCell::new(Vec::new()) };
}

/// Sets the handler that receives warnings outside of [`capture_warnings`].
///
/// `None` restores the default handler, which writes
/// `"{category}: {message}"` to standard error. The handler is global to the
/// process.
pub fn set_warning_handler(handler: Option<WarningHandler>) {
    let mut slot = HANDLER
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *slot = handler;
}

/// Emits a warning.
///
/// The warning is recorded by the innermost [`capture_warnings`] scope of the
/// current thread if there is one. Otherwise it is passed to the warning
/// handler.
pub fn warn(warning: Warning) {
    let uncaptured = CAPTURE_STACK.with(|stack| match stack.borrow_mut().last_mut() {
        Some(scope) => {
            scope.push(warning);
            None
        }
        None => Some(warning),
    });
    let Some(warning) = uncaptured else {
        return;
    };
    let handler = HANDLER
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    match handler {
        Some(handler) => handler(&warning),
        None => eprintln!("{}: {warning}", warning.sklearn_category()),
    }
}

/// Runs `f` and returns its result with the warnings it emitted on the
/// current thread, in emission order.
///
/// This is the equivalent of `warnings.catch_warnings(record=True)`.
/// Scopes can be nested; a warning is recorded only by the innermost scope.
/// Warnings emitted on other threads are not recorded.
pub fn capture_warnings<R>(f: impl FnOnce() -> R) -> (R, Vec<Warning>) {
    struct ScopeGuard;

    impl Drop for ScopeGuard {
        fn drop(&mut self) {
            CAPTURE_STACK.with(|stack| {
                stack.borrow_mut().pop();
            });
        }
    }

    CAPTURE_STACK.with(|stack| stack.borrow_mut().push(Vec::new()));
    let guard = ScopeGuard;
    let result = f();
    let warnings = CAPTURE_STACK.with(|stack| {
        stack
            .borrow_mut()
            .last_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    });
    drop(guard);
    (result, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convergence(message: &str) -> Warning {
        Warning::Convergence {
            message: message.to_owned(),
        }
    }

    #[test]
    fn capture_records_warnings_in_order() {
        let (value, warnings) = capture_warnings(|| {
            warn(convergence("first"));
            warn(Warning::Efficiency {
                message: "second".to_owned(),
            });
            42
        });
        assert_eq!(value, 42);
        assert_eq!(
            warnings,
            vec![
                convergence("first"),
                Warning::Efficiency {
                    message: "second".to_owned()
                },
            ]
        );
    }

    #[test]
    fn nested_capture_records_only_in_the_innermost_scope() {
        let ((_, inner), outer) = capture_warnings(|| {
            warn(convergence("outer before"));
            let inner = capture_warnings(|| warn(convergence("inner")));
            warn(convergence("outer after"));
            inner
        });
        assert_eq!(inner, vec![convergence("inner")]);
        assert_eq!(
            outer,
            vec![convergence("outer before"), convergence("outer after")]
        );
    }

    #[test]
    fn capture_scope_is_removed_after_a_panic() {
        let result = std::panic::catch_unwind(|| {
            capture_warnings(|| panic!("failure inside the scope"));
        });
        assert!(result.is_err());
        CAPTURE_STACK.with(|stack| assert!(stack.borrow().is_empty()));
    }

    #[test]
    fn capture_does_not_record_warnings_from_other_threads() {
        let (_, warnings) = capture_warnings(|| {
            std::thread::spawn(|| {
                let (_, inner) = capture_warnings(|| warn(convergence("other thread")));
                assert_eq!(inner.len(), 1);
            })
            .join()
            .unwrap();
        });
        assert!(warnings.is_empty());
    }

    #[test]
    fn simple_warnings_display_their_message() {
        assert_eq!(
            convergence("did not converge").to_string(),
            "did not converge"
        );
    }

    #[test]
    fn each_variant_maps_to_its_sklearn_category() {
        let message = String::new;
        let cases = [
            (
                Warning::Convergence { message: message() },
                "ConvergenceWarning",
            ),
            (
                Warning::DataConversion { message: message() },
                "DataConversionWarning",
            ),
            (
                Warning::DataDimensionality { message: message() },
                "DataDimensionalityWarning",
            ),
            (
                Warning::Efficiency { message: message() },
                "EfficiencyWarning",
            ),
            (
                Warning::FitFailed { message: message() },
                "FitFailedWarning",
            ),
            (
                Warning::UndefinedMetric { message: message() },
                "UndefinedMetricWarning",
            ),
            (
                Warning::PositiveSpectrum { message: message() },
                "PositiveSpectrumWarning",
            ),
            (Warning::User { message: message() }, "UserWarning"),
            (Warning::Runtime { message: message() }, "RuntimeWarning"),
            (Warning::Future { message: message() }, "FutureWarning"),
            (Warning::LinAlg { message: message() }, "LinAlgWarning"),
        ];
        for (warning, expected) in cases {
            assert_eq!(warning.sklearn_category(), expected);
        }
    }
}
