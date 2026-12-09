//! Differential tests against `sklearn.exceptions` of scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/exceptions.py`.

use std::collections::BTreeSet;

use ferrikit_core::{Error, Warning};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/exceptions.json")).expect("valid fixture")
}

fn text(value: &Value) -> String {
    value.as_str().expect("string value").to_owned()
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(
        fixture()["sklearn_version"],
        ferrikit_core::SKLEARN_REFERENCE_VERSION
    );
}

#[test]
fn not_fitted_message_matches() {
    let case = &fixture()["not_fitted"];
    let error = Error::not_fitted(&text(&case["estimator"]));
    assert_eq!(error.to_string(), text(&case["message"]));
    assert_eq!(error.sklearn_exception(), Some("NotFittedError"));
}

#[test]
fn inconsistent_version_message_matches() {
    let case = &fixture()["inconsistent_version"];
    let fields = &case["fields"];
    let warning = Warning::InconsistentVersion {
        estimator_name: text(&fields["estimator_name"]),
        current_version: text(&fields["current_sklearn_version"]),
        original_version: text(&fields["original_sklearn_version"]),
    };
    assert_eq!(warning.to_string(), text(&case["str"]));
}

#[test]
fn estimator_check_failed_messages_match() {
    for case in fixture()["estimator_check_failed"]
        .as_array()
        .expect("array of cases")
    {
        let fields = &case["fields"];
        let warning = Warning::EstimatorCheckFailed {
            estimator: text(&case["estimator"]),
            check_name: text(&fields["check_name"]),
            exception: text(&fields["exception"]),
            status: text(&fields["status"]),
            expected_to_fail: fields["expected_to_fail"].as_bool().expect("bool"),
            expected_to_fail_reason: text(&fields["expected_to_fail_reason"]),
        };
        assert_eq!(warning.to_string(), text(&case["str"]));
    }
}

#[test]
fn every_sklearn_exception_class_is_mapped_or_listed_as_out_of_scope() {
    let message = String::new;
    let mapped: BTreeSet<&str> = [
        Error::not_fitted("X").sklearn_exception().expect("mapped"),
        Warning::Convergence { message: message() }.sklearn_category(),
        Warning::DataConversion { message: message() }.sklearn_category(),
        Warning::DataDimensionality { message: message() }.sklearn_category(),
        Warning::Efficiency { message: message() }.sklearn_category(),
        Warning::FitFailed { message: message() }.sklearn_category(),
        Warning::UndefinedMetric { message: message() }.sklearn_category(),
        Warning::PositiveSpectrum { message: message() }.sklearn_category(),
        Warning::InconsistentVersion {
            estimator_name: message(),
            current_version: message(),
            original_version: message(),
        }
        .sklearn_category(),
        Warning::EstimatorCheckFailed {
            estimator: message(),
            check_name: message(),
            exception: message(),
            status: message(),
            expected_to_fail: false,
            expected_to_fail_reason: message(),
        }
        .sklearn_category(),
    ]
    .into_iter()
    .collect();
    // Not in the API reference of 1.9.1. UnsetMetadataPassedError comes with
    // metadata routing and SkipTestWarning with the estimator checks.
    let out_of_scope = BTreeSet::from(["SkipTestWarning", "UnsetMetadataPassedError"]);

    let reference: BTreeSet<String> = fixture()["classes"]
        .as_array()
        .expect("array of names")
        .iter()
        .map(text)
        .collect();
    let covered: BTreeSet<String> = mapped
        .union(&out_of_scope)
        .map(|name| (*name).to_owned())
        .collect();
    assert_eq!(covered, reference);
}
