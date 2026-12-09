//! The facade exposes the core items under scikit-learn module names.

use ferrikit::base::{Estimator, Param, ParamValue, clone, is_classifier};
use ferrikit::exceptions::{Error, Result, Warning, capture_warnings, warn};
use ferrikit::utils::{Tags, get_tags};

#[derive(Debug, Clone)]
struct Constant {
    value: f64,
}

impl Estimator for Constant {
    fn estimator_name(&self) -> &'static str {
        "Constant"
    }

    fn params(&self) -> Vec<Param> {
        vec![Param::new("value", self.value, 0.0)]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        self.value = value.expect_float(self.estimator_name(), name)?;
        Ok(())
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }

    fn tags(&self) -> Tags {
        Tags::base().classifier_mixin()
    }
}

#[test]
fn core_items_are_reachable_through_the_facade() {
    let mut estimator = Constant { value: 0.0 };
    estimator.set_params(&[("value", 2.5.into())]).unwrap();
    assert_eq!(clone(&estimator).repr(), "Constant(value=2.5)");
    assert!(is_classifier(&estimator));
    assert!(get_tags(&estimator).target_tags.required);
    assert_eq!(
        Error::not_fitted("Constant").sklearn_exception(),
        Some("NotFittedError")
    );
    let (_, warnings) = capture_warnings(|| {
        warn(Warning::User {
            message: "checked".to_owned(),
        })
    });
    assert_eq!(warnings.len(), 1);
}
