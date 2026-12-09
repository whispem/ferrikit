//! The facade exposes the core items under scikit-learn module names.

use ferrikit::base::{Estimator, Param, ParamValue, clone, is_classifier};
use ferrikit::exceptions::{Error, Result, Warning, capture_warnings, warn};
use ferrikit::utils::multiclass::{TargetType, type_of_target};
use ferrikit::utils::validation::{CheckOptions, column_or_1d};
use ferrikit::utils::{Tags, check_array, get_tags};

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

#[test]
fn validation_is_reachable_through_the_facade() {
    let x = ndarray::array![[1.0, 2.0], [3.0, 4.0]];
    assert_eq!(check_array(x.view(), &CheckOptions::default()), Ok(()));
    let y = ndarray::array![[0_i64], [1]];
    let flat = column_or_1d(y.view(), false).unwrap();
    assert_eq!(
        type_of_target(flat.view(), "y", false),
        Ok(TargetType::Binary)
    );
}
