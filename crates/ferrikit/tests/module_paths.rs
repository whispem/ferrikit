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

#[test]
fn standard_scaler_is_reachable_through_the_facade() {
    use ferrikit::base::{FitTransform, InverseTransform};
    use ferrikit::preprocessing::StandardScaler;

    let x = ndarray::array![[1.0_f32, 10.0], [3.0, 30.0]];
    let mut scaler = StandardScaler::new();
    let scaled = scaler.fit_transform(x.view()).unwrap();
    assert_eq!(scaled, ndarray::array![[-1.0_f32, -1.0], [1.0, 1.0]]);
    assert_eq!(scaler.inverse_transform(scaled.view()).unwrap(), x);
}

#[test]
fn readme_example() {
    use ferrikit::base::{FitTransform, InverseTransform};
    use ferrikit::preprocessing::StandardScaler;
    use ndarray::array;

    let x = array![[1.0, 10.0], [3.0, 30.0]];
    let mut scaler = StandardScaler::new();
    let scaled = scaler.fit_transform(x.view()).unwrap();
    assert_eq!(scaled, array![[-1.0, -1.0], [1.0, 1.0]]);
    assert_eq!(scaler.inverse_transform(scaled.view()).unwrap(), x);
}

#[test]
fn random_state_is_reachable_through_the_facade() {
    use ferrikit::utils::{Seed, check_random_state};

    let rng = check_random_state(&Seed::Int(0)).unwrap();
    let value = rng.lock().unwrap().random_sample();
    // numpy.random.RandomState(0).random_sample()
    assert_eq!(value, 0.5488135039273248);
}

#[test]
fn metrics_are_reachable_through_the_facade() {
    use ferrikit::metrics::{Multioutput, accuracy_score, r2_score};

    let y_true = ndarray::array![1, 2, 3, 4];
    let y_pred = ndarray::array![1, 2, 0, 4];
    assert_eq!(
        accuracy_score(y_true.view(), y_pred.view(), true, None),
        Ok(0.75)
    );
    let y = ndarray::array![1.0, 2.0, 3.0];
    let score = r2_score(y.view(), y.view(), None, &Multioutput::UniformAverage, true).unwrap();
    assert_eq!(score.as_scalar(), Some(1.0));
}

#[test]
fn dummy_regressor_is_reachable_through_the_facade() {
    use ferrikit::base::{FitSupervised, Predict, Score};
    use ferrikit::dummy::{DummyRegressor, RegressorStrategy};

    let x = ndarray::Array2::<f64>::zeros((4, 2));
    let y = ndarray::array![1.0, 2.0, 3.0, 10.0].into_dyn();
    let mut regressor = DummyRegressor::new().strategy(RegressorStrategy::Median);
    regressor.fit(x.view(), y.view()).unwrap();
    let predicted: ndarray::ArrayD<f64> = regressor.predict(x.view()).unwrap();
    assert_eq!(predicted, ndarray::array![2.5, 2.5, 2.5, 2.5].into_dyn());
    assert!(regressor.score(x.view(), y.view(), None).unwrap() < 0.0);
}

#[test]
fn dummy_classifier_is_reachable_through_the_facade() {
    use ferrikit::base::{FitSupervised, Predict, PredictProba, Score};
    use ferrikit::dummy::{ClassifierStrategy, DummyClassifier};

    let x = ndarray::Array2::<f64>::zeros((4, 2));
    let y = ndarray::array![1_i64, 2, 2, 3].into_dyn();
    let mut classifier = DummyClassifier::new().strategy(ClassifierStrategy::MostFrequent);
    classifier.fit(x.view(), y.view()).unwrap();
    let predicted: ndarray::ArrayD<i64> = classifier.predict(x.view()).unwrap();
    assert_eq!(predicted, ndarray::array![2_i64, 2, 2, 2].into_dyn());
    let probabilities = classifier.predict_proba(x.view()).unwrap();
    assert_eq!(
        probabilities.outputs()[0].row(0).to_vec(),
        vec![0.0, 1.0, 0.0]
    );
    assert_eq!(classifier.score(x.view(), y.view(), None).unwrap(), 0.5);
}

#[test]
fn linear_regression_is_reachable_through_the_facade() {
    use ferrikit::base::{FitSupervised, Predict, Score};
    use ferrikit::linear_model::LinearRegression;

    let x = ndarray::array![[0.0], [1.0], [2.0], [3.0]];
    let y = ndarray::array![1.0, 3.0, 5.0, 7.0].into_dyn();
    let mut regressor = LinearRegression::new();
    regressor.fit(x.view(), y.view()).unwrap();
    let predicted: ndarray::ArrayD<f64> = regressor.predict(ndarray::array![[4.0]].view()).unwrap();
    assert!((predicted[[0]] - 9.0).abs() < 1e-12);
    assert!((regressor.score(x.view(), y.view(), None).unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn ridge_is_reachable_through_the_facade() {
    use ferrikit::base::{FitSupervised, Predict};
    use ferrikit::linear_model::{Ridge, RidgeAlpha, RidgeSolver};

    let x = ndarray::array![[0.0], [1.0], [2.0], [3.0]];
    let y = ndarray::array![1.0, 3.0, 5.0, 7.0].into_dyn();
    let mut regressor = Ridge::new()
        .alpha(RidgeAlpha::Scalar(0.0))
        .solver(RidgeSolver::Svd);
    regressor.fit(x.view(), y.view()).unwrap();
    let predicted: ndarray::ArrayD<f64> = regressor.predict(ndarray::array![[4.0]].view()).unwrap();
    assert!((predicted[[0]] - 9.0).abs() < 1e-12);
}

#[test]
fn logistic_regression_is_reachable_through_the_facade() {
    use ferrikit::base::{FitSupervised, Predict, PredictProba, Probabilities};
    use ferrikit::linear_model::{LogisticRegression, LogisticSolver};

    let x = ndarray::array![[0.0], [1.0], [3.0], [4.0]];
    let y = ndarray::array![0_i64, 0, 1, 1].into_dyn();
    let mut classifier = LogisticRegression::<i64>::new().solver(LogisticSolver::Lbfgs);
    classifier.fit(x.view(), y.view()).unwrap();
    let predicted = Predict::<f64, i64>::predict(&classifier, x.view()).unwrap();
    assert_eq!(predicted, y);
    let Probabilities::Single(proba) = classifier.predict_proba(x.view()).unwrap() else {
        panic!("one output");
    };
    assert!(
        proba
            .rows()
            .into_iter()
            .all(|row| (row.sum() - 1.0).abs() < 1e-12)
    );
}

#[test]
fn regression_metrics_are_reachable_through_the_facade() {
    use ferrikit::metrics::{Multioutput, max_error, mean_squared_error};

    let y_true = ndarray::array![3.0, -0.5, 2.0, 7.0];
    let y_pred = ndarray::array![2.5, 0.0, 2.0, 8.0];
    let mse =
        mean_squared_error(y_true.view(), y_pred.view(), None, &Multioutput::default()).unwrap();
    assert_eq!(mse.as_scalar(), Some(0.375));
    assert_eq!(max_error(y_true.view(), y_pred.view()), Ok(1.0));
}

#[test]
fn scalers_are_reachable_through_the_facade() {
    use ferrikit::base::FitTransform;
    use ferrikit::preprocessing::{MaxAbsScaler, MinMaxScaler, RobustScaler};

    let x = ndarray::array![[1.0, -4.0], [3.0, 2.0], [2.0, 0.0]];
    let scaled = MinMaxScaler::new().fit_transform(x.view()).unwrap();
    assert_eq!(scaled.column(0).to_vec(), vec![0.0, 1.0, 0.5]);
    let scaled = MaxAbsScaler::new().fit_transform(x.view()).unwrap();
    assert_eq!(scaled.column(1).to_vec(), vec![-1.0, 0.5, 0.0]);
    let scaled = RobustScaler::new().fit_transform(x.view()).unwrap();
    assert_eq!(scaled.column(0).to_vec(), vec![-1.0, 1.0, 0.0]);
}

#[test]
fn confusion_matrices_are_reachable_through_the_facade() {
    use ferrikit::metrics::{balanced_accuracy_score, confusion_matrix};

    let y_true = ndarray::array![0, 1, 1, 0];
    let y_pred = ndarray::array![0, 1, 0, 0];
    let cm = confusion_matrix(y_true.view(), y_pred.view(), None, None, None).unwrap();
    assert_eq!(cm, ndarray::array![[2.0, 0.0], [1.0, 1.0]]);
    let score = balanced_accuracy_score(y_true.view(), y_pred.view(), None, false).unwrap();
    assert!((score - 0.75).abs() < 1e-15);
}

#[test]
fn precision_and_recall_are_reachable_through_the_facade() {
    use ferrikit::metrics::{Average, PrfOptions, f1_score, precision_score};

    let y_true = ndarray::array![0, 1, 2, 0, 1, 2];
    let y_pred = ndarray::array![0, 2, 1, 0, 0, 1];
    let options = PrfOptions {
        average: Some(Average::Macro),
        ..PrfOptions::default()
    };
    let precision = precision_score(y_true.view(), y_pred.view(), &options).unwrap();
    assert!((precision.as_scalar().unwrap() - 2.0 / 9.0).abs() < 1e-15);
    let f1 = f1_score(y_true.view(), y_pred.view(), &options).unwrap();
    assert!((f1.as_scalar().unwrap() - 4.0 / 15.0).abs() < 1e-15);
}

#[test]
fn log_loss_is_reachable_through_the_facade() {
    use ferrikit::metrics::log_loss;

    let y_true = ndarray::array![0, 1];
    let y_proba = ndarray::array![0.5, 0.5];
    let loss = log_loss(y_true.view(), y_proba.view(), true, None, None).unwrap();
    assert!((loss - std::f64::consts::LN_2).abs() < 1e-15);
}
