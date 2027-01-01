//! Estimators called through `Box<dyn Estimator>` and
//! `ferrikit::base::dynamic` give the results of their typed methods.
//!
//! The methods that each estimator exposes are those that `hasattr` finds on
//! a fitted scikit-learn 1.9.1 estimator:
//!
//! ```python
//! [m for m in ["transform", "inverse_transform", "predict", "predict_proba",
//!              "predict_log_proba", "decision_function", "score", "classes_",
//!              "n_features_in_"] if hasattr(fitted, m)]
//! ```

use ferrikit::base::dynamic::{FeatureArray, Features, FitParams, Output, Target};
use ferrikit::base::{
    Estimator, Fit, FitSupervised, InverseTransform, Predict, PredictProba, Score, Transform,
};
use ferrikit::dummy::{DummyClassifier, DummyRegressor};
use ferrikit::exceptions::Error;
use ferrikit::linear_model::{ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge};
use ferrikit::naive_bayes::{BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB};
use ferrikit::neighbors::{KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors, Weights};
use ferrikit::preprocessing::{MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler};
use ndarray::{Array2, ArrayD, array};

fn x() -> Array2<f64> {
    array![
        [0.5, -1.0],
        [1.5, 0.0],
        [-0.5, 2.0],
        [2.0, 1.0],
        [0.0, -2.0],
        [3.0, 0.5]
    ]
}

fn labels() -> ArrayD<i64> {
    array![0_i64, 1, 0, 1, 0, 1].into_dyn()
}

fn targets() -> ArrayD<f64> {
    array![1.0, 2.5, -0.5, 3.0, 0.0, 4.0].into_dyn()
}

const METHODS: [&str; 9] = [
    "transform",
    "inverse_transform",
    "predict",
    "predict_proba",
    "predict_log_proba",
    "decision_function",
    "score",
    "classes_",
    "n_features_in_",
];

/// The methods that the dynamic layer of a fitted estimator exposes.
fn methods(estimator: &dyn Estimator, y: Target<'_>) -> Vec<&'static str> {
    let dynamic = estimator.as_dyn().expect("a dynamic estimator");
    let x = x();
    let features = Features::F64(x.view());
    let mut slot: Option<ArrayD<i64>> = None;
    let mut classes: Option<ArrayD<i64>> = None;
    let present = [
        dynamic.dyn_transform(features).is_some(),
        dynamic.dyn_inverse_transform(features).is_some(),
        dynamic
            .dyn_predict(features, Output::new(&mut slot))
            .is_some(),
        dynamic.dyn_predict_proba(features).is_some(),
        dynamic.dyn_predict_log_proba(features).is_some(),
        dynamic.dyn_decision_function(features).is_some(),
        dynamic.dyn_score(features, y, None).is_some(),
        dynamic.dyn_classes(Output::new(&mut classes)).is_some(),
        dynamic.dyn_n_features_in().is_some(),
    ];
    METHODS
        .iter()
        .zip(present)
        .filter(|(_, present)| *present)
        .map(|(name, _)| *name)
        .collect()
}

fn fit_dyn(estimator: &mut dyn Estimator, y: Option<Target<'_>>) {
    let x = x();
    estimator
        .as_dyn_mut()
        .expect("a dynamic estimator")
        .dyn_fit(Features::F64(x.view()), y, &FitParams::default())
        .unwrap();
}

fn transformed(estimator: &dyn Estimator) -> (Array2<f64>, Array2<f64>) {
    let dynamic = estimator.as_dyn().unwrap();
    let x = x();
    let forward = match dynamic
        .dyn_transform(Features::F64(x.view()))
        .unwrap()
        .unwrap()
    {
        FeatureArray::F64(x) => x,
        FeatureArray::F32(_) => panic!("float64 in, float64 out"),
    };
    let inverse = dynamic
        .dyn_inverse_transform(Features::F64(x.view()))
        .unwrap()
        .unwrap()
        .into_float::<f64>();
    (forward, inverse)
}

fn check_scaler<S: Estimator + Fit<f64> + Transform<f64> + InverseTransform<f64>>(mut typed: S) {
    let name = typed.estimator_name();
    let mut dynamic = typed.clone_unfitted();
    typed.fit(x().view()).unwrap();
    fit_dyn(dynamic.as_mut(), None);
    let (forward, inverse) = transformed(dynamic.as_ref());
    assert_eq!(forward, typed.transform(x().view()).unwrap(), "{name}");
    assert_eq!(
        inverse,
        typed.inverse_transform(x().view()).unwrap(),
        "{name}"
    );
    let y = labels();
    assert_eq!(
        methods(dynamic.as_ref(), Target::new(&y)),
        vec!["transform", "inverse_transform", "n_features_in_"],
        "{name}"
    );
}

#[test]
fn scalers_transform_as_their_typed_methods() {
    check_scaler(StandardScaler::new());
    check_scaler(MinMaxScaler::new());
    check_scaler(MaxAbsScaler::new());
    check_scaler(RobustScaler::new());
}

#[test]
fn scalers_keep_float32() {
    let mut scaler: Box<dyn Estimator> = Box::new(StandardScaler::new());
    let x = x().mapv(|v| v as f32);
    let dynamic = scaler.as_dyn_mut().unwrap();
    dynamic
        .dyn_fit(Features::F32(x.view()), None, &FitParams::default())
        .unwrap();
    let mut typed = StandardScaler::new();
    Fit::<f32>::fit(&mut typed, x.view()).unwrap();
    match scaler
        .as_dyn()
        .unwrap()
        .dyn_transform(Features::F32(x.view()))
    {
        Some(Ok(FeatureArray::F32(transformed))) => {
            assert_eq!(transformed, typed.transform(x.view()).unwrap());
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn sample_weights_reach_the_estimators_that_take_them() {
    let x = x();
    let weights = array![1.0, 2.0, 0.5, 1.0, 3.0, 1.0];
    let params = FitParams {
        sample_weight: Some(weights.view()),
    };
    let mut dynamic = StandardScaler::new();
    dynamic
        .as_dyn_mut()
        .unwrap()
        .dyn_fit(Features::F64(x.view()), None, &params)
        .unwrap();
    let mut typed = StandardScaler::new();
    typed
        .fit_with_sample_weight(x.view(), Some(weights.view()))
        .unwrap();
    assert_eq!(dynamic.mean().unwrap(), typed.mean().unwrap());

    for (mut estimator, name) in [
        (
            Box::new(MinMaxScaler::new()) as Box<dyn Estimator>,
            "MinMaxScaler",
        ),
        (Box::new(MaxAbsScaler::new()), "MaxAbsScaler"),
        (Box::new(RobustScaler::new()), "RobustScaler"),
    ] {
        let error = estimator
            .as_dyn_mut()
            .unwrap()
            .dyn_fit(Features::F64(x.view()), None, &params)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidType { .. }), "{error:?}");
        assert_eq!(
            error.to_string(),
            format!("{name}.fit() got an unexpected keyword argument 'sample_weight'")
        );
    }

    let y = targets();
    let mut dynamic = LinearRegression::new();
    dynamic
        .as_dyn_mut()
        .unwrap()
        .dyn_fit(Features::F64(x.view()), Some(Target::new(&y)), &params)
        .unwrap();
    let mut typed = LinearRegression::new();
    typed
        .fit_with_sample_weight(x.view(), y.view(), Some(weights.view()))
        .unwrap();
    assert_eq!(dynamic.coef().unwrap(), typed.coef().unwrap());
}

fn check_regressor<
    R: Estimator + FitSupervised<f64, f64> + Predict<f64, f64> + Predict<f64, f32> + Score<f64, f64>,
>(
    mut typed: R,
) {
    let name = typed.estimator_name();
    let mut dynamic = typed.clone_unfitted();
    let y = targets();
    typed.fit(x().view(), y.view()).unwrap();
    fit_dyn(dynamic.as_mut(), Some(Target::new(&y)));
    let estimator = dynamic.as_dyn().unwrap();
    let x = x();
    let mut f64_slot: Option<ArrayD<f64>> = None;
    estimator
        .dyn_predict(Features::F64(x.view()), Output::new(&mut f64_slot))
        .unwrap()
        .unwrap();
    assert_eq!(
        f64_slot.unwrap(),
        typed.predict(x.view()).unwrap(),
        "{name}"
    );
    let mut f32_slot: Option<ArrayD<f32>> = None;
    estimator
        .dyn_predict(Features::F64(x.view()), Output::new(&mut f32_slot))
        .unwrap()
        .unwrap();
    assert_eq!(
        f32_slot.unwrap(),
        Predict::<f64, f32>::predict(&typed, x.view()).unwrap(),
        "{name}"
    );
    assert_eq!(
        estimator
            .dyn_score(Features::F64(x.view()), Target::new(&y), None)
            .unwrap()
            .unwrap(),
        typed.score(x.view(), y.view(), None).unwrap(),
        "{name}"
    );
    assert_eq!(
        methods(dynamic.as_ref(), Target::new(&y)),
        vec!["predict", "score", "n_features_in_"],
        "{name}"
    );
    let labels = labels();
    let error = dynamic
        .as_dyn_mut()
        .unwrap()
        .dyn_fit(
            Features::F64(x.view()),
            Some(Target::new(&labels)),
            &FitParams::default(),
        )
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("This {name} takes a float target, not int64.")
    );
    let mut labels_slot: Option<ArrayD<i64>> = None;
    let error = dynamic
        .as_dyn()
        .unwrap()
        .dyn_predict(Features::F64(x.view()), Output::new(&mut labels_slot))
        .unwrap()
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("This {name} gives labels of dtype float64, not int64.")
    );
}

#[test]
fn regressors_predict_as_their_typed_methods() {
    check_regressor(LinearRegression::new());
    check_regressor(Ridge::new());
    check_regressor(DummyRegressor::new());
    check_regressor(ElasticNet::new().alpha(0.1));
    check_regressor(Lasso::new().alpha(0.1));
    check_regressor(KNeighborsRegressor::new().n_neighbors(3));
    check_regressor(KNeighborsRegressor::new().weights(Weights::Distance));
}

#[test]
fn logistic_regression_predicts_as_its_typed_methods() {
    let mut typed = LogisticRegression::<i64>::new();
    let mut dynamic = typed.clone_unfitted();
    let y = labels();
    typed.fit(x().view(), y.view()).unwrap();
    fit_dyn(dynamic.as_mut(), Some(Target::new(&y)));
    let estimator = dynamic.as_dyn().unwrap();
    let x = x();
    let features = Features::F64(x.view());
    let mut slot: Option<ArrayD<i64>> = None;
    estimator
        .dyn_predict(features, Output::new(&mut slot))
        .unwrap()
        .unwrap();
    assert_eq!(slot.unwrap(), typed.predict(x.view()).unwrap());
    assert_eq!(
        estimator.dyn_predict_proba(features).unwrap().unwrap(),
        typed.predict_proba(x.view()).unwrap()
    );
    let log_proba = estimator.dyn_predict_log_proba(features).unwrap().unwrap();
    assert_eq!(
        log_proba.outputs()[0],
        &typed.predict_log_proba(x.view()).unwrap()
    );
    assert_eq!(
        estimator.dyn_decision_function(features).unwrap().unwrap(),
        typed.decision_function(x.view()).unwrap()
    );
    let mut classes: Option<ArrayD<i64>> = None;
    estimator
        .dyn_classes(Output::new(&mut classes))
        .unwrap()
        .unwrap();
    assert_eq!(classes.unwrap(), array![0_i64, 1].into_dyn());
    assert_eq!(
        methods(dynamic.as_ref(), Target::new(&y)),
        vec![
            "predict",
            "predict_proba",
            "predict_log_proba",
            "decision_function",
            "score",
            "classes_",
            "n_features_in_"
        ]
    );
    let strings = y.mapv(|v| v.to_string());
    let error = dynamic
        .as_dyn_mut()
        .unwrap()
        .dyn_fit(features, Some(Target::new(&strings)), &FitParams::default())
        .unwrap_err();
    assert!(matches!(error, Error::InvalidType { .. }), "{error:?}");
    assert_eq!(
        error.to_string(),
        "This LogisticRegression takes labels of dtype int64, not str."
    );
}

#[test]
fn dummy_classifier_predicts_as_its_typed_methods() {
    let mut typed = DummyClassifier::<i64>::new();
    let mut dynamic = typed.clone_unfitted();
    let y = labels();
    typed.fit(x().view(), y.view()).unwrap();
    fit_dyn(dynamic.as_mut(), Some(Target::new(&y)));
    let x = x();
    let features = Features::F64(x.view());
    let estimator = dynamic.as_dyn().unwrap();
    assert_eq!(
        estimator.dyn_predict_proba(features).unwrap().unwrap(),
        typed.predict_proba(x.view()).unwrap()
    );
    assert_eq!(
        estimator.dyn_predict_log_proba(features).unwrap().unwrap(),
        typed.predict_log_proba(x.view()).unwrap()
    );
    assert_eq!(
        methods(dynamic.as_ref(), Target::new(&y)),
        vec![
            "predict",
            "predict_proba",
            "predict_log_proba",
            "score",
            "classes_",
            "n_features_in_"
        ]
    );
}

#[test]
fn kneighbors_classifier_predicts_as_its_typed_methods() {
    let mut typed = KNeighborsClassifier::<i64>::new().n_neighbors(3);
    let mut dynamic = typed.clone_unfitted();
    let y = labels();
    typed.fit(x().view(), y.view()).unwrap();
    fit_dyn(dynamic.as_mut(), Some(Target::new(&y)));
    let x = x();
    let features = Features::F64(x.view());
    let estimator = dynamic.as_dyn().unwrap();
    assert_eq!(
        estimator.dyn_predict_proba(features).unwrap().unwrap(),
        typed.predict_proba(x.view()).unwrap()
    );
    let mut slot: Option<ArrayD<i64>> = None;
    estimator
        .dyn_predict(features, Output::new(&mut slot))
        .unwrap()
        .unwrap();
    assert_eq!(slot.unwrap(), typed.predict(x.view()).unwrap());
    assert_eq!(
        methods(dynamic.as_ref(), Target::new(&y)),
        vec![
            "predict",
            "predict_proba",
            "score",
            "classes_",
            "n_features_in_"
        ]
    );
    let weights = array![1.0, 2.0, 0.5, 1.0, 3.0, 1.0];
    let error = dynamic
        .as_dyn_mut()
        .unwrap()
        .dyn_fit(
            features,
            Some(Target::new(&y)),
            &FitParams {
                sample_weight: Some(weights.view()),
            },
        )
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "KNeighborsClassifier.fit() got an unexpected keyword argument 'sample_weight'"
    );
}

#[test]
fn supervised_estimators_require_a_target() {
    let x = x();
    let cases: [(Box<dyn Estimator>, &str); 7] = [
        (
            Box::new(KNeighborsClassifier::<i64>::new()),
            "This KNeighborsClassifier estimator requires y to be passed, but the target y is \
             None.",
        ),
        (
            Box::new(KNeighborsRegressor::new()),
            "This KNeighborsRegressor estimator requires y to be passed, but the target y is \
             None.",
        ),
        (
            Box::new(LinearRegression::new()),
            "This LinearRegression estimator requires y to be passed, but the target y is None.",
        ),
        (
            Box::new(Ridge::new()),
            "This Ridge estimator requires y to be passed, but the target y is None.",
        ),
        (
            Box::new(LogisticRegression::<i64>::new()),
            "This LogisticRegression estimator requires y to be passed, but the target y is \
             None.",
        ),
        (
            Box::new(DummyClassifier::<i64>::new()),
            "Found input variables with inconsistent numbers of samples: [6, 1]",
        ),
        (
            Box::new(DummyRegressor::new()),
            "Input should have at least 1 dimension i.e. satisfy `len(x.shape) > 0`, got scalar \
             `array(None, dtype=object)` instead.",
        ),
    ];
    for (mut estimator, message) in cases {
        let error = estimator
            .as_dyn_mut()
            .unwrap()
            .dyn_fit(Features::F64(x.view()), None, &FitParams::default())
            .unwrap_err();
        assert_eq!(error.to_string(), message);
    }
}

#[test]
fn has_method_agrees_with_the_methods() {
    use ferrikit::base::dynamic::Method;
    let all = [
        Method::Transform,
        Method::InverseTransform,
        Method::Predict,
        Method::PredictProba,
        Method::PredictLogProba,
        Method::DecisionFunction,
        Method::Score,
        Method::Classes,
        Method::NFeaturesIn,
    ];
    let y = labels();
    let estimators: [Box<dyn Estimator>; 4] = [
        Box::new(StandardScaler::new()),
        Box::new(Ridge::new()),
        Box::new(LogisticRegression::<i64>::new()),
        Box::new(DummyClassifier::<i64>::new()),
    ];
    for estimator in estimators {
        let dynamic = estimator.as_dyn().unwrap();
        let named: Vec<&str> = all
            .iter()
            .filter(|m| dynamic.has_method(**m))
            .map(|m| m.name())
            .collect();
        assert_eq!(named, methods(estimator.as_ref(), Target::new(&y)));
    }
}

#[test]
fn fitted_copies_keep_the_fitted_state() {
    let mut scaler = StandardScaler::new();
    scaler.fit(x().view()).unwrap();
    let copy = scaler.clone_fitted().unwrap();
    assert!(copy.is_fitted());
    assert!(!scaler.clone_unfitted().is_fitted());
    assert_eq!(
        copy.python_type(),
        "<class 'sklearn.preprocessing._data.StandardScaler'>"
    );
    assert_eq!(
        LogisticRegression::<i64>::new().python_type(),
        "<class 'sklearn.linear_model._logistic.LogisticRegression'>"
    );
}

#[test]
fn features_reborrow_with_a_shorter_lifetime() {
    let x = x();
    let features = Features::F64(x.view());
    assert_eq!(features.reborrow().ncols(), 2);
    assert_eq!(features.reborrow().nrows(), 6);
}

#[test]
fn pipelines_end_with_nearest_neighbors() {
    use ferrikit::base::FitTransform;
    use ferrikit::pipeline::{Step, make_pipeline};
    let x = x();
    let y = labels();
    let mut pipeline = make_pipeline(vec![
        Step::estimator(StandardScaler::new()),
        Step::estimator(KNeighborsClassifier::<i64>::new().n_neighbors(3)),
    ]);
    FitSupervised::<f64, i64>::fit(&mut pipeline, x.view(), y.view()).unwrap();
    let mut scaler = StandardScaler::new();
    let scaled = scaler.fit_transform(x.view()).unwrap();
    let mut typed = KNeighborsClassifier::<i64>::new().n_neighbors(3);
    typed.fit(scaled.view(), y.view()).unwrap();
    let predicted: ArrayD<i64> = Predict::<f64, i64>::predict(&pipeline, x.view()).unwrap();
    assert_eq!(predicted, typed.predict(scaled.view()).unwrap());
    assert_eq!(
        pipeline.predict_proba(x.view()).unwrap(),
        typed.predict_proba(scaled.view()).unwrap()
    );
}

#[test]
fn nearest_neighbors_only_expose_their_number_of_features() {
    let mut dynamic: Box<dyn Estimator> = Box::new(NearestNeighbors::new().n_neighbors(2));
    let y = labels();
    // NearestNeighbors.fit ignores y, as in scikit-learn.
    fit_dyn(dynamic.as_mut(), Some(Target::new(&y)));
    assert_eq!(
        methods(dynamic.as_ref(), Target::new(&y)),
        vec!["n_features_in_"]
    );
    assert_eq!(
        dynamic.python_type(),
        "<class 'sklearn.neighbors._unsupervised.NearestNeighbors'>"
    );
}

#[test]
fn gaussian_nb_predicts_as_its_typed_methods() {
    let mut typed = GaussianNB::<i64>::new();
    let mut dynamic = typed.clone_unfitted();
    let y = labels();
    typed.fit(x().view(), y.view()).unwrap();
    fit_dyn(dynamic.as_mut(), Some(Target::new(&y)));
    let x = x();
    let features = Features::F64(x.view());
    let estimator = dynamic.as_dyn().unwrap();
    assert_eq!(
        estimator.dyn_predict_proba(features).unwrap().unwrap(),
        typed.predict_proba(x.view()).unwrap()
    );
    assert_eq!(
        methods(dynamic.as_ref(), Target::new(&y)),
        vec![
            "predict",
            "predict_proba",
            "predict_log_proba",
            "score",
            "classes_",
            "n_features_in_"
        ]
    );
}

#[test]
fn discrete_naive_bayes_expose_the_methods_of_scikit_learn() {
    let y = labels();
    let counts = x().mapv(|v| (v * 3.0).abs().round());
    let cases: [Box<dyn Estimator>; 4] = [
        Box::new(MultinomialNB::<i64>::new()),
        Box::new(ComplementNB::<i64>::new()),
        Box::new(BernoulliNB::<i64>::new()),
        Box::new(CategoricalNB::<i64>::new()),
    ];
    for mut model in cases {
        model
            .as_dyn_mut()
            .unwrap()
            .dyn_fit(
                Features::F64(counts.view()),
                Some(Target::new(&y)),
                &FitParams::default(),
            )
            .unwrap();
        assert_eq!(
            methods(model.as_ref(), Target::new(&y)),
            vec![
                "predict",
                "predict_proba",
                "predict_log_proba",
                "score",
                "classes_",
                "n_features_in_"
            ],
            "{}",
            model.estimator_name()
        );
    }
}
