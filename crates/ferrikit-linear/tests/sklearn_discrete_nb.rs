//! Differential tests against `MultinomialNB`, `ComplementNB`,
//! `BernoulliNB` and `CategoricalNB` of scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/discrete_nb.py`.

use ferrikit_core::{
    Estimator, Float, Label, ParamValue, Predict, PredictProba, Result, Score, capture_warnings,
};
use ferrikit_linear::naive_bayes::{BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB};
use ferrikit_testing::{assert_allclose, float, float_array};
use ndarray::{Array1, Array2, ArrayD, Ix1, Ix2, IxDyn};
use serde_json::Value;

/// scikit-learn hands the matrix products to BLAS, whose sums are ordered
/// otherwise.
const RTOL: f64 = 1e-12;
const ATOL: f64 = 1e-12;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/discrete_nb.json")).expect("valid fixture")
}

trait FixtureLabel: Label + PartialEq + Sized {
    fn parse(value: &Value) -> Self;
}

impl FixtureLabel for i64 {
    fn parse(value: &Value) -> Self {
        value.as_i64().unwrap()
    }
}

impl FixtureLabel for String {
    fn parse(value: &Value) -> Self {
        value.as_str().unwrap().to_owned()
    }
}

fn labels<T: FixtureLabel>(value: &Value) -> ArrayD<T> {
    let shape: Vec<usize> = value["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap() as usize)
        .collect();
    let data: Vec<T> = value["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(T::parse)
        .collect();
    ArrayD::from_shape_vec(IxDyn(&shape), data).unwrap()
}

fn matrix<F: Float>(value: &Value) -> Array2<F> {
    float_array(value)
        .into_dimensionality::<Ix2>()
        .unwrap()
        .mapv(F::from_f64)
}

fn param(value: &Value) -> ParamValue {
    match value {
        Value::Null => ParamValue::None,
        Value::Bool(b) => ParamValue::Bool(*b),
        Value::Number(n) if n.is_i64() => ParamValue::Int(n.as_i64().unwrap()),
        Value::Number(n) => ParamValue::Float(n.as_f64().unwrap()),
        Value::Array(items) => ParamValue::List(items.iter().map(param).collect()),
        other => panic!("unexpected parameter {other}"),
    }
}

/// The common interface of the four classifiers, for the test.
trait Model<T: FixtureLabel>:
    Estimator + Predict<f64, T> + Predict<f32, T> + Score<f64, T> + Score<f32, T> + Sized
{
    fn make() -> Self;
    fn fit_weighted(
        &mut self,
        x: &Array2<f64>,
        y: &ArrayD<T>,
        w: Option<&Array1<f64>>,
    ) -> Result<()>;
    fn fit_weighted_f32(
        &mut self,
        x: &Array2<f32>,
        y: &ArrayD<T>,
        w: Option<&Array1<f64>>,
    ) -> Result<()>;
    fn partial(
        &mut self,
        x: &Array2<f64>,
        y: &ArrayD<T>,
        classes: Option<&[T]>,
        w: Option<&Array1<f64>>,
    ) -> Result<()>;
    fn class_count(&self) -> Vec<f64>;
    fn class_log_prior(&self) -> Vec<f64>;
    fn classes(&self) -> Vec<T>;
    fn features(&self, case: &Value, rtol: f64);
    fn outputs(&self, x: &Array2<f64>) -> (Probabilities2, Array2<f64>, Array2<f64>);
    fn outputs_f32(&self, x: &Array2<f32>) -> (Probabilities2, Array2<f64>, Array2<f64>);
}

type Probabilities2 = Array2<f64>;

macro_rules! model {
    ($name:ident) => {
        impl<T: FixtureLabel> Model<T> for $name<T> {
            fn make() -> Self {
                $name::new()
            }
            fn fit_weighted(
                &mut self,
                x: &Array2<f64>,
                y: &ArrayD<T>,
                w: Option<&Array1<f64>>,
            ) -> Result<()> {
                self.fit_with_sample_weight(x.view(), y.view(), w.map(|w| w.view()))
            }
            fn fit_weighted_f32(
                &mut self,
                x: &Array2<f32>,
                y: &ArrayD<T>,
                w: Option<&Array1<f64>>,
            ) -> Result<()> {
                self.fit_with_sample_weight(x.view(), y.view(), w.map(|w| w.view()))
            }
            fn partial(
                &mut self,
                x: &Array2<f64>,
                y: &ArrayD<T>,
                classes: Option<&[T]>,
                w: Option<&Array1<f64>>,
            ) -> Result<()> {
                self.partial_fit(x.view(), y.view(), classes, w.map(|w| w.view()))
            }
            fn class_count(&self) -> Vec<f64> {
                $name::class_count(self).unwrap().to_vec()
            }
            fn class_log_prior(&self) -> Vec<f64> {
                $name::class_log_prior(self).unwrap().to_vec()
            }
            fn classes(&self) -> Vec<T> {
                $name::classes(self).unwrap().to_vec()
            }
            fn features(&self, case: &Value, rtol: f64) {
                features_of(self, case, rtol);
            }
            fn outputs(&self, x: &Array2<f64>) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
                let proba = PredictProba::<f64>::predict_proba(self, x.view()).unwrap();
                (
                    proba.outputs()[0].clone(),
                    self.predict_log_proba(x.view()).unwrap(),
                    self.predict_joint_log_proba(x.view()).unwrap(),
                )
            }
            fn outputs_f32(&self, x: &Array2<f32>) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
                let proba = PredictProba::<f32>::predict_proba(self, x.view()).unwrap();
                (
                    proba.outputs()[0].clone(),
                    self.predict_log_proba(x.view()).unwrap(),
                    self.predict_joint_log_proba(x.view()).unwrap(),
                )
            }
        }
    };
}

model!(MultinomialNB);
model!(ComplementNB);
model!(BernoulliNB);
model!(CategoricalNB);

trait FeatureAttributes {
    fn check_features(&self, case: &Value, rtol: f64);
}

fn close(actual: ArrayD<f64>, expected: &Value, rtol: f64, what: &str) {
    assert_allclose(
        actual.view(),
        float_array(expected).view(),
        rtol,
        ATOL,
        what,
    );
}

impl<T: FixtureLabel> FeatureAttributes for MultinomialNB<T> {
    fn check_features(&self, case: &Value, rtol: f64) {
        let name = case["name"].as_str().unwrap();
        close(
            self.feature_count().unwrap().clone().into_dyn(),
            &case["feature_count_"],
            rtol,
            &format!("{name}: feature_count_"),
        );
        close(
            self.feature_log_prob().unwrap().clone().into_dyn(),
            &case["feature_log_prob_"],
            rtol,
            &format!("{name}: feature_log_prob_"),
        );
    }
}

impl<T: FixtureLabel> FeatureAttributes for ComplementNB<T> {
    fn check_features(&self, case: &Value, rtol: f64) {
        let name = case["name"].as_str().unwrap();
        close(
            self.feature_count().unwrap().clone().into_dyn(),
            &case["feature_count_"],
            rtol,
            &format!("{name}: feature_count_"),
        );
        close(
            self.feature_log_prob().unwrap().clone().into_dyn(),
            &case["feature_log_prob_"],
            rtol,
            &format!("{name}: feature_log_prob_"),
        );
        close(
            self.feature_all().unwrap().clone().into_dyn(),
            &case["feature_all_"],
            rtol,
            &format!("{name}: feature_all_"),
        );
    }
}

impl<T: FixtureLabel> FeatureAttributes for BernoulliNB<T> {
    fn check_features(&self, case: &Value, rtol: f64) {
        let name = case["name"].as_str().unwrap();
        close(
            self.feature_count().unwrap().clone().into_dyn(),
            &case["feature_count_"],
            rtol,
            &format!("{name}: feature_count_"),
        );
        close(
            self.feature_log_prob().unwrap().clone().into_dyn(),
            &case["feature_log_prob_"],
            rtol,
            &format!("{name}: feature_log_prob_"),
        );
    }
}

impl<T: FixtureLabel> FeatureAttributes for CategoricalNB<T> {
    fn check_features(&self, case: &Value, rtol: f64) {
        let name = case["name"].as_str().unwrap();
        let counts = self.category_count().unwrap();
        let expected = case["category_count_"].as_array().unwrap();
        assert_eq!(counts.len(), expected.len(), "{name}");
        for (a, e) in counts.iter().zip(expected) {
            close(
                a.clone().into_dyn(),
                e,
                rtol,
                &format!("{name}: category_count_"),
            );
        }
        let flp = self.feature_log_prob().unwrap();
        for (a, e) in flp
            .iter()
            .zip(case["feature_log_prob_"].as_array().unwrap())
        {
            close(
                a.clone().into_dyn(),
                e,
                rtol,
                &format!("{name}: feature_log_prob_"),
            );
        }
        let n: Vec<f64> = self
            .n_categories()
            .unwrap()
            .iter()
            .map(|v| *v as f64)
            .collect();
        assert_eq!(
            Array1::from(n).into_dyn(),
            float_array(&case["n_categories_"]),
            "{name}"
        );
    }
}

fn features_of<M: FeatureAttributes>(model: &M, case: &Value, rtol: f64) {
    model.check_features(case, rtol);
}

fn check<T: FixtureLabel, M: Model<T>>(case: &Value) {
    let name = case["name"].as_str().unwrap();
    let mut model = M::make();
    let params: Vec<(String, ParamValue)> = case["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), param(v)))
        .collect();
    let params: Vec<(&str, ParamValue)> = params
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    model.set_params(&params).unwrap();
    let float32 = case["X_test"]["dtype"] == "float32";
    let (_, warnings) = capture_warnings(|| {
        for call in case["calls"].as_array().unwrap() {
            let y = labels::<T>(&call["y"]);
            let weights = call
                .get("sample_weight")
                .map(|w| float_array(w).into_dimensionality::<Ix1>().unwrap());
            let result = if call["method"] == "fit" {
                if float32 {
                    model.fit_weighted_f32(&matrix::<f32>(&call["X"]), &y, weights.as_ref())
                } else {
                    model.fit_weighted(&matrix::<f64>(&call["X"]), &y, weights.as_ref())
                }
            } else {
                let classes: Option<Vec<T>> = call
                    .get("classes")
                    .map(|c| labels::<T>(c).into_iter().collect());
                model.partial(
                    &matrix::<f64>(&call["X"]),
                    &y,
                    classes.as_deref(),
                    weights.as_ref(),
                )
            };
            result.unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    });
    let expected = case["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), expected.len(), "{name}: {warnings:?}");
    for (warning, expected) in warnings.iter().zip(expected) {
        assert_eq!(warning.sklearn_category(), expected["category"], "{name}");
        assert_eq!(warning.to_string(), expected["message"], "{name}");
    }
    assert_eq!(
        Array1::from(model.classes()).into_dyn(),
        labels::<T>(&case["classes_"]),
        "{name}"
    );
    close(
        Array1::from(model.class_count()).into_dyn(),
        &case["class_count_"],
        RTOL,
        &format!("{name}: class_count_"),
    );
    close(
        Array1::from(model.class_log_prior()).into_dyn(),
        &case["class_log_prior_"],
        RTOL,
        &format!("{name}: class_log_prior_"),
    );
    model.features(case, RTOL);
    let (predicted, (proba, log_proba, jll)) = if float32 {
        let x = matrix::<f32>(&case["X_test"]);
        (
            Predict::<f32, T>::predict(&model, x.view()).unwrap(),
            model.outputs_f32(&x),
        )
    } else {
        let x = matrix::<f64>(&case["X_test"]);
        (
            Predict::<f64, T>::predict(&model, x.view()).unwrap(),
            model.outputs(&x),
        )
    };
    assert_eq!(predicted, labels::<T>(&case["predict"]), "{name}: predict");
    close(
        proba.into_dyn(),
        &case["predict_proba"],
        RTOL,
        &format!("{name}: predict_proba"),
    );
    close(
        log_proba.into_dyn(),
        &case["predict_log_proba"],
        RTOL,
        &format!("{name}: predict_log_proba"),
    );
    close(
        jll.into_dyn(),
        &case["predict_joint_log_proba"],
        RTOL,
        &format!("{name}: predict_joint_log_proba"),
    );
    let y_test = labels::<T>(&case["y_test"]);
    let score = if float32 {
        let x = matrix::<f32>(&case["X_test"]);
        Score::<f32, T>::score(&model, x.view(), y_test.view(), None)
    } else {
        let x = matrix::<f64>(&case["X_test"]);
        Score::<f64, T>::score(&model, x.view(), y_test.view(), None)
    }
    .unwrap();
    assert_eq!(score, float(&case["score"]), "{name}: score");
}

#[test]
fn fits_match_scikit_learn() {
    let fixture = fixture();
    let cases = fixture["fit"].as_array().unwrap();
    assert_eq!(cases.len(), 46);
    for case in cases {
        let string = case["label_kind"] == "str";
        match (case["estimator"].as_str().unwrap(), string) {
            ("MultinomialNB", false) => check::<i64, MultinomialNB<i64>>(case),
            ("MultinomialNB", true) => check::<String, MultinomialNB<String>>(case),
            ("ComplementNB", false) => check::<i64, ComplementNB<i64>>(case),
            ("ComplementNB", true) => check::<String, ComplementNB<String>>(case),
            ("BernoulliNB", false) => check::<i64, BernoulliNB<i64>>(case),
            ("BernoulliNB", true) => check::<String, BernoulliNB<String>>(case),
            ("CategoricalNB", false) => check::<i64, CategoricalNB<i64>>(case),
            ("CategoricalNB", true) => check::<String, CategoricalNB<String>>(case),
            other => panic!("unknown case {other:?}"),
        }
    }
}

/// The errors of the fixture use 10 samples with 3 count features and two
/// classes.
fn error_of(name: &str) -> ferrikit_core::Error {
    let x = Array2::from_shape_fn((10, 3), |(i, j)| ((i * 7 + j * 3) % 5) as f64);
    let y = Array1::from_shape_fn(10, |i| (i % 2) as i64).into_dyn();
    let mut negative = x.clone();
    negative[[3, 1]] = -1.0;
    let (estimator, test) = name.split_once('_').unwrap();
    fn run<M: Model<i64>>(
        test: &str,
        x: &Array2<f64>,
        y: &ArrayD<i64>,
        negative: &Array2<f64>,
    ) -> Result<()> {
        let with = |params: &[(&str, ParamValue)]| -> Result<M> {
            let mut model = M::make();
            model.set_params(params)?;
            model.fit_weighted(x, y, None)?;
            Ok(model)
        };
        let narrow = Array2::from_shape_fn((x.nrows(), 2), |(i, j)| x[[i, j]]);
        let floats =
            |v: &[f64]| ParamValue::List(v.iter().map(|f| ParamValue::Float(*f)).collect());
        match test {
            "alpha_negative" => with(&[("alpha", ParamValue::Float(-1.0))]).map(drop),
            "class_prior_length" => with(&[("class_prior", floats(&[0.2, 0.3, 0.5]))]).map(drop),
            "not_fitted" => Predict::<f64, i64>::predict(&M::make(), x.view()).map(drop),
            "wrong_features" => {
                with(&[]).and_then(|m| Predict::<f64, i64>::predict(&m, narrow.view()).map(drop))
            }
            "partial_fit_without_classes" => M::make().partial(x, y, None, None),
            "partial_fit_wrong_features" => {
                let mut m = M::make();
                m.partial(x, y, Some(&[0, 1]), None).unwrap();
                m.partial(&narrow, y, None, None)
            }
            "sample_weight_length" => M::make().fit_weighted(x, y, Some(&Array1::ones(3))),
            "negative" => M::make().fit_weighted(negative, y, None),
            "alpha_array_length" => with(&[("alpha", floats(&[1.0, 2.0]))]).map(drop),
            "alpha_array_negative" => with(&[("alpha", floats(&[1.0, -2.0, 1.0]))]).map(drop),
            "category_out_of_range" => with(&[]).and_then(|m| {
                let shifted = x.mapv(|v| v + 20.0);
                Predict::<f64, i64>::predict(&m, shifted.view()).map(drop)
            }),
            "min_categories_float" => with(&[(
                "min_categories",
                ParamValue::List(vec![
                    ParamValue::Float(1.5),
                    ParamValue::Int(2),
                    ParamValue::Int(2),
                ]),
            )])
            .map(drop),
            "min_categories_shape" => with(&[(
                "min_categories",
                ParamValue::List(vec![ParamValue::Int(2), ParamValue::Int(2)]),
            )])
            .map(drop),
            "negative_predict" => {
                with(&[]).and_then(|m| Predict::<f64, i64>::predict(&m, negative.view()).map(drop))
            }
            other => panic!("no counterpart for {other}"),
        }
    }
    let result = match estimator {
        "MultinomialNB" => run::<MultinomialNB<i64>>(test, &x, &y, &negative),
        "ComplementNB" => run::<ComplementNB<i64>>(test, &x, &y, &negative),
        "BernoulliNB" => run::<BernoulliNB<i64>>(test, &x, &y, &negative),
        "CategoricalNB" => run::<CategoricalNB<i64>>(test, &x, &y, &negative),
        other => panic!("unknown estimator {other}"),
    };
    result.expect_err(name)
}

#[test]
fn errors_match_scikit_learn() {
    for case in fixture()["errors"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        // The messages of the category error print the first value out of
        // range, which depends on the data of the oracle.
        let error = error_of(name);
        let expected = &case["error"];
        assert_eq!(
            error.sklearn_exception(),
            expected["type"].as_str(),
            "{name}: {error:?}"
        );
        if name != "CategoricalNB_category_out_of_range" {
            assert_eq!(
                error.to_string(),
                expected["message"].as_str().unwrap(),
                "{name}"
            );
        }
    }
}

#[test]
fn parameters_match_scikit_learn() {
    let fixture = fixture();
    let params = &fixture["params"];
    let shown = |model: &dyn Estimator| -> Value {
        Value::Array(
            model
                .get_params(false)
                .into_iter()
                .map(|(k, v)| serde_json::json!([k, v.to_string()]))
                .collect(),
        )
    };
    assert_eq!(shown(&MultinomialNB::<i64>::new()), params["MultinomialNB"]);
    assert_eq!(shown(&ComplementNB::<i64>::new()), params["ComplementNB"]);
    assert_eq!(shown(&BernoulliNB::<i64>::new()), params["BernoulliNB"]);
    assert_eq!(shown(&CategoricalNB::<i64>::new()), params["CategoricalNB"]);
    assert_eq!(
        ComplementNB::<i64>::new().norm(true).repr(),
        "ComplementNB(norm=True)"
    );
}

#[test]
fn categories_out_of_range_are_reported() {
    let x = Array2::from_shape_fn((6, 2), |(i, j)| ((i + j) % 3) as f64);
    let y = Array1::from_shape_fn(6, |i| (i % 2) as i64).into_dyn();
    let mut model = CategoricalNB::<i64>::new();
    model
        .fit_with_sample_weight(x.view(), y.view(), None)
        .unwrap();
    let outside = ndarray::array![[1.0, 0.0], [7.0, 1.0]];
    let error = Predict::<f64, i64>::predict(&model, outside.view()).unwrap_err();
    assert_eq!(
        error.to_string(),
        "index 7 is out of bounds for axis 1 with size 3"
    );
}
