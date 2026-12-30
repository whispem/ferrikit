//! `ColumnTransformer` and `make_column_transformer` against scikit-learn
//! 1.9.1.
//!
//! The fixture is written by `tools/oracle/column_transformer.py`.

use ferrikit::base::dynamic::{FeatureArray, Features};
use ferrikit::base::{Estimator, FitSupervised, Predict, PredictProba};
use ferrikit::compose::{
    ColumnTransformer, Columns, FeatureNamesOut, Transformer, make_column_transformer,
};
use ferrikit::linear_model::LogisticRegression;
use ferrikit::pipeline::{Step, make_pipeline};
use ferrikit::preprocessing::{MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler};
use ferrikit_testing::{assert_allclose, float_array};
use ndarray::{Array2, ArrayD, Ix2};
use serde_json::Value;

/// The scalers compute in the order of NumPy; the summation order of a
/// few reductions differs in the last bits.
const F64_RTOL: f64 = 1e-12;
const F64_ATOL: f64 = 1e-13;
const F32_RTOL: f64 = 1e-6;
const F32_ATOL: f64 = 1e-6;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/column_transformer.json")).expect("valid fixture")
}

/// scikit-learn wraps long representations over several lines; ferrikit
/// writes them on one line, as documented in the known limitations.
fn one_line(repr: &str) -> String {
    repr.split('\n')
        .map(str::trim_start)
        .collect::<Vec<_>>()
        .join(" ")
}

fn transformer(spec: &Value) -> Transformer {
    match spec {
        Value::String(s) if s == "drop" => Transformer::Drop,
        Value::String(s) if s == "passthrough" => Transformer::Passthrough,
        Value::Array(parts) => {
            let name = parts[0].as_str().unwrap();
            if name == "Pipeline" {
                let steps = parts[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| match transformer(s) {
                        Transformer::Estimator(e) => Step::Estimator(e),
                        other => panic!("unexpected step {other:?}"),
                    })
                    .collect();
                return Transformer::Estimator(Box::new(make_pipeline(steps)));
            }
            let mut estimator: Box<dyn Estimator> = match name {
                "StandardScaler" => Box::new(StandardScaler::new()),
                "MinMaxScaler" => Box::new(MinMaxScaler::new()),
                "MaxAbsScaler" => Box::new(MaxAbsScaler::new()),
                "RobustScaler" => Box::new(RobustScaler::new()),
                other => panic!("unknown transformer {other}"),
            };
            for (key, value) in parts[1].as_object().unwrap() {
                let value = match value {
                    Value::Array(items) => ferrikit::base::ParamValue::Tuple(
                        items
                            .iter()
                            .map(|v| ferrikit::base::ParamValue::Int(v.as_i64().unwrap()))
                            .collect(),
                    ),
                    other => panic!("unexpected parameter {other}"),
                };
                estimator.set_params(&[(key.as_str(), value)]).unwrap();
            }
            Transformer::Estimator(estimator)
        }
        other => panic!("unexpected transformer {other}"),
    }
}

fn columns(spec: &Value) -> Columns {
    match spec {
        Value::Number(n) => Columns::Index(n.as_i64().unwrap()),
        Value::Object(o) => {
            let part = |v: &Value| v.as_i64();
            let s = o["slice"].as_array().unwrap();
            Columns::Slice(part(&s[0]), part(&s[1]), part(&s[2]))
        }
        Value::Array(items) if items.iter().all(Value::is_boolean) && !items.is_empty() => {
            Columns::Mask(items.iter().map(|b| b.as_bool().unwrap()).collect())
        }
        Value::Array(items) => {
            Columns::Indices(items.iter().map(|i| i.as_i64().unwrap()).collect())
        }
        other => panic!("unexpected columns {other}"),
    }
}

fn build(case: &Value) -> ColumnTransformer {
    let transformers = case["transformers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                t[0].as_str().unwrap().to_owned(),
                transformer(&t[1]),
                columns(&t[2]),
            )
        })
        .collect();
    let mut model = ColumnTransformer::new(transformers);
    let params = &case["params"];
    if let Some(remainder) = params.get("remainder") {
        model = model.remainder(transformer(remainder));
    }
    if let Some(weights) = params.get("transformer_weights") {
        model = model.transformer_weights(Some(
            weights
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
                .collect(),
        ));
    }
    if let Some(names) = params.get("verbose_feature_names_out") {
        model = model.verbose_feature_names_out(match names {
            Value::Bool(true) => FeatureNamesOut::Prefixed,
            Value::Bool(false) => FeatureNamesOut::Plain,
            Value::String(s) => FeatureNamesOut::Format(s.clone()),
            other => panic!("unexpected {other}"),
        });
    }
    model
}

fn features(value: &Value) -> FeatureArray {
    let x = float_array(value).into_dimensionality::<Ix2>().unwrap();
    if value["dtype"] == "float32" {
        FeatureArray::F32(x.mapv(|v| v as f32))
    } else {
        FeatureArray::F64(x)
    }
}

fn check_output(name: &str, what: &str, actual: FeatureArray, expected: &Value) {
    let (actual, float32) = match actual {
        FeatureArray::F64(a) => (a, false),
        FeatureArray::F32(a) => (a.mapv(f64::from), true),
    };
    assert_eq!(
        float32,
        expected["dtype"] == "float32",
        "{name}: {what} dtype"
    );
    let (rtol, atol) = if float32 {
        (F32_RTOL, F32_ATOL)
    } else {
        (F64_RTOL, F64_ATOL)
    };
    assert_allclose(
        actual.into_dyn().view(),
        float_array(expected).view(),
        rtol,
        atol,
        &format!("{name}: {what}"),
    );
}

fn describe(transformer: &Transformer) -> String {
    match transformer {
        Transformer::Drop => "drop".to_owned(),
        Transformer::Passthrough => "passthrough".to_owned(),
        Transformer::Estimator(e) => e.repr(),
    }
}

fn columns_json(columns: &Columns) -> Value {
    match columns {
        Columns::Index(i) => serde_json::json!(i),
        Columns::Indices(items) => serde_json::json!(items),
        Columns::Mask(items) => serde_json::json!(items),
        Columns::Slice(a, b, c) => serde_json::json!({"slice": [a, b, c]}),
    }
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn fits_match_scikit_learn() {
    let fixture = fixture();
    let cases = fixture["fit"].as_array().unwrap();
    assert_eq!(cases.len(), 18);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let mut model = build(case);
        assert_eq!(
            model.repr(),
            one_line(case["repr"].as_str().unwrap()),
            "{name}: repr"
        );
        let x = features(&case["X"]);
        let x_test = features(&case["X_test"]);
        let fitted = match &x {
            FeatureArray::F64(x) => model.fit_transform_with_target(x.view(), None),
            FeatureArray::F32(x) => model.fit_transform_with_target(x.view(), None),
        }
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        check_output(name, "fit_transform", fitted, &case["fit_transform"]);
        let transformed = model
            .as_dyn()
            .unwrap()
            .dyn_transform(x_test.view())
            .unwrap()
            .unwrap();
        check_output(name, "transform", transformed, &case["transform"]);
        let summary: Vec<Value> = model
            .transformers_()
            .unwrap()
            .into_iter()
            .map(|(n, t, c)| serde_json::json!([n, one_line(&describe(t)), columns_json(c)]))
            .collect();
        let expected: Vec<Value> = case["transformers_"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| serde_json::json!([t[0], one_line(t[1].as_str().unwrap()), t[2]]))
            .collect();
        assert_eq!(summary, expected, "{name}: transformers_");
        match case["output_indices_"].as_object() {
            None => assert!(model.output_indices().is_err(), "{name}"),
            Some(expected) => {
                let actual = model.output_indices().unwrap();
                assert_eq!(actual.len(), expected.len(), "{name}: output_indices_");
                for (key, range) in actual {
                    let e = &expected[key];
                    assert_eq!(
                        [range.start as u64, range.end as u64],
                        [e[0].as_u64().unwrap(), e[1].as_u64().unwrap()],
                        "{name}: output_indices_[{key}]"
                    );
                }
            }
        }
        assert_eq!(
            model.get_feature_names_out(None).unwrap(),
            strings(&case["feature_names_out"]),
            "{name}: get_feature_names_out"
        );
        if let Some(input) = case.get("input_features") {
            let input = strings(input);
            assert_eq!(
                model.get_feature_names_out(Some(&input)).unwrap(),
                strings(&case["named_feature_names_out"]),
                "{name}: get_feature_names_out(input_features)"
            );
        }
        assert_eq!(
            model.n_features_in().unwrap() as u64,
            case["n_features_in_"].as_u64().unwrap()
        );
        assert!(case["warnings"].as_array().unwrap().is_empty());
    }
}

#[test]
fn a_pipeline_ends_with_a_classifier() {
    let fixture = fixture();
    let case = &fixture["pipeline"][0];
    let x = float_array(&case["X"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    let y = float_array(&case["y"]).mapv(|v| v as i64);
    let x_test = float_array(&case["X_test"])
        .into_dimensionality::<Ix2>()
        .unwrap();
    let mut model = make_pipeline(vec![
        Step::estimator(ColumnTransformer::new(vec![
            (
                "std".to_owned(),
                Transformer::estimator(StandardScaler::new()),
                Columns::Indices(vec![0, 2]),
            ),
            (
                "range".to_owned(),
                Transformer::estimator(MinMaxScaler::new()),
                Columns::Indices(vec![1]),
            ),
        ])),
        Step::estimator(LogisticRegression::<i64>::new()),
    ]);
    FitSupervised::<f64, i64>::fit(&mut model, x.view(), y.view()).unwrap();
    let predicted: ArrayD<i64> = Predict::<f64, i64>::predict(&model, x_test.view()).unwrap();
    assert_eq!(predicted.mapv(|v| v as f64), float_array(&case["predict"]));
    let proba = PredictProba::<f64>::predict_proba(&model, x_test.view()).unwrap();
    // L-BFGS-B stops at its tolerance, which the summation order moves.
    assert_allclose(
        proba.outputs()[0].clone().into_dyn().view(),
        float_array(&case["predict_proba"]).view(),
        1e-6,
        1e-6,
        "predict_proba",
    );
}

#[test]
fn make_column_transformer_names_as_scikit_learn() {
    let fixture = fixture();
    let expected = &fixture["make_column_transformer"];
    let model = make_column_transformer(vec![
        (
            Transformer::estimator(StandardScaler::new()),
            Columns::Indices(vec![0]),
        ),
        (
            Transformer::estimator(StandardScaler::new()),
            Columns::Indices(vec![1]),
        ),
        (Transformer::Passthrough, Columns::Indices(vec![2])),
        (
            Transformer::estimator(MinMaxScaler::new()),
            Columns::Indices(vec![3]),
        ),
        (Transformer::Drop, Columns::Indices(vec![4])),
    ])
    .remainder(Transformer::Passthrough);
    let names: Vec<String> = model
        .transformers()
        .iter()
        .map(|(n, _, _)| n.clone())
        .collect();
    assert_eq!(names, strings(&expected["names"]));
    assert_eq!(model.repr(), one_line(expected["repr"].as_str().unwrap()));
}

fn error_of(name: &str) -> ferrikit::exceptions::Error {
    let x = Array2::from_shape_fn((8, 4), |(i, j)| {
        ((i * 5 + j * 3) % 7) as f64 - 3.0 + j as f64
    });
    let one = |t: Transformer, c: Columns| ColumnTransformer::new(vec![("a".to_owned(), t, c)]);
    let std = || Transformer::estimator(StandardScaler::new());
    let fit =
        |mut model: ColumnTransformer| model.fit_transform_with_target(x.view(), None).map(drop);
    let result = match name {
        "scalar_column" => fit(one(std(), Columns::Index(0))),
        "scalar_passthrough" => fit(one(Transformer::Passthrough, Columns::Index(0))),
        "index_too_large" => fit(one(std(), Columns::Indices(vec![5]))),
        "index_too_small" => fit(one(std(), Columns::Indices(vec![-5]))),
        "mask_length" => fit(one(std(), Columns::Mask(vec![true, false]))),
        "duplicate_names" => fit(ColumnTransformer::new(vec![
            ("a".to_owned(), std(), Columns::Indices(vec![0])),
            (
                "a".to_owned(),
                Transformer::estimator(MinMaxScaler::new()),
                Columns::Indices(vec![1]),
            ),
        ])),
        "double_underscore" => fit(ColumnTransformer::new(vec![(
            "a__b".to_owned(),
            std(),
            Columns::Indices(vec![0]),
        )])),
        "name_conflict" => fit(ColumnTransformer::new(vec![(
            "remainder".to_owned(),
            std(),
            Columns::Indices(vec![0]),
        )])),
        "not_a_transformer" => fit(one(
            Transformer::estimator(LogisticRegression::<i64>::new()),
            Columns::Indices(vec![0]),
        )),
        "sparse_threshold" => {
            let mut model = one(std(), Columns::Indices(vec![0]));
            model
                .set_params(&[("sparse_threshold", ferrikit::base::ParamValue::Int(2))])
                .unwrap();
            fit(model)
        }
        "wrong_features" => {
            let mut model = one(std(), Columns::Indices(vec![0]));
            model.fit_transform_with_target(x.view(), None).unwrap();
            let narrow = Array2::from_shape_fn((8, 3), |(i, j)| x[[i, j]]);
            model
                .as_dyn()
                .unwrap()
                .dyn_transform(Features::F64(narrow.view()))
                .unwrap()
                .map(drop)
        }
        "not_fitted" => one(std(), Columns::Indices(vec![0]))
            .as_dyn()
            .unwrap()
            .dyn_transform(Features::F64(x.view()))
            .unwrap()
            .map(drop),
        "names_not_unique" => {
            let mut model = ColumnTransformer::new(vec![
                ("a".to_owned(), std(), Columns::Indices(vec![0])),
                (
                    "b".to_owned(),
                    Transformer::estimator(MinMaxScaler::new()),
                    Columns::Indices(vec![0]),
                ),
            ])
            .verbose_feature_names_out(FeatureNamesOut::Plain);
            model.fit_transform_with_target(x.view(), None).unwrap();
            model.get_feature_names_out(None).map(drop)
        }
        "input_features_length" => {
            let mut model = one(std(), Columns::Indices(vec![0]));
            model.fit_transform_with_target(x.view(), None).unwrap();
            model
                .get_feature_names_out(Some(&["p".to_owned(), "q".to_owned()]))
                .map(drop)
        }
        other => panic!("no counterpart for {other}"),
    };
    result.expect_err(name)
}

#[test]
fn errors_match_scikit_learn() {
    for case in fixture()["errors"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let error = error_of(name);
        let expected = &case["error"];
        assert_eq!(
            error.to_string(),
            expected["message"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            error.sklearn_exception(),
            expected["type"].as_str(),
            "{name}: {error:?}"
        );
    }
}

#[test]
fn parameters_match_scikit_learn() {
    let fixture = fixture();
    let model = ColumnTransformer::new(vec![(
        "a".to_owned(),
        Transformer::estimator(StandardScaler::new()),
        Columns::Indices(vec![0]),
    )]);
    let shallow: Vec<Value> = model
        .get_params(false)
        .into_iter()
        .map(|(k, v)| serde_json::json!([k, v.to_string()]))
        .collect();
    assert_eq!(Value::Array(shallow), fixture["params"]["shallow"]);
    let deep: Vec<String> = model.get_params(true).into_iter().map(|(k, _)| k).collect();
    assert_eq!(deep, strings(&fixture["params"]["deep"]));
}

#[test]
fn nested_parameters_reach_the_transformers() {
    let mut model = ColumnTransformer::new(vec![(
        "a".to_owned(),
        Transformer::estimator(StandardScaler::new()),
        Columns::Indices(vec![0]),
    )]);
    model
        .set_params(&[
            ("a__with_mean", ferrikit::base::ParamValue::Bool(false)),
            (
                "remainder",
                ferrikit::base::ParamValue::Str("passthrough".to_owned()),
            ),
        ])
        .unwrap();
    assert_eq!(
        model.repr(),
        "ColumnTransformer(remainder='passthrough', transformers=[('a', \
         StandardScaler(with_mean=False), [0])])"
    );
    model
        .set_params(&[(
            "a",
            ferrikit::base::ParamValue::Estimator(Box::new(MinMaxScaler::new())),
        )])
        .unwrap();
    assert_eq!(
        model.repr(),
        "ColumnTransformer(remainder='passthrough', transformers=[('a', MinMaxScaler(), \
         [0])])"
    );
    let error = model
        .set_params(&[(
            "remainder",
            ferrikit::base::ParamValue::Str("keep".to_owned()),
        )])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("The 'remainder' parameter of ColumnTransformer")
    );
}
