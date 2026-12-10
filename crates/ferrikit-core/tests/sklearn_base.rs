//! Differential tests against `sklearn.base` and the tags of
//! `sklearn.utils` in scikit-learn 1.9.1.
//!
//! `Leaf`, `Meta` and `Chain` mirror the estimators defined in
//! `tools/oracle/base.py`, which writes the fixture.

use ferrikit_core::{
    ClassifierTags, Error, Estimator, EstimatorType, InputTags, Param, ParamValue, RegressorTags,
    Result, Tags, TargetTags, TransformerTags, clone, get_tags, is_classifier, is_clusterer,
    is_outlier_detector, is_regressor, pyfmt,
};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/base.json")).expect("valid fixture")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("string value")
}

#[derive(Debug, Clone)]
struct Leaf {
    alpha: f64,
    fit_intercept: bool,
    solver: String,
    max_iter: Option<i64>,
    hidden: Vec<i64>,
    tol: f64,
}

impl Default for Leaf {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            solver: "auto".to_owned(),
            max_iter: None,
            hidden: vec![100],
            tol: 1e-4,
        }
    }
}

fn int_tuple(values: &[i64]) -> ParamValue {
    ParamValue::Tuple(values.iter().map(|v| ParamValue::Int(*v)).collect())
}

impl Estimator for Leaf {
    fn estimator_name(&self) -> &'static str {
        "Leaf"
    }

    fn params(&self) -> Vec<Param> {
        let default = Self::default();
        vec![
            Param::new("alpha", self.alpha, default.alpha),
            Param::new("fit_intercept", self.fit_intercept, default.fit_intercept),
            Param::new("solver", self.solver.as_str(), default.solver),
            Param::new("max_iter", self.max_iter, default.max_iter),
            Param::new(
                "hidden",
                int_tuple(&self.hidden),
                int_tuple(&default.hidden),
            ),
            Param::new("tol", self.tol, default.tol),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let estimator = self.estimator_name();
        match name {
            "alpha" => self.alpha = value.expect_float(estimator, name)?,
            "fit_intercept" => self.fit_intercept = value.expect_bool(estimator, name)?,
            "solver" => self.solver = value.expect_str(estimator, name)?,
            "max_iter" => {
                self.max_iter = match value {
                    ParamValue::None => None,
                    other => Some(other.expect_int(estimator, name)?),
                }
            }
            "hidden" => {
                self.hidden = match &value {
                    ParamValue::Tuple(items) => items
                        .iter()
                        .map(|item| item.expect_int(estimator, name))
                        .collect::<Result<_>>()?,
                    _ => return Err(value.type_error(estimator, name, "a tuple of int")),
                }
            }
            "tol" => self.tol = value.expect_float(estimator, name)?,
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
}

#[derive(Debug, Default)]
struct Meta {
    estimator: Option<Box<dyn Estimator>>,
    n_rounds: i64,
    fitted: bool,
}

impl Meta {
    fn new(estimator: Option<Box<dyn Estimator>>, n_rounds: i64) -> Self {
        Self {
            estimator,
            n_rounds,
            fitted: false,
        }
    }
}

fn optional_estimator(estimator: &Option<Box<dyn Estimator>>) -> ParamValue {
    match estimator {
        Some(estimator) => ParamValue::Estimator(estimator.clone_unfitted()),
        None => ParamValue::None,
    }
}

impl Estimator for Meta {
    fn estimator_name(&self) -> &'static str {
        "Meta"
    }

    fn params(&self) -> Vec<Param> {
        vec![
            Param::new(
                "estimator",
                optional_estimator(&self.estimator),
                ParamValue::None,
            ),
            Param::new("n_rounds", self.n_rounds, 3),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match (name, value) {
            ("estimator", ParamValue::None) => self.estimator = None,
            ("estimator", ParamValue::Estimator(estimator)) => self.estimator = Some(estimator),
            ("n_rounds", value) => self.n_rounds = value.expect_int("Meta", name)?,
            (_, value) => return Err(value.type_error("Meta", name, "an estimator or None")),
        }
        Ok(())
    }

    fn nested_estimator_mut(&mut self, name: &str) -> Option<&mut dyn Estimator> {
        match name {
            "estimator" => self.estimator.as_deref_mut(),
            _ => None,
        }
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(Self {
            estimator: self.estimator.as_ref().map(|e| e.clone_unfitted()),
            n_rounds: self.n_rounds,
            fitted: false,
        })
    }
}

#[derive(Debug)]
struct Chain {
    steps: Vec<(String, Box<dyn Estimator>)>,
    verbose: bool,
}

impl Estimator for Chain {
    fn estimator_name(&self) -> &'static str {
        "Chain"
    }

    fn params(&self) -> Vec<Param> {
        let steps = self
            .steps
            .iter()
            .map(|(name, estimator)| {
                ParamValue::Tuple(vec![
                    ParamValue::from(name.as_str()),
                    ParamValue::Estimator(estimator.clone_unfitted()),
                ])
            })
            .collect();
        vec![
            Param::required("steps", ParamValue::List(steps)),
            Param::new("verbose", self.verbose, false),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "verbose" => self.verbose = value.expect_bool("Chain", name)?,
            _ => return Err(Error::unsupported("Chain.set_params(steps=...)")),
        }
        Ok(())
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(Self {
            steps: self
                .steps
                .iter()
                .map(|(name, estimator)| (name.clone(), estimator.clone_unfitted()))
                .collect(),
            verbose: self.verbose,
        })
    }
}

fn leaf(configure: impl FnOnce(&mut Leaf)) -> Box<dyn Estimator> {
    let mut estimator = Leaf::default();
    configure(&mut estimator);
    Box::new(estimator)
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(
        fixture()["sklearn_version"],
        ferrikit_core::SKLEARN_REFERENCE_VERSION
    );
}

#[test]
fn float_repr_matches_python() {
    for case in fixture()["floats"].as_array().expect("array") {
        let value = f64::from_bits(case["bits"].as_u64().expect("u64 bits"));
        assert_eq!(pyfmt::format_float(value), text(&case["repr"]), "{value:e}");
    }
}

#[test]
fn string_repr_matches_python() {
    for case in fixture()["strings"].as_array().expect("array") {
        assert_eq!(pyfmt::format_str(text(&case["value"])), text(&case["repr"]));
    }
}

#[test]
fn repr_matches_python() {
    let fixture = fixture();
    let expected = &fixture["repr"];
    let cases: Vec<(&str, Box<dyn Estimator>)> = vec![
        ("leaf_default", leaf(|_| {})),
        (
            "leaf_changed",
            leaf(|e| {
                e.alpha = 2.0;
                e.solver = "lbfgs".to_owned();
                e.max_iter = Some(100);
                e.hidden = vec![50, 20];
            }),
        ),
        ("leaf_nan", leaf(|e| e.alpha = f64::NAN)),
        ("leaf_empty_tuple", leaf(|e| e.hidden = vec![])),
        ("meta_default", Box::new(Meta::new(None, 3))),
        (
            "meta_nested_default",
            Box::new(Meta::new(Some(leaf(|_| {})), 3)),
        ),
        (
            "meta_nested_changed",
            Box::new(Meta::new(Some(leaf(|e| e.alpha = 0.5)), 5)),
        ),
        (
            "chain",
            Box::new(Chain {
                steps: vec![
                    ("a".to_owned(), leaf(|_| {})),
                    ("b".to_owned(), leaf(|e| e.tol = 0.1)),
                ],
                verbose: false,
            }),
        ),
        (
            "chain_verbose",
            Box::new(Chain {
                steps: vec![],
                verbose: true,
            }),
        ),
    ];
    assert_eq!(cases.len(), expected.as_object().expect("object").len());
    for (name, estimator) in cases {
        assert_eq!(estimator.repr(), text(&expected[name]), "{name}");
        assert_eq!(estimator.to_string(), text(&expected[name]), "{name}");
    }
}

fn params_as_text(params: Vec<(String, ParamValue)>) -> Vec<(String, String)> {
    params
        .into_iter()
        .map(|(key, value)| (key, value.to_string()))
        .collect()
}

fn expected_params(value: &Value) -> Vec<(String, String)> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|pair| (text(&pair[0]).to_owned(), text(&pair[1]).to_owned()))
        .collect()
}

#[test]
fn get_params_matches_python_order_and_values() {
    let fixture = fixture();
    let estimator = Meta::new(Some(leaf(|e| e.alpha = 0.5)), 5);
    assert_eq!(
        params_as_text(estimator.get_params(false)),
        expected_params(&fixture["get_params"]["shallow"])
    );
    assert_eq!(
        params_as_text(estimator.get_params(true)),
        expected_params(&fixture["get_params"]["deep"])
    );
}

fn check_set_params(
    case: &Value,
    mut estimator: Box<dyn Estimator>,
    params: &[(&str, ParamValue)],
) {
    let result = estimator.set_params(params);
    match case["error"].as_str() {
        None => assert_eq!(result, Ok(())),
        Some(expected_class) => {
            let error = result.expect_err("an error is expected");
            assert_eq!(error.sklearn_exception(), Some(expected_class));
            assert_eq!(error.to_string(), text(&case["message"]));
        }
    }
    assert_eq!(estimator.repr(), text(&case["repr"]));
}

#[test]
fn set_params_matches_python() {
    let fixture = fixture();
    let cases = &fixture["set_params"];
    check_set_params(
        &cases["simple"],
        leaf(|_| {}),
        &[("alpha", 3.0.into()), ("solver", "saga".into())],
    );
    check_set_params(
        &cases["nested_after_replacement"],
        Box::new(Meta::new(None, 3)),
        &[
            ("estimator", ParamValue::Estimator(leaf(|_| {}))),
            ("estimator__alpha", 3.0.into()),
        ],
    );
    check_set_params(
        &cases["nested"],
        Box::new(Meta::new(Some(leaf(|_| {})), 3)),
        &[("estimator__tol", 0.01.into()), ("n_rounds", 7.into())],
    );
    check_set_params(&cases["unknown"], leaf(|_| {}), &[("beta", 1.into())]);
    check_set_params(
        &cases["unknown_after_partial_update"],
        leaf(|_| {}),
        &[("alpha", 5.0.into()), ("bogus", 1.into())],
    );
    check_set_params(
        &cases["unknown_nested"],
        Box::new(Meta::new(Some(leaf(|_| {})), 3)),
        &[("estimator__beta", 1.into())],
    );
    check_set_params(
        &cases["nested_on_none"],
        Box::new(Meta::new(None, 3)),
        &[("estimator__alpha", 1.0.into())],
    );
    check_set_params(
        &cases["nested_on_int"],
        Box::new(Meta::new(None, 3)),
        &[("n_rounds__x", 1.0.into())],
    );
}

#[test]
fn set_params_with_no_parameters_does_nothing() {
    let mut estimator = Leaf::default();
    assert_eq!(estimator.set_params(&[]), Ok(()));
    assert_eq!(estimator.repr(), "Leaf()");
}

#[test]
fn set_params_rejects_values_of_the_wrong_type() {
    let mut estimator = Leaf::default();
    let error = estimator
        .set_params(&[("fit_intercept", "yes".into())])
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "The 'fit_intercept' parameter of Leaf must be an instance of 'bool' or an instance of \
         'numpy.bool'. Got 'yes' instead."
    );
}

#[test]
fn clone_copies_parameters_without_fitted_state() {
    let fixture = fixture();
    let mut original = Meta::new(Some(leaf(|e| e.alpha = 0.5)), 5);
    original.fitted = true;
    let copy = clone(&original);
    assert_eq!(copy.repr(), text(&fixture["clone"]["repr"]));
    assert!(!fixture["clone"]["has_fitted_attribute"].as_bool().unwrap());
    assert!(format!("{copy:?}").contains("fitted: false"));
    assert!(!format!("{copy:?}").contains("fitted: true"));
}

#[test]
fn param_values_compare_estimators_by_parameters() {
    let a = ParamValue::Estimator(leaf(|e| e.alpha = 0.5));
    let b = ParamValue::Estimator(leaf(|e| e.alpha = 0.5));
    let c = ParamValue::Estimator(leaf(|e| e.alpha = 0.6));
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_eq!(a.clone(), a);
}

#[derive(Debug, Clone)]
struct Tagged {
    name: &'static str,
    tags: Tags,
}

impl Estimator for Tagged {
    fn estimator_name(&self) -> &'static str {
        self.name
    }

    fn params(&self) -> Vec<Param> {
        Vec::new()
    }

    fn set_param(&mut self, _name: &str, _value: ParamValue) -> Result<()> {
        unreachable!("no parameters")
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }

    fn tags(&self) -> Tags {
        self.tags.clone()
    }
}

fn optional_bool_struct<T>(value: &Value, build: impl FnOnce(&Value) -> T) -> Option<T> {
    if value.is_null() {
        None
    } else {
        Some(build(value))
    }
}

fn flag(value: &Value, key: &str) -> bool {
    value[key]
        .as_bool()
        .unwrap_or_else(|| panic!("missing boolean {key}"))
}

fn tags_from_fixture(value: &Value) -> Tags {
    let mut tags = Tags::base();
    tags.estimator_type = match value["estimator_type"].as_str() {
        None => None,
        Some("classifier") => Some(EstimatorType::Classifier),
        Some("regressor") => Some(EstimatorType::Regressor),
        Some("clusterer") => Some(EstimatorType::Clusterer),
        Some("density_estimator") => Some(EstimatorType::DensityEstimator),
        Some("outlier_detector") => Some(EstimatorType::OutlierDetector),
        Some(other) => panic!("unknown estimator type {other}"),
    };
    let target = &value["target_tags"];
    tags.target_tags = TargetTags::new(flag(target, "required"));
    tags.target_tags.one_d_labels = flag(target, "one_d_labels");
    tags.target_tags.two_d_labels = flag(target, "two_d_labels");
    tags.target_tags.positive_only = flag(target, "positive_only");
    tags.target_tags.multi_output = flag(target, "multi_output");
    tags.target_tags.single_output = flag(target, "single_output");
    tags.transformer_tags = optional_bool_struct(&value["transformer_tags"], |t| {
        let mut tags = TransformerTags::default();
        tags.preserves_dtype = t["preserves_dtype"]
            .as_array()
            .expect("array")
            .iter()
            .map(|dtype| text(dtype).to_owned())
            .collect();
        tags
    });
    tags.classifier_tags = optional_bool_struct(&value["classifier_tags"], |t| {
        let mut tags = ClassifierTags::default();
        tags.poor_score = flag(t, "poor_score");
        tags.multi_class = flag(t, "multi_class");
        tags.multi_label = flag(t, "multi_label");
        tags
    });
    tags.regressor_tags = optional_bool_struct(&value["regressor_tags"], |t| {
        let mut tags = RegressorTags::default();
        tags.poor_score = flag(t, "poor_score");
        tags
    });
    tags.array_api_support = flag(value, "array_api_support");
    tags.no_validation = flag(value, "no_validation");
    tags.non_deterministic = flag(value, "non_deterministic");
    tags.requires_fit = flag(value, "requires_fit");
    let input = &value["input_tags"];
    let mut input_tags = InputTags::default();
    input_tags.one_d_array = flag(input, "one_d_array");
    input_tags.two_d_array = flag(input, "two_d_array");
    input_tags.three_d_array = flag(input, "three_d_array");
    input_tags.sparse = flag(input, "sparse");
    input_tags.categorical = flag(input, "categorical");
    input_tags.string = flag(input, "string");
    input_tags.dict = flag(input, "dict");
    input_tags.positive_only = flag(input, "positive_only");
    input_tags.allow_nan = flag(input, "allow_nan");
    input_tags.pairwise = flag(input, "pairwise");
    tags.input_tags = input_tags;
    tags
}

#[test]
fn mixin_tags_match_python() {
    let fixture = fixture();
    let expected = fixture["tags"].as_object().expect("object");
    // Mixins are applied from the one closest to BaseEstimator outwards, as
    // the super() chain of __sklearn_tags__ does.
    let cases: Vec<(&str, Tags)> = vec![
        ("base", Tags::base()),
        ("classifier", Tags::base().classifier_mixin()),
        ("regressor", Tags::base().regressor_mixin()),
        ("clusterer", Tags::base().cluster_mixin()),
        ("transformer", Tags::base().transformer_mixin()),
        ("density", Tags::base().density_mixin()),
        ("outlier", Tags::base().outlier_mixin()),
        (
            "transformer_then_cluster",
            Tags::base().cluster_mixin().transformer_mixin(),
        ),
        (
            "cluster_then_transformer",
            Tags::base().transformer_mixin().cluster_mixin(),
        ),
        (
            "multi_output_regressor",
            Tags::base().regressor_mixin().multi_output_mixin(),
        ),
    ];
    assert_eq!(cases.len(), expected.len());
    for (name, tags) in cases {
        let case = &expected[name];
        let estimator = Tagged { name, tags };
        assert_eq!(
            get_tags(&estimator),
            tags_from_fixture(&case["tags"]),
            "{name}"
        );
        assert_eq!(
            is_classifier(&estimator),
            flag(case, "is_classifier"),
            "{name}"
        );
        assert_eq!(
            is_regressor(&estimator),
            flag(case, "is_regressor"),
            "{name}"
        );
        assert_eq!(
            is_clusterer(&estimator),
            flag(case, "is_clusterer"),
            "{name}"
        );
        assert_eq!(
            is_outlier_detector(&estimator),
            flag(case, "is_outlier_detector"),
            "{name}"
        );
    }
}
