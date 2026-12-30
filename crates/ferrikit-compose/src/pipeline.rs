//! `sklearn.pipeline`: [`Pipeline`] and [`make_pipeline`].
//!
//! A pipeline chains transformers and a final estimator, held as
//! `Box<dyn Estimator>` and called through
//! [`ferrikit_core::dynamic::DynEstimator`]. Its parameters, errors and
//! methods are those of scikit-learn 1.9.1, with these differences:
//!
//! - `memory`, `verbose=True` and `transform_input` are not supported:
//!   fitting returns [`Error::Unsupported`] for the first two and, for
//!   `transform_input`, the error of scikit-learn without metadata routing,
//!   which ferrikit does not have. `set_output` and `feature_names_in_` are not
//!   provided.
//! - The only fit parameter routed to the steps is `sample_weight`, as
//!   `<step>__sample_weight`; others fail as an unexpected keyword argument.
//! - Slicing copies the steps, with their fitted state, where Python shares
//!   them: fitting the slice does not fit the pipeline.
//! - Types are checked when a parameter is set, as for every ferrikit
//!   estimator, where scikit-learn checks them in `fit`.

use ferrikit_core::dynamic::{
    DynEstimator, FeatureArray, Features, FitParams, Method, Output, Target,
};
use ferrikit_core::validation::check_is_fitted;
use ferrikit_core::{
    Error, Estimator, Fit, FitSupervised, Float, InverseTransform, Label, Param, ParamValue,
    Predict, PredictProba, Probabilities, Result, Score, Tags, Transform,
};
use ndarray::{Array1, Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD};

const NAME: &str = "Pipeline";
const PARAMS: [&str; 4] = ["memory", "steps", "transform_input", "verbose"];
const BOOL: &str = "an instance of 'bool' or an instance of 'numpy.bool'";

/// One step of a pipeline.
#[derive(Debug)]
pub enum Step {
    /// An estimator.
    Estimator(Box<dyn Estimator>),
    /// The string `"passthrough"`: the step is skipped.
    Passthrough,
    /// `None`: the step is skipped, as `"passthrough"`.
    None,
    /// Any other value, which fitting rejects as scikit-learn does.
    Other(ParamValue),
}

impl Step {
    /// A step holding `estimator`.
    pub fn estimator(estimator: impl Estimator) -> Self {
        Self::Estimator(Box::new(estimator))
    }

    fn from_param(value: ParamValue) -> Self {
        match value {
            ParamValue::Estimator(estimator) => Self::Estimator(estimator),
            ParamValue::Str(s) if s == "passthrough" => Self::Passthrough,
            ParamValue::None => Self::None,
            other => Self::Other(other),
        }
    }

    fn to_param(&self) -> ParamValue {
        match self {
            Self::Estimator(estimator) => ParamValue::Estimator(estimator.clone_unfitted()),
            Self::Passthrough => ParamValue::Str("passthrough".to_owned()),
            Self::None => ParamValue::None,
            Self::Other(value) => value.clone(),
        }
    }

    fn clone_unfitted(&self) -> Self {
        Self::from_param(self.to_param())
    }

    fn clone_fitted(&self) -> Result<Self> {
        match self {
            Self::Estimator(estimator) => estimator.clone_fitted().map(Self::Estimator).ok_or_else(
                || {
                    Error::unsupported(format!(
                        "slicing a Pipeline with a {} step, which cannot be copied with its fitted \
                     state",
                        estimator.estimator_name()
                    ))
                },
            ),
            other => Ok(other.clone_unfitted()),
        }
    }

    /// The estimator of the step, or `None` for `"passthrough"`, `None` and
    /// other values.
    pub fn as_estimator(&self) -> Option<&dyn Estimator> {
        match self {
            Self::Estimator(estimator) => Some(estimator.as_ref()),
            _ => None,
        }
    }

    /// Whether the step is skipped: `"passthrough"` or `None`.
    pub fn is_passthrough(&self) -> bool {
        matches!(self, Self::Passthrough | Self::None)
    }

    /// The Python class name of the step, for attribute errors.
    fn python_name(&self) -> String {
        match self {
            Self::Estimator(estimator) => estimator.estimator_name().to_owned(),
            Self::Passthrough => "str".to_owned(),
            Self::None => "NoneType".to_owned(),
            Self::Other(value) => value.python_type_name().to_owned(),
        }
    }

    /// `'%s' (type %s)`, as the messages of `_validate_steps` print it.
    fn describe(&self) -> String {
        match self {
            Self::Estimator(estimator) => {
                format!("'{}' (type {})", estimator.repr(), estimator.python_type())
            }
            Self::Passthrough => "'passthrough' (type <class 'str'>)".to_owned(),
            Self::None => "'None' (type <class 'NoneType'>)".to_owned(),
            Self::Other(ParamValue::Str(s)) => format!("'{s}' (type <class 'str'>)"),
            Self::Other(value) => {
                format!("'{value}' (type <class '{}'>)", value.python_type_name())
            }
        }
    }

    fn dynamic(&self) -> Option<&dyn DynEstimator> {
        self.as_estimator().and_then(|estimator| estimator.as_dyn())
    }

    fn has(&self, method: Method) -> bool {
        self.dynamic().is_some_and(|step| step.has_method(method))
    }
}

/// Fit parameters routed to one step.
#[derive(Debug, Default)]
struct StepParams {
    sample_weight: Option<Array1<f64>>,
    /// Parameters that ferrikit does not route, which fail as unexpected
    /// keyword arguments of the step.
    other: Vec<String>,
}

/// A sequence of transformers with a final estimator, as
/// `sklearn.pipeline.Pipeline`.
#[derive(Debug)]
pub struct Pipeline {
    steps: Vec<(String, Step)>,
    /// `memory`. Only `None` is supported.
    pub memory: ParamValue,
    /// `transform_input`. Only `None` is supported: scikit-learn needs
    /// metadata routing for it.
    pub transform_input: ParamValue,
    /// `verbose`. Only `false` is supported.
    pub verbose: bool,
}

impl Pipeline {
    /// A pipeline with the given named steps.
    pub fn new(steps: Vec<(String, Step)>) -> Self {
        Self {
            steps,
            memory: ParamValue::None,
            transform_input: ParamValue::None,
            verbose: false,
        }
    }

    /// The named steps, as `steps`.
    pub fn steps(&self) -> &[(String, Step)] {
        &self.steps
    }

    /// Number of steps, as `len(pipeline)`.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether the pipeline has no steps.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The step at `index`, as `pipeline[index]`; negative indices count
    /// from the end.
    pub fn step(&self, index: isize) -> Result<&Step> {
        let len = self.steps.len() as isize;
        let position = if index < 0 { index + len } else { index };
        if !(0..len).contains(&position) {
            return Err(Error::index("list index out of range"));
        }
        Ok(&self.steps[position as usize].1)
    }

    /// The step named `name`, as `pipeline[name]` or `named_steps[name]`.
    pub fn named_step(&self, name: &str) -> Result<&Step> {
        self.steps
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, step)| step)
            .ok_or_else(|| Error::key(format!("'{name}'")))
    }

    /// The step named `name`, for setting its parameters or reading its
    /// fitted attributes through its concrete type.
    pub fn named_step_mut(&mut self, name: &str) -> Result<&mut Step> {
        self.steps
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, step)| step)
            .ok_or_else(|| Error::key(format!("'{name}'")))
    }

    /// The sub-pipeline `pipeline[start:stop:step]`, with the bounds of a
    /// Python slice. Only a step of 1 is supported, as in scikit-learn.
    ///
    /// The steps are copied with their fitted state, where Python shares
    /// them.
    pub fn slice(
        &self,
        start: Option<isize>,
        stop: Option<isize>,
        step: Option<isize>,
    ) -> Result<Self> {
        if !matches!(step, None | Some(1)) {
            return Err(Error::invalid_input(
                "Pipeline slicing only supports a step of 1",
            ));
        }
        let len = self.steps.len() as isize;
        let clamp = |bound: isize| {
            let bound = if bound < 0 { bound + len } else { bound };
            bound.clamp(0, len) as usize
        };
        let start = start.map_or(0, clamp);
        let stop = stop.map_or(len as usize, clamp).max(start);
        let steps = self.steps[start..stop]
            .iter()
            .map(|(name, step)| Ok((name.clone(), step.clone_fitted()?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            steps,
            memory: self.memory.clone(),
            transform_input: ParamValue::None,
            verbose: self.verbose,
        })
    }

    fn final_step(&self) -> Option<&Step> {
        self.steps.last().map(|(_, step)| step)
    }

    /// `_final_estimator` with a method, as `_final_estimator_has`.
    fn final_has(&self, method: Method) -> bool {
        self.final_step().is_some_and(|step| step.has(method))
    }

    fn no_attribute(method: &str) -> Error {
        Error::attribute(format!("This 'Pipeline' has no attribute '{method}'"))
    }

    fn require(&self, method: Method) -> Result<()> {
        if !self.final_has(method) {
            return Err(Self::no_attribute(method.name()));
        }
        check_is_fitted(self, None)
    }

    /// The transformers before the final step that are not skipped.
    fn transformers(&self) -> impl Iterator<Item = &dyn DynEstimator> {
        let stop = self.steps.len().saturating_sub(1);
        self.steps[..stop]
            .iter()
            .filter_map(|(_, step)| step.dynamic())
    }

    fn final_dynamic(&self) -> &dyn DynEstimator {
        self.final_step()
            .and_then(Step::dynamic)
            .expect("checked by require")
    }

    /// `X` transformed by the transformers before the final step.
    fn transform_before_final(&self, x: Features<'_>) -> Result<Option<FeatureArray>> {
        let mut current: Option<FeatureArray> = None;
        for step in self.transformers() {
            let input = input_of(&current, &x);
            current = Some(step.dyn_transform(input).expect("checked transformer")?);
        }
        Ok(current)
    }

    /// `_validate_names` and `_validate_steps`.
    fn validate_steps(&self) -> Result<()> {
        if self.steps.is_empty() {
            return Err(Error::invalid_input(
                "The pipeline is empty. Please add steps.",
            ));
        }
        let names: Vec<&str> = self.steps.iter().map(|(name, _)| name.as_str()).collect();
        let quoted = |names: &[&str]| {
            names
                .iter()
                .map(|n| ferrikit_core::pyfmt::format_str(n))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut unique = names.clone();
        unique.sort_unstable();
        unique.dedup();
        if unique.len() != names.len() {
            return Err(Error::invalid_input(format!(
                "Names provided are not unique: [{}]",
                quoted(&names)
            )));
        }
        let conflicts: Vec<&str> = unique
            .iter()
            .copied()
            .filter(|n| PARAMS.contains(n))
            .collect();
        if !conflicts.is_empty() {
            return Err(Error::invalid_input(format!(
                "Estimator names conflict with constructor arguments: [{}]",
                quoted(&conflicts)
            )));
        }
        let invalid: Vec<&str> = names.iter().copied().filter(|n| n.contains("__")).collect();
        if !invalid.is_empty() {
            return Err(Error::invalid_input(format!(
                "Estimator names must not contain __: got [{}]",
                quoted(&invalid)
            )));
        }
        let (last, transformers) = self.steps.split_last().expect("not empty");
        for (_, step) in transformers {
            let transformer = match step {
                Step::Passthrough | Step::None => true,
                Step::Estimator(_) => step.has(Method::Transform),
                Step::Other(_) => false,
            };
            if !transformer {
                return Err(Error::invalid_type(format!(
                    "All intermediate steps should be transformers and implement fit and \
                     transform or be the string 'passthrough' {} doesn't",
                    step.describe()
                )));
            }
        }
        if let Step::Other(_) = last.1 {
            return Err(Error::invalid_type(format!(
                "Last step of Pipeline should implement fit or be the string 'passthrough'. {} \
                 doesn't",
                last.1.describe()
            )));
        }
        Ok(())
    }

    /// `_check_method_params` without metadata routing.
    fn route(&self, params: &[(&str, ArrayView1<'_, f64>)]) -> Result<Vec<StepParams>> {
        let mut routed: Vec<StepParams> =
            self.steps.iter().map(|_| StepParams::default()).collect();
        for (key, value) in params {
            let Some((step, param)) = key.split_once("__") else {
                return Err(Error::invalid_input(format!(
                    "Pipeline.fit does not accept the {key} parameter. You can pass parameters \
                     to specific steps of your pipeline using the stepname__parameter format, \
                     e.g. `Pipeline.fit(X, y, logisticregression__sample_weight=sample_weight)`."
                )));
            };
            let index = self
                .steps
                .iter()
                .position(|(name, s)| name == step && !matches!(s, Step::None))
                .ok_or_else(|| Error::key(format!("'{step}'")))?;
            if param == "sample_weight" {
                routed[index].sample_weight = Some(value.to_owned());
            } else {
                routed[index].other.push(param.to_owned());
            }
        }
        Ok(routed)
    }

    fn check_fit_params(&self) -> Result<()> {
        if self.transform_input != ParamValue::None {
            return Err(Error::invalid_input(
                "The `transform_input` parameter can only be set if metadata routing is \
                 enabled. You can enable metadata routing using \
                 `sklearn.set_config(enable_metadata_routing=True)`.",
            ));
        }
        if self.memory != ParamValue::None {
            return Err(Error::unsupported("the memory parameter of Pipeline"));
        }
        if self.verbose {
            return Err(Error::unsupported(
                "verbose=True in Pipeline, whose messages report elapsed times",
            ));
        }
        Ok(())
    }

    fn fit_step(
        step: &mut Step,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &StepParams,
    ) -> Result<()> {
        let Step::Estimator(estimator) = step else {
            return Ok(());
        };
        let name = estimator.estimator_name();
        if let Some(param) = params.other.first() {
            return Err(Error::invalid_type(format!(
                "{name}.fit() got an unexpected keyword argument '{param}'"
            )));
        }
        let dynamic = estimator.as_dyn_mut().ok_or_else(|| {
            Error::unsupported(format!(
                "{name} in a Pipeline: it does not provide the methods of \
                 ferrikit_core::dynamic"
            ))
        })?;
        let fit_params = FitParams {
            sample_weight: params.sample_weight.as_ref().map(|w| w.view()),
        };
        dynamic.dyn_fit(x, y, &fit_params)
    }

    /// `_fit`: fits the transformers in place and returns `X` transformed by
    /// them, or `None` when every transformer is skipped.
    fn fit_transformers(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        routed: &[StepParams],
    ) -> Result<Option<FeatureArray>> {
        self.validate_steps()?;
        let stop = self.steps.len() - 1;
        let mut current: Option<FeatureArray> = None;
        for (index, (_, step)) in self.steps[..stop].iter_mut().enumerate() {
            if step.is_passthrough() {
                continue;
            }
            let input = input_of(&current, &x);
            Self::fit_step(step, input, y, &routed[index])?;
            let transformed = step
                .dynamic()
                .and_then(|s| s.dyn_transform(input))
                .expect("checked by validate_steps")?;
            current = Some(transformed);
        }
        Ok(current)
    }

    fn fit_dyn(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &[(&str, ArrayView1<'_, f64>)],
    ) -> Result<()> {
        self.check_fit_params()?;
        let routed = self.route(params)?;
        let transformed = self.fit_transformers(x, y, &routed)?;
        let input = input_of(&transformed, &x);
        let last = self.steps.len() - 1;
        Self::fit_step(&mut self.steps[last].1, input, y, &routed[last])
    }

    /// `fit(X, y, **params)`, with fit parameters given as
    /// `("<step>__sample_weight", weights)`.
    pub fn fit_with_params<F: Float, T: Label>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: Option<ArrayViewD<'_, T>>,
        params: &[(&str, ArrayView1<'_, f64>)],
    ) -> Result<()> {
        let y = y.map(|y| y.to_owned());
        self.fit_dyn(F::features(x), y.as_ref().map(Target::new), params)
    }

    fn can_transform(&self) -> bool {
        self.final_step()
            .is_some_and(|step| step.is_passthrough() || step.has(Method::Transform))
    }

    fn fit_transform_dyn(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &[(&str, ArrayView1<'_, f64>)],
    ) -> Result<FeatureArray> {
        if !self.can_transform() {
            return Err(Self::no_attribute("fit_transform"));
        }
        self.check_fit_params()?;
        let routed = self.route(params)?;
        let transformed = self.fit_transformers(x, y, &routed)?;
        let last = self.steps.len() - 1;
        let input = input_of(&transformed, &x);
        if self.steps[last].1.is_passthrough() {
            return Ok(transformed.unwrap_or_else(|| copy(x)));
        }
        Self::fit_step(&mut self.steps[last].1, input, y, &routed[last])?;
        self.steps[last]
            .1
            .dynamic()
            .and_then(|s| s.dyn_transform(input))
            .expect("checked by can_transform")
    }

    /// `fit_transform(X, y, **params)`, available when the final step is a
    /// transformer or is skipped.
    pub fn fit_transform_with_params<F: Float, T: Label>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: Option<ArrayViewD<'_, T>>,
        params: &[(&str, ArrayView1<'_, f64>)],
    ) -> Result<Array2<F>> {
        let y = y.map(|y| y.to_owned());
        self.fit_transform_dyn(F::features(x), y.as_ref().map(Target::new), params)
            .map(FeatureArray::into_float)
    }

    fn transform_dyn(&self, x: Features<'_>) -> Result<FeatureArray> {
        if !self.can_transform() {
            return Err(Self::no_attribute("transform"));
        }
        check_is_fitted(self, None)?;
        let mut current: Option<FeatureArray> = None;
        for (_, step) in &self.steps {
            if let Some(step) = step.dynamic() {
                let input = input_of(&current, &x);
                current = Some(step.dyn_transform(input).expect("checked transformer")?);
            }
        }
        Ok(current.unwrap_or_else(|| copy(x)))
    }

    fn can_inverse_transform(&self) -> bool {
        self.steps
            .iter()
            .filter(|(_, step)| !step.is_passthrough())
            .all(|(_, step)| step.has(Method::InverseTransform))
    }

    fn inverse_transform_dyn(&self, x: Features<'_>) -> Result<FeatureArray> {
        if !self.can_inverse_transform() {
            return Err(Self::no_attribute("inverse_transform"));
        }
        check_is_fitted(self, None)?;
        let mut current: Option<FeatureArray> = None;
        for (_, step) in self.steps.iter().rev() {
            if let Some(step) = step.dynamic() {
                let input = input_of(&current, &x);
                current = Some(
                    step.dyn_inverse_transform(input)
                        .expect("checked by can_inverse_transform")?,
                );
            }
        }
        Ok(current.unwrap_or_else(|| copy(x)))
    }

    fn predict_dyn(&self, x: Features<'_>, output: Output<'_>) -> Result<()> {
        self.require(Method::Predict)?;
        let transformed = self.transform_before_final(x)?;
        let input = input_of(&transformed, &x);
        self.final_dynamic()
            .dyn_predict(input, output)
            .expect("checked by require")
    }

    fn probabilities_dyn(&self, x: Features<'_>, method: Method) -> Result<Probabilities> {
        self.require(method)?;
        let transformed = self.transform_before_final(x)?;
        let input = input_of(&transformed, &x);
        let last = self.final_dynamic();
        match method {
            Method::PredictProba => last.dyn_predict_proba(input),
            _ => last.dyn_predict_log_proba(input),
        }
        .expect("checked by require")
    }

    fn decision_function_dyn(&self, x: Features<'_>) -> Result<ArrayD<f64>> {
        self.require(Method::DecisionFunction)?;
        let transformed = self.transform_before_final(x)?;
        let input = input_of(&transformed, &x);
        self.final_dynamic()
            .dyn_decision_function(input)
            .expect("checked by require")
    }

    fn score_dyn(
        &self,
        x: Features<'_>,
        y: Target<'_>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<f64> {
        self.require(Method::Score)?;
        let transformed = self.transform_before_final(x)?;
        let input = input_of(&transformed, &x);
        self.final_dynamic()
            .dyn_score(input, y, sample_weight)
            .expect("checked by require")
    }

    /// `predict_log_proba(X)` of the final estimator, after the transformers.
    pub fn predict_log_proba<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<Probabilities> {
        self.probabilities_dyn(F::features(x), Method::PredictLogProba)
    }

    /// `decision_function(X)` of the final estimator, after the
    /// transformers.
    pub fn decision_function<F: Float>(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<f64>> {
        self.decision_function_dyn(F::features(x))
    }

    /// An attribute of a step that is missing, unset or not provided.
    fn missing_attribute(step: &Step, attribute: &str) -> Error {
        Error::attribute(format!(
            "'{}' object has no attribute '{attribute}'",
            step.python_name()
        ))
    }

    fn classes_dyn(&self, output: Output<'_>) -> Result<()> {
        let Some(step) = self.final_step() else {
            return Err(Error::attribute(
                "'Pipeline' object has no attribute 'classes_'",
            ));
        };
        let fitted = step.as_estimator().is_some_and(|e| e.is_fitted());
        match step.dynamic() {
            Some(dynamic) if fitted => dynamic
                .dyn_classes(output)
                .unwrap_or_else(|| Err(Self::missing_attribute(step, "classes_"))),
            _ => Err(Self::missing_attribute(step, "classes_")),
        }
    }

    /// `classes_` of the final estimator.
    pub fn classes<T: Label>(&self) -> Result<Vec<T>> {
        let mut slot: Option<ArrayD<T>> = None;
        self.classes_dyn(Output::new(&mut slot))?;
        Ok(slot.expect("set by dyn_classes").iter().cloned().collect())
    }

    /// `n_features_in_` of the first step.
    pub fn n_features_in(&self) -> Result<usize> {
        let Some((_, step)) = self.steps.first() else {
            return Err(Error::attribute(
                "'Pipeline' object has no attribute 'n_features_in_'",
            ));
        };
        let fitted = step.as_estimator().is_some_and(|e| e.is_fitted());
        match step.dynamic() {
            Some(dynamic) if fitted => dynamic
                .dyn_n_features_in()
                .unwrap_or_else(|| Err(Self::missing_attribute(step, "n_features_in_"))),
            _ => Err(Self::missing_attribute(step, "n_features_in_")),
        }
    }

    fn set_steps(&mut self, value: ParamValue) -> Result<()> {
        let items = match value {
            ParamValue::List(items) | ParamValue::Tuple(items) => items,
            other => {
                return Err(other.type_error(NAME, "steps", "an instance of 'list'"));
            }
        };
        let mut steps = Vec::with_capacity(items.len());
        for item in items {
            match item {
                ParamValue::Tuple(pair) | ParamValue::List(pair) if pair.len() == 2 => {
                    let mut pair = pair.into_iter();
                    let (name, step) = (pair.next().expect("two"), pair.next().expect("two"));
                    let ParamValue::Str(name) = name else {
                        return Err(Error::invalid_type(format!(
                            "The names of the steps of a Pipeline must be strings, got {name}."
                        )));
                    };
                    steps.push((name, Step::from_param(step)));
                }
                other => {
                    return Err(Error::invalid_type(format!(
                        "The steps of a Pipeline must be (name, estimator) pairs, got {other}."
                    )));
                }
            }
        }
        self.steps = steps;
        Ok(())
    }

    fn steps_param(&self) -> ParamValue {
        ParamValue::List(
            self.steps
                .iter()
                .map(|(name, step)| {
                    ParamValue::Tuple(vec![ParamValue::Str(name.clone()), step.to_param()])
                })
                .collect(),
        )
    }
}

/// The features that the next step takes: the output of the previous
/// step, or `x` when every step so far was skipped.
fn input_of<'a>(current: &'a Option<FeatureArray>, x: &'a Features<'_>) -> Features<'a> {
    match current {
        Some(transformed) => transformed.view(),
        None => x.reborrow(),
    }
}

fn copy(x: Features<'_>) -> FeatureArray {
    match x {
        Features::F64(x) => FeatureArray::F64(x.to_owned()),
        Features::F32(x) => FeatureArray::F32(x.to_owned()),
    }
}

impl Clone for Pipeline {
    /// A copy without fitted state, as `sklearn.base.clone`.
    fn clone(&self) -> Self {
        Self {
            steps: self
                .steps
                .iter()
                .map(|(name, step)| (name.clone(), step.clone_unfitted()))
                .collect(),
            memory: self.memory.clone(),
            transform_input: self.transform_input.clone(),
            verbose: self.verbose,
        }
    }
}

/// `make_pipeline(*steps)`: a [`Pipeline`] whose steps are named after the
/// lowercase class names of their estimators, numbered when several steps
/// share a name, as `_name_estimators`.
pub fn make_pipeline(steps: Vec<Step>) -> Pipeline {
    let names: Vec<String> = steps
        .iter()
        .map(|step| match step {
            Step::Passthrough => "passthrough".to_owned(),
            Step::Other(ParamValue::Str(s)) => s.clone(),
            other => other.python_name().to_lowercase(),
        })
        .collect();
    Pipeline::new(name_estimators(names).into_iter().zip(steps).collect())
}

/// `_name_estimators`: the names numbered `-1`, `-2` and so on where
/// several are the same.
pub(crate) fn name_estimators(mut names: Vec<String>) -> Vec<String> {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for name in &names {
        match counts.iter_mut().find(|(n, _)| n == name) {
            Some((_, count)) => *count += 1,
            None => counts.push((name.clone(), 1)),
        }
    }
    counts.retain(|(_, count)| *count > 1);
    for name in names.iter_mut().rev() {
        if let Some((_, count)) = counts.iter_mut().find(|(n, _)| n == name) {
            name.push_str(&format!("-{count}"));
            *count -= 1;
        }
    }
    names
}

impl Estimator for Pipeline {
    /// The model file of the fitted pipeline, whose steps hold the model
    /// files of their estimators.
    fn model_file(&self) -> Option<Result<ferrikit_core::model_file::ModelFile>> {
        use ferrikit_core::model_file::{ModelFile, StepRef};
        if !self.is_fitted() {
            return Some(Err(Error::not_fitted(NAME)));
        }
        let steps: Vec<(String, StepRef<'_>)> = self
            .steps
            .iter()
            .map(|(name, step)| {
                let step = match step {
                    Step::Estimator(estimator) => StepRef::Estimator(estimator.as_ref()),
                    Step::Passthrough => StepRef::Passthrough,
                    Step::None => StepRef::None,
                    Step::Other(value) => StepRef::Other(value),
                };
                (name.clone(), step)
            })
            .collect();
        Some(ModelFile::of_pipeline(self, "steps", &steps))
    }

    fn estimator_name(&self) -> &'static str {
        NAME
    }

    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.pipeline")
    }

    fn clone_fitted(&self) -> Option<Box<dyn Estimator>> {
        self.slice(None, None, None).ok().map(|mut pipeline| {
            pipeline.transform_input = self.transform_input.clone();
            Box::new(pipeline) as Box<dyn Estimator>
        })
    }

    fn as_dyn(&self) -> Option<&dyn DynEstimator> {
        Some(self)
    }

    fn as_dyn_mut(&mut self) -> Option<&mut dyn DynEstimator> {
        Some(self)
    }

    fn params(&self) -> Vec<Param> {
        vec![
            Param::new("memory", self.memory.clone(), ParamValue::None),
            Param {
                name: "steps",
                value: self.steps_param(),
                default: None,
            },
            Param::new(
                "transform_input",
                self.transform_input.clone(),
                ParamValue::None,
            ),
            Param::new("verbose", self.verbose, false),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "steps" => self.set_steps(value)?,
            "memory" => match value {
                ParamValue::None | ParamValue::Str(_) => self.memory = value,
                other => {
                    return Err(other.type_error(
                        NAME,
                        name,
                        "None, an instance of 'str' or an object implementing 'cache'",
                    ));
                }
            },
            "transform_input" => match value {
                ParamValue::None | ParamValue::List(_) => self.transform_input = value,
                other => {
                    return Err(other.type_error(NAME, name, "an instance of 'list' or None"));
                }
            },
            "verbose" => match value {
                ParamValue::Bool(verbose) => self.verbose = verbose,
                other => return Err(other.type_error(NAME, name, BOOL)),
            },
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn nested_estimator_mut(&mut self, name: &str) -> Option<&mut dyn Estimator> {
        self.steps
            .iter_mut()
            .find(|(n, _)| n == name)
            .and_then(|(_, step)| match step {
                Step::Estimator(estimator) => Some(estimator.as_mut()),
                _ => None,
            })
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }

    fn tags(&self) -> Tags {
        let mut tags = Tags::base();
        if let Some(last) = self.final_step().and_then(Step::as_estimator) {
            let last = last.tags();
            tags.estimator_type = last.estimator_type;
            tags.target_tags.multi_output = last.target_tags.multi_output;
            tags.classifier_tags = last.classifier_tags;
            tags.regressor_tags = last.regressor_tags;
            tags.transformer_tags = last.transformer_tags;
        }
        tags
    }

    /// `__sklearn_is_fitted__`: whether the last step that is not
    /// `"passthrough"` is fitted. A pipeline whose last such step is `None`,
    /// or that has none, counts as fitted.
    fn is_fitted(&self) -> bool {
        match self
            .steps
            .iter()
            .rev()
            .map(|(_, step)| step)
            .find(|step| !matches!(step, Step::Passthrough))
        {
            None | Some(Step::None) => true,
            Some(Step::Estimator(estimator)) => estimator.is_fitted(),
            Some(Step::Other(_) | Step::Passthrough) => false,
        }
    }

    /// `_get_params("steps", deep)`: the parameters of the pipeline, then,
    /// with `deep`, the steps by name and the parameters of each step as
    /// `<step>__<parameter>`.
    fn get_params(&self, deep: bool) -> Vec<(String, ParamValue)> {
        let mut out: Vec<(String, ParamValue)> = self
            .params()
            .into_iter()
            .map(|param| (param.name.to_owned(), param.value))
            .collect();
        if deep {
            for (name, step) in &self.steps {
                out.push((name.clone(), step.to_param()));
            }
            for (name, step) in &self.steps {
                if let Step::Estimator(estimator) = step {
                    out.extend(
                        estimator
                            .get_params(true)
                            .into_iter()
                            .map(|(key, value)| (format!("{name}__{key}"), value)),
                    );
                }
            }
        }
        out
    }

    /// `_set_params("steps", **params)`: `steps` first, then the steps
    /// replaced by name, then the other parameters and the parameters of
    /// the steps, as `BaseEstimator.set_params`.
    fn set_params(&mut self, params: &[(&str, ParamValue)]) -> Result<()> {
        if let Some((_, steps)) = params.iter().find(|(key, _)| *key == "steps") {
            self.set_steps(steps.clone())?;
        }
        let mut rest: Vec<(&str, ParamValue)> = Vec::new();
        for (key, value) in params {
            if *key == "steps" {
                continue;
            }
            if !key.contains("__")
                && let Some(index) = self.steps.iter().position(|(n, _)| n == key)
            {
                self.steps[index].1 = Step::from_param(value.clone());
            } else {
                rest.push((key, value.clone()));
            }
        }
        let valid: Vec<String> = self
            .get_params(true)
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        let mut nested: Vec<(String, Vec<(String, ParamValue)>)> = Vec::new();
        for (key, value) in rest {
            let (name, sub_key) = match key.split_once("__") {
                Some((name, sub_key)) => (name, Some(sub_key)),
                None => (key, None),
            };
            if !valid.iter().any(|v| v == name) {
                let local = PARAMS
                    .iter()
                    .map(|p| ferrikit_core::pyfmt::format_str(p))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(Error::invalid_input(format!(
                    "Invalid parameter {} for estimator {}. Valid parameters are: [{local}].",
                    ferrikit_core::pyfmt::format_str(name),
                    self.repr()
                )));
            }
            match sub_key {
                Some(sub_key) => match nested.iter_mut().find(|(n, _)| n == name) {
                    Some((_, entries)) => entries.push((sub_key.to_owned(), value)),
                    None => nested.push((name.to_owned(), vec![(sub_key.to_owned(), value)])),
                },
                None => self.set_param(name, value)?,
            }
        }
        for (name, entries) in nested {
            let borrowed: Vec<(&str, ParamValue)> = entries
                .iter()
                .map(|(key, value)| (key.as_str(), value.clone()))
                .collect();
            let step = &self
                .named_step(&name)
                .expect("a valid step name")
                .python_name();
            match self.nested_estimator_mut(&name) {
                Some(estimator) => estimator.set_params(&borrowed)?,
                None => {
                    return Err(Error::attribute(format!(
                        "'{step}' object has no attribute 'set_params'"
                    )));
                }
            }
        }
        Ok(())
    }
}

impl DynEstimator for Pipeline {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        let weights = params.sample_weight.map(|w| ("sample_weight", w));
        let params: Vec<(&str, ArrayView1<'_, f64>)> = weights.into_iter().collect();
        self.fit_dyn(x, y, &params)
    }

    fn dyn_transform(&self, x: Features<'_>) -> Option<Result<FeatureArray>> {
        self.can_transform().then(|| self.transform_dyn(x))
    }

    fn dyn_inverse_transform(&self, x: Features<'_>) -> Option<Result<FeatureArray>> {
        self.can_inverse_transform()
            .then(|| self.inverse_transform_dyn(x))
    }

    fn dyn_predict(&self, x: Features<'_>, output: Output<'_>) -> Option<Result<()>> {
        self.final_has(Method::Predict)
            .then(|| self.predict_dyn(x, output))
    }

    fn dyn_predict_proba(&self, x: Features<'_>) -> Option<Result<Probabilities>> {
        self.final_has(Method::PredictProba)
            .then(|| self.probabilities_dyn(x, Method::PredictProba))
    }

    fn dyn_predict_log_proba(&self, x: Features<'_>) -> Option<Result<Probabilities>> {
        self.final_has(Method::PredictLogProba)
            .then(|| self.probabilities_dyn(x, Method::PredictLogProba))
    }

    fn dyn_decision_function(&self, x: Features<'_>) -> Option<Result<ArrayD<f64>>> {
        self.final_has(Method::DecisionFunction)
            .then(|| self.decision_function_dyn(x))
    }

    fn dyn_score(
        &self,
        x: Features<'_>,
        y: Target<'_>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Option<Result<f64>> {
        self.final_has(Method::Score)
            .then(|| self.score_dyn(x, y, sample_weight))
    }

    fn dyn_classes(&self, output: Output<'_>) -> Option<Result<()>> {
        Some(self.classes_dyn(output))
    }

    fn dyn_get_feature_names_out(
        &self,
        input_features: Option<&[String]>,
    ) -> Option<Result<Vec<String>>> {
        Some(self.get_feature_names_out(input_features))
    }

    fn dyn_n_features_in(&self) -> Option<Result<usize>> {
        Some(self.n_features_in())
    }
}

impl Pipeline {
    /// `get_feature_names_out(input_features)`: the names through every
    /// step that is not skipped.
    pub fn get_feature_names_out(&self, input_features: Option<&[String]>) -> Result<Vec<String>> {
        let mut names: Option<Vec<String>> = input_features.map(<[String]>::to_vec);
        for (name, step) in &self.steps {
            let Some(estimator) = step.as_estimator() else {
                continue;
            };
            let out = estimator
                .as_dyn()
                .and_then(|d| d.dyn_get_feature_names_out(names.as_deref()))
                .ok_or_else(|| {
                    Error::attribute(format!(
                        "Estimator {name} does not provide get_feature_names_out. Did you mean \
                         to call pipeline[:-1].get_feature_names_out()?"
                    ))
                })??;
            names = Some(out);
        }
        Ok(names.unwrap_or_default())
    }
}

impl<F: Float> Fit<F> for Pipeline {
    /// `fit(X)`, without target.
    fn fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.fit_dyn(F::features(x), None, &[])
    }
}

impl<F: Float, T: Label> FitSupervised<F, T> for Pipeline {
    fn fit(&mut self, x: ArrayView2<'_, F>, y: ArrayViewD<'_, T>) -> Result<()> {
        self.fit_with_params(x, Some(y), &[])
    }
}

impl<F: Float> Transform<F> for Pipeline {
    fn transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        self.transform_dyn(F::features(x))
            .map(FeatureArray::into_float)
    }
}

impl<F: Float> InverseTransform<F> for Pipeline {
    fn inverse_transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        self.inverse_transform_dyn(F::features(x))
            .map(FeatureArray::into_float)
    }
}

impl<F: Float, T: Label> Predict<F, T> for Pipeline {
    fn predict(&self, x: ArrayView2<'_, F>) -> Result<ArrayD<T>> {
        let mut slot: Option<ArrayD<T>> = None;
        self.predict_dyn(F::features(x), Output::new(&mut slot))?;
        Ok(slot.expect("set by dyn_predict"))
    }
}

impl<F: Float> PredictProba<F> for Pipeline {
    fn predict_proba(&self, x: ArrayView2<'_, F>) -> Result<Probabilities> {
        self.probabilities_dyn(F::features(x), Method::PredictProba)
    }
}

impl<F: Float, T: Label> Score<F, T> for Pipeline {
    fn score(
        &self,
        x: ArrayView2<'_, F>,
        y: ArrayViewD<'_, T>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<f64> {
        let y = y.to_owned();
        self.score_dyn(F::features(x), Target::new(&y), sample_weight)
    }
}
