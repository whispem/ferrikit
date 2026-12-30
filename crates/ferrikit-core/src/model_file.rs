//! Model files: estimators fitted with scikit-learn, loaded in ferrikit.
//!
//! A model file is a JSON document written by `python/ferrikit_export.py`
//! from a fitted scikit-learn estimator. It holds the parameters and the
//! fitted attributes of the estimator, so that ferrikit can predict with a
//! model trained in Python. It holds no code: unlike a pickle, loading it
//! runs nothing.
//!
//! This is a ferrikit extension; scikit-learn has no such format. Estimators
//! that can be loaded provide a `from_model_file` constructor, which checks
//! that the file describes an estimator of their type with consistent
//! attributes. Fitted estimators also write their own file with
//! [`Estimator::model_file`], which `ferrikit_export.load` reads back into a
//! scikit-learn estimator; such files have the content that the exporter
//! writes for the same model, except that their float arrays are
//! `float64`.
//!
//! The document has the following keys:
//!
//! - `format`: `"ferrikit-sklearn-model"`;
//! - `format_version`: `1`;
//! - `estimator`: the class name, such as `"LogisticRegression"`;
//! - `sklearn_version`: the version of scikit-learn that fitted the model;
//! - `params`: the parameters, as `get_params(deep=False)`;
//! - `attributes`: the fitted attributes, such as `coef_`.
//!
//! Parameter values are `null`, booleans, integers, floats, strings, or
//! objects with one key: `{"float": "nan"}` (also `"inf"` and `"-inf"`),
//! `{"tuple": [...]}`, `{"list": [...]}` and `{"dict": [[key, value], ...]}`.
//! The steps of a `Pipeline` hold fitted estimators, which are written as
//! `{"model": {...}}`, a model file of their own; such parameters are read
//! with [`ModelFile::steps`].
//! Attributes are `null`, integers, floats, or arrays written as
//! `{"shape": [...], "dtype": "...", "data": [...]}` with the values in
//! row-major order; non-finite floats are the strings `"nan"`, `"inf"` and
//! `"-inf"`.

use std::path::Path;

use ndarray::{ArrayD, IxDyn};

use crate::SKLEARN_REFERENCE_VERSION;
use crate::data::{Label, LabelKind};
use crate::error::{Error, Result};
use crate::estimator::Estimator;
use crate::json::Json;
use crate::params::ParamValue;
use crate::warning::{Warning, warn};

/// Value of the `format` key of a model file.
pub const FORMAT: &str = "ferrikit-sklearn-model";

/// Version of the model file format read by this version of ferrikit.
pub const FORMAT_VERSION: i64 = 1;

/// Floating-point type of a fitted array, its NumPy dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatDtype {
    /// `float64`.
    Float64,
    /// `float32`.
    Float32,
}

/// A parsed model file.
#[derive(Debug, Clone)]
pub struct ModelFile {
    estimator: String,
    sklearn_version: String,
    params: Vec<(String, ParamValue)>,
    /// Parameters that hold model files, kept as JSON and read by
    /// [`ModelFile::steps`]; `params` holds `None` for them.
    nested: Vec<(String, Json)>,
    attributes: Vec<(String, Json)>,
}

/// A step of a `Pipeline` in a model file.
#[derive(Debug, Clone)]
pub enum StepFile {
    /// A fitted estimator.
    Model(ModelFile),
    /// The string `"passthrough"`.
    Passthrough,
    /// `None`.
    None,
}

/// Whether a parameter value holds a model file, at any depth.
fn holds_model(value: &Json) -> bool {
    match value {
        Json::Object(entries) => entries
            .iter()
            .any(|(key, value)| key == "model" || holds_model(value)),
        Json::Array(items) => items.iter().any(holds_model),
        _ => false,
    }
}

/// `a` or `an`, as English writes it before `word`.
fn article(word: &str) -> &'static str {
    match word.chars().next() {
        Some('A' | 'E' | 'I' | 'O' | 'U') => "an",
        _ => "a",
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_input(format!("Invalid model file: {}", message.into()))
}

fn string_field(document: &Json, key: &str) -> Result<String> {
    match document.get(key) {
        Some(Json::String(s)) => Ok(s.clone()),
        Some(_) => Err(invalid(format!("`{key}` must be a string."))),
        None => Err(invalid(format!("`{key}` is missing."))),
    }
}

fn non_finite(text: &str) -> Option<f64> {
    match text {
        "nan" => Some(f64::NAN),
        "inf" => Some(f64::INFINITY),
        "-inf" => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

fn number(text: &str) -> Result<ParamValue> {
    if Json::is_integer(text) {
        text.parse()
            .map(ParamValue::Int)
            .map_err(|_| invalid(format!("the integer {text} is out of range.")))
    } else {
        Ok(ParamValue::Float(text.parse().expect("a JSON number")))
    }
}

fn param_value(value: &Json) -> Result<ParamValue> {
    match value {
        Json::Null => Ok(ParamValue::None),
        Json::Bool(b) => Ok(ParamValue::Bool(*b)),
        Json::Number(n) => number(n),
        Json::String(s) => Ok(ParamValue::Str(s.clone())),
        Json::Object(object) if object.len() == 1 => {
            let (kind, inner) = &object[0];
            let items = |inner: &Json| -> Result<Vec<ParamValue>> {
                inner
                    .as_array()
                    .ok_or_else(|| invalid(format!("`{kind}` must hold an array.")))?
                    .iter()
                    .map(param_value)
                    .collect()
            };
            match (kind.as_str(), inner) {
                ("float", Json::String(s)) => non_finite(s)
                    .map(ParamValue::Float)
                    .ok_or_else(|| invalid(format!("unknown float {s:?}."))),
                ("tuple", inner) => items(inner).map(ParamValue::Tuple),
                ("list", inner) => items(inner).map(ParamValue::List),
                ("dict", Json::Array(pairs)) => pairs
                    .iter()
                    .map(|pair| match pair.as_array() {
                        Some([key, value]) => Ok((param_value(key)?, param_value(value)?)),
                        _ => Err(invalid("`dict` items must be [key, value] pairs.")),
                    })
                    .collect::<Result<_>>()
                    .map(ParamValue::Dict),
                _ => Err(invalid(format!(
                    "unknown parameter value of kind `{kind}`."
                ))),
            }
        }
        _ => Err(invalid("unknown parameter value.")),
    }
}

impl ModelFile {
    /// Parses a model file from its JSON text.
    ///
    /// The format and its version are checked here; the estimator and its
    /// attributes are checked by the `from_model_file` constructor of the
    /// estimator.
    pub fn from_json(text: &str) -> Result<Self> {
        let document = Json::parse(text).map_err(|e| invalid(format!("not valid JSON ({e}).")))?;
        Self::from_document(&document)
    }

    fn from_document(document: &Json) -> Result<Self> {
        let Some(keys) = document.as_object() else {
            return Err(invalid("the document must be a JSON object."));
        };
        if string_field(document, "format")? != FORMAT {
            return Err(invalid(format!("`format` must be {FORMAT:?}.")));
        }
        match document.get("format_version").and_then(Json::as_i64) {
            Some(FORMAT_VERSION) => {}
            Some(other) => {
                return Err(invalid(format!(
                    "format version {other} is not supported; this version of ferrikit \
                     reads version {FORMAT_VERSION}."
                )));
            }
            None => return Err(invalid("`format_version` must be an integer.")),
        }
        let estimator = string_field(document, "estimator")?;
        let sklearn_version = string_field(document, "sklearn_version")?;
        let Some(Json::Object(params)) = document.get("params") else {
            return Err(invalid("`params` must be a JSON object."));
        };
        let mut nested = Vec::new();
        let params = params
            .iter()
            .map(|(name, value)| {
                if holds_model(value) {
                    nested.push((name.clone(), value.clone()));
                    return Ok((name.clone(), ParamValue::None));
                }
                Ok((name.clone(), param_value(value)?))
            })
            .collect::<Result<_>>()?;
        let Some(Json::Object(attributes)) = document.get("attributes") else {
            return Err(invalid("`attributes` must be a JSON object."));
        };
        for (key, _) in keys {
            if !matches!(
                key.as_str(),
                "format"
                    | "format_version"
                    | "estimator"
                    | "sklearn_version"
                    | "params"
                    | "attributes"
            ) {
                return Err(invalid(format!("unknown key `{key}`.")));
            }
        }
        Ok(Self {
            estimator,
            sklearn_version,
            params,
            nested,
            attributes: attributes.clone(),
        })
    }

    /// The steps of the parameter `name` of a `Pipeline`: a list of
    /// `(name, step)` pairs whose steps are model files, `"passthrough"` or
    /// `None`.
    pub fn steps(&self, name: &str) -> Result<Vec<(String, StepFile)>> {
        let not_steps = || invalid(format!("`{name}` must be a list of (name, step) pairs."));
        let value = match self.nested.iter().find(|(n, _)| n == name) {
            Some((_, value)) => value.clone(),
            None if self.params.iter().any(|(n, _)| n == name) => {
                return match self.params.iter().find(|(n, _)| n == name) {
                    Some((_, ParamValue::List(items))) if items.is_empty() => Ok(Vec::new()),
                    _ => Err(invalid(format!(
                        "`{name}` holds no model file; its steps must be fitted estimators, \
                         \"passthrough\" or None."
                    ))),
                };
            }
            None => return Err(invalid(format!("the parameter `{name}` is missing."))),
        };
        let items = value
            .get("list")
            .and_then(Json::as_array)
            .ok_or_else(not_steps)?;
        items
            .iter()
            .map(|item| {
                let pair = item
                    .get("tuple")
                    .and_then(Json::as_array)
                    .ok_or_else(not_steps)?;
                let [step_name, step] = pair else {
                    return Err(not_steps());
                };
                let step_name = step_name.as_str().ok_or_else(not_steps)?.to_owned();
                let step = match step {
                    Json::Null => StepFile::None,
                    Json::String(s) if s == "passthrough" => StepFile::Passthrough,
                    other => match other.get("model") {
                        Some(document) if other.as_object().is_some_and(|o| o.len() == 1) => {
                            StepFile::Model(Self::from_document(document)?)
                        }
                        _ => {
                            return Err(invalid(format!(
                                "the step `{step_name}` must be a model file, \"passthrough\" \
                                 or None."
                            )));
                        }
                    },
                };
                Ok((step_name, step))
            })
            .collect()
    }

    /// Reads and parses a model file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::runtime(format!("Cannot read {}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    /// Class name of the estimator, as `type(estimator).__name__`.
    pub fn estimator(&self) -> &str {
        &self.estimator
    }

    /// Version of scikit-learn that fitted the model.
    pub fn sklearn_version(&self) -> &str {
        &self.sklearn_version
    }

    /// Parameters, in the order of the file.
    pub fn params(&self) -> &[(String, ParamValue)] {
        &self.params
    }

    /// Checks that the file holds an estimator named `name` with all the
    /// `required` attributes, and no others than those and the `optional`
    /// ones, for the `from_model_file` constructors.
    ///
    /// Warns with a [`Warning::User`] when the model was fitted with another
    /// version of scikit-learn than the one ferrikit is verified against.
    pub fn expect(&self, name: &str, required: &[&str], optional: &[&str]) -> Result<()> {
        if self.estimator != name {
            return Err(invalid(format!(
                "it holds {} {}, not {} {name}.",
                article(&self.estimator),
                self.estimator,
                article(name)
            )));
        }
        for (key, _) in &self.attributes {
            if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
                return Err(invalid(format!(
                    "{name} has no supported attribute `{key}`."
                )));
            }
        }
        for key in required {
            if !self.has(key) {
                return Err(invalid(format!("the attribute `{key}` is missing.")));
            }
        }
        if self.sklearn_version != SKLEARN_REFERENCE_VERSION {
            warn(Warning::User {
                message: format!(
                    "The {name} was fitted with scikit-learn {}; ferrikit is verified \
                     against scikit-learn {SKLEARN_REFERENCE_VERSION}. Its predictions \
                     may differ.",
                    self.sklearn_version
                ),
            });
        }
        Ok(())
    }

    /// Sets the parameters of the file on `estimator` with
    /// [`Estimator::set_param`], which checks their types.
    pub fn apply_params(&self, estimator: &mut dyn Estimator) -> Result<()> {
        self.apply_params_except(estimator, &[])
    }

    /// [`ModelFile::apply_params`] for the parameters other than `skipped`,
    /// which the caller sets itself, such as the steps of a `Pipeline`.
    /// Parameters that hold model files must be among them.
    pub fn apply_params_except(
        &self,
        estimator: &mut dyn Estimator,
        skipped: &[&str],
    ) -> Result<()> {
        if let Some((name, _)) = self
            .nested
            .iter()
            .find(|(n, _)| !skipped.contains(&n.as_str()))
        {
            return Err(invalid(format!(
                "the parameter `{name}` of {} holds a model file, which only the steps of a \
                 Pipeline can.",
                self.estimator
            )));
        }
        let known: Vec<&str> = estimator.params().iter().map(|p| p.name).collect();
        for name in &known {
            if !self.params.iter().any(|(n, _)| n == name) {
                return Err(invalid(format!("the parameter `{name}` is missing.")));
            }
        }
        for (name, value) in &self.params {
            if !known.contains(&name.as_str()) {
                return Err(invalid(format!(
                    "{} has no parameter `{name}`.",
                    self.estimator
                )));
            }
            if !skipped.contains(&name.as_str()) {
                estimator.set_param(name, value.clone())?;
            }
        }
        Ok(())
    }

    fn attribute(&self, name: &str) -> Result<&Json> {
        self.attributes
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
            .ok_or_else(|| invalid(format!("the attribute `{name}` is missing.")))
    }

    /// Whether the file has the attribute `name`, for optional attributes.
    pub fn has(&self, name: &str) -> bool {
        self.attributes.iter().any(|(k, _)| k == name)
    }

    /// The attribute `name` as a string, such as `solver_`.
    pub fn string(&self, name: &str) -> Result<String> {
        self.attribute(name)?
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| invalid(format!("`{name}` must be a string.")))
    }

    /// Whether the attribute `name` is `null`, as `None` in Python.
    pub fn is_none(&self, name: &str) -> Result<bool> {
        Ok(*self.attribute(name)? == Json::Null)
    }

    /// The attribute `name` as a non-negative integer.
    pub fn usize(&self, name: &str) -> Result<usize> {
        self.attribute(name)?
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| invalid(format!("`{name}` must be a non-negative integer.")))
    }

    fn array(&self, name: &str) -> Result<(Vec<usize>, String, &[Json])> {
        let value = self.attribute(name)?;
        let not_array = || invalid(format!("`{name}` must be an array."));
        let object = value.as_object().ok_or_else(not_array)?;
        let field = |key: &str| object.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        let shape = field("shape")
            .and_then(Json::as_array)
            .ok_or_else(not_array)?
            .iter()
            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(not_array)?;
        let dtype = field("dtype")
            .and_then(Json::as_str)
            .ok_or_else(not_array)?
            .to_owned();
        let data = field("data")
            .and_then(Json::as_array)
            .ok_or_else(not_array)?;
        if object.len() != 3 || shape.iter().product::<usize>() != data.len() {
            return Err(invalid(format!(
                "`{name}` has {} values for the shape {shape:?}.",
                data.len()
            )));
        }
        Ok((shape, dtype, data))
    }

    /// The attribute `name` as an array of floats, with its dtype.
    pub fn float_array(&self, name: &str) -> Result<(ArrayD<f64>, FloatDtype)> {
        let (shape, dtype, data) = self.array(name)?;
        let dtype = match dtype.as_str() {
            "float64" => FloatDtype::Float64,
            "float32" => FloatDtype::Float32,
            other => {
                return Err(invalid(format!(
                    "`{name}` must be a float64 or float32 array, not {other}."
                )));
            }
        };
        let values = data
            .iter()
            .map(|v| match v {
                Json::Number(_) => v.as_f64(),
                Json::String(s) => non_finite(s),
                _ => None,
            })
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| invalid(format!("`{name}` holds a value that is not a float.")))?;
        let array = ArrayD::from_shape_vec(IxDyn(&shape), values).expect("checked length");
        Ok((array, dtype))
    }

    /// The attribute `name` as floats: a number is returned as a
    /// zero-dimensional array, and integer arrays are converted, as counts
    /// such as `n_samples_seen_` are integers or floats.
    pub fn numeric(&self, name: &str) -> Result<ArrayD<f64>> {
        if let number @ Json::Number(_) = self.attribute(name)? {
            let value = number.as_f64().expect("a JSON number");
            return Ok(ArrayD::from_elem(IxDyn(&[]), value));
        }
        let (shape, dtype, data) = self.array(name)?;
        if !(dtype.starts_with("int") || dtype.starts_with("uint") || dtype.starts_with("float")) {
            return Err(invalid(format!("`{name}` must be numeric, not {dtype}.")));
        }
        let values = data
            .iter()
            .map(|v| match v {
                Json::Number(_) => v.as_f64(),
                Json::String(s) => non_finite(s),
                _ => None,
            })
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| invalid(format!("`{name}` holds a value that is not a number.")))?;
        Ok(ArrayD::from_shape_vec(IxDyn(&shape), values).expect("checked length"))
    }

    /// The one-dimensional attribute `name` as labels of type `T`, such as
    /// `classes_`.
    pub fn labels<T: Label>(&self, name: &str) -> Result<Vec<T>> {
        let (shape, dtype, data) = self.array(name)?;
        if shape.len() != 1 {
            return Err(invalid(format!("`{name}` must be one-dimensional.")));
        }
        let kind = match dtype.as_str() {
            "bool" => LabelKind::Bool,
            "str" => LabelKind::Str,
            d if d.starts_with("int") || d.starts_with("uint") => LabelKind::Integer,
            d if d.starts_with("float") => LabelKind::Float,
            other => return Err(invalid(format!("`{name}` has the unknown dtype {other}."))),
        };
        if kind != T::KIND {
            return Err(Error::invalid_type(format!(
                "The labels of the model file have the dtype {dtype}, which cannot be \
                 loaded as {}.",
                T::DTYPE
            )));
        }
        data.iter()
            .map(|v| {
                let value = match v {
                    Json::String(s) if kind == LabelKind::Float => {
                        non_finite(s).map(ParamValue::Float)
                    }
                    other => param_value(other).ok(),
                };
                value.as_ref().and_then(T::from_param).ok_or_else(|| {
                    Error::invalid_type(format!(
                        "A label of the model file cannot be loaded as {}.",
                        T::DTYPE
                    ))
                })
            })
            .collect()
    }
}

/// A fitted attribute to write in a model file.
#[derive(Debug, Clone, PartialEq)]
pub enum Attribute {
    /// Python `None`.
    None,
    /// A Python `int`.
    Int(i64),
    /// A Python `float`.
    Float(f64),
    /// A Python `str`.
    Str(String),
    /// A float array.
    Floats(ArrayD<f64>, FloatDtype),
    /// An integer array, with its NumPy dtype such as `"int64"`.
    Ints(ArrayD<i64>, &'static str),
    /// A one-dimensional array of labels, with their NumPy dtype.
    Labels(Vec<ParamValue>, &'static str),
}

impl Attribute {
    /// A `float64` array.
    pub fn floats(values: ArrayD<f64>) -> Self {
        Self::Floats(values, FloatDtype::Float64)
    }

    /// The labels `values` of type `T`, as `classes_`.
    pub fn labels<T: Label>(values: &[T]) -> Self {
        Self::Labels(values.iter().map(Label::to_param).collect(), T::DTYPE)
    }

    fn to_json(&self, name: &str) -> Result<Json> {
        let float = |v: f64| match non_finite_text(v) {
            Some(text) => Json::String(text.to_owned()),
            None => Json::Number(crate::pyfmt::format_float(v)),
        };
        let array = |shape: &[usize], dtype: &str, data: Vec<Json>| {
            Json::Object(vec![
                (
                    "shape".to_owned(),
                    Json::Array(shape.iter().map(|d| Json::Number(d.to_string())).collect()),
                ),
                ("dtype".to_owned(), Json::String(dtype.to_owned())),
                ("data".to_owned(), Json::Array(data)),
            ])
        };
        Ok(match self {
            Self::None => Json::Null,
            Self::Int(v) => Json::Number(v.to_string()),
            Self::Float(v) => float(*v),
            Self::Str(s) => Json::String(s.clone()),
            Self::Floats(values, dtype) => {
                let dtype = match dtype {
                    FloatDtype::Float64 => "float64",
                    FloatDtype::Float32 => "float32",
                };
                array(
                    values.shape(),
                    dtype,
                    values.iter().map(|v| float(*v)).collect(),
                )
            }
            Self::Ints(values, dtype) => array(
                values.shape(),
                dtype,
                values.iter().map(|v| Json::Number(v.to_string())).collect(),
            ),
            Self::Labels(values, dtype) => {
                let data = values
                    .iter()
                    .map(|v| match v {
                        ParamValue::Bool(b) => Ok(Json::Bool(*b)),
                        ParamValue::Int(i) => Ok(Json::Number(i.to_string())),
                        ParamValue::Float(f) => Ok(float(*f)),
                        ParamValue::Str(s) => Ok(Json::String(s.clone())),
                        other => Err(Error::invalid_type(format!(
                            "Cannot export {name}: the label {other} is not supported."
                        ))),
                    })
                    .collect::<Result<_>>()?;
                array(&[values.len()], dtype, data)
            }
        })
    }
}

fn non_finite_text(value: f64) -> Option<&'static str> {
    if value.is_nan() {
        Some("nan")
    } else if value == f64::INFINITY {
        Some("inf")
    } else if value == f64::NEG_INFINITY {
        Some("-inf")
    } else {
        None
    }
}

/// A parameter value as the exporter writes it.
fn param_json(name: &str, value: &ParamValue) -> Result<Json> {
    let items = |items: &[ParamValue]| -> Result<Json> {
        items
            .iter()
            .map(|item| param_json(name, item))
            .collect::<Result<_>>()
            .map(Json::Array)
    };
    let tagged = |kind: &str, inner: Json| Json::Object(vec![(kind.to_owned(), inner)]);
    Ok(match value {
        ParamValue::None => Json::Null,
        ParamValue::Bool(b) => Json::Bool(*b),
        ParamValue::Int(i) => Json::Number(i.to_string()),
        ParamValue::Float(f) => match non_finite_text(*f) {
            Some(text) => tagged("float", Json::String(text.to_owned())),
            None => Json::Number(crate::pyfmt::format_float(*f)),
        },
        ParamValue::Str(s) => Json::String(s.clone()),
        ParamValue::Tuple(values) => tagged("tuple", items(values)?),
        ParamValue::List(values) => tagged("list", items(values)?),
        ParamValue::Dict(pairs) => tagged(
            "dict",
            Json::Array(
                pairs
                    .iter()
                    .map(|(k, v)| {
                        Ok(Json::Array(vec![
                            param_json(name, k)?,
                            param_json(name, v)?,
                        ]))
                    })
                    .collect::<Result<_>>()?,
            ),
        ),
        ParamValue::Estimator(estimator) => match estimator.model_file() {
            Some(file) => tagged("model", file?.document()),
            None => return Err(unsupported_value(name, estimator.estimator_name())),
        },
        ParamValue::RandomState(_) => return Err(unsupported_value(name, "RandomState")),
        ParamValue::Slice(..) => return Err(unsupported_value(name, "slice")),
    })
}

fn unsupported_value(name: &str, type_name: &str) -> Error {
    Error::invalid_type(format!(
        "Cannot export the parameter '{name}': values of type {type_name} are not supported."
    ))
}

/// Whether a parameter value holds an estimator, at any depth.
fn holds_estimator(value: &ParamValue) -> bool {
    match value {
        ParamValue::Estimator(_) => true,
        ParamValue::Tuple(items) | ParamValue::List(items) => items.iter().any(holds_estimator),
        ParamValue::Dict(pairs) => pairs
            .iter()
            .any(|(k, v)| holds_estimator(k) || holds_estimator(v)),
        _ => false,
    }
}

/// A step of a fitted `Pipeline`, for [`ModelFile::of_pipeline`].
pub enum StepRef<'a> {
    /// A fitted estimator.
    Estimator(&'a dyn Estimator),
    /// The string `"passthrough"`.
    Passthrough,
    /// `None`.
    None,
    /// Another value, which cannot be written unless it is a plain value.
    Other(&'a ParamValue),
}

impl ModelFile {
    /// The model file of a fitted `Pipeline`: as
    /// [`ModelFile::of_estimator`], with the parameter `steps_name` written
    /// from the fitted `steps`, since `get_params` copies them unfitted.
    pub fn of_pipeline(
        estimator: &dyn Estimator,
        steps_name: &str,
        steps: &[(String, StepRef<'_>)],
    ) -> Result<Self> {
        let mut file = Self::of_estimator_except(estimator, &[steps_name])?;
        let items = steps
            .iter()
            .map(|(name, step)| {
                let step = match step {
                    StepRef::Estimator(estimator) => match estimator.model_file() {
                        Some(model) => Json::Object(vec![("model".to_owned(), model?.document())]),
                        None => {
                            return Err(unsupported_value(steps_name, estimator.estimator_name()));
                        }
                    },
                    StepRef::Passthrough => Json::String("passthrough".to_owned()),
                    StepRef::None => Json::Null,
                    StepRef::Other(value) => param_json(steps_name, value)?,
                };
                Ok(Json::Object(vec![(
                    "tuple".to_owned(),
                    Json::Array(vec![Json::String(name.clone()), step]),
                )]))
            })
            .collect::<Result<_>>()?;
        file.nested.push((
            steps_name.to_owned(),
            Json::Object(vec![("list".to_owned(), Json::Array(items))]),
        ));
        Ok(file)
    }

    /// The model file of a fitted estimator: its name, its parameters as
    /// `get_params(deep=False)` and the fitted `attributes`, for the
    /// [`Estimator::model_file`] implementations. Parameters that hold
    /// estimators hold their model files.
    pub fn of_estimator(
        estimator: &dyn Estimator,
        attributes: Vec<(&str, Attribute)>,
    ) -> Result<Self> {
        let mut file = Self::of_estimator_except(estimator, &[])?;
        file.attributes = attributes
            .into_iter()
            .map(|(name, value)| Ok((name.to_owned(), value.to_json(name)?)))
            .collect::<Result<_>>()?;
        Ok(file)
    }

    /// The file without attributes, with placeholders for the parameters
    /// `skipped`, which the caller writes.
    fn of_estimator_except(estimator: &dyn Estimator, skipped: &[&str]) -> Result<Self> {
        let mut params = Vec::new();
        let mut nested = Vec::new();
        for (name, value) in estimator.get_params(false) {
            if skipped.contains(&name.as_str()) {
                params.push((name, ParamValue::None));
            } else if holds_estimator(&value) {
                nested.push((name.clone(), param_json(&name, &value)?));
                params.push((name, ParamValue::None));
            } else {
                // Checks that the value can be written.
                param_json(&name, &value)?;
                params.push((name, value));
            }
        }
        Ok(Self {
            estimator: estimator.estimator_name().to_owned(),
            sklearn_version: SKLEARN_REFERENCE_VERSION.to_owned(),
            params,
            nested,
            attributes: Vec::new(),
        })
    }

    fn document(&self) -> Json {
        let params = self
            .params
            .iter()
            .map(|(name, value)| {
                let value = match self.nested.iter().find(|(n, _)| n == name) {
                    Some((_, json)) => json.clone(),
                    None => param_json(name, value).expect("checked when the file was made"),
                };
                (name.clone(), value)
            })
            .collect();
        Json::Object(vec![
            ("format".to_owned(), Json::String(FORMAT.to_owned())),
            (
                "format_version".to_owned(),
                Json::Number(FORMAT_VERSION.to_string()),
            ),
            ("estimator".to_owned(), Json::String(self.estimator.clone())),
            (
                "sklearn_version".to_owned(),
                Json::String(self.sklearn_version.clone()),
            ),
            ("params".to_owned(), Json::Object(params)),
            (
                "attributes".to_owned(),
                Json::Object(self.attributes.clone()),
            ),
        ])
    }

    /// The JSON text of the file, as the exporter writes it.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.document().write(&mut out);
        out
    }

    /// Writes the file to `path`, with a final newline as the exporter.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let mut text = self.to_json();
        text.push('\n');
        std::fs::write(path, text)
            .map_err(|e| Error::runtime(format!("Cannot write {}: {e}", path.display())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(params: &str, attributes: &str) -> String {
        format!(
            r#"{{"format": "ferrikit-sklearn-model", "format_version": 1,
                "estimator": "Thing", "sklearn_version": "1.9.1",
                "params": {params}, "attributes": {attributes}}}"#
        )
    }

    #[test]
    fn parses_every_parameter_kind() {
        let file = ModelFile::from_json(&document(
            r#"{"a": null, "b": true, "c": 3, "d": 1.0, "e": "x",
                "f": {"float": "inf"}, "g": {"tuple": [1, 2]},
                "h": {"list": []}, "i": {"dict": [[0, 1.5], ["k", null]]}}"#,
            "{}",
        ))
        .unwrap();
        let values: Vec<ParamValue> = file.params().iter().map(|(_, v)| v.clone()).collect();
        assert_eq!(
            values,
            vec![
                ParamValue::None,
                ParamValue::Bool(true),
                ParamValue::Int(3),
                ParamValue::Float(1.0),
                ParamValue::Str("x".into()),
                ParamValue::Float(f64::INFINITY),
                ParamValue::Tuple(vec![ParamValue::Int(1), ParamValue::Int(2)]),
                ParamValue::List(vec![]),
                ParamValue::Dict(vec![
                    (ParamValue::Int(0), ParamValue::Float(1.5)),
                    (ParamValue::Str("k".into()), ParamValue::None),
                ]),
            ]
        );
    }

    #[test]
    fn rejects_malformed_documents() {
        let cases = [
            ("not json".to_owned(), "not valid JSON"),
            ("[]".to_owned(), "must be a JSON object"),
            (
                document("{}", "{}").replace("ferrikit-sklearn-model", "other"),
                "`format` must be",
            ),
            (
                document("{}", "{}").replace("\"format_version\": 1", "\"format_version\": 2"),
                "format version 2 is not supported",
            ),
            (
                document(r#"{"a": {"float": "big"}}"#, "{}"),
                "unknown float",
            ),
            (document(r#"{"a": [1]}"#, "{}"), "unknown parameter value"),
            (document("{}", "[]"), "`attributes` must be"),
            (
                document("{}", "{}").replacen("{", r#"{"extra": 1, "#, 1),
                "unknown key `extra`",
            ),
        ];
        for (text, message) in cases {
            let error = ModelFile::from_json(&text).unwrap_err().to_string();
            assert!(error.starts_with("Invalid model file: "), "{error}");
            assert!(
                error.contains(message),
                "{error} does not contain {message}"
            );
        }
    }

    #[test]
    fn reads_arrays_and_labels() {
        let file = ModelFile::from_json(&document(
            "{}",
            r#"{"w": {"shape": [2, 1], "dtype": "float32", "data": [0.5, "-inf"]},
                "c": {"shape": [2], "dtype": "int64", "data": [-1, 4]},
                "s": {"shape": [1], "dtype": "str", "data": ["a"]},
                "bad": {"shape": [3], "dtype": "float64", "data": [1.0]},
                "n": null, "k": 7, "t": "svd"}"#,
        ))
        .unwrap();
        let (w, dtype) = file.float_array("w").unwrap();
        assert_eq!(dtype, FloatDtype::Float32);
        assert_eq!(w.shape(), &[2, 1]);
        assert_eq!(w[[1, 0]], f64::NEG_INFINITY);
        assert_eq!(file.labels::<i64>("c").unwrap(), vec![-1, 4]);
        assert_eq!(file.labels::<String>("s").unwrap(), vec!["a".to_owned()]);
        assert!(file.labels::<String>("c").is_err());
        assert!(file.labels::<u8>("c").is_err());
        assert!(file.float_array("c").is_err());
        assert!(file.float_array("bad").is_err());
        assert!(file.is_none("n").unwrap());
        assert_eq!(file.usize("k").unwrap(), 7);
        assert!(file.usize("w").is_err());
        assert!(file.float_array("missing").is_err());
        assert_eq!(file.numeric("k").unwrap().shape(), &[] as &[usize]);
        assert_eq!(file.numeric("c").unwrap().as_slice().unwrap(), &[-1.0, 4.0]);
        assert!(file.numeric("s").is_err());
        assert_eq!(file.string("t").unwrap(), "svd");
        assert!(file.string("k").is_err());
        assert!(file.has("t"));
        assert!(!file.has("missing"));
    }

    #[test]
    fn expect_checks_the_estimator_and_its_attributes() {
        let file = ModelFile::from_json(&document("{}", r#"{"a_": 1}"#)).unwrap();
        assert!(file.expect("Thing", &["a_"], &[]).is_ok());
        assert!(file.expect("Thing", &[], &["a_", "b_"]).is_ok());
        let error = file.expect("Other", &["a_"], &[]).unwrap_err().to_string();
        assert!(error.contains("it holds a Thing, not an Other"), "{error}");
        let error = file.expect("Thing", &[], &[]).unwrap_err().to_string();
        assert!(error.contains("no supported attribute `a_`"), "{error}");
        let error = file
            .expect("Thing", &["a_", "b_"], &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains("`b_` is missing"), "{error}");
    }

    #[test]
    fn reads_the_steps_of_a_pipeline() {
        let inner = document("{}", r#"{"a_": 1}"#);
        let text = document(
            &format!(
                r#"{{"steps": {{"list": [
                    {{"tuple": ["scale", {{"model": {inner}}}]}},
                    {{"tuple": ["skip", "passthrough"]}},
                    {{"tuple": ["none", null]}}]}},
                   "verbose": false}}"#
            ),
            "{}",
        );
        let file = ModelFile::from_json(&text).unwrap();
        let steps = file.steps("steps").unwrap();
        let names: Vec<&str> = steps.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["scale", "skip", "none"]);
        match &steps[0].1 {
            StepFile::Model(model) => {
                assert_eq!(model.estimator(), "Thing");
                assert_eq!(model.usize("a_").unwrap(), 1);
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(steps[1].1, StepFile::Passthrough));
        assert!(matches!(steps[2].1, StepFile::None));
        let error = file.steps("verbose").unwrap_err().to_string();
        assert!(error.contains("`verbose` holds no model file"), "{error}");
        assert!(file.steps("missing").is_err());
    }

    #[test]
    fn model_files_in_parameters_belong_to_steps() {
        let inner = document("{}", "{}");
        let text = document(&format!(r#"{{"steps": {{"model": {inner}}}}}"#), "{}");
        let file = ModelFile::from_json(&text).unwrap();
        let error = file.steps("steps").unwrap_err().to_string();
        assert!(
            error.contains("must be a list of (name, step) pairs"),
            "{error}"
        );
        let text = document(
            r#"{"steps": {"list": [{"tuple": ["a", "other"]}, {"tuple": ["b", {"model": 1}]}]}}"#,
            "{}",
        );
        let file = ModelFile::from_json(&text).unwrap();
        let error = file.steps("steps").unwrap_err().to_string();
        assert!(error.contains("`a` must be a model file"), "{error}");
    }

    #[test]
    fn warns_about_another_sklearn_version() {
        let text = document("{}", "{}");
        let (result, warnings) = crate::capture_warnings(|| {
            ModelFile::from_json(&text)
                .unwrap()
                .expect("Thing", &[], &[])
        });
        assert!(result.is_ok());
        assert!(warnings.is_empty());
        let text = text.replace("1.9.1", "1.8.0");
        let (result, warnings) = crate::capture_warnings(|| {
            ModelFile::from_json(&text)
                .unwrap()
                .expect("Thing", &[], &[])
        });
        assert!(result.is_ok());
        assert_eq!(
            warnings.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "The Thing was fitted with scikit-learn 1.8.0; ferrikit is verified against \
                 scikit-learn 1.9.1. Its predictions may differ."
                    .to_owned()
            ]
        );
    }
}
