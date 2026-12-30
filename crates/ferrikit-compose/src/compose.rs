//! `sklearn.compose`: [`ColumnTransformer`] and
//! [`make_column_transformer`].
//!
//! A column transformer applies a transformer to each selection of columns
//! and stacks the results side by side. Its transformers are held as
//! `Box<dyn Estimator>` and called through
//! [`ferrikit_core::dynamic::DynEstimator`]. Parameters, errors and outputs
//! are those of scikit-learn 1.9.1 for dense arrays, with these
//! differences:
//!
//! - Columns are selected by position: an integer, a list of integers, a
//!   slice or a boolean mask. Column names and callables need a dataframe,
//!   which ferrikit does not take, and return [`Error::Unsupported`], as
//!   does `make_column_selector`.
//! - The output is always dense: `sparse_threshold` is checked and has no
//!   effect, and `sparse_output_` is `false`. `n_jobs` has no effect.
//! - `verbose=True`, whose messages report elapsed times, callables as
//!   `verbose_feature_names_out`, `set_output` and metadata routing are not
//!   supported.
//! - Types are checked when a parameter is set, as for every ferrikit
//!   estimator, where scikit-learn checks them in `fit`.

use std::ops::Range;

use ferrikit_core::dynamic::{DynEstimator, FeatureArray, Features, FitParams, Method, Target};
use ferrikit_core::validation::{check_feature_names_in, check_is_fitted, check_n_features};
use ferrikit_core::{
    Error, Estimator, Fit, Float, Param, ParamValue, Result, Tags, Transform, pyfmt,
};
use ndarray::{Array2, ArrayView2, Axis};

use crate::pipeline::name_estimators;

const NAME: &str = "ColumnTransformer";
const PARAMS: [&str; 7] = [
    "n_jobs",
    "remainder",
    "sparse_threshold",
    "transformer_weights",
    "transformers",
    "verbose",
    "verbose_feature_names_out",
];
const BOOL: &str = "an instance of 'bool' or an instance of 'numpy.bool'";

/// The columns a transformer takes, by position.
#[derive(Debug, Clone, PartialEq)]
pub enum Columns {
    /// One column given as a scalar, which scikit-learn passes as a
    /// one-dimensional array: estimators reject it.
    Index(i64),
    /// Positions, negative ones counting from the end.
    Indices(Vec<i64>),
    /// `slice(start, stop, step)`.
    Slice(Option<i64>, Option<i64>, Option<i64>),
    /// A boolean mask over the columns.
    Mask(Vec<bool>),
}

impl Columns {
    fn to_param(&self) -> ParamValue {
        match self {
            Self::Index(i) => ParamValue::Int(*i),
            Self::Indices(items) => {
                ParamValue::List(items.iter().map(|i| ParamValue::Int(*i)).collect())
            }
            Self::Slice(start, stop, step) => ParamValue::Slice(*start, *stop, *step),
            Self::Mask(items) => {
                ParamValue::List(items.iter().map(|b| ParamValue::Bool(*b)).collect())
            }
        }
    }

    fn from_param(value: &ParamValue) -> Result<Self> {
        let unsupported = || {
            Error::unsupported(format!(
                "ColumnTransformer columns {value}: ferrikit selects columns by position, a \
                 slice or a boolean mask"
            ))
        };
        match value {
            ParamValue::Int(i) => Ok(Self::Index(*i)),
            ParamValue::Slice(start, stop, step) => Ok(Self::Slice(*start, *stop, *step)),
            ParamValue::List(items) | ParamValue::Tuple(items) => {
                if items.iter().all(|v| matches!(v, ParamValue::Bool(_))) && !items.is_empty() {
                    Ok(Self::Mask(
                        items
                            .iter()
                            .map(|v| matches!(v, ParamValue::Bool(true)))
                            .collect(),
                    ))
                } else {
                    items
                        .iter()
                        .map(|v| match v {
                            ParamValue::Int(i) => Ok(*i),
                            _ => Err(unsupported()),
                        })
                        .collect::<Result<Vec<i64>>>()
                        .map(Self::Indices)
                }
            }
            _ => Err(unsupported()),
        }
    }

    /// `_is_empty_column_selection`.
    fn is_empty(&self) -> bool {
        match self {
            Self::Index(_) | Self::Slice(..) => false,
            Self::Indices(items) => items.is_empty(),
            Self::Mask(items) => !items.iter().any(|b| *b),
        }
    }

    /// `_get_column_indices`: the positions selected among `n` columns.
    fn indices(&self, n: usize) -> Result<Vec<usize>> {
        let n_i = n as i64;
        let out_of_range = || {
            Error::invalid_input(format!(
                "all features must be in [0, {}] or [-{n}, 0]",
                n_i - 1
            ))
        };
        let position = |i: i64| -> Result<usize> {
            let p = if i < 0 { i + n_i } else { i };
            if (0..n_i).contains(&p) {
                Ok(p as usize)
            } else {
                Err(out_of_range())
            }
        };
        match self {
            Self::Index(i) => Ok(vec![position(*i)?]),
            Self::Indices(items) => items.iter().map(|i| position(*i)).collect(),
            Self::Mask(items) => {
                if items.len() != n {
                    return Err(out_of_range());
                }
                Ok((0..n).filter(|&i| items[i]).collect())
            }
            Self::Slice(start, stop, step) => {
                let step = step.unwrap_or(1);
                if step == 0 {
                    return Err(Error::invalid_input("slice step cannot be zero"));
                }
                // slice.indices(n) of Python.
                let clamp = |v: Option<i64>, default: i64, low: i64, high: i64| match v {
                    None => default,
                    Some(v) if v < 0 => (v + n_i).max(low),
                    Some(v) => v.min(high),
                };
                let (start, stop) = if step > 0 {
                    (clamp(*start, 0, 0, n_i), clamp(*stop, n_i, 0, n_i))
                } else {
                    (
                        clamp(*start, n_i - 1, -1, n_i - 1),
                        clamp(*stop, -1, -1, n_i - 1),
                    )
                };
                let mut out = Vec::new();
                let mut i = start;
                while (step > 0 && i < stop) || (step < 0 && i > stop) {
                    out.push(i as usize);
                    i += step;
                }
                Ok(out)
            }
        }
    }
}

/// What a selection of columns goes through.
#[derive(Debug)]
pub enum Transformer {
    /// An estimator with `fit` and `transform`.
    Estimator(Box<dyn Estimator>),
    /// `"drop"`: the columns are left out.
    Drop,
    /// `"passthrough"`: the columns are kept as they are.
    Passthrough,
}

impl Transformer {
    /// A transformer holding `estimator`.
    pub fn estimator(estimator: impl Estimator) -> Self {
        Self::Estimator(Box::new(estimator))
    }

    fn to_param(&self) -> ParamValue {
        match self {
            Self::Estimator(estimator) => ParamValue::Estimator(estimator.clone_unfitted()),
            Self::Drop => ParamValue::Str("drop".to_owned()),
            Self::Passthrough => ParamValue::Str("passthrough".to_owned()),
        }
    }

    fn clone_unfitted(&self) -> Self {
        match self {
            Self::Estimator(estimator) => Self::Estimator(estimator.clone_unfitted()),
            Self::Drop => Self::Drop,
            Self::Passthrough => Self::Passthrough,
        }
    }

    fn clone_fitted(&self) -> Option<Self> {
        Some(match self {
            Self::Estimator(estimator) => Self::Estimator(estimator.clone_fitted()?),
            Self::Drop => Self::Drop,
            Self::Passthrough => Self::Passthrough,
        })
    }

    /// The estimator, for an [`Transformer::Estimator`].
    pub fn as_estimator(&self) -> Option<&dyn Estimator> {
        match self {
            Self::Estimator(estimator) => Some(estimator.as_ref()),
            _ => None,
        }
    }

    fn from_transformer_param(value: ParamValue) -> Result<Self> {
        match value {
            ParamValue::Estimator(estimator) => Ok(Self::Estimator(estimator)),
            ParamValue::Str(s) if s == "drop" => Ok(Self::Drop),
            ParamValue::Str(s) if s == "passthrough" => Ok(Self::Passthrough),
            other => Err(Error::invalid_type(format!(
                "All estimators should implement fit and transform, or can be 'drop' or \
                 'passthrough' specifiers. '{}' (type <class '{}'>) doesn't.",
                match &other {
                    ParamValue::Str(s) => s.clone(),
                    v => v.to_string(),
                },
                other.python_type_name()
            ))),
        }
    }

    fn from_remainder_param(value: ParamValue) -> Result<Self> {
        match value {
            ParamValue::Estimator(estimator) => Ok(Self::Estimator(estimator)),
            ParamValue::Str(s) if s == "drop" => Ok(Self::Drop),
            ParamValue::Str(s) if s == "passthrough" => Ok(Self::Passthrough),
            other => Err(other.type_error(
                NAME,
                "remainder",
                // scikit-learn prints a set, whose order varies; ferrikit
                // sorts it.
                "a str among {'drop', 'passthrough'}, an object implementing 'fit' and \
                 'transform' or an object implementing 'fit_transform' and 'transform'",
            )),
        }
    }
}

/// The `verbose_feature_names_out` parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeatureNamesOut {
    /// `True`: names are prefixed with `<transformer>__`.
    Prefixed,
    /// `False`: names are kept, and must be unique.
    Plain,
    /// A format string with the fields `{transformer_name}` and
    /// `{feature_name}`.
    Format(String),
}

/// A fitted transformer of `transformers_`.
#[derive(Debug)]
struct FittedEntry {
    name: String,
    transformer: Transformer,
    columns: Columns,
    indices: Vec<usize>,
}

#[derive(Debug)]
struct Fitted {
    n_features_in: usize,
    entries: Vec<FittedEntry>,
    /// `output_indices_`, unset when nothing was transformed.
    output_indices: Option<Vec<(String, Range<usize>)>>,
}

/// Applies transformers to selections of columns and stacks their
/// outputs, as `sklearn.compose.ColumnTransformer`. See the [module
/// documentation](self).
#[derive(Debug)]
pub struct ColumnTransformer {
    transformers: Vec<(String, Transformer, Columns)>,
    remainder: Transformer,
    sparse_threshold: ParamValue,
    n_jobs: Option<i64>,
    transformer_weights: Option<Vec<(String, f64)>>,
    verbose: bool,
    verbose_feature_names_out: FeatureNamesOut,
    fitted: Option<Fitted>,
}

impl Clone for ColumnTransformer {
    /// A copy without fitted state, as `sklearn.base.clone`.
    fn clone(&self) -> Self {
        Self {
            transformers: self
                .transformers
                .iter()
                .map(|(n, t, c)| (n.clone(), t.clone_unfitted(), c.clone()))
                .collect(),
            remainder: self.remainder.clone_unfitted(),
            sparse_threshold: self.sparse_threshold.clone(),
            n_jobs: self.n_jobs,
            transformer_weights: self.transformer_weights.clone(),
            verbose: self.verbose,
            verbose_feature_names_out: self.verbose_feature_names_out.clone(),
            fitted: None,
        }
    }
}

/// `make_column_transformer(*transformers)`: a [`ColumnTransformer`] whose
/// transformers are named after the lowercase class names of their
/// estimators, numbered when several share a name.
pub fn make_column_transformer(transformers: Vec<(Transformer, Columns)>) -> ColumnTransformer {
    let names: Vec<String> = transformers
        .iter()
        .map(|(t, _)| match t {
            Transformer::Estimator(e) => e.estimator_name().to_lowercase(),
            Transformer::Drop => "drop".to_owned(),
            Transformer::Passthrough => "passthrough".to_owned(),
        })
        .collect();
    ColumnTransformer::new(
        name_estimators(names)
            .into_iter()
            .zip(transformers)
            .map(|(name, (t, c))| (name, t, c))
            .collect(),
    )
}

/// `(n_samples, 0)` features, as `np.zeros((n_samples, 0))`.
fn empty(n_samples: usize) -> FeatureArray {
    FeatureArray::F64(Array2::zeros((n_samples, 0)))
}

fn select(x: Features<'_>, indices: &[usize]) -> FeatureArray {
    match x {
        Features::F64(x) => FeatureArray::F64(x.select(Axis(1), indices)),
        Features::F32(x) => FeatureArray::F32(x.select(Axis(1), indices)),
    }
}

/// `res * weight`, in the type of the output.
fn weighted(x: FeatureArray, weight: Option<f64>) -> FeatureArray {
    match (x, weight) {
        (x, None) => x,
        (FeatureArray::F64(x), Some(w)) => FeatureArray::F64(x * w),
        (FeatureArray::F32(x), Some(w)) => FeatureArray::F32(x * (w as f32)),
    }
}

/// `np.hstack`: `float32` when every part is, `float64` otherwise.
fn hstack(parts: Vec<FeatureArray>) -> FeatureArray {
    let all_f32 = parts.iter().all(|p| matches!(p, FeatureArray::F32(_)));
    if all_f32 {
        let views: Vec<ArrayView2<'_, f32>> = parts
            .iter()
            .map(|p| match p {
                FeatureArray::F32(x) => x.view(),
                FeatureArray::F64(_) => unreachable!("all float32"),
            })
            .collect();
        FeatureArray::F32(ndarray::concatenate(Axis(1), &views).expect("same number of rows"))
    } else {
        let owned: Vec<Array2<f64>> = parts.into_iter().map(FeatureArray::into_float).collect();
        let views: Vec<ArrayView2<'_, f64>> = owned.iter().map(|a| a.view()).collect();
        FeatureArray::F64(ndarray::concatenate(Axis(1), &views).expect("same number of rows"))
    }
}

fn n_rows(x: &FeatureArray) -> usize {
    match x {
        FeatureArray::F64(x) => x.nrows(),
        FeatureArray::F32(x) => x.nrows(),
    }
}

fn n_cols(x: &FeatureArray) -> usize {
    match x {
        FeatureArray::F64(x) => x.ncols(),
        FeatureArray::F32(x) => x.ncols(),
    }
}

const ERR_1D_COLUMN: &str = "1D data passed to a transformer that expects 2D data. Try to \
                             specify the column selection as a list of one item instead of a \
                             scalar.";

impl ColumnTransformer {
    /// A column transformer with the default parameters: the columns left
    /// out of `transformers` are dropped.
    pub fn new(transformers: Vec<(String, Transformer, Columns)>) -> Self {
        Self {
            transformers,
            remainder: Transformer::Drop,
            sparse_threshold: ParamValue::Float(0.3),
            n_jobs: None,
            transformer_weights: None,
            verbose: false,
            verbose_feature_names_out: FeatureNamesOut::Prefixed,
            fitted: None,
        }
    }

    /// Sets `remainder`.
    pub fn remainder(mut self, remainder: Transformer) -> Self {
        self.remainder = remainder;
        self
    }

    /// Sets `transformer_weights`, the factor of the output of each named
    /// transformer.
    pub fn transformer_weights(mut self, weights: Option<Vec<(String, f64)>>) -> Self {
        self.transformer_weights = weights;
        self
    }

    /// Sets `verbose_feature_names_out`.
    pub fn verbose_feature_names_out(mut self, names: FeatureNamesOut) -> Self {
        self.verbose_feature_names_out = names;
        self
    }

    /// The transformers as given, `transformers`.
    pub fn transformers(&self) -> &[(String, Transformer, Columns)] {
        &self.transformers
    }

    fn fitted(&self) -> Result<&Fitted> {
        self.fitted.as_ref().ok_or_else(|| Error::not_fitted(NAME))
    }

    /// Number of features seen during `fit`, as `n_features_in_`.
    pub fn n_features_in(&self) -> Result<usize> {
        Ok(self.fitted()?.n_features_in)
    }

    /// The fitted transformers, as `transformers_`: one entry per
    /// transformer, with the remainder last when columns remain. Entries
    /// without columns keep their unfitted transformer.
    pub fn transformers_(&self) -> Result<Vec<(&str, &Transformer, &Columns)>> {
        Ok(self
            .fitted()?
            .entries
            .iter()
            .map(|e| (e.name.as_str(), &e.transformer, &e.columns))
            .collect())
    }

    /// The fitted transformer named `name`, as `named_transformers_[name]`.
    pub fn named_transformer(&self, name: &str) -> Result<&Transformer> {
        self.fitted()?
            .entries
            .iter()
            .find(|e| e.name == name)
            .map(|e| &e.transformer)
            .ok_or_else(|| Error::key(format!("'{name}' is not a valid transformer name")))
    }

    /// The columns of the output that each transformer produced, as
    /// `output_indices_`. Unset, as in scikit-learn, when nothing was
    /// transformed.
    pub fn output_indices(&self) -> Result<&[(String, Range<usize>)]> {
        self.fitted()?.output_indices.as_deref().ok_or_else(|| {
            Error::attribute("'ColumnTransformer' object has no attribute 'output_indices_'")
        })
    }

    /// `sparse_output_`: always `false`, ferrikit stacks dense arrays.
    pub fn sparse_output(&self) -> Result<bool> {
        self.fitted().map(|_| false)
    }

    fn validate_params(&self) -> Result<()> {
        let threshold = match self.sparse_threshold {
            ParamValue::Int(v) => v as f64,
            ParamValue::Float(v) => v,
            _ => f64::NAN,
        };
        if !(0.0..=1.0).contains(&threshold) {
            return Err(self.sparse_threshold.type_error(
                NAME,
                "sparse_threshold",
                "a float in the range [0.0, 1.0]",
            ));
        }
        if self.verbose {
            return Err(Error::unsupported(
                "verbose=True in ColumnTransformer, whose messages report elapsed times",
            ));
        }
        Ok(())
    }

    /// `_validate_transformers`.
    fn validate_transformers(&self) -> Result<()> {
        if self.transformers.is_empty() {
            return Ok(());
        }
        let names: Vec<&str> = self
            .transformers
            .iter()
            .map(|(n, _, _)| n.as_str())
            .collect();
        let quoted = |names: &[&str]| {
            names
                .iter()
                .map(|n| pyfmt::format_str(n))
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
        for (_, transformer, _) in &self.transformers {
            if let Transformer::Estimator(estimator) = transformer {
                Self::check_transformer(estimator.as_ref())?;
            }
        }
        Ok(())
    }

    fn check_transformer(estimator: &dyn Estimator) -> Result<()> {
        let transforms = estimator
            .as_dyn()
            .is_some_and(|d| d.has_method(Method::Transform));
        if !transforms {
            return Err(Error::invalid_type(format!(
                "All estimators should implement fit and transform, or can be 'drop' or \
                 'passthrough' specifiers. '{}' (type {}) doesn't.",
                estimator.repr(),
                estimator.python_type()
            )));
        }
        Ok(())
    }

    fn weight(&self, name: &str) -> Option<f64> {
        self.transformer_weights
            .as_ref()
            .and_then(|w| w.iter().find(|(n, _)| n == name).map(|(_, v)| *v))
    }

    /// `fit_transform(X, y)`: fits a copy of each transformer on its
    /// columns and stacks the outputs.
    fn fit_transform_dyn(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
    ) -> Result<FeatureArray> {
        self.fitted = None;
        self.validate_params()?;
        let (n_samples, n_features) = match x {
            Features::F64(x) => x.dim(),
            Features::F32(x) => x.dim(),
        };
        self.validate_transformers()?;
        let mut selections: Vec<Vec<usize>> = Vec::with_capacity(self.transformers.len());
        for (_, _, columns) in &self.transformers {
            selections.push(columns.indices(n_features)?);
        }
        let used: std::collections::BTreeSet<usize> =
            selections.iter().flatten().copied().collect();
        let remaining: Vec<usize> = (0..n_features).filter(|i| !used.contains(i)).collect();
        if let Transformer::Estimator(estimator) = &self.remainder {
            Self::check_transformer(estimator.as_ref())?;
        }
        let all_masks = !self.transformers.is_empty()
            && self
                .transformers
                .iter()
                .all(|(_, _, c)| matches!(c, Columns::Mask(_)));
        let remainder_columns = if all_masks {
            Columns::Mask((0..n_features).map(|i| remaining.contains(&i)).collect())
        } else {
            Columns::Indices(remaining.iter().map(|i| *i as i64).collect())
        };

        let mut entries: Vec<FittedEntry> = Vec::new();
        let mut outputs: Vec<(usize, FeatureArray)> = Vec::new();
        let mut plan: Vec<(String, &Transformer, Columns, Vec<usize>)> = self
            .transformers
            .iter()
            .zip(&selections)
            .map(|((n, t, c), s)| (n.clone(), t, c.clone(), s.clone()))
            .collect();
        if !remaining.is_empty() {
            plan.push((
                "remainder".to_owned(),
                &self.remainder,
                remainder_columns,
                remaining,
            ));
        }
        let mut one_d: Option<String> = None;
        for (name, transformer, columns, indices) in plan {
            let skip = matches!(transformer, Transformer::Drop) || columns.is_empty();
            let fitted = if skip {
                transformer.clone_unfitted()
            } else {
                let selected = select(x.reborrow(), &indices);
                let weight = self.weight(&name);
                let scalar = matches!(columns, Columns::Index(_));
                match transformer {
                    Transformer::Passthrough => {
                        if scalar && one_d.is_none() {
                            one_d = Some(name.clone());
                        }
                        outputs.push((entries.len(), weighted(selected, weight)));
                        Transformer::Passthrough
                    }
                    Transformer::Estimator(estimator) => {
                        if scalar {
                            return Err(Error::invalid_input(ERR_1D_COLUMN));
                        }
                        let mut copy = estimator.clone_unfitted();
                        let dynamic = copy.as_dyn_mut().ok_or_else(|| {
                            Error::unsupported(format!(
                                "{} in a ColumnTransformer: it does not provide the methods \
                                 of ferrikit_core::dynamic",
                                estimator.estimator_name()
                            ))
                        })?;
                        dynamic.dyn_fit(selected.view(), y, &FitParams::default())?;
                        let out = copy
                            .as_dyn()
                            .and_then(|d| d.dyn_transform(selected.view()))
                            .expect("checked transformer")?;
                        outputs.push((entries.len(), weighted(out, weight)));
                        Transformer::Estimator(copy)
                    }
                    Transformer::Drop => unreachable!("skipped"),
                }
            };
            entries.push(FittedEntry {
                name,
                transformer: fitted,
                columns,
                indices,
            });
        }
        if let Some(name) = one_d {
            return Err(Error::invalid_input(format!(
                "The output of the '{name}' transformer should be 2D (numpy array, scipy \
                 sparse array, dataframe)."
            )));
        }
        if outputs.is_empty() {
            self.fitted = Some(Fitted {
                n_features_in: n_features,
                entries,
                output_indices: None,
            });
            return Ok(empty(n_samples));
        }
        let mut output_indices: Vec<(String, Range<usize>)> = Vec::new();
        let mut start = 0;
        for (entry, out) in &outputs {
            let width = n_cols(out);
            output_indices.push((entries[*entry].name.clone(), start..start + width));
            start += width;
        }
        let all_names = self
            .transformers
            .iter()
            .map(|(n, _, _)| n.clone())
            .chain(["remainder".to_owned()]);
        for name in all_names {
            if !output_indices.iter().any(|(n, _)| *n == name) {
                output_indices.push((name, 0..0));
            }
        }
        let stacked = hstack(outputs.into_iter().map(|(_, out)| out).collect());
        debug_assert_eq!(n_rows(&stacked), n_samples);
        self.fitted = Some(Fitted {
            n_features_in: n_features,
            entries,
            output_indices: Some(output_indices),
        });
        Ok(stacked)
    }

    fn transform_dyn(&self, x: Features<'_>) -> Result<FeatureArray> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let (n_samples, n_features) = match x {
            Features::F64(x) => x.dim(),
            Features::F32(x) => x.dim(),
        };
        check_n_features(NAME, fitted.n_features_in, n_features)?;
        let mut outputs = Vec::new();
        for entry in &fitted.entries {
            if matches!(entry.transformer, Transformer::Drop) || entry.columns.is_empty() {
                continue;
            }
            let selected = select(x.reborrow(), &entry.indices);
            let weight = self.weight(&entry.name);
            let out = match &entry.transformer {
                Transformer::Passthrough => selected,
                Transformer::Estimator(estimator) => estimator
                    .as_dyn()
                    .and_then(|d| d.dyn_transform(selected.view()))
                    .expect("fitted transformer")?,
                Transformer::Drop => unreachable!("skipped"),
            };
            outputs.push(weighted(out, weight));
        }
        if outputs.is_empty() {
            return Ok(empty(n_samples));
        }
        Ok(hstack(outputs))
    }

    /// `fit_transform(X, y)`: fits the transformers and returns their
    /// stacked outputs on `x`.
    pub fn fit_transform_with_target<F: Float>(
        &mut self,
        x: ArrayView2<'_, F>,
        y: Option<Target<'_>>,
    ) -> Result<FeatureArray> {
        self.fit_transform_dyn(F::features(x), y)
    }

    /// The output feature names, as `get_feature_names_out(input_features)`.
    pub fn get_feature_names_out(&self, input_features: Option<&[String]>) -> Result<Vec<String>> {
        check_is_fitted(self, None)?;
        let fitted = self.fitted()?;
        let input = check_feature_names_in(fitted.n_features_in, input_features)?;
        let mut per_transformer: Vec<(&str, Vec<String>)> = Vec::new();
        for entry in &fitted.entries {
            if matches!(entry.transformer, Transformer::Drop) || entry.columns.is_empty() {
                continue;
            }
            let names: Vec<String> = entry.indices.iter().map(|i| input[*i].clone()).collect();
            let out = match &entry.transformer {
                Transformer::Passthrough => names,
                Transformer::Estimator(estimator) => estimator
                    .as_dyn()
                    .and_then(|d| d.dyn_get_feature_names_out(Some(&names)))
                    .ok_or_else(|| {
                        Error::attribute(format!(
                            "Transformer {} (type {}) does not provide get_feature_names_out.",
                            entry.name,
                            estimator.estimator_name()
                        ))
                    })??,
                Transformer::Drop => unreachable!("skipped"),
            };
            per_transformer.push((entry.name.as_str(), out));
        }
        let format = match &self.verbose_feature_names_out {
            FeatureNamesOut::Prefixed => Some("{transformer_name}__{feature_name}"),
            FeatureNamesOut::Format(format) => Some(format.as_str()),
            FeatureNamesOut::Plain => None,
        };
        if let Some(format) = format {
            return per_transformer
                .iter()
                .flat_map(|(name, features)| {
                    features.iter().map(move |f| format_name(format, name, f))
                })
                .collect();
        }
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for (_, features) in &per_transformer {
            for feature in features {
                match counts.iter_mut().find(|(n, _)| n == feature) {
                    Some((_, c)) => *c += 1,
                    None => counts.push((feature, 1)),
                }
            }
        }
        // Counter.most_common(6): by count, then in order of first
        // appearance.
        let mut ranked = counts.clone();
        ranked.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        let mut overlap: Vec<&str> = ranked
            .iter()
            .take(6)
            .filter(|(_, c)| *c > 1)
            .map(|(n, _)| *n)
            .collect();
        overlap.sort_unstable();
        if !overlap.is_empty() {
            let quoted: Vec<String> = overlap.iter().map(|n| pyfmt::format_str(n)).collect();
            let names = if overlap.len() == 6 {
                format!("[{}, ...]", quoted[..5].join(", "))
            } else {
                format!("[{}]", quoted.join(", "))
            };
            return Err(Error::invalid_input(format!(
                "Output feature names: {names} are not unique. Please set \
                 verbose_feature_names_out=True to add prefixes to feature names"
            )));
        }
        Ok(per_transformer.into_iter().flat_map(|(_, f)| f).collect())
    }

    fn transformers_param(&self) -> ParamValue {
        ParamValue::List(
            self.transformers
                .iter()
                .map(|(name, t, c)| {
                    ParamValue::Tuple(vec![
                        ParamValue::Str(name.clone()),
                        t.to_param(),
                        c.to_param(),
                    ])
                })
                .collect(),
        )
    }

    fn set_transformers(&mut self, value: ParamValue) -> Result<()> {
        let items = match value {
            ParamValue::List(items) | ParamValue::Tuple(items) => items,
            other => return Err(other.type_error(NAME, "transformers", "an instance of 'list'")),
        };
        let mut transformers = Vec::with_capacity(items.len());
        for item in items {
            let parts = match item {
                ParamValue::Tuple(parts) | ParamValue::List(parts) if parts.len() == 3 => parts,
                other => {
                    return Err(Error::invalid_type(format!(
                        "A transformer must be a (name, transformer, columns) tuple, got {other}"
                    )));
                }
            };
            let mut parts = parts.into_iter();
            let name = match parts.next().expect("three parts") {
                ParamValue::Str(name) => name,
                other => {
                    return Err(Error::invalid_type(format!(
                        "A transformer name must be a str, got {other}"
                    )));
                }
            };
            let transformer =
                Transformer::from_transformer_param(parts.next().expect("three parts"))?;
            let columns = Columns::from_param(&parts.next().expect("three parts"))?;
            transformers.push((name, transformer, columns));
        }
        self.transformers = transformers;
        Ok(())
    }

    fn feature_names_out_param(&self) -> ParamValue {
        match &self.verbose_feature_names_out {
            FeatureNamesOut::Prefixed => ParamValue::Bool(true),
            FeatureNamesOut::Plain => ParamValue::Bool(false),
            FeatureNamesOut::Format(format) => ParamValue::Str(format.clone()),
        }
    }
}

/// `str_format.format(transformer_name=..., feature_name=...)` for the two
/// fields; other replacement fields are not supported.
fn format_name(format: &str, transformer: &str, feature: &str) -> Result<String> {
    let mut out = String::new();
    let mut rest = format;
    while let Some(start) = rest.find(['{', '}']) {
        out.push_str(&rest[..start]);
        let tail = &rest[start..];
        if let Some(after) = tail.strip_prefix("{{") {
            out.push('{');
            rest = after;
        } else if let Some(after) = tail.strip_prefix("}}") {
            out.push('}');
            rest = after;
        } else if let Some(field) = tail.strip_prefix("{transformer_name}") {
            out.push_str(transformer);
            rest = field;
        } else if let Some(field) = tail.strip_prefix("{feature_name}") {
            out.push_str(feature);
            rest = field;
        } else {
            return Err(Error::unsupported(format!(
                "verbose_feature_names_out={}: only the fields {{transformer_name}} and \
                 {{feature_name}} are supported",
                pyfmt::format_str(format)
            )));
        }
    }
    out.push_str(rest);
    Ok(out)
}

impl Estimator for ColumnTransformer {
    fn estimator_name(&self) -> &'static str {
        NAME
    }

    fn python_module(&self) -> Option<&'static str> {
        Some("sklearn.compose._column_transformer")
    }

    fn clone_fitted(&self) -> Option<Box<dyn Estimator>> {
        let fitted = match &self.fitted {
            None => None,
            Some(fitted) => Some(Fitted {
                n_features_in: fitted.n_features_in,
                entries: fitted
                    .entries
                    .iter()
                    .map(|e| {
                        Some(FittedEntry {
                            name: e.name.clone(),
                            transformer: e.transformer.clone_fitted()?,
                            columns: e.columns.clone(),
                            indices: e.indices.clone(),
                        })
                    })
                    .collect::<Option<_>>()?,
                output_indices: fitted.output_indices.clone(),
            }),
        };
        let mut copy = self.clone();
        copy.fitted = fitted;
        Some(Box::new(copy))
    }

    fn as_dyn(&self) -> Option<&dyn DynEstimator> {
        Some(self)
    }

    fn as_dyn_mut(&mut self) -> Option<&mut dyn DynEstimator> {
        Some(self)
    }

    fn params(&self) -> Vec<Param> {
        vec![
            Param::new("n_jobs", self.n_jobs, ParamValue::None),
            Param::new("remainder", self.remainder.to_param(), "drop"),
            Param::new("sparse_threshold", self.sparse_threshold.clone(), 0.3),
            Param::new(
                "transformer_weights",
                self.transformer_weights
                    .as_ref()
                    .map_or(ParamValue::None, |w| {
                        ParamValue::Dict(
                            w.iter()
                                .map(|(n, v)| (ParamValue::Str(n.clone()), ParamValue::Float(*v)))
                                .collect(),
                        )
                    }),
                ParamValue::None,
            ),
            Param::required("transformers", self.transformers_param()),
            Param::new("verbose", self.verbose, false),
            Param::new(
                "verbose_feature_names_out",
                self.feature_names_out_param(),
                true,
            ),
        ]
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name {
            "transformers" => self.set_transformers(value)?,
            "remainder" => self.remainder = Transformer::from_remainder_param(value)?,
            "sparse_threshold" => {
                self.sparse_threshold = match value {
                    ParamValue::Int(_) | ParamValue::Float(_) => value,
                    other => {
                        return Err(other.type_error(
                            NAME,
                            name,
                            "a float in the range [0.0, 1.0]",
                        ));
                    }
                }
            }
            "n_jobs" => {
                self.n_jobs = match value {
                    ParamValue::None => None,
                    ParamValue::Int(n) => Some(n),
                    other => {
                        return Err(other.type_error(NAME, name, "an instance of 'int' or None"));
                    }
                }
            }
            "transformer_weights" => {
                self.transformer_weights = match value {
                    ParamValue::None => None,
                    ParamValue::Dict(items) => Some(
                        items
                            .into_iter()
                            .map(|(k, v)| match (k, v) {
                                (ParamValue::Str(k), ParamValue::Float(v)) => Ok((k, v)),
                                (ParamValue::Str(k), ParamValue::Int(v)) => Ok((k, v as f64)),
                                (k, v) => Err(Error::unsupported(format!(
                                    "ColumnTransformer(transformer_weights={{{k}: {v}}})"
                                ))),
                            })
                            .collect::<Result<_>>()?,
                    ),
                    other => {
                        return Err(other.type_error(NAME, name, "an instance of 'dict' or None"));
                    }
                }
            }
            "verbose" => {
                self.verbose = match value {
                    ParamValue::Bool(b) => b,
                    ParamValue::Int(i) => i != 0,
                    other => {
                        return Err(other.type_error(
                            NAME,
                            name,
                            "an int, an instance of 'bool' or an instance of 'numpy.bool'",
                        ));
                    }
                }
            }
            "verbose_feature_names_out" => {
                self.verbose_feature_names_out = match value {
                    ParamValue::Bool(true) => FeatureNamesOut::Prefixed,
                    ParamValue::Bool(false) => FeatureNamesOut::Plain,
                    ParamValue::Str(format) => FeatureNamesOut::Format(format),
                    other => {
                        return Err(other.type_error(
                            NAME,
                            name,
                            &format!("{BOOL}, an instance of 'str' or a callable"),
                        ));
                    }
                }
            }
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    fn nested_estimator_mut(&mut self, name: &str) -> Option<&mut dyn Estimator> {
        if name == "remainder" {
            return match &mut self.remainder {
                Transformer::Estimator(e) => Some(e.as_mut()),
                _ => None,
            };
        }
        self.transformers
            .iter_mut()
            .find(|(n, _, _)| n == name)
            .and_then(|(_, t, _)| match t {
                Transformer::Estimator(e) => Some(e.as_mut()),
                _ => None,
            })
    }

    fn clone_unfitted(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }

    /// Tags of scikit-learn 1.9.1, except `input_tags.sparse`, which is
    /// `false` because ferrikit does not support sparse input.
    fn tags(&self) -> Tags {
        Tags::base().transformer_mixin()
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// `_get_params("_transformers", deep)`: the parameters, then, with
    /// `deep`, the transformers by name and their parameters as
    /// `<name>__<parameter>`.
    fn get_params(&self, deep: bool) -> Vec<(String, ParamValue)> {
        let mut params = self.params();
        params.sort_by(|a, b| a.name.cmp(b.name));
        let mut out = Vec::new();
        for param in params {
            if deep && let ParamValue::Estimator(nested) = &param.value {
                out.extend(
                    nested
                        .get_params(true)
                        .into_iter()
                        .map(|(key, value)| (format!("{}__{key}", param.name), value)),
                );
            }
            out.push((param.name.to_owned(), param.value));
        }
        if deep {
            for (name, transformer, _) in &self.transformers {
                out.push((name.clone(), transformer.to_param()));
            }
            for (name, transformer, _) in &self.transformers {
                if let Transformer::Estimator(estimator) = transformer {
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

    /// `_set_params("_transformers", **params)`: transformers replaced by
    /// name, then the other parameters and those of the transformers.
    fn set_params(&mut self, params: &[(&str, ParamValue)]) -> Result<()> {
        if let Some((_, value)) = params.iter().find(|(key, _)| *key == "transformers") {
            self.set_transformers(value.clone())?;
        }
        let mut rest: Vec<(&str, ParamValue)> = Vec::new();
        for (key, value) in params {
            if *key == "transformers" {
                continue;
            }
            if !key.contains("__")
                && let Some(index) = self.transformers.iter().position(|(n, _, _)| n == key)
            {
                self.transformers[index].1 = Transformer::from_transformer_param(value.clone())?;
            } else {
                rest.push((key, value.clone()));
            }
        }
        let valid: Vec<String> = self.get_params(true).into_iter().map(|(k, _)| k).collect();
        let mut nested: Vec<(String, Vec<(String, ParamValue)>)> = Vec::new();
        for (key, value) in rest {
            let (name, sub_key) = match key.split_once("__") {
                Some((name, sub)) => (name, Some(sub)),
                None => (key, None),
            };
            if !valid.iter().any(|v| v == name) {
                let local = PARAMS
                    .iter()
                    .map(|p| pyfmt::format_str(p))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(Error::invalid_input(format!(
                    "Invalid parameter {} for estimator {}. Valid parameters are: [{local}].",
                    pyfmt::format_str(name),
                    self.repr()
                )));
            }
            match sub_key {
                Some(sub) => match nested.iter_mut().find(|(n, _)| n == name) {
                    Some((_, entries)) => entries.push((sub.to_owned(), value)),
                    None => nested.push((name.to_owned(), vec![(sub.to_owned(), value)])),
                },
                None => self.set_param(name, value)?,
            }
        }
        for (name, entries) in nested {
            let borrowed: Vec<(&str, ParamValue)> = entries
                .iter()
                .map(|(k, v)| (k.as_str(), v.clone()))
                .collect();
            match self.nested_estimator_mut(&name) {
                Some(estimator) => estimator.set_params(&borrowed)?,
                None => {
                    return Err(Error::attribute(format!(
                        "'str' object has no attribute 'set_params' (the transformer {name})"
                    )));
                }
            }
        }
        Ok(())
    }
}

impl DynEstimator for ColumnTransformer {
    fn dyn_fit(
        &mut self,
        x: Features<'_>,
        y: Option<Target<'_>>,
        params: &FitParams<'_>,
    ) -> Result<()> {
        if params.sample_weight.is_some() {
            return Err(Error::unsupported(
                "sample_weight in ColumnTransformer.fit, which routes it only with metadata \
                 routing",
            ));
        }
        self.fit_transform_dyn(x, y).map(drop)
    }

    fn dyn_transform(&self, x: Features<'_>) -> Option<Result<FeatureArray>> {
        Some(self.transform_dyn(x))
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

impl<F: Float> Fit<F> for ColumnTransformer {
    fn fit(&mut self, x: ArrayView2<'_, F>) -> Result<()> {
        self.fit_transform_dyn(F::features(x), None).map(drop)
    }
}

impl<F: Float> Transform<F> for ColumnTransformer {
    /// The stacked outputs, converted to `F`. The output is `float64`
    /// when a transformer gives `float64` for `float32` input; use
    /// [`DynEstimator::dyn_transform`] to keep its type.
    fn transform(&self, x: ArrayView2<'_, F>) -> Result<Array2<F>> {
        self.transform_dyn(F::features(x))
            .map(FeatureArray::into_float)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_follow_python() {
        let indices = |s: Columns| s.indices(5).unwrap();
        assert_eq!(indices(Columns::Slice(Some(1), None, Some(2))), vec![1, 3]);
        assert_eq!(
            indices(Columns::Slice(None, None, Some(-1))),
            vec![4, 3, 2, 1, 0]
        );
        assert_eq!(indices(Columns::Slice(Some(-2), Some(9), None)), vec![3, 4]);
        assert_eq!(
            indices(Columns::Slice(Some(3), Some(1), None)),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn names_are_formatted() {
        assert_eq!(
            format_name("{feature_name}@{transformer_name}", "t", "x0").unwrap(),
            "x0@t"
        );
        assert_eq!(
            format_name("{{x}}-{feature_name}", "t", "f").unwrap(),
            "{x}-f"
        );
        assert!(format_name("{other}", "t", "f").is_err());
    }
}
