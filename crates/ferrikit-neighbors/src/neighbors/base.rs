//! Parameters, metrics and neighbor search shared by the estimators, as
//! `sklearn.neighbors._base`.

use ferrikit_core::model_file::ModelFile;
use ferrikit_core::validation::{CheckOptions, check_array, check_n_features};
use ferrikit_core::{
    Error, Float, Param, ParamValue, Result, Warning, capture_warnings, pyfmt, warn,
};
use ndarray::{Array2, ArrayView2, Ix2};

/// The metrics accepted by the parameter validation of scikit-learn: the
/// union of `VALID_METRICS`, sorted.
const ALL_METRICS: [&str; 28] = [
    "braycurtis",
    "canberra",
    "chebyshev",
    "cityblock",
    "correlation",
    "cosine",
    "dice",
    "euclidean",
    "hamming",
    "haversine",
    "infinity",
    "jaccard",
    "l1",
    "l2",
    "mahalanobis",
    "manhattan",
    "minkowski",
    "nan_euclidean",
    "p",
    "precomputed",
    "pyfunc",
    "rogerstanimoto",
    "russellrao",
    "seuclidean",
    "sokalmichener",
    "sokalsneath",
    "sqeuclidean",
    "yule",
];

/// `VALID_METRICS["kd_tree"]`.
const KD_TREE_METRICS: [&str; 9] = [
    "chebyshev",
    "cityblock",
    "euclidean",
    "infinity",
    "l1",
    "l2",
    "manhattan",
    "minkowski",
    "p",
];

/// `VALID_METRICS["ball_tree"]`.
const BALL_TREE_METRICS: [&str; 22] = [
    "braycurtis",
    "canberra",
    "chebyshev",
    "cityblock",
    "dice",
    "euclidean",
    "hamming",
    "haversine",
    "infinity",
    "jaccard",
    "l1",
    "l2",
    "mahalanobis",
    "manhattan",
    "minkowski",
    "p",
    "pyfunc",
    "rogerstanimoto",
    "russellrao",
    "seuclidean",
    "sokalmichener",
    "sokalsneath",
];

/// `VALID_METRICS["brute"]`.
const BRUTE_METRICS: [&str; 24] = [
    "braycurtis",
    "canberra",
    "chebyshev",
    "cityblock",
    "correlation",
    "cosine",
    "dice",
    "euclidean",
    "hamming",
    "haversine",
    "jaccard",
    "l1",
    "l2",
    "mahalanobis",
    "manhattan",
    "minkowski",
    "nan_euclidean",
    "precomputed",
    "rogerstanimoto",
    "russellrao",
    "seuclidean",
    "sokalsneath",
    "sqeuclidean",
    "yule",
];

/// `ArgKminClassMode.valid_metrics()`: the metrics for which the uniform
/// vote of `KNeighborsClassifier` takes the class mode reduction.
pub(crate) const CLASS_MODE_METRICS: [&str; 15] = [
    "braycurtis",
    "canberra",
    "chebyshev",
    "cityblock",
    "haversine",
    "infinity",
    "kulsinski",
    "l1",
    "l2",
    "manhattan",
    "matching",
    "minkowski",
    "p",
    "seuclidean",
    "sokalmichener",
];

/// The `algorithm` parameter.
///
/// ferrikit searches neighbors by brute force whatever the value; the value
/// still selects the errors and warnings of scikit-learn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Algorithm {
    /// `"auto"`: chosen from the data and the parameters, as in
    /// scikit-learn.
    #[default]
    Auto,
    /// `"ball_tree"`.
    BallTree,
    /// `"kd_tree"`.
    KdTree,
    /// `"brute"`.
    Brute,
}

impl Algorithm {
    // The order of the set in the messages of scikit-learn 1.9.1 depends on
    // string hashing; ferrikit sorts the names.
    const SORTED: [Self; 4] = [Self::Auto, Self::BallTree, Self::Brute, Self::KdTree];

    /// Name used by scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::BallTree => "ball_tree",
            Self::KdTree => "kd_tree",
            Self::Brute => "brute",
        }
    }

    fn parse(value: &ParamValue, estimator: &str) -> Result<Self> {
        if let ParamValue::Str(name) = value
            && let Some(algorithm) = Self::SORTED.into_iter().find(|a| a.as_str() == name)
        {
            return Ok(algorithm);
        }
        Err(value.type_error(
            estimator,
            "algorithm",
            &format!("a str among {}", options(Self::SORTED.map(Self::as_str))),
        ))
    }
}

/// The `weights` parameter: how the neighbors of a sample are weighted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Weights {
    /// `"uniform"`: every neighbor counts the same.
    #[default]
    Uniform,
    /// `"distance"`: neighbors count with the inverse of their distance.
    /// Neighbors at distance zero, when a sample has any, are the only ones
    /// that count.
    Distance,
}

impl Weights {
    /// Name used by scikit-learn.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Distance => "distance",
        }
    }
}

/// `{'a', 'b'}` as Python prints a set of strings.
fn options<const N: usize>(names: [&str; N]) -> String {
    let names: Vec<String> = names.iter().map(|n| pyfmt::format_str(n)).collect();
    format!("{{{}}}", names.join(", "))
}

/// A distance between two samples, computed as by the `DistanceMetric`
/// classes of scikit-learn: a reduced distance summed over the features in
/// order, then transformed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Distance {
    /// Square root of the sum of squared differences.
    Euclidean,
    /// Sum of absolute differences.
    Manhattan,
    /// Largest absolute difference.
    Chebyshev,
    /// `p`-th root of the sum of the `p`-th powers of absolute differences.
    Minkowski(f64),
}

impl Distance {
    fn reduced(self, a: &[f64], b: &[f64]) -> f64 {
        let pairs = a.iter().zip(b);
        match self {
            Self::Euclidean => pairs.fold(0.0, |sum, (x, y)| sum + (x - y) * (x - y)),
            Self::Manhattan => pairs.fold(0.0, |sum, (x, y)| sum + (x - y).abs()),
            Self::Chebyshev => pairs.fold(0.0, |max: f64, (x, y)| max.max((x - y).abs())),
            Self::Minkowski(p) => pairs.fold(0.0, |sum, (x, y)| sum + (x - y).abs().powf(p)),
        }
    }

    fn finish(self, reduced: f64) -> f64 {
        match self {
            Self::Euclidean => reduced.sqrt(),
            Self::Manhattan | Self::Chebyshev => reduced,
            Self::Minkowski(p) => reduced.powf(1.0 / p),
        }
    }

    /// The distance of a metric name that takes no parameter.
    pub(crate) fn of_name(name: &str) -> Option<Self> {
        match name {
            "euclidean" | "l2" => Some(Self::Euclidean),
            "manhattan" | "cityblock" | "l1" => Some(Self::Manhattan),
            "chebyshev" | "infinity" => Some(Self::Chebyshev),
            _ => None,
        }
    }
}

/// Numeric value of an `int` or `float` parameter.
fn number(value: &ParamValue) -> Option<f64> {
    match value {
        ParamValue::Int(v) => Some(*v as f64),
        ParamValue::Float(v) => Some(*v),
        _ => None,
    }
}

/// The parameters shared by `KNeighborsClassifier` and
/// `KNeighborsRegressor`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Settings {
    pub(crate) n_neighbors: Option<i64>,
    pub(crate) weights: Option<Weights>,
    pub(crate) algorithm: Algorithm,
    pub(crate) leaf_size: i64,
    /// `None`, an `int` or a `float`, kept as given for the representation.
    pub(crate) p: ParamValue,
    pub(crate) metric: String,
    pub(crate) metric_params: Option<Vec<(ParamValue, ParamValue)>>,
    pub(crate) n_jobs: Option<i64>,
    /// `None`, an `int` or a `float`; only `NearestNeighbors` has it.
    pub(crate) radius: ParamValue,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            n_neighbors: Some(5),
            weights: Some(Weights::Uniform),
            algorithm: Algorithm::Auto,
            leaf_size: 30,
            p: ParamValue::Int(2),
            metric: "minkowski".to_owned(),
            metric_params: None,
            n_jobs: None,
            radius: ParamValue::Float(1.0),
        }
    }
}

impl Settings {
    /// The parameters; `NearestNeighbors` has `radius` and no `weights`.
    pub(crate) fn params(&self, unsupervised: bool) -> Vec<Param> {
        let mut params = vec![
            Param::new("n_neighbors", self.n_neighbors, ParamValue::Int(5)),
            Param::new(
                "weights",
                self.weights.map(Weights::as_str),
                ParamValue::from("uniform"),
            ),
            Param::new("algorithm", self.algorithm.as_str(), "auto"),
            Param::new("leaf_size", self.leaf_size, ParamValue::Int(30)),
            Param::new("p", self.p.clone(), ParamValue::Int(2)),
            Param::new("metric", self.metric.as_str(), "minkowski"),
            Param::new(
                "metric_params",
                self.metric_params
                    .clone()
                    .map_or(ParamValue::None, ParamValue::Dict),
                ParamValue::None,
            ),
            Param::new("n_jobs", self.n_jobs, ParamValue::None),
        ];
        if unsupervised {
            params[1] = Param::new("radius", self.radius.clone(), ParamValue::Float(1.0));
        }
        params
    }

    pub(crate) fn set_param(
        &mut self,
        estimator: &str,
        name: &str,
        value: ParamValue,
    ) -> Result<()> {
        match name {
            "n_neighbors" => {
                self.n_neighbors = match value {
                    ParamValue::None => None,
                    ParamValue::Int(n) => Some(n),
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "an int in the range [1, inf) or None",
                        ));
                    }
                }
            }
            "weights" => {
                self.weights = match &value {
                    ParamValue::None => None,
                    ParamValue::Str(s) if s == "uniform" => Some(Weights::Uniform),
                    ParamValue::Str(s) if s == "distance" => Some(Weights::Distance),
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "a str among {'distance', 'uniform'}, a callable or None",
                        ));
                    }
                }
            }
            "algorithm" => self.algorithm = Algorithm::parse(&value, estimator)?,
            "leaf_size" => {
                self.leaf_size = match value {
                    ParamValue::Int(n) => n,
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "an int in the range [1, inf)",
                        ));
                    }
                }
            }
            "p" => {
                self.p = match value {
                    ParamValue::None | ParamValue::Int(_) | ParamValue::Float(_) => value,
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "a float in the range (0.0, inf] or None",
                        ));
                    }
                }
            }
            "metric" => {
                self.metric = match &value {
                    ParamValue::Str(s) if ALL_METRICS.contains(&s.as_str()) => s.clone(),
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            &format!(
                                "a str among {}, a callable or an instance of \
                                 'sklearn.metrics._dist_metrics.DistanceMetric'",
                                options(ALL_METRICS)
                            ),
                        ));
                    }
                }
            }
            "metric_params" => {
                self.metric_params = match value {
                    ParamValue::None => None,
                    ParamValue::Dict(items) => Some(items),
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "an instance of 'dict' or None",
                        ));
                    }
                }
            }
            "radius" => {
                self.radius = match value {
                    ParamValue::None | ParamValue::Int(_) | ParamValue::Float(_) => value,
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "a float in the range [0.0, inf] or None",
                        ));
                    }
                }
            }
            "n_jobs" => {
                self.n_jobs = match value {
                    ParamValue::None => None,
                    ParamValue::Int(n) => Some(n),
                    other => {
                        return Err(other.type_error(
                            estimator,
                            name,
                            "an instance of 'int' or None",
                        ));
                    }
                }
            }
            _ => unreachable!("set_params only passes known names"),
        }
        Ok(())
    }

    /// The range checks of the parameter validation of scikit-learn, made at
    /// `fit`.
    pub(crate) fn validate(&self, estimator: &str) -> Result<()> {
        if let Some(n) = self.n_neighbors
            && n < 1
        {
            return Err(ParamValue::Int(n).type_error(
                estimator,
                "n_neighbors",
                "an int in the range [1, inf) or None",
            ));
        }
        if self.leaf_size < 1 {
            return Err(ParamValue::Int(self.leaf_size).type_error(
                estimator,
                "leaf_size",
                "an int in the range [1, inf)",
            ));
        }
        if let Some(radius) = number(&self.radius)
            && (radius < 0.0 || radius.is_nan())
        {
            return Err(self.radius.type_error(
                estimator,
                "radius",
                "a float in the range [0.0, inf] or None",
            ));
        }
        if let Some(p) = number(&self.p)
            && (p <= 0.0 || p.is_nan())
        {
            return Err(self.p.type_error(
                estimator,
                "p",
                "a float in the range (0.0, inf] or None",
            ));
        }
        Ok(())
    }

    fn metric_param(&self, key: &str) -> Option<&ParamValue> {
        self.metric_params.as_ref().and_then(|items| {
            items
                .iter()
                .find(|(k, _)| matches!(k, ParamValue::Str(s) if s == key))
                .map(|(_, v)| v)
        })
    }
}

/// The training samples and the metric found by `fit`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Index {
    pub(crate) fit_x: Array2<f64>,
    pub(crate) distance: Distance,
    pub(crate) effective_metric: String,
    pub(crate) effective_metric_params: Vec<(String, ParamValue)>,
    pub(crate) fit_method: Algorithm,
}

const NONE_LESS_THAN_INT: &str = "'<' not supported between instances of 'NoneType' and 'int'";

/// The part of `NeighborsBase._fit` that follows the validation of the
/// data, which the caller has made.
pub(crate) fn build_index<F: Float>(
    settings: &Settings,
    estimator: &str,
    x: ArrayView2<'_, F>,
) -> Result<Index> {
    let metric = settings.metric.as_str();
    // _check_algorithm_metric
    let alg_check = match settings.algorithm {
        Algorithm::Auto if metric == "precomputed" => "brute",
        Algorithm::Auto if BALL_TREE_METRICS.contains(&metric) => "ball_tree",
        Algorithm::Auto => "brute",
        other => other.as_str(),
    };
    let valid: &[&str] = match alg_check {
        "kd_tree" => &KD_TREE_METRICS,
        "ball_tree" => &BALL_TREE_METRICS,
        _ => &BRUTE_METRICS,
    };
    if !valid.contains(&metric) {
        return Err(Error::invalid_input(format!(
            "Metric '{metric}' not valid. Use sorted(sklearn.neighbors.VALID_METRICS['{alg_check}']) \
             to get valid options. Metric can also be a callable function."
        )));
    }
    if settings.metric_param("p").is_some() && settings.p != ParamValue::None {
        warn(Warning::Syntax {
            message: "Parameter p is found in metric_params. The corresponding parameter from \
                      __init__ is ignored."
                .to_owned(),
        });
    }

    // effective_metric_ and effective_metric_params_
    let mut effective_params: Vec<(String, ParamValue)> = Vec::new();
    for (key, value) in settings.metric_params.iter().flatten() {
        match key {
            ParamValue::Str(key) if key == "p" || key == "w" => {
                effective_params.push((key.clone(), value.clone()));
            }
            other => {
                return Err(Error::unsupported(format!(
                    "{estimator}(metric_params={{{other}: ...}})"
                )));
            }
        }
    }
    if !effective_params.is_empty() && metric != "minkowski" {
        return Err(Error::unsupported(format!(
            "{estimator}(metric='{metric}', metric_params=...)"
        )));
    }
    let take = |params: &mut Vec<(String, ParamValue)>, key: &str| {
        params
            .iter()
            .position(|(k, _)| k == key)
            .map(|i| params.remove(i).1)
    };
    let mut effective_metric = metric.to_owned();
    let distance = if metric == "minkowski" {
        let effective_p = settings
            .metric_param("p")
            .cloned()
            .unwrap_or_else(|| settings.p.clone());
        take(&mut effective_params, "p");
        let w = take(&mut effective_params, "w").unwrap_or(ParamValue::None);
        if w != ParamValue::None {
            return Err(Error::unsupported(format!(
                "{estimator}(metric='minkowski') with a weight 'w' in metric_params"
            )));
        }
        let p = match &effective_p {
            ParamValue::None => None,
            other => Some(number(other).ok_or_else(|| {
                Error::unsupported(format!(
                    "{estimator}(metric_params={{'p': {other}}}) with a p that is not a number"
                ))
            })?),
        };
        match p {
            Some(1.0) => {
                effective_metric = "manhattan".to_owned();
                Distance::Manhattan
            }
            Some(2.0) => {
                effective_metric = "euclidean".to_owned();
                Distance::Euclidean
            }
            Some(p) if p == f64::INFINITY => {
                effective_metric = "chebyshev".to_owned();
                Distance::Chebyshev
            }
            Some(p) => {
                effective_params.push(("p".to_owned(), effective_p.clone()));
                effective_params.push(("w".to_owned(), ParamValue::None));
                Distance::Minkowski(p)
            }
            None => return Err(Error::invalid_type(NONE_LESS_THAN_INT)),
        }
    } else {
        Distance::of_name(metric)
            .ok_or_else(|| Error::unsupported(format!("{estimator}(metric='{metric}')")))?
    };

    let (n_samples, n_features) = x.dim();
    if n_samples == 0 {
        return Err(Error::invalid_input("n_samples must be greater than 0"));
    }
    let minkowski_p = match distance {
        Distance::Minkowski(p) => Some(p),
        _ => None,
    };
    let fit_method = match settings.algorithm {
        Algorithm::Auto => {
            if n_features > 15
                || settings
                    .n_neighbors
                    .is_some_and(|k| k >= (n_samples / 2) as i64)
                || minkowski_p.is_some_and(|p| p < 1.0)
            {
                Algorithm::Brute
            } else {
                // Every metric of ferrikit is valid for KDTree.
                Algorithm::KdTree
            }
        }
        other => other,
    };
    if minkowski_p.is_some_and(|p| p < 1.0) {
        if fit_method == Algorithm::Brute {
            warn(Warning::User {
                message: "Mind that for 0 < p < 1, Minkowski metrics are not distance metrics. \
                          Continuing the execution with `algorithm='brute'`."
                    .to_owned(),
            });
        } else {
            return Err(Error::invalid_input(format!(
                "algorithm=\"{}\" does not support 0 < p < 1 for the Minkowski metric. To \
                 resolve this problem either set p >= 1 or algorithm=\"brute\".",
                fit_method.as_str()
            )));
        }
    }
    Ok(Index {
        fit_x: x.mapv(Float::as_f64),
        distance,
        effective_metric,
        effective_metric_params: effective_params,
        fit_method,
    })
}

/// The `k` nearest training samples of each query, closest first; samples
/// at equal distances are in the order of their index.
pub(crate) fn search(
    fit_x: &Array2<f64>,
    distance: Distance,
    queries: ArrayView2<'_, f64>,
    k: usize,
) -> (Array2<f64>, Array2<usize>) {
    let n_queries = queries.nrows();
    let mut distances = Array2::zeros((n_queries, k));
    let mut indices = Array2::zeros((n_queries, k));
    let train: Vec<Vec<f64>> = fit_x.rows().into_iter().map(|r| r.to_vec()).collect();
    let order = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    for (q, query) in queries.rows().into_iter().enumerate() {
        let query = query.to_vec();
        let mut candidates: Vec<(f64, usize)> = train
            .iter()
            .enumerate()
            .map(|(i, sample)| (distance.reduced(&query, sample), i))
            .collect();
        if k < candidates.len() {
            candidates.select_nth_unstable_by(k - 1, order);
            candidates.truncate(k);
        }
        candidates.sort_unstable_by(order);
        for (j, (reduced, i)) in candidates.into_iter().enumerate() {
            distances[[q, j]] = distance.finish(reduced);
            indices[[q, j]] = i;
        }
    }
    (distances, indices)
}

/// Validates query samples, as `validate_data(reset=False)`.
pub(crate) fn check_queries<F: Float>(
    estimator: &str,
    n_features_in: usize,
    x: ArrayView2<'_, F>,
) -> Result<Array2<f64>> {
    check_array(x, &CheckOptions::for_estimator(estimator))?;
    check_n_features(estimator, n_features_in, x.ncols())?;
    Ok(x.mapv(Float::as_f64))
}

/// `KNeighborsMixin.kneighbors`: the distances and indices of the
/// neighbors of `x`, or of the training samples without themselves when
/// `x` is `None`.
pub(crate) fn kneighbors<F: Float>(
    settings: &Settings,
    index: &Index,
    estimator: &str,
    n_features_in: usize,
    x: Option<ArrayView2<'_, F>>,
    n_neighbors: Option<usize>,
) -> Result<(Array2<f64>, Array2<usize>)> {
    let k = match n_neighbors {
        Some(0) => return Err(Error::invalid_input("Expected n_neighbors > 0. Got 0")),
        Some(n) => Some(n as i64),
        None => settings.n_neighbors,
    };
    let query_is_train = x.is_none();
    let queries = match x {
        None => None,
        Some(x) => Some(check_queries(estimator, n_features_in, x)?),
    };
    let k = match (k, query_is_train) {
        (Some(k), true) => k + 1,
        (Some(k), false) => k,
        (None, true) => {
            return Err(Error::invalid_type(
                "unsupported operand type(s) for +=: 'NoneType' and 'int'",
            ));
        }
        (None, false) => {
            return Err(Error::invalid_type(
                "'>' not supported between instances of 'NoneType' and 'int'",
            ));
        }
    };
    let queries = queries.as_ref().unwrap_or(&index.fit_x);
    let n_samples_fit = index.fit_x.nrows() as i64;
    if k > n_samples_fit {
        let (k, inequality) = if query_is_train {
            (k - 1, "n_neighbors < n_samples_fit")
        } else {
            (k, "n_neighbors <= n_samples_fit")
        };
        return Err(Error::invalid_input(format!(
            "Expected {inequality}, but n_neighbors = {k}, n_samples_fit = {n_samples_fit}, \
             n_samples = {}",
            queries.nrows()
        )));
    }
    let k = k as usize;
    let (distances, indices) = search(&index.fit_x, index.distance, queries.view(), k);
    if !query_is_train {
        return Ok((distances, indices));
    }
    // Each training sample is removed from its own neighbors. When it is not
    // among them, because of duplicates, the first neighbor is removed.
    let n_queries = queries.nrows();
    let mut kept_distances = Array2::zeros((n_queries, k - 1));
    let mut kept_indices = Array2::zeros((n_queries, k - 1));
    for q in 0..n_queries {
        let row = indices.row(q);
        let skip = row.iter().position(|&i| i == q).unwrap_or(0);
        for (j, c) in (0..k).filter(|&c| c != skip).enumerate() {
            kept_distances[[q, j]] = distances[[q, c]];
            kept_indices[[q, j]] = indices[[q, c]];
        }
    }
    Ok((kept_distances, kept_indices))
}

/// `RadiusNeighborsMixin.radius_neighbors`: the distances and indices of
/// the training samples within `radius` of each row of `x`, or of each
/// training sample without itself when `x` is `None`. `radius` set to
/// `None` uses the parameter. Neighbors are in the order of their index, or
/// closest first with `sort_results`.
pub(crate) fn radius_neighbors<F: Float>(
    settings: &Settings,
    index: &Index,
    estimator: &str,
    n_features_in: usize,
    x: Option<ArrayView2<'_, F>>,
    radius: Option<f64>,
    sort_results: bool,
) -> Result<RadiusNeighbors> {
    let queries = match x {
        None => None,
        Some(x) => Some(check_queries(estimator, n_features_in, x)?),
    };
    let query_is_train = queries.is_none();
    let queries = queries.as_ref().unwrap_or(&index.fit_x);
    let radius = radius.or_else(|| number(&settings.radius));
    let radius = match (radius, index.fit_method) {
        (None, Algorithm::Brute) => {
            return Err(Error::invalid_type("must be real number, not NoneType"));
        }
        (Some(r), Algorithm::Brute) if r < 0.0 => {
            return Err(Error::invalid_input(format!(
                "radius == {}, must be >= 0.",
                pyfmt::format_float(r)
            )));
        }
        // The trees find nothing within a negative or missing radius.
        (None, _) => f64::NEG_INFINITY,
        (Some(r), _) => r,
    };
    let train: Vec<Vec<f64>> = index.fit_x.rows().into_iter().map(|r| r.to_vec()).collect();
    let mut distances = Vec::with_capacity(queries.nrows());
    let mut indices = Vec::with_capacity(queries.nrows());
    for (q, query) in queries.rows().into_iter().enumerate() {
        let query = query.to_vec();
        let mut found: Vec<(f64, usize)> = train
            .iter()
            .enumerate()
            .filter(|(i, _)| !(query_is_train && *i == q))
            .map(|(i, sample)| {
                (
                    index
                        .distance
                        .finish(index.distance.reduced(&query, sample)),
                    i,
                )
            })
            .filter(|(d, _)| *d <= radius)
            .collect();
        if sort_results {
            found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
        distances.push(found.iter().map(|(d, _)| *d).collect());
        indices.push(found.iter().map(|(_, i)| *i).collect());
    }
    Ok(RadiusNeighbors { distances, indices })
}

/// Neighbors within a radius: one list per query, of varying lengths, as
/// the object arrays of scikit-learn.
#[derive(Debug, Clone, PartialEq)]
pub struct RadiusNeighbors {
    /// Distances to the neighbors of each query.
    pub distances: Vec<Vec<f64>>,
    /// Indices of the neighbors of each query, in the training samples.
    pub indices: Vec<Vec<usize>>,
}

/// The fitted attributes that every model file of a neighbors estimator
/// holds.
pub(crate) const MODEL_ATTRIBUTES: [&str; 5] = [
    "_fit_X",
    "n_samples_fit_",
    "n_features_in_",
    "effective_metric_",
    "_fit_method",
];

/// The attributes of [`MODEL_ATTRIBUTES`] for the model file of a fitted
/// estimator.
pub(crate) fn index_attributes(
    index: &Index,
    n_features_in: usize,
) -> Vec<(&'static str, ferrikit_core::model_file::Attribute)> {
    use ferrikit_core::model_file::Attribute;
    vec![
        ("_fit_X", Attribute::floats(index.fit_x.clone().into_dyn())),
        ("n_samples_fit_", Attribute::Int(index.fit_x.nrows() as i64)),
        ("n_features_in_", Attribute::Int(n_features_in as i64)),
        (
            "effective_metric_",
            Attribute::Str(index.effective_metric.clone()),
        ),
        (
            "_fit_method",
            Attribute::Str(index.fit_method.as_str().to_owned()),
        ),
    ]
}

/// The training samples of a model file, indexed as `fit` would, with the
/// number of features. The parameters must have been applied to
/// `settings`; the metric and fit method found from them must be those of
/// the file.
pub(crate) fn index_from_model_file(
    settings: &Settings,
    estimator: &str,
    file: &ModelFile,
) -> Result<(Index, usize)> {
    let invalid = |message: String| Error::invalid_input(format!("Invalid model file: {message}"));
    let (fit_x, _) = file.float_array("_fit_X")?;
    let fit_x = fit_x
        .into_dimensionality::<Ix2>()
        .map_err(|_| invalid("`_fit_X` must be two-dimensional.".to_owned()))?;
    let n_features_in = file.usize("n_features_in_")?;
    if fit_x.ncols() != n_features_in {
        return Err(invalid(format!(
            "`_fit_X` has {} features, but `n_features_in_` is {n_features_in}.",
            fit_x.ncols()
        )));
    }
    let n_samples_fit = file.usize("n_samples_fit_")?;
    if fit_x.nrows() != n_samples_fit {
        return Err(invalid(format!(
            "`_fit_X` has {} samples, but `n_samples_fit_` is {n_samples_fit}.",
            fit_x.nrows()
        )));
    }
    if fit_x.iter().any(|v| !v.is_finite()) {
        return Err(invalid("`_fit_X` must hold finite values.".to_owned()));
    }
    // The warnings of fit were already shown when the model was fitted.
    let (index, _) = capture_warnings(|| build_index(settings, estimator, fit_x.view()));
    let index = index?;
    let metric = file.string("effective_metric_")?;
    if metric != index.effective_metric {
        return Err(invalid(format!(
            "`effective_metric_` is '{metric}', but the parameters give '{}'.",
            index.effective_metric
        )));
    }
    let fit_method = file.string("_fit_method")?;
    if fit_method != index.fit_method.as_str() {
        return Err(invalid(format!(
            "`_fit_method` is '{fit_method}', but the parameters give '{}'.",
            index.fit_method.as_str()
        )));
    }
    Ok((index, n_features_in))
}

/// `_get_weights` for `weights="distance"`: the inverse of the distances,
/// except for samples with a neighbor at distance zero, whose neighbors at
/// distance zero have weight one and the others zero.
pub(crate) fn distance_weights(distances: &Array2<f64>) -> Array2<f64> {
    let mut weights = distances.mapv(|d| 1.0 / d);
    for mut row in weights.rows_mut() {
        if row.iter().any(|w| w.is_infinite()) {
            row.mapv_inplace(|w| if w.is_infinite() { 1.0 } else { 0.0 });
        }
    }
    weights
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn search_orders_ties_by_index() {
        let fit_x = array![[1.0], [0.0], [-1.0], [3.0]];
        let (distances, indices) = search(&fit_x, Distance::Euclidean, array![[0.0]].view(), 3);
        assert_eq!(indices, array![[1, 0, 2]]);
        assert_eq!(distances, array![[0.0, 1.0, 1.0]]);
    }

    #[test]
    fn distances_follow_their_metric() {
        let a = [0.0, 0.0];
        let b = [3.0, -4.0];
        let of = |d: Distance| d.finish(d.reduced(&a, &b));
        assert_eq!(of(Distance::Euclidean), 5.0);
        assert_eq!(of(Distance::Manhattan), 7.0);
        assert_eq!(of(Distance::Chebyshev), 4.0);
        assert!((of(Distance::Minkowski(3.0)) - 91f64.cbrt()).abs() < 1e-15);
    }

    #[test]
    fn zero_distances_take_all_the_weight() {
        let weights = distance_weights(&array![[0.0, 2.0, 0.0], [1.0, 2.0, 4.0]]);
        assert_eq!(weights, array![[1.0, 0.0, 1.0], [1.0, 0.5, 0.25]]);
    }

    #[test]
    fn options_are_printed_as_a_python_set() {
        assert_eq!(options(["a", "b"]), "{'a', 'b'}");
    }
}
