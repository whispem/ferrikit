# ferrikit

ferrikit aims to reimplement scikit-learn in Rust, with every result checked
against scikit-learn itself.

> **Early stage.** Out of the 585 public symbols of scikit-learn 1.9.1,
> 25 are verified, 36 functionally implemented and 22 in progress; 8 are
> marked unsupported and 494 are not started. The
> [compatibility matrix](docs/inventory/compatibility-matrix.md) gives the
> status of each one.

The target is functional parity with the public API of scikit-learn 1.9.1:
the same estimators, preprocessing, metrics, model selection, pipelines and
reproducibility rules. The library is pure Rust and does not need Python at
runtime.

## Why ferrikit

Train in Python, predict in Rust, and get the same results. Tuning and
model selection stay in scikit-learn; the fitted model is
[exported to a file](#loading-models-fitted-with-scikit-learn) and loaded
by a Rust program, which can be a single binary on a small machine, with no
Python runtime. Because ferrikit follows the numerical paths of
scikit-learn and tests them, its predictions are those of scikit-learn, not
an approximation of them.

The same contract serves code that fits its models in Rust and must match a
Python reference: a pipeline ported from Python, or a Rust tool whose
numbers must agree with scikit-learn.

- The parameters, defaults, attributes, errors and warnings are those of
  scikit-learn, down to the messages.
- The numerical paths follow scikit-learn, SciPy and NumPy: the same
  solvers, the same branches and the same random streams, so that fits and
  predictions agree to rounding rather than approximately.
- Every agreement is tested, and anything not reproduced fails with an
  explicit error instead of returning a different result.

[linfa](https://github.com/rust-ml/linfa) is the established machine
learning toolkit of Rust, with its own API and algorithms, and other crates
follow the API of scikit-learn. ferrikit has a narrower contract: giving the
results of scikit-learn, and proving it with tests. Speed is not the goal
yet: [the benchmarks](docs/benchmarks.md) measure ferrikit against
scikit-learn on eleven workloads, as a baseline.

## How results are verified

```mermaid
flowchart TB
    REF["scikit-learn 1.9.1<br/>NumPy 2.5.5 · SciPy 1.18.1"]
    ORA["Python oracles<br/>tools/oracle"]
    FIX[("JSON fixtures<br/>committed")]
    FK["ferrikit<br/>Rust crates"]
    TEST["Differential tests<br/>cargo test"]
    MUT["Mutation testing"]
    CI["CI regenerates<br/>and compares fixtures"]
    ST["verified status<br/>compatibility matrix"]
    REF --> ORA --> FIX --> TEST
    FK --> TEST
    MUT -.-> TEST
    CI -.-> FIX
    TEST --> ST
    classDef ref fill:#0E5E6F,stroke:#0A4A57,color:#FFFFFF
    classDef step fill:#13959B,stroke:#0E5E6F,color:#FFFFFF
    classDef data fill:#D3EEEE,stroke:#13959B,color:#0A4A57
    classDef check fill:#FFFFFF,stroke:#13959B,color:#0A4A57,stroke-dasharray:4 3
    class REF,FK ref
    class ORA,TEST,ST step
    class FIX data
    class MUT,CI check
    linkStyle default stroke:#13959B,stroke-width:1.5px
```

- Python oracles run the pinned reference versions on hand-picked and
  random cases, including edge cases, errors and warnings, and write the
  results as JSON fixtures.
- Rust tests compare ferrikit with the fixtures, at the tolerances set in
  the [parity criteria](docs/parity-criteria.md).
- The CI regenerates every fixture from the reference libraries and checks
  that they match the committed ones.
- Mutation testing changes the code on purpose to check that the tests
  catch it.
- A symbol is marked verified only when its tests cover it.

## Status

Nineteen estimators are implemented for dense input: `StandardScaler`,
`MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `DummyRegressor`,
`DummyClassifier`, `LinearRegression`, `Ridge` (with the `auto`,
`cholesky` and `svd` solvers), `Lasso` and `ElasticNet` (by coordinate
descent), `LogisticRegression` (with the `lbfgs` solver), the five naive
Bayes classifiers (`GaussianNB`, `MultinomialNB`, `ComplementNB`,
`BernoulliNB` and `CategoricalNB`), `NearestNeighbors`,
`KNeighborsClassifier` and `KNeighborsRegressor`; `Pipeline` chains them
and `ColumnTransformer` applies them to selections of columns. The
repository also contains the errors and warnings of `sklearn.exceptions`, the
estimator contract of `sklearn.base`, dense input validation and target
types from `sklearn.utils`, a `RandomState` that reproduces the random
streams of NumPy, the classification metrics `accuracy_score`,
`balanced_accuracy_score`, `confusion_matrix`,
`multilabel_confusion_matrix`, `precision_recall_fscore_support`,
`precision_score`, `recall_score`, `f1_score`, `fbeta_score` and
`log_loss`, the
regression metrics `r2_score`,
`mean_absolute_error`, `mean_squared_error`, `root_mean_squared_error`,
`mean_absolute_percentage_error`, `median_absolute_error`, `max_error` and
`explained_variance_score`.

## Reference version

ferrikit follows scikit-learn 1.9.1, commit
`866c0f51e7560ef0303cbcc5f159df5382ea9e3f`. The reference is frozen. A change
of reference version is a documented migration.

## Documentation

- [Architecture](docs/architecture.md)
- [Parity criteria](docs/parity-criteria.md)
- [Compatibility inventory](docs/inventory/README.md)
- [Benchmarks](docs/benchmarks.md)
- [Changelog](CHANGELOG.md)

## Requirements

- Rust 1.97 or later. The repository pins 1.97.0 in `rust-toolchain.toml`.
- Python 3.12 or later, NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.9.1,
  only to regenerate the inventory (`tools/inventory`) and the differential
  test fixtures (`tools/oracle/regenerate.sh`).

## Installation

```sh
cargo add ferrikit
```

The [`ferrikit`](https://crates.io/crates/ferrikit) crate re-exports the
others under the module paths of scikit-learn: `ferrikit::linear_model`,
`ferrikit::preprocessing`, `ferrikit::metrics` and so on. The API
documentation is on [docs.rs](https://docs.rs/ferrikit).

## Example

```rust
use ferrikit::base::{FitTransform, InverseTransform};
use ferrikit::preprocessing::StandardScaler;
use ndarray::array;

let x = array![[1.0, 10.0], [3.0, 30.0]];
let mut scaler = StandardScaler::new();
let scaled = scaler.fit_transform(x.view()).unwrap();
assert_eq!(scaled, array![[-1.0, -1.0], [1.0, 1.0]]);
assert_eq!(scaler.inverse_transform(scaled.view()).unwrap(), x);
```

The same code runs as a test in `crates/ferrikit/tests/module_paths.rs`.

## WebAssembly

ferrikit is pure Rust, so it compiles to WebAssembly: the CI builds it for
`wasm32-wasip1` and `wasm32-unknown-unknown`. Its tests do not run on these
targets yet, because some of them catch panics, which abort there.

On `wasm32-unknown-unknown`, the `getrandom` crate, used to seed an unseeded
`RandomState`, needs a source of randomness chosen by the application. For a
web page or Node.js, enable its `wasm_js` feature in the application:

```toml
[dependencies]
getrandom = { version = "0.4", features = ["wasm_js"] }
```

## Pipelines

`ferrikit::pipeline::Pipeline` chains transformers and a final estimator,
with the parameters, methods and errors of `sklearn.pipeline.Pipeline`:

```rust,ignore
use ferrikit::base::{Estimator, FitSupervised, ParamValue, Predict};
use ferrikit::linear_model::LogisticRegression;
use ferrikit::pipeline::{Step, make_pipeline};
use ferrikit::preprocessing::StandardScaler;

let mut model = make_pipeline(vec![
    Step::estimator(StandardScaler::new()),
    Step::estimator(LogisticRegression::<i64>::new()),
]);
model.set_params(&[("logisticregression__C", ParamValue::Float(10.0))])?;
model.fit(x.view(), y.view())?;
let labels: ndarray::ArrayD<i64> = model.predict(x.view())?;
```

Steps can be `"passthrough"`, parameters of steps are set as
`logisticregression__C`, and sample weights are routed to a step as
`<step>__sample_weight`. `memory`, `verbose=True` and `transform_input`
are not supported.

## Loading models fitted with scikit-learn

A model trained in Python can predict in Rust. Export it with
[`python/ferrikit_export.py`](python/ferrikit_export.py), a single file that
needs only NumPy and scikit-learn:

```python
from ferrikit_export import export

export(fitted_model, "model.json")
```

Then load it with the `from_model_file` constructor of the estimator:

```rust,ignore
use ferrikit::base::Predict;
use ferrikit::linear_model::LogisticRegression;
use ferrikit::model_file::ModelFile;

let file = ModelFile::read("model.json")?;
let model = LogisticRegression::<i64>::from_model_file(&file)?;
let labels = model.predict(x.view())?;
```

The file is JSON with the parameters and fitted attributes of the model. It
holds no code, so unlike a pickle it is safe to load. These estimators can
be loaded, whatever the solver used for fitting:

- `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` and
  `LogisticRegression`;
- `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler` and `RobustScaler`;
- `GaussianNB`;
- `NearestNeighbors`, `KNeighborsRegressor` and `KNeighborsClassifier`
  fitted on one output, whose files hold their training samples;
- `Pipeline` of them, nested or not, with `"passthrough"` and `None` steps.

`ferrikit::model_file::load` loads any of them as a `Box<dyn Estimator>`,
and `load_pipeline` gives a `Pipeline`:

```rust,ignore
use ferrikit::model_file::{ModelFile, load_pipeline};

let model = load_pipeline::<i64>(&ModelFile::read("pipeline.json")?)?;
```

The other way works too: a model fitted in Rust writes its file, and
`ferrikit_export.load` turns it into a scikit-learn estimator.

```rust,ignore
use ferrikit::base::Estimator;

model.model_file().expect("a supported estimator")?.write("model.json")?;
```

```python
from ferrikit_export import load

estimator = load("model.json")
```

The tests export models fitted with scikit-learn 1.9.1, load them and check
that ferrikit gives the same outputs, and that ferrikit writes them back
with the content of the exporter. Models fitted by ferrikit are loaded into
scikit-learn, which gives the outputs of ferrikit. Loading a model fitted
with another version warns. This is a ferrikit extension, with no
counterpart in scikit-learn.

## Building and testing

```sh
cargo test --workspace --all-targets --locked
cargo test --workspace --doc --locked
```

`tools/bench/run.sh` times ferrikit and scikit-learn on this machine and
rewrites [docs/benchmarks.md](docs/benchmarks.md).

## Known limitations

- Only `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`,
  `DummyRegressor`, `DummyClassifier`, `LinearRegression`, `Ridge`,
  `Lasso`, `ElasticNet`, `LogisticRegression`, the five naive Bayes
  classifiers, `NearestNeighbors`, `KNeighborsClassifier` and
  `KNeighborsRegressor` are implemented among the estimators, and only
  `accuracy_score`, `balanced_accuracy_score`, the confusion matrices,
  precision, recall, F-scores, `log_loss` and the regression metrics among
  the metrics.
- `Ridge` supports the `auto`, `cholesky` and `svd` solvers only, without
  `positive=True`.
- `Lasso` and `ElasticNet` do not support `precompute=True` or a
  precomputed Gram matrix.
- `NearestNeighbors`, `KNeighborsClassifier` and `KNeighborsRegressor`
  search neighbors by brute force whatever `algorithm`, with the
  Minkowski, Euclidean, Manhattan and Chebyshev distances only. Neighbors
  at equal distances may come in another order than with the trees of
  scikit-learn.
- `LogisticRegression` supports the `lbfgs` solver only, with the L2 penalty
  or none. On ill-conditioned problems its solutions agree with
  scikit-learn only to the stopping tolerance.
- Model files can be read and written for thirteen estimators and
  pipelines of them only. They do not keep `feature_names_in_`: the
  columns of the data must be in the order used for fitting. ferrikit
  writes the arrays of models fitted on `float32` data as `float64`,
  except for `LogisticRegression` and `GaussianNB`.
- The tests do not run on WebAssembly targets; the CI only builds the
  library for them.
- `ColumnTransformer` selects columns by position, slice or boolean mask
  only, since ferrikit takes arrays and not dataframes, and its output is
  always dense.
- `Pipeline` routes only `sample_weight` to its steps, and does not
  support `memory`, `verbose=True`, `transform_input`, `set_output` or
  `feature_names_in_`. Slicing a pipeline copies its fitted steps instead of
  sharing them.
- Sparse input is not supported.
- A `capture_warnings` scope records only the warnings emitted on its own
  thread.
- The default warning handler does not deduplicate repeated warnings.
- Estimator representations are always on one line. scikit-learn wraps them
  beyond 80 characters and shortens them beyond 700 non-blank characters.
- Parameter types are checked by `set_params`, not by `fit`.
- `get_params` returns unfitted copies of nested estimators.
- Messages that print a NumPy array in scikit-learn describe its shape or
  type instead.
- `sklearn.callback` is out of scope until the callback API is stable
  upstream.

## Versions

### 0.12.0

The rest of naive Bayes, and benchmarks.

- `ferrikit::naive_bayes::MultinomialNB`, `ComplementNB`, `BernoulliNB`
  and `CategoricalNB`, with `fit` and `partial_fit`, smoothing per feature,
  priors and sample weights; 46 fits are compared with scikit-learn.
- `docs/benchmarks.md` measures ferrikit against scikit-learn on eleven
  workloads, and `tools/bench/run.sh` measures them again on any machine.

No breaking changes.

### 0.11.0

Naive Bayes, column transformers, and model files both ways.

- `ferrikit::naive_bayes::GaussianNB`, with `fit` and `partial_fit`,
  computed in the precision of the data in the order of NumPy; 15 fits are
  compared with scikit-learn.
- `ferrikit::compose::ColumnTransformer` and `make_column_transformer`,
  with columns by position, slice or mask, `remainder`, weights and output
  feature names; 18 fits are compared with scikit-learn.
- Models fitted by ferrikit write model files, and
  `ferrikit_export.load` turns them into scikit-learn estimators with the
  same outputs.

No breaking changes.

### 0.10.0

Nearest neighbors, from Python to Rust.

- `ferrikit::neighbors::NearestNeighbors`, with `kneighbors` and
  `radius_neighbors`, compared on 9 fits with scikit-learn.
- Predictions of `KNeighborsClassifier` and `KNeighborsRegressor` for the
  training samples, as `predict(None)` in scikit-learn.
- Model files for the three estimators, so that a model fitted with
  scikit-learn predicts in Rust with the same results.

No breaking changes.

### 0.9.0

Nearest neighbors.

- `ferrikit::neighbors::KNeighborsClassifier` and `KNeighborsRegressor`,
  in the new crate `ferrikit-neighbors`: uniform and distance weights, the
  Minkowski, Euclidean, Manhattan and Chebyshev metrics, multi-output
  targets, `kneighbors`, `predict`, `predict_proba` and `score`.
- 26 fits are compared with scikit-learn for every `algorithm`, with the
  same neighbors, distances, probabilities, warnings and errors.
- Both can be used in a `Pipeline`.

No breaking changes.

### 0.8.0

Lasso and ElasticNet.

- `ferrikit::linear_model::Lasso` and `ElasticNet`, fitted by coordinate
  descent in the precision of `X`, with `l1_ratio`, sample weights,
  multi-output targets, `positive`, `warm_start` and random `selection`.
  26 fits are compared with scikit-learn, with the same numbers of
  iterations.
- The coordinate descent is a port of the Cython code of scikit-learn,
  compared on 23 problems with the original function.
- Both can be loaded from model files and used in a `Pipeline`.

No breaking changes.

### 0.7.0

Pipelines, in Rust and from Python.

- `ferrikit::pipeline::Pipeline` and `make_pipeline`, as
  `sklearn.pipeline`: steps with `"passthrough"` and `None`,
  `<step>__<parameter>`, indexing and slicing, `fit`, `predict`,
  `predict_proba`, `transform`, `score` and the other methods, and
  `<step>__sample_weight` routing. 15 fitted pipelines and 40 error cases
  are compared with scikit-learn.
- Model files for `LinearRegression`, `Ridge`, `MinMaxScaler`,
  `MaxAbsScaler`, `RobustScaler` and `Pipeline`, nested or not.
  `ferrikit::model_file::load` loads any supported estimator.
- Estimators can be called through `Box<dyn Estimator>`, with
  `ferrikit::base::dynamic`.
- Fix: the defaults `intercept_scaling=1` of `LogisticRegression` and
  `feature_range=(0, 1)` of `MinMaxScaler` print as integers.

Breaking: `ModelFile::expect` takes a third argument.

### 0.6.0

Train in Python, predict in Rust.

- Model files: `python/ferrikit_export.py` exports a fitted
  `StandardScaler` or `LogisticRegression`, and `from_model_file` loads it
  in ferrikit. The file is JSON and holds no code. Models fitted with the
  `lbfgs`, `newton-cholesky`, `liblinear` and `saga` solvers are tested to
  give the outputs of scikit-learn.
- The library is built for `wasm32-wasip1` and `wasm32-unknown-unknown` in
  the CI; the tests do not run there yet.
- The readme says what ferrikit is for, and the API documentation has
  examples that run as tests.
- Fix: `StandardScaler.partial_fit` after a weighted fit continues from the
  sample count as scikit-learn casts it.

No breaking changes.

### 0.5.1

The first version published on crates.io, with the code of 0.5.0.

- `ferrikit`, `ferrikit-core`, `ferrikit-numeric`, `ferrikit-metrics`,
  `ferrikit-preprocessing` and `ferrikit-linear` on crates.io, with their
  readmes, licenses and notices.
- Installation with `cargo add ferrikit`; the API documentation is on
  docs.rs.

No code changes and no breaking changes.

### 0.5.0

The first classifier fitted by optimization: `LogisticRegression` with the
`lbfgs` solver. It is not published on crates.io.

- `LogisticRegression` with the `lbfgs` solver: binary and multinomial
  fits, `C` including `np.inf`, `fit_intercept`, `tol`, `max_iter`,
  `class_weight`, sample weights, `warm_start`, float32 and float64
  features, `decision_function`, `predict`, `predict_proba`,
  `predict_log_proba` and `score`.
- `minimize_lbfgsb`, a port of the L-BFGS-B solver of SciPy, and
  `pairwise_sum`, the summation order of `numpy.sum`.
- The logistic losses of scikit-learn and their gradients:
  `HalfBinomialLoss`, `HalfMultinomialLoss` and `LinearModelLoss`.
- `THIRD_PARTY_LICENSES`, with the notices of the code that ferrikit ports.
- Compatibility inventory: 25 verified, 36 functionally implemented, 8 in
  progress, 8 unsupported and 508 not started, out of 585 symbols.

No breaking changes.

Known limitations: `LogisticRegression` supports only the `lbfgs` solver,
with the L2 penalty or none; no sparse input, data frames, `set_output` or
metadata routing.

### 0.4.0

Classification metrics. It is not published on crates.io.

- `confusion_matrix` with `labels`, `sample_weight` and `normalize`, and
  `multilabel_confusion_matrix` with `samplewise`.
- `balanced_accuracy_score` with `adjusted`.
- `precision_recall_fscore_support`, `precision_score`, `recall_score`,
  `f1_score` and `fbeta_score`, with every `average` and `zero_division`
  option.
- `log_loss` with `normalize`, `sample_weight` and `labels`.
- Compatibility inventory: 25 verified, 36 functionally implemented, 7 in
  progress, 8 unsupported and 509 not started, out of 585 symbols.

No breaking changes.

Known limitations: no classifier beyond `DummyClassifier` yet;
classification metrics do not accept sparse matrices; no sparse input, data
frames, `set_output` or metadata routing.

### 0.3.0

Regularized linear models, regression metrics and scalers. It is not
published on crates.io.

- `Ridge` with the `auto`, `cholesky` and `svd` solvers, scalar or
  per-target penalties, sample weights and multi-output targets, including
  the fallbacks of scikit-learn when the Cholesky factorization fails.
- `mean_absolute_error`, `mean_squared_error`, `root_mean_squared_error`,
  `mean_absolute_percentage_error`, `median_absolute_error`, `max_error`
  and `explained_variance_score`, all verified.
- `MinMaxScaler`, `MaxAbsScaler` and `RobustScaler`, with NaN handling and
  `partial_fit` where scikit-learn has it.
- Solvers in `ferrikit-numeric`: `solve_positive_definite`, the weighted
  percentile with averaging and `ndtri`.
- Compatibility inventory: 23 verified, 29 functionally implemented, 7 in
  progress, 8 unsupported and 518 not started, out of 585 symbols.

Breaking changes: `Error` and `Warning` gain a `LinAlg` variant; `svd` and
`lstsq` report non-convergence as `Error::LinAlg`.

Known limitations: eight estimators and nine metrics; `Ridge` without its
iterative solvers and `positive=True`; no sparse input, data frames,
`set_output` or metadata routing; float32 inputs are computed in f64.

### 0.2.0

First supervised estimators. It is not published on crates.io.

- `DummyRegressor` and `DummyClassifier`, with every strategy, sample
  weights and multi-output targets; `predict_proba` and `predict_log_proba`
  for the classifier.
- `LinearRegression`, including `positive=True`, sample weights and
  multi-output targets.
- `accuracy_score`, `r2_score` and the `score` methods of `RegressorMixin`
  and `ClassifierMixin`.
- `RandomState`, which reproduces the streams of the legacy NumPy generator,
  and `check_random_state`.
- Solvers in `ferrikit-numeric`: `svd` and `lstsq` built on `faer`, and
  `nnls`, a port of the solver of `scipy.optimize.nnls`.
- Compatibility inventory: 16 verified, 26 functionally implemented, 6 in
  progress, 8 unsupported and 529 not started, out of 585 symbols.

Breaking changes: `Label` gains the required methods `to_param` and
`from_param`.

Known limitations: four estimators and two metrics; no sparse input, data
frames, `set_output` or metadata routing; float32 inputs of
`LinearRegression` are solved in f64.

### 0.1.0

First release. It is not published on crates.io.

- `StandardScaler` for dense `f32` and `f64` input: `fit`, `partial_fit`,
  `transform`, `inverse_transform`, `fit_transform`,
  `get_feature_names_out`, sample weights and missing values.
- Estimator contract of `sklearn.base`: parameters by name, `clone`, the
  representation and tags.
- Errors and warnings of `sklearn.exceptions`.
- Dense input validation and target types from `sklearn.utils`.
- Compatibility inventory of the 585 public symbols of scikit-learn 1.9.1:
  14 verified, 20 functionally implemented, 8 in progress, 8 unsupported and
  535 not started.

Breaking changes: none, this is the first release.

Known limitations: no other estimator and no metric; no sparse input, data
frames, `set_output` or metadata routing.

## License

Apache License 2.0. Copyright 2026 Emilie PERETTI. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).

Parts of ferrikit are ports of scikit-learn, SciPy (including L-BFGS-B 3.0
and its Python wrapper), xsf, the Cephes Math Library, LAPACK and NumPy.
Their copyright notices and licenses are in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
