# Architecture

Status: accepted.

## Toolchain

- Rust edition 2024.
- Minimum supported Rust version: 1.97. The toolchain is pinned to 1.97.0 in
  `rust-toolchain.toml` so that local runs and CI use the same compiler.
- All builds and tests use `--locked`.

## Runtime constraints

- The library is pure Rust. No C, C++, Fortran, Cython or Python code is
  needed to build or run it.
- BLAS and LAPACK bindings are excluded for this reason. Linear algebra comes
  from a pure Rust crate.
- Python is used only outside the library: by development tools, the
  inventory generator and the scripts that produce reference fixtures for
  differential tests, and by `python/ferrikit_export.py`, which exports
  models fitted with scikit-learn to model files that ferrikit loads.

## Workspace

The workspace groups scikit-learn modules by dependency, not one crate per
module. A crate is created when its first brick starts. Empty crates are not
created in advance.

| Crate | scikit-learn modules |
|---|---|
| `ferrikit` | Facade. Re-exports every module under its scikit-learn name. |
| `ferrikit-core` | `base`, `exceptions`, configuration, `utils` (validation, tags, multiclass utilities), random state, data types, model files and estimators called through trait objects (ferrikit extensions) |
| `ferrikit-numeric` | Linear algebra adapters, optimisers (L-BFGS, coordinate descent, line search), special functions, statistics |
| `ferrikit-metrics` | `metrics` |
| `ferrikit-model-selection` | `model_selection` |
| `ferrikit-compose` | `pipeline`, `compose`, `multiclass`, `multioutput`, `frozen` |
| `ferrikit-preprocessing` | `preprocessing`, `impute`, `feature_selection`, `feature_extraction` |
| `ferrikit-linear` | `linear_model`, `svm`, `kernel_ridge`, `discriminant_analysis`, `naive_bayes`, `isotonic`, `dummy`, `calibration` |
| `ferrikit-tree` | `tree`, `ensemble` |
| `ferrikit-neighbors` | `neighbors`, `semi_supervised` |
| `ferrikit-cluster` | `cluster`, `mixture`, `covariance` |
| `ferrikit-decomposition` | `decomposition`, `manifold`, `cross_decomposition`, `random_projection`, `kernel_approximation`, `gaussian_process` |
| `ferrikit-neural-network` | `neural_network` |
| `ferrikit-inspection` | `inspection` |
| `ferrikit-datasets` | `datasets` |
| `ferrikit-testing` | Test helpers: tolerance assertions, fixture loading. Not published. |

Dependency rules:

- Every crate may depend on `ferrikit-core` and `ferrikit-numeric`.
- Estimator crates may depend on `ferrikit-metrics`, because the `score`
  methods of the scikit-learn mixins call metrics.
- Algorithm crates do not depend on each other, except where scikit-learn
  does (for example `ensemble` on `tree`). Each exception is listed in the
  crate manifest description.
- `ferrikit-compose` and `ferrikit-model-selection` work on trait objects and
  do not depend on algorithm crates.
- Only the facade depends on every crate.

The grouping can change before 1.0.0 if a dependency makes it wrong. Such a
change is recorded in this document.

## Estimator model

scikit-learn estimators are mutable objects: `fit` stores the fitted state in
the estimator, and `clone` copies only the parameters. Meta-estimators
(`Pipeline`, `GridSearchCV`, `ColumnTransformer`) set parameters by name and
fit estimators whose type is known only at runtime.

ferrikit keeps this model:

- An estimator is a struct with parameter fields and a private fitted state.
  It implements the `Estimator` trait.
- `fit` replaces the fitted state. A failed `fit` leaves the estimator
  unfitted.
- Methods that need a fitted state return `Error::NotFitted` when it is
  absent. Fitted attributes are read through methods that return the same
  error.
- An implementor lists its parameters with `params()`, each with its current
  and default value, and sets one parameter with `set_param`. A parameter
  that holds an estimator is exposed for nested access with
  `nested_estimator_mut`.
- The trait provides `get_params(deep)`, `set_params` with nested names such
  as `svc__C`, and `repr()`, with the ordering, error messages and
  representation rules of scikit-learn. Values are `ParamValue`, an enum of
  the Python types used by parameters.
- `set_param` checks the type of the value, because fields are typed.
  scikit-learn checks types in `fit`. Value ranges are checked in `fit`, as in
  scikit-learn.
- `clone_unfitted()` returns a copy with the same parameters and no fitted
  state, as `sklearn.base.clone` does.
- Capabilities are traits generic over the float type of the features:
  `Fit`, `PartialFit`, `Transform`, `InverseTransform`, `FitTransform` and
  `FeatureNamesOut`, and for supervised estimators `FitSupervised`, `Predict`
  and `Score`. `PredictProba` and `DecisionFunction` come with the first
  classifiers. Each trait is object
  safe so that meta-estimators can hold `Box<dyn ...>`, and methods return
  `Result<()>` instead of `&mut Self` for that reason.
- `Fit` takes the features only, as unsupervised `fit(X, y=None)`.
  `FitSupervised` takes the features and a target. Targets and predictions
  are arrays of any dimension: `(n_samples,)` for one output and
  `(n_samples, n_outputs)` for several, as in scikit-learn.
- The `score` methods of `ClassifierMixin` and `RegressorMixin` are helper
  functions of `ferrikit-metrics`, such as `regressor_score`, that the
  estimators call from their `Score` implementation. Optional fit arguments such as
  `sample_weight` are inherent methods of the estimators that accept them,
  for example `fit_with_sample_weight`, until metadata routing is designed.
- Fitted attributes are methods named after the attribute without the
  trailing underscore, such as `mean()` for `mean_`.
- Estimator tags (`__sklearn_tags__`) are a `Tags` struct returned by
  `Estimator::tags`. The changes made by each scikit-learn mixin are methods
  of `Tags`, applied from the mixin closest to `BaseEstimator` outwards.

A typestate design (one type before fitting, one after) was considered and
rejected: it does not support setting parameters by name on estimators of
unknown type, which grid search and pipelines need.

## Data

- Dense arrays use `ndarray`. Inputs are views (`ArrayView1`, `ArrayView2`).
  Outputs are owned arrays.
- Floating-point code is generic over a sealed `Float` trait implemented for
  `f32` and `f64`, because scikit-learn preserves `float32` for many
  estimators. Where scikit-learn converts to `float64`, ferrikit does the
  same.
- Missing values are `NaN`, as in scikit-learn.
- Sparse inputs use a CSR and CSC type defined in `ferrikit-core`. The choice
  between an own type and the `sprs` crate is made in the first brick that
  needs sparse data.
- Class labels and targets are generic over a `Label` trait, implemented
  for booleans, integers, floats and strings. Labels are ordered with
  `Label::label_cmp`, a total order that matches `numpy.unique`, so float
  labels work although `f64` is not `Ord`. `classes_` is sorted, as in
  scikit-learn.
- Validation functions take typed arrays. The dtype, order and dimension
  options of scikit-learn are expressed by the argument types, and the
  functions check values and shapes only.
- Heterogeneous tabular input (columns of different types, as in a pandas
  DataFrame) is needed by `ColumnTransformer` and the categorical encoders.
  Its representation is decided in the first brick that needs it.

## Numerical libraries

| Need | Choice | Reason |
|---|---|---|
| Arrays | `ndarray` 0.17 | Standard n-dimensional array type in Rust; views and slicing; MIT or Apache-2.0 |
| Linear algebra | `faer` 0.24 | Pure Rust decompositions (Cholesky, LU, QR, SVD, eigen); MIT |
| Array interop | `faer-ext` 0.8 with the `ndarray` feature | Views between `ndarray` and `faer`; MIT |
| Parallelism | `rayon` 1 | Work stealing; also used by `faer` |
| Errors | `thiserror` 2 | Derives `std::error::Error` without runtime cost |
| Serialization | `serde` 1, optional feature | Saving fitted models |
| Property tests | `proptest` 1, dev only | Shrinking of failing inputs |
| Benchmarks | `criterion` 0.8, dev only | Statistical measurement; added with the first benchmark |

Rejected:

- `ndarray-linalg`: depends on LAPACK.
- `nalgebra`: oriented to small fixed-size matrices; slower on large dense
  decompositions than `faer`.
- `linfa`: a different API and scope; ferrikit needs its own estimator model.

`faer-ext` converts `ndarray` views to `faer` views. The conversion is
done in `ferrikit-numeric`. A unit test of `ferrikit_numeric::linalg`
checks that standard and Fortran layouts are converted without a copy.

`faer` is used without its default features, so its routines run on one
thread and give the same results on every run. Whether to enable its
`rayon` feature is decided with the parallelism of the estimators.

## Random numbers

scikit-learn draws random numbers with NumPy `RandomState` (MT19937 and the
legacy distribution algorithms). NumPy froze the `RandomState` stream under
NEP 19.

Decision: ferrikit implements MT19937 and the legacy `RandomState` methods
used by scikit-learn, with the same seeding, in `ferrikit_core::random`.

Reason: with the same seed, `train_test_split`, `KFold(shuffle=True)`,
`KMeans` initialisation and the other randomised steps give the same results
as scikit-learn. Differential tests of randomised estimators become exact
comparisons instead of statistical ones.

Implemented: integer and array seeding, `random_sample`, `standard_normal`
(polar method with the cached second value), `normal`, `uniform`, `randint`
(masked rejection, including the 32-bit and 64-bit paths), `shuffle`,
`permutation` and `choice` with and without replacement and probabilities.
Other distributions (`binomial`, `poisson`, `multivariate_normal`, and so on)
are added with the first estimator that needs them. Each method is compared
value for value with NumPy 2.5.5.

`random_state` is a `Seed`: `None` uses a process-wide generator seeded from
operating system entropy, as `numpy.random.mtrand._rand`; an integer creates a
new generator; a shared generator (`Arc<Mutex<RandomState>>`) is used as is,
so that several estimators can draw from the same stream as in
scikit-learn.

## Errors and warnings

- One error enum in `ferrikit-core`, with variants that correspond to
  scikit-learn exception classes: `InvalidParameter`, `InvalidInput`,
  `Type`, `NotFitted`, `Unsupported`, and others as needed.
- `Unsupported` is returned by every option or method that is not
  implemented. It names the symbol and the option.
- Warnings (`ConvergenceWarning`, `DataConversionWarning`, and others) are
  values of a `Warning` enum, emitted with `warn`.
- `capture_warnings` records the warnings emitted on the current thread
  while a closure runs, as `warnings.catch_warnings(record=True)` does.
  Scopes nest; a warning is recorded by the innermost scope only.
- Warnings outside a capture scope go to a process-wide handler set with
  `set_warning_handler`. The default handler writes them to standard error.
  Unlike Python, it does not deduplicate repeated warnings.
- Warnings emitted on rayon worker threads are forwarded to the calling
  thread by the parallelism layer. Until it exists, a capture scope records
  only the warnings of its own thread.

## Configuration

`set_config`, `get_config` and `config_context` map to a thread-local
configuration with a scope guard. Rayon worker threads receive the
configuration of the calling thread.

## Parallelism

- `n_jobs` maps to a rayon thread pool. Parallelism is enabled by the default
  `parallel` feature and can be disabled.
- Results must not depend on the number of threads. Reductions that would
  depend on it are done in a fixed order.

## Differential tests

- `tools/oracle/` contains Python scripts that run scikit-learn 1.9.1 on fixed
  inputs and write the results to `tests/fixtures/` as JSON. Floats are
  written with shortest round-trip representation.
- Fixtures are committed. The Rust test suite reads them and does not need
  Python.
- CI regenerates the fixtures and compares them with the committed ones
  using `tools/oracle/compare_fixtures.py`. Strings, integers and structure
  must be identical. Floats may differ by a relative 1e-12, because
  scikit-learn uses BLAS for some reductions and BLAS sums in an order that
  depends on the CPU.

## CI

GitHub Actions on every push and pull request:

- `cargo fmt --all --check`
- `cargo clippy --workspace --all-targets --locked -- -D warnings`
- `cargo test --workspace --all-targets --locked`
- `cargo doc --workspace --no-deps --locked` with `-D warnings`
- regeneration of the inventory, checked against the committed files

## Open decisions

| Decision | Settled in |
|---|---|
| Sparse matrix type: own type or `sprs` | First brick with sparse input |
| Representation of heterogeneous tabular data | First brick with `ColumnTransformer` or categorical encoders |
| Format of saved models | First release that offers serialization |
