# ferrikit

ferrikit is a reimplementation of scikit-learn in Rust.

The target is functional parity with the public API of scikit-learn 1.9.1:
the same estimators, preprocessing, metrics, model selection, pipelines and
reproducibility rules. The library is pure Rust and does not need Python at
runtime.

## Status

Nine estimators are implemented for dense input: `StandardScaler`,
`MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `DummyRegressor`,
`DummyClassifier`, `LinearRegression`, `Ridge` (with the `auto`,
`cholesky` and `svd` solvers) and `LogisticRegression` (with the `lbfgs`
solver). The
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
Nothing is published on crates.io.

The status of every scikit-learn symbol is in the
[compatibility matrix](docs/inventory/compatibility-matrix.md).

## Reference version

ferrikit follows scikit-learn 1.9.1, commit
`866c0f51e7560ef0303cbcc5f159df5382ea9e3f`. The reference is frozen. A change
of reference version is a documented migration.

## Documentation

- [Architecture](docs/architecture.md)
- [Parity criteria](docs/parity-criteria.md)
- [Compatibility inventory](docs/inventory/README.md)
- [Changelog](CHANGELOG.md)

## Requirements

- Rust 1.97 or later. The repository pins 1.97.0 in `rust-toolchain.toml`.
- Python 3.12 or later, NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.9.1,
  only to regenerate the inventory (`tools/inventory`) and the differential
  test fixtures (`tools/oracle/regenerate.sh`).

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

## Building and testing

```sh
cargo test --workspace --all-targets --locked
```

## Known limitations

- Only `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`,
  `DummyRegressor`, `DummyClassifier`, `LinearRegression`, `Ridge` and
  `LogisticRegression` are implemented among the estimators, and only `accuracy_score`,
  `balanced_accuracy_score`, the confusion matrices, precision, recall,
  F-scores, `log_loss` and the regression metrics among the metrics.
- `Ridge` supports the `auto`, `cholesky` and `svd` solvers only, without
  `positive=True`.
- `LogisticRegression` supports the `lbfgs` solver only, with the L2 penalty
  or none. On ill-conditioned problems its solutions agree with
  scikit-learn only to the stopping tolerance.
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
