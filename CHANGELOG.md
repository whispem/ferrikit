# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Faster finiteness checks for every estimator, with a vectorizable first
  pass.
- Faster `MinMaxScaler` and `MaxAbsScaler`: the columns are reduced in one
  pass over the rows, and per-feature operations of all scalers run on
  contiguous rows. `MinMaxScaler` fit and transform goes from 3.9 to 1.05
  times the time of scikit-learn in `docs/benchmarks.md`.
- Faster discrete naive Bayes classifiers: feature counts and joint log
  likelihoods are matrix products of ndarray. `MultinomialNB` fit and
  predict goes from 4.2 to 1.3 times the time of scikit-learn; the results
  stay within the tolerances of the tests.
- The benchmark example takes a part of a workload name to run only the
  matching workloads.

## [0.12.0] - 2027-01-01

The four discrete naive Bayes classifiers, and a first measure of speed
against scikit-learn.

### Added

- `MultinomialNB`, `ComplementNB`, `BernoulliNB` and `CategoricalNB`, as
  `sklearn.naive_bayes`, in `ferrikit-linear` and re-exported as
  `ferrikit::naive_bayes`: `fit` and `partial_fit`, `alpha` as a number or
  one value per feature, `force_alpha`, `fit_prior`, `class_prior`,
  sample weights, `norm`, `binarize` and `min_categories`, with `predict`,
  `predict_proba`, `predict_log_proba`, `predict_joint_log_proba` and
  `score`.
- `tools/oracle/discrete_nb.py` and a test of 46 fits and 41 errors.
- Benchmarks of ferrikit against scikit-learn on eleven workloads:
  `crates/ferrikit/examples/benchmark.rs`, `tools/bench/sklearn_bench.py`,
  `tools/bench/run.sh`, and the measured results in `docs/benchmarks.md`.

## [0.11.0] - 2026-12-30

`GaussianNB`, `ColumnTransformer`, and model files in both directions:
models fitted in Rust now predict in scikit-learn.

### Added

- `ColumnTransformer` and `make_column_transformer`, as `sklearn.compose`,
  in `ferrikit-compose` and re-exported as `ferrikit::compose`: columns by
  position, slice or boolean mask, `"drop"` and `"passthrough"`,
  `remainder`, `transformer_weights`, `verbose_feature_names_out`,
  `transformers_`, `output_indices_` and `get_feature_names_out`, with the
  errors of scikit-learn. Column names and callables return
  `Unsupported`.
- `tools/oracle/column_transformer.py` and a test of 18 fits, a pipeline
  ending with `LogisticRegression`, 14 errors and the parameters.
- `Pipeline::get_feature_names_out`,
  `DynEstimator::dyn_get_feature_names_out` for the scalers and pipelines,
  and `ParamValue::Slice`.
- `GaussianNB`, as `sklearn.naive_bayes`, in `ferrikit-linear` and
  re-exported as `ferrikit::naive_bayes`: `fit` and `partial_fit`,
  `priors`, `var_smoothing`, sample weights, `predict`, `predict_proba`,
  `predict_log_proba`, `predict_joint_log_proba` and `score`, computed in
  the precision of the data in the order of NumPy.
- `tools/oracle/gaussian_nb.py` and a test of 15 fits, including
  `partial_fit` sequences and `float32` models, with the warnings and
  errors of scikit-learn.
- Model files written by ferrikit: `Estimator::model_file` gives the file
  of a fitted scaler, linear model, `GaussianNB`, nearest neighbors
  estimator or `Pipeline` of them, and `ModelFile::to_json` and `write`
  write it as the exporter does.
- `ferrikit_export.load`, `loads` and `from_dict` read a model file into a
  scikit-learn estimator, so that a model fitted in Rust predicts in
  Python.
- Model files for `GaussianNB`, in both directions.
- Tests that ferrikit writes back the files of the exporter, and a fixture
  of 14 models fitted by ferrikit that `tools/oracle/model_files.py` loads
  into scikit-learn and checks against the outputs of ferrikit.

## [0.10.0] - 2026-12-30

`NearestNeighbors`, and models of the nearest neighbors estimators trained
in Python that predict in Rust.

### Added

- `NearestNeighbors`, as `sklearn.neighbors`: `kneighbors` and
  `radius_neighbors` with or without `X`, with `sort_results`, and the
  `radius` parameter, with the warnings and errors of scikit-learn. Unsorted
  radius neighbors are in the order of their index.
- 9 fits of `NearestNeighbors` and 5 errors in `tools/oracle/kneighbors.py`.
- `predict_indexed` and `predict_proba_indexed` of `KNeighborsClassifier`
  and `predict_indexed` of `KNeighborsRegressor`: the predictions for the
  training samples, each without itself, as `predict(None)` in
  scikit-learn, compared on the 26 fits.
- Model files for `NearestNeighbors`, `KNeighborsRegressor` and
  `KNeighborsClassifier` fitted on one output, which hold the training
  samples, and the three in `ferrikit::model_file::load`. Loading checks
  that the parameters give the metric and fit method of the file.

## [0.9.0] - 2026-12-30

The first estimators of `sklearn.neighbors`, in the new crate
`ferrikit-neighbors`.

### Added

- The new crate `ferrikit-neighbors`, re-exported as `ferrikit::neighbors`,
  with `KNeighborsClassifier` and `KNeighborsRegressor` for dense input:
  `n_neighbors`, uniform and distance `weights`, the Minkowski metric for
  any `p > 0` and the Euclidean, Manhattan and Chebyshev metrics with their
  aliases, `p` in `metric_params`, `kneighbors` with or without `X`,
  multi-output targets, `predict`, `predict_proba` and `score`, with the
  warnings and errors of scikit-learn for every `algorithm`. Neighbors are
  found by an exact brute force search; other metrics and callables
  return `Unsupported`.
- `tools/oracle/kneighbors.py` and a test of 26 fits that compares the
  neighbors, distances, predictions, probabilities, scores, fitted
  attributes, warnings and errors, and the class mode reduction that
  scikit-learn uses for uniform votes by brute force.
- Both estimators in the dynamic layer, so a `Pipeline` can end with them.
- `ferrikit_core::multiclass::check_classification_targets` and
  `Warning::Syntax`, for `SyntaxWarning`.

## [0.8.0] - 2026-12-30

`Lasso` and `ElasticNet` come to ferrikit, with the coordinate descent of
scikit-learn ported iteration for iteration.

### Added

- `ElasticNet` and `Lasso`, fitted by coordinate descent for dense input
  in the precision of `X`, as `sklearn.linear_model`: `alpha`, `l1_ratio`,
  `fit_intercept`, sample weights, multi-output and column targets,
  `positive`, `warm_start`, cyclic and random `selection`, `coef_`,
  `intercept_`, `n_iter_`, `dual_gap_`, `predict` and `score`, with the
  warnings and errors of scikit-learn. `precompute=True` returns
  `Unsupported`.
- `tools/oracle/elastic_net.py` and a test of 26 fits that compares the
  numbers of iterations exactly, and the coefficients, intercepts, gaps,
  predictions, scores, warnings and errors.
- Model files for `ElasticNet` and `Lasso`, and both in
  `ferrikit::model_file::load` and the dynamic layer.
- `ferrikit_numeric::optimize::enet_coordinate_descent`, a port of the
  coordinate descent for the elastic net of scikit-learn 1.9.1 on dense
  data, with its duality gap, Gap Safe screening rules, random coordinate
  order and convergence warning, in the precision of the data.
- `ferrikit_core::pyfmt::format_exp`, for Python's `.6e` formatting.
- `tools/oracle/enet_coordinate_descent.py` and a test that calls the
  Cython function of scikit-learn on 23 problems (lasso, elastic net,
  ridge and least squares, positive, random order, warm starts, float32,
  runs that do not converge) and compares the coefficients, the gap, the
  number of iterations and the warnings.

### Changed

- The error for a model file of another estimator writes `an` before a
  vowel, as in "it holds an ElasticNet, not a Lasso".

## [0.7.0] - 2026-12-24

`sklearn.pipeline` comes to ferrikit: `Pipeline` and `make_pipeline`, with
the parameters, methods and errors of scikit-learn. Pipelines fitted with
scikit-learn, and five more estimators, can be loaded from model files.

### Added

- Model files for `LinearRegression`, `Ridge`, `MinMaxScaler`,
  `MaxAbsScaler` and `RobustScaler`: `python/ferrikit_export.py` exports
  them and their `from_model_file` constructors load them. `Ridge` models
  fitted with any solver can be loaded; their `solver_` and `n_iter_` are
  those of the file.
- Model files for `Pipeline`: `python/ferrikit_export.py` writes its fitted
  steps as model files of their own, `ModelFile::steps` reads them, and
  `ferrikit::model_file::load_pipeline` loads the pipeline, nested
  pipelines included. `ferrikit::model_file::load` loads any supported
  estimator as a `Box<dyn Estimator>`. `ModelFile::apply_params_except`
  sets the parameters other than the steps.
- The model file test covers 6 pipelines: classifiers with integer and
  string labels, a regressor with `None` and `"passthrough"` steps, a
  nested pipeline, transformers only and a float32 fit.
- `ModelFile::has` and `ModelFile::string`, for optional attributes such
  as `rank_`, which `LinearRegression` leaves unset with `positive=True`,
  and string attributes such as `solver_`.
- `ferrikit::pipeline::Pipeline` and `make_pipeline`, in the new
  `ferrikit-compose` crate, as `sklearn.pipeline`: steps with
  `"passthrough"` and `None`, the checks of `_validate_steps`, `get_params`
  and `set_params` with `<step>__<parameter>`, indexing, slicing and named
  steps, `fit`, `fit_transform`, `predict`, `predict_proba`,
  `predict_log_proba`, `decision_function`, `score`, `transform`,
  `inverse_transform`, `classes_`, `n_features_in_`, and
  `<step>__sample_weight` routing, with the errors of scikit-learn.
  Pipelines nest. `memory` and `verbose=True` return `Unsupported`, and
  `transform_input` the error of scikit-learn without metadata routing.
- `tools/oracle/pipeline.py` and a test that compare 15 fitted pipelines,
  their parameters, `make_pipeline` names, indexing and 40 errors with
  scikit-learn.
- `Error::Key`, for `KeyError`; `Estimator::python_module`,
  `Estimator::python_type` and `Estimator::clone_fitted`;
  `DynEstimator::has_method` and `Features::reborrow`.
- `ferrikit::base::dynamic`: the methods of an estimator with erased types,
  through `Estimator::as_dyn` and `Estimator::as_dyn_mut`, so that
  meta-estimators such as `Pipeline` can call the estimators they hold as
  `Box<dyn Estimator>`. Every estimator of ferrikit provides it, with the
  methods that `hasattr` finds on the same fitted scikit-learn estimator,
  the errors of scikit-learn for a missing target or an unexpected
  `sample_weight`, and an `InvalidType` error for labels of another type.
- The model file test covers 59 models: 22 scalers, 18 logistic
  regressions, 8 linear regressions and 11 ridge regressions, including
  float32 fits, rank-deficient features, one or two targets, and
  `partial_fit` after loading.

### Fixed

- `LogisticRegression` reports its default `intercept_scaling` as the
  integer `1` and `MinMaxScaler` its default `feature_range` as `(0, 1)`,
  as scikit-learn does, and both keep integers given by `set_params`.

### Changed

- Breaking: `ModelFile::expect` takes the optional attributes as a third
  argument.
- The `Float` trait has two more methods, `features` and
  `from_feature_array`; it is sealed, so no implementation outside ferrikit
  breaks. `Estimator` has new methods with default implementations.
- The new crate `ferrikit-compose` holds the meta-estimators; the
  `ferrikit` crate re-exports it as `ferrikit::pipeline`.

## [0.6.0] - 2026-12-16

Models fitted with scikit-learn can be loaded: a `StandardScaler` or a
`LogisticRegression` trained in Python predicts in Rust with the outputs of
scikit-learn. The library is built for WebAssembly in the CI.

### Added

- Model files: `python/ferrikit_export.py` exports a fitted scikit-learn
  `StandardScaler` or `LogisticRegression` to a JSON file, and
  `StandardScaler::from_model_file` and `LogisticRegression::from_model_file`
  load it, so that a model trained in Python predicts in Rust. The format is
  read by `ferrikit::model_file` with a JSON reader of its own, without new
  dependencies. Loading checks that the attributes are consistent with the
  parameters, and warns when the model was fitted with another version of
  scikit-learn than 1.9.1.
- A `wasm` job in the CI, which builds the library for `wasm32-wasip1` and
  `wasm32-unknown-unknown`. The tests do not run on these targets.
- A `Documentation examples` step in the CI, which runs the examples of
  the API documentation; `--all-targets` leaves them out.
- `tools/oracle/model_files.py` and a test that load exported models and
  compare their outputs with those of scikit-learn, for 9 scalers and 18
  logistic regressions with integer, float, boolean and string labels,
  float32 fits and the `lbfgs`, `newton-cholesky`, `liblinear` and `saga`
  solvers.

### Changed

- The readme explains what ferrikit is for: training in Python and
  predicting in Rust with the same results, or matching a Python reference
  from Rust. Speed is not the goal.
- The documentation of the `ferrikit` crate shows how to fit, predict and
  load a model fitted with scikit-learn, with examples that run as tests.

### Fixed

- `StandardScaler.partial_fit` after a fit whose sample count is shared by
  every feature starts, as scikit-learn, from that count cast to the dtype
  of the new counts: `int64` without sample weights, which truncates a sum
  of weights, and the dtype of `X` with them.

## [0.5.1] - 2026-12-15

The first version published on crates.io. The code is that of 0.5.0.

### Added

- Publication on crates.io: `ferrikit`, `ferrikit-core`, `ferrikit-numeric`,
  `ferrikit-metrics`, `ferrikit-preprocessing` and `ferrikit-linear`, with
  their readmes, licenses and notices. The tests and fixtures stay in the
  repository.
- A `Package` step in the CI, which builds and verifies the packages
  without uploading them.

### Changed

- The readme has an installation section, and the description of the
  `ferrikit` crate states the early stage of the port.

## [0.5.0] - 2026-12-15

The first classifier fitted by optimization: `LogisticRegression` with the
`lbfgs` solver, on a port of the L-BFGS-B solver of SciPy and the logistic
losses of scikit-learn. Nothing is published on crates.io.

### Added

- `THIRD_PARTY_LICENSES`, with the copyright notices and licenses of the
  code that ferrikit ports: scikit-learn, SciPy, L-BFGS-B 3.0 and its
  Python wrapper, xsf, Cephes, LAPACK and NumPy. `NOTICE`, the readme and
  the ported modules refer to it.
- `ferrikit_numeric::optimize::minimize_lbfgsb`, a port of the L-BFGS-B
  code and driver of `scipy.optimize.minimize(method="L-BFGS-B")`, with
  bounds and the options `maxcor`, `ftol`, `gtol`, `maxfun`, `maxiter` and
  `maxls`.
- `ferrikit_numeric::reduce::pairwise_sum`, the summation order of
  `numpy.sum`.
- `LogisticRegression` with the `lbfgs` solver: binary and multinomial
  fits, `C`, `fit_intercept`, `tol`, `max_iter`, `class_weight`, sample
  weights, `warm_start`, float32 and float64 features, `decision_function`,
  `predict`, `predict_proba`, `predict_log_proba` and `score`. The other
  solvers are not supported yet.
- `ParamValue::Dict`, for parameters such as `class_weight` that take a
  dict.
- `ferrikit_linear::loss`: `HalfBinomialLoss`, `HalfMultinomialLoss` and
  `LinearModelLoss`, the logistic losses and their gradients that
  `LogisticRegression` is fitted with, as the private modules
  `sklearn._loss.loss` and `sklearn.linear_model._linear_loss`.

### Changed

- The readme states the progress of the port first, explains what ferrikit
  is for and how its results are verified.

### Known limitations

- Estimators: `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`,
  `RobustScaler`, `DummyRegressor`, `DummyClassifier`, `LinearRegression`,
  `Ridge` and `LogisticRegression`.
- `LogisticRegression` supports only the `lbfgs` solver, with the L2
  penalty or none. On ill-conditioned problems its solutions agree with
  scikit-learn only to the stopping tolerance.
- `Ridge` supports the `auto`, `cholesky` and `svd` solvers only, without
  `positive=True`.
- Sparse input, data frames, `set_output` and metadata routing are not
  supported.
- See the compatibility matrix for the status of every symbol.

## [0.4.0] - 2026-12-14

Classification metrics: confusion matrices, balanced accuracy, precision,
recall, F-scores and the logistic loss. Nothing is published on crates.io.

### Added

- `confusion_matrix` with `labels`, `sample_weight` and `normalize`,
  `multilabel_confusion_matrix` with `samplewise`, and
  `balanced_accuracy_score` with `adjusted`.
- `precision_recall_fscore_support`, `precision_score`, `recall_score`,
  `f1_score` and `fbeta_score`, with every `average` and `zero_division`
  option, configured by `PrfOptions`.
- `log_loss` with `normalize`, `sample_weight` and `labels`.

### Known limitations

- Estimators: `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`,
  `RobustScaler`, `DummyRegressor`, `DummyClassifier`, `LinearRegression`
  and `Ridge`. No classifier beyond `DummyClassifier` yet.
- Classification metrics do not accept sparse matrices.
- `Ridge` supports the `auto`, `cholesky` and `svd` solvers only, without
  `positive=True`.
- Sparse input, data frames, `set_output` and metadata routing are not
  supported.
- float32 inputs are computed in f64.
- See the compatibility matrix for the status of every symbol.

## [0.3.0] - 2026-12-11

Regularized linear models, regression metrics and scalers: `Ridge`, seven
regression error metrics, `MinMaxScaler`, `MaxAbsScaler` and
`RobustScaler`. Nothing is published on crates.io.

### Added

- `Error::LinAlg` for `LinAlgError` and `Warning::LinAlg` for
  `LinAlgWarning`.
- `ferrikit_numeric::linalg::solve_positive_definite`, as
  `scipy.linalg.solve(assume_a="pos")`.
- `Ridge` for dense input with the `auto`, `cholesky` and `svd` solvers,
  exposed as `ferrikit::linear_model`. The other solvers and
  `positive=True` are not supported yet.
- `mean_absolute_error`, `mean_squared_error`, `root_mean_squared_error`,
  `mean_absolute_percentage_error`, `median_absolute_error`, `max_error`
  and `explained_variance_score`.
- `ferrikit_numeric::stats::weighted_percentile_average`, the weighted
  percentile with averaging of `_weighted_percentile`.
- `MinMaxScaler`, `MaxAbsScaler` and `RobustScaler` for dense input,
  exposed as `ferrikit::preprocessing`.
- `ferrikit_numeric::special::ndtri`, a port of the Cephes function behind
  `scipy.special.ndtri` and `scipy.stats.norm.ppf`.

### Fixed

- `ParamValue::expect_bool` reports the message of the `boolean` constraint
  of scikit-learn 1.9.1, which also names `numpy.bool`. `StandardScaler`
  and the other scalers use it.

### Changed

- `svd` and `lstsq` report a decomposition that does not converge as
  `Error::LinAlg` instead of `Error::InvalidInput`.

### Breaking changes

- `Error` and `Warning` gain a `LinAlg` variant. Exhaustive `match`
  expressions on them outside ferrikit must handle it.
- `svd` and `lstsq` return `Error::LinAlg` instead of
  `Error::InvalidInput` when a decomposition does not converge.

### Known limitations

- Estimators: `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`,
  `RobustScaler`, `DummyRegressor`, `DummyClassifier`, `LinearRegression`
  and `Ridge`. Metrics: `accuracy_score` and the regression metrics.
- `Ridge` supports the `auto`, `cholesky` and `svd` solvers only, without
  `positive=True`.
- Sparse input, data frames, `set_output` and metadata routing are not
  supported.
- float32 inputs are computed in f64.
- Estimator representations are always on one line.
- See the compatibility matrix for the status of every symbol.

## [0.2.0] - 2026-12-10

First supervised estimators: `DummyRegressor`, `DummyClassifier` and
`LinearRegression`, with the metrics, solvers and random numbers they need.
Nothing is published on crates.io.

### Added

- `RandomState`, a reimplementation of the legacy NumPy generator that
  reproduces its streams: integer and array seeding, `random_sample`,
  `standard_normal`, `normal`, `uniform`, `randint`, `shuffle`,
  `permutation` and `choice`.
- `check_random_state` with `Seed` and `SharedRandomState`, exposed under
  `ferrikit::utils`.
- `Error::Overflow` for `OverflowError`.
- `ferrikit-metrics` crate with `accuracy_score` and `r2_score`, exposed as
  `ferrikit::metrics`.
- `Error::ZeroDivision` for `ZeroDivisionError`.
- `check_array_1d_or_2d` for one- and two-dimensional inputs.
- Supervised capability traits `FitSupervised`, `Predict` and `Score`.
- `Error::Index` for `IndexError`.
- `ferrikit-numeric` crate with `average`, `median`, `percentile` and
  `weighted_percentile`.
- `regressor_score`, the `score` method of `RegressorMixin`.
- `ferrikit-linear` crate with `DummyRegressor`, exposed as
  `ferrikit::dummy`.
- `RandomState::binomial` and `RandomState::multinomial`, reproducing the
  NumPy streams.
- `ParamValue::RandomState`, so that a shared `RandomState` can be passed
  as a parameter, and `Label` conversions to and from parameter values.
- `PredictProba` capability trait and `Probabilities`, exposed under
  `ferrikit::base`.
- `classifier_score`, the `score` method of `ClassifierMixin`.
- `DummyClassifier` with every strategy, `predict_proba`,
  `predict_log_proba` and `score`.
- `ferrikit_numeric::linalg` with `svd` and `lstsq`, built on `faer`.
- `check_sample_weight_with` and `SampleWeightOptions`, for
  `ensure_non_negative`.
- `ferrikit_numeric::optimize::nnls`, a port of the Lawson-Hanson solver
  of `scipy.optimize.nnls`.
- `Error::Runtime` for `RuntimeError`.
- `LinearRegression` for dense input, including `positive=True`, exposed as
  `ferrikit::linear_model`.

### Changed

- Regenerating the fixtures requires NumPy 2.5.5 and SciPy 1.18.1, pinned in
  `tools/inventory/requirements.txt`, and therefore Python 3.12 or later.

### Breaking changes

- `Label` gains the required methods `to_param` and `from_param`. Types
  outside ferrikit that implement `Label` must add them.

### Known limitations

- Estimators: `StandardScaler`, `DummyRegressor`, `DummyClassifier` and
  `LinearRegression`. Metrics: `accuracy_score` and `r2_score`.
- Sparse input, data frames, `set_output` and metadata routing are not
  supported.
- float32 inputs of `LinearRegression` are solved in f64.
- Estimator representations are always on one line.
- See the compatibility matrix for the status of every symbol.

## [0.1.0] - 2026-12-09

First release. Dense `StandardScaler` and the core of the estimator API.
Nothing is published on crates.io.

### Added

- Compatibility inventory of the 585 public symbols of scikit-learn 1.9.1.
- Parity criteria for the `verified` status.
- Architecture document.
- Cargo workspace with the `ferrikit` and `ferrikit-core` crates, pinned to
  Rust 1.97 and edition 2024.
- Continuous integration for formatting, lints, tests, documentation and
  inventory freshness.
- Apache-2.0 license and notice.
- `ferrikit_core::Error`, with variants for `NotFittedError`,
  `InvalidParameterError`, `ValueError`, `TypeError`, `NotImplementedError`
  and unsupported features.
- `ferrikit_core::Warning`, covering the warning classes of
  `sklearn.exceptions` and the built-in `UserWarning`, `RuntimeWarning` and
  `FutureWarning`.
- `warn`, `capture_warnings` and `set_warning_handler`.
- Differential test fixtures generated from scikit-learn 1.9.1 by
  `tools/oracle`, checked in CI.
- `ferrikit_core::Estimator`, with `get_params`, `set_params`, `repr` and
  `clone_unfitted`, and `ParamValue` and `Param` for parameters by name.
- `clone`, `is_classifier`, `is_regressor`, `is_clusterer` and
  `is_outlier_detector`.
- `Tags`, `InputTags`, `TargetTags`, `TransformerTags`, `ClassifierTags`,
  `RegressorTags`, `EstimatorType`, `get_tags` and the tag changes of the
  scikit-learn mixins.
- `Error::Attribute` for `AttributeError`.
- `ferrikit_core::pyfmt`, Python `repr` formatting of floats, strings and
  booleans.
- `ferrikit::base`, `ferrikit::exceptions` and `ferrikit::utils` modules in the
  facade crate.
- `Float` for `f32` and `f64` features and `Label` for target values, with
  the sorting of `numpy.unique`.
- Dense input validation: `assert_all_finite`, `check_array`, `check_x_y`,
  `check_consistent_length`, `column_or_1d`, `check_scalar` and
  `check_symmetric`.
- `type_of_target`, `is_multilabel` and `unique_labels`.
- `ferrikit::utils::validation` and `ferrikit::utils::multiclass` in the facade.
- Capability traits `Fit`, `PartialFit`, `Transform`, `InverseTransform`,
  `FitTransform` and `FeatureNamesOut`, and `Estimator::is_fitted`.
- `check_is_fitted`, `check_n_features`, `check_sample_weight` and
  `check_feature_names_in`.
- `ferrikit-preprocessing` crate with `StandardScaler`, exposed as
  `ferrikit::preprocessing`.
- `ferrikit-testing` crate with fixture decoding and tolerance assertions for
  tests.

### Known limitations

- `StandardScaler` is the only estimator. No metric is implemented.
- Sparse input, data frames, `set_output` and metadata routing are not
  supported.
- Estimator representations are always on one line.
- See the compatibility matrix for the status of every symbol.

[Unreleased]: https://github.com/whispem/ferrikit/compare/v0.12.0...HEAD
[0.12.0]: https://github.com/whispem/ferrikit/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/whispem/ferrikit/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/whispem/ferrikit/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/whispem/ferrikit/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/whispem/ferrikit/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/whispem/ferrikit/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/whispem/ferrikit/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/whispem/ferrikit/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/whispem/ferrikit/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/whispem/ferrikit/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/whispem/ferrikit/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/whispem/ferrikit/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/whispem/ferrikit/releases/tag/v0.1.0
