# ferrikit-linear

This crate is the linear and baseline estimators of ferrikit, a reimplementation of scikit-learn in Rust whose
results are checked against scikit-learn 1.9.1.

It contains `LinearRegression`, `Ridge` and `LogisticRegression` of `sklearn.linear_model`, `DummyClassifier` and `DummyRegressor` of `sklearn.dummy`, and the logistic losses they are fitted with.

Most users should depend on the [`ferrikit`](https://crates.io/crates/ferrikit)
crate, which re-exports this one under the module paths of scikit-learn.
The project is at an early stage; its readme, compatibility matrix and
verification method are in the
[repository](https://github.com/whispem/ferrikit).

## License

Apache License 2.0. Copyright 2026 Emilie PERETTI. Parts of the crate are
ports of BSD and MIT licensed code; their notices are in `NOTICE` and
`THIRD_PARTY_LICENSES`.
