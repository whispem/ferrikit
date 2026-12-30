//! Meta-estimators of ferrikit: estimators built from other estimators.
//!
//! This crate holds `sklearn.pipeline` and `ColumnTransformer` of
//! `sklearn.compose` so far; `multiclass`, `multioutput` and `frozen` will
//! join them. See `docs/architecture.md` in the repository.

pub mod compose;
pub mod pipeline;
