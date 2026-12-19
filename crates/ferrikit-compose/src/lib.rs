//! Meta-estimators of ferrikit: estimators built from other estimators.
//!
//! This crate holds `sklearn.pipeline` so far; `compose`, `multiclass`,
//! `multioutput` and `frozen` will join it. See `docs/architecture.md` in
//! the repository.

pub mod pipeline;
