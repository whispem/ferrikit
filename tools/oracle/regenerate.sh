#!/bin/sh
# Regenerates every differential test fixture from scikit-learn 1.9.1.
# PYTHON selects the interpreter; it must have tools/inventory/requirements.txt installed.
set -eu
python="${PYTHON:-python3}"
cd "$(dirname "$0")/../.."
"$python" tools/oracle/exceptions.py crates/ferrikit-core/tests/fixtures/exceptions.json
"$python" tools/oracle/base.py crates/ferrikit-core/tests/fixtures/base.json
"$python" tools/oracle/validation.py crates/ferrikit-core/tests/fixtures/validation.json
"$python" tools/oracle/random_state.py crates/ferrikit-core/tests/fixtures/random_state.json
"$python" tools/oracle/lstsq.py crates/ferrikit-numeric/tests/fixtures/lstsq.json
"$python" tools/oracle/nnls.py crates/ferrikit-numeric/tests/fixtures/nnls.json
"$python" tools/oracle/lbfgsb.py crates/ferrikit-numeric/tests/fixtures/lbfgsb.json
"$python" tools/oracle/pairwise_sum.py crates/ferrikit-numeric/tests/fixtures/pairwise_sum.json
"$python" tools/oracle/solve_positive_definite.py crates/ferrikit-numeric/tests/fixtures/solve_positive_definite.json
"$python" tools/oracle/ndtri.py crates/ferrikit-numeric/tests/fixtures/ndtri.json
"$python" tools/oracle/metrics.py crates/ferrikit-metrics/tests/fixtures/metrics.json
"$python" tools/oracle/regression_metrics.py crates/ferrikit-metrics/tests/fixtures/regression_metrics.json
"$python" tools/oracle/confusion.py crates/ferrikit-metrics/tests/fixtures/confusion.json
"$python" tools/oracle/prf.py crates/ferrikit-metrics/tests/fixtures/prf.json
"$python" tools/oracle/log_loss.py crates/ferrikit-metrics/tests/fixtures/log_loss.json
"$python" tools/oracle/standard_scaler.py crates/ferrikit-preprocessing/tests/fixtures/standard_scaler.json
"$python" tools/oracle/scalers.py crates/ferrikit-preprocessing/tests/fixtures/scalers.json
"$python" tools/oracle/dummy_regressor.py crates/ferrikit-linear/tests/fixtures/dummy_regressor.json
"$python" tools/oracle/dummy_classifier.py crates/ferrikit-linear/tests/fixtures/dummy_classifier.json
"$python" tools/oracle/linear_regression.py crates/ferrikit-linear/tests/fixtures/linear_regression.json
"$python" tools/oracle/ridge.py crates/ferrikit-linear/tests/fixtures/ridge.json
"$python" tools/oracle/linear_loss.py crates/ferrikit-linear/tests/fixtures/linear_loss.json
"$python" tools/oracle/logistic_regression.py crates/ferrikit-linear/tests/fixtures/logistic_regression.json
"$python" tools/oracle/model_files.py crates/ferrikit/tests/fixtures/model_files.json
"$python" tools/oracle/pipeline.py crates/ferrikit/tests/fixtures/pipeline.json
"$python" tools/oracle/enet_coordinate_descent.py crates/ferrikit-numeric/tests/fixtures/enet_coordinate_descent.json
"$python" tools/oracle/elastic_net.py crates/ferrikit-linear/tests/fixtures/elastic_net.json
"$python" tools/oracle/kneighbors.py crates/ferrikit-neighbors/tests/fixtures/kneighbors.json
"$python" tools/oracle/gaussian_nb.py crates/ferrikit-linear/tests/fixtures/gaussian_nb.json
"$python" tools/oracle/column_transformer.py crates/ferrikit/tests/fixtures/column_transformer.json
"$python" tools/oracle/discrete_nb.py crates/ferrikit-linear/tests/fixtures/discrete_nb.json
