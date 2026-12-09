"""Write reference outputs of sklearn.exceptions for the ferrikit-core tests.

Usage:
    python exceptions.py OUTPUT_JSON
"""

import inspect
import json
import sys
import warnings

import numpy as np
import sklearn
from sklearn import exceptions
from sklearn.svm import LinearSVC

REFERENCE_VERSION = "1.9.1"


def not_fitted_message():
    try:
        LinearSVC().predict(np.array([[1.0, 2.0], [2.0, 3.0]]))
    except exceptions.NotFittedError as error:
        return {"estimator": "LinearSVC", "message": str(error)}
    raise AssertionError("LinearSVC.predict did not raise NotFittedError")




def defined_classes():
    return sorted(
        name
        for name, obj in vars(exceptions).items()
        if inspect.isclass(obj)
        and issubclass(obj, BaseException)
        and obj.__module__ == exceptions.__name__
    )


def inconsistent_version():
    fields = {
        "estimator_name": "StandardScaler",
        "current_sklearn_version": "1.9.1",
        "original_sklearn_version": "1.6.0",
    }
    warning = exceptions.InconsistentVersionWarning(**fields)
    return {"fields": fields, "str": str(warning)}


def estimator_check_failed(expected_to_fail):
    estimator = LinearSVC(C=2.0)
    fields = {
        "check_name": "check_fit2d_1sample",
        "exception": "boom",
        "status": "failed",
        "expected_to_fail": expected_to_fail,
        "expected_to_fail_reason": "known issue",
    }
    warning = exceptions.EstimatorCheckFailedWarning(
        estimator=estimator,
        check_name=fields["check_name"],
        exception=ValueError(fields["exception"]),
        status=fields["status"],
        expected_to_fail=fields["expected_to_fail"],
        expected_to_fail_reason=fields["expected_to_fail_reason"],
    )
    return {"estimator": repr(estimator), "fields": fields, "str": str(warning)}


def main():
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(f"scikit-learn {REFERENCE_VERSION} is required")
    warnings.simplefilter("error")
    output = {
        "sklearn_version": sklearn.__version__,
        "not_fitted": not_fitted_message(),
        "classes": defined_classes(),
        "inconsistent_version": inconsistent_version(),
        "estimator_check_failed": [
            estimator_check_failed(True),
            estimator_check_failed(False),
        ],
    }
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(output, file, indent=1, sort_keys=True, ensure_ascii=False)
        file.write("\n")


if __name__ == "__main__":
    main()
