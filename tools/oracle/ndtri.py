"""Write reference outputs of scipy.special.ndtri.

Usage:
    python ndtri.py OUTPUT_JSON
"""

import json
import math
import sys

import numpy as np
import scipy
from scipy.special import ndtri

REFERENCE_VERSION = "1.18.1"


def scalar(value):
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def points():
    # Every branch: the central region, both tails with z below and above 8,
    # the bounds and values outside the domain.
    central = np.linspace(0.14, 0.86, 37)
    tails = np.logspace(-300, np.log10(0.135), 60)
    values = list(central) + list(tails) + list(1.0 - tails[tails > 1e-16])
    values += [0.0, 1.0, 0.5, 0.135335283236612691, 1.0 - 0.135335283236612691, -0.1, 1.5, 5e-324]
    return values


def main():
    if scipy.__version__ != REFERENCE_VERSION:
        sys.exit(f"SciPy {REFERENCE_VERSION} is required")
    cases = [{"y": scalar(float(y)), "ndtri": scalar(float(ndtri(y)))} for y in points()]
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump({"scipy_version": scipy.__version__, "cases": cases}, file, indent=1, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
