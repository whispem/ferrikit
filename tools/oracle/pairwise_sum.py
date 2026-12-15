"""Write reference outputs of numpy.sum over contiguous float arrays.

Arrays are written as objects with their shape, dtype and values in
row-major order.

Usage:
    python pairwise_sum.py OUTPUT_JSON
"""

import json
import sys

import numpy as np

REFERENCE_VERSION = "2.5.5"


def encode(value):
    return {"shape": list(value.shape), "dtype": str(value.dtype), "data": value.reshape(-1).tolist()}


def main():
    if np.__version__ != REFERENCE_VERSION:
        sys.exit(f"NumPy {REFERENCE_VERSION} is required")
    rng = np.random.RandomState(0)
    cases = []
    # Lengths around the sequential limit (8), the block size (128) and the
    # splits of longer arrays.
    lengths = [0, 1, 2, 7, 8, 9, 15, 16, 17, 63, 127, 128, 129, 136, 255, 256, 257, 300, 1000, 1031, 2053]
    for dtype in (np.float64, np.float32):
        for n in lengths:
            # Magnitudes spread over many orders, with signs, so that the
            # order of the additions changes the rounded sum.
            values = (rng.standard_normal(n) * 10.0 ** rng.uniform(-3.0, 6.0, n)).astype(dtype)
            cases.append({"values": encode(values), "sum": float(np.sum(values))})
    output = {"numpy_version": np.__version__, "cases": cases}
    with open(sys.argv[1], "w") as handle:
        json.dump(output, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
