"""Compare regenerated fixtures with the committed ones.

Strings, integers, booleans and structure must be identical. Floats may
differ slightly: scikit-learn and SciPy call BLAS and LAPACK, whose kernels
depend on the CPU, so the last digits of some results change between
machines. A regenerated float matches when

    |a - b| <= rtol * max(|a|, |b|) + atol

with these tolerances:

- float64 values: rtol = 1e-12, five orders of magnitude below the default
  tolerance of the Rust tests;
- values of a float32 array: rtol = 1e-5, a hundred times the float32
  machine precision;
- inside an array object ({"shape", "dtype", "data"}), atol is rtol times
  the largest finite magnitude of the array. LAPACK errors are bounded
  relative to the norm of the result, so values that are zero in exact
  arithmetic (singular values of rank-deficient matrices, for example) come
  out as different multiples of the machine precision;
- an object with a "fixture_rtol" key uses that rtol for everything it
  contains. Oracles set it on ill-conditioned cases, with the reason next to
  the case;
- an object with a "fixture_atol" key uses at least that atol for
  everything it contains. Oracles set it to the scale of a problem, so that
  scalars that are zero in exact arithmetic, such as the residual norm of a
  consistent system, are compared with the precision of that scale.

Usage:
    python compare_fixtures.py COMMITTED_DIR REGENERATED_DIR

Both directories hold the same relative paths. Every JSON file under
COMMITTED_DIR is compared with its counterpart.
"""

import json
import math
import sys
from pathlib import Path

RTOL = 1e-12
FLOAT32_RTOL = 1e-5


def is_array(value):
    return isinstance(value, dict) and value.keys() == {"shape", "dtype", "data"}


def magnitude(values):
    finite = [abs(v) for v in values if isinstance(v, float) and math.isfinite(v)]
    return max(finite, default=0.0)


def close(a, b, rtol, atol):
    if a == b:
        return True
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= rtol * max(abs(a), abs(b)) + atol


def compare(committed, regenerated, path, differences, rtol=RTOL, atol=0.0):
    if isinstance(committed, dict) and isinstance(regenerated, dict):
        if committed.keys() != regenerated.keys():
            differences.append(f"{path}: keys {sorted(committed)} != {sorted(regenerated)}")
            return
        rtol = committed.get("fixture_rtol", rtol)
        atol = max(atol, committed.get("fixture_atol", 0.0))
        if is_array(committed) and committed["dtype"] == "float32":
            rtol = max(rtol, FLOAT32_RTOL)
        if is_array(committed) and isinstance(committed["data"], list):
            atol = max(atol, rtol * magnitude(committed["data"]))
        for key in committed:
            compare(committed[key], regenerated[key], f"{path}.{key}", differences, rtol, atol)
    elif isinstance(committed, list) and isinstance(regenerated, list):
        if len(committed) != len(regenerated):
            differences.append(f"{path}: length {len(committed)} != {len(regenerated)}")
            return
        for index, (a, b) in enumerate(zip(committed, regenerated)):
            compare(a, b, f"{path}[{index}]", differences, rtol, atol)
    elif isinstance(committed, float) and isinstance(regenerated, float):
        if not close(committed, regenerated, rtol, atol):
            differences.append(f"{path}: {committed!r} != {regenerated!r}")
    elif type(committed) is not type(regenerated) or committed != regenerated:
        differences.append(f"{path}: {committed!r} != {regenerated!r}")


def main():
    committed_dir, regenerated_dir = (Path(arg) for arg in sys.argv[1:3])
    files = sorted(committed_dir.rglob("*.json"))
    if not files:
        sys.exit(f"no fixture found under {committed_dir}")
    differences = []
    for committed_path in files:
        relative = committed_path.relative_to(committed_dir)
        regenerated_path = regenerated_dir / relative
        if not regenerated_path.exists():
            differences.append(f"{relative}: missing after regeneration")
            continue
        compare(
            json.loads(committed_path.read_text(encoding="utf-8")),
            json.loads(regenerated_path.read_text(encoding="utf-8")),
            str(relative),
            differences,
        )
    for difference in differences:
        print(difference)
    if differences:
        sys.exit(f"{len(differences)} difference(s) in the fixtures")
    print(f"{len(files)} fixture(s) match")


if __name__ == "__main__":
    main()
