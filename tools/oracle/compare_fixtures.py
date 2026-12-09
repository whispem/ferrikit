"""Compare regenerated fixtures with the committed ones.

Strings, integers, booleans and structure must be identical. Floats may
differ by a relative tolerance of 1e-12: scikit-learn calls BLAS for some
reductions, and BLAS kernels sum in an order that depends on the CPU, so
the last digits of a few results change between machines. The tolerance is
five orders of magnitude below the default tolerance of the Rust tests.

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


def close(a, b):
    if a == b:
        return True
    return abs(a - b) <= RTOL * max(abs(a), abs(b))


def compare(committed, regenerated, path, differences):
    if isinstance(committed, dict) and isinstance(regenerated, dict):
        if committed.keys() != regenerated.keys():
            differences.append(f"{path}: keys {sorted(committed)} != {sorted(regenerated)}")
            return
        for key in committed:
            compare(committed[key], regenerated[key], f"{path}.{key}", differences)
    elif isinstance(committed, list) and isinstance(regenerated, list):
        if len(committed) != len(regenerated):
            differences.append(f"{path}: length {len(committed)} != {len(regenerated)}")
            return
        for index, (a, b) in enumerate(zip(committed, regenerated)):
            compare(a, b, f"{path}[{index}]", differences)
    elif isinstance(committed, float) and isinstance(regenerated, float):
        if not (math.isfinite(committed) and math.isfinite(regenerated) and close(committed, regenerated)):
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
