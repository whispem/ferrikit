"""Build the ferrikit compatibility inventory from a scikit-learn source tree.

The source tree must be checked out at the reference tag and the same version
of scikit-learn must be importable. The output is deterministic so that a
regeneration can be compared with the committed files.

Usage:
    python generate_inventory.py --sklearn-src PATH --out-dir PATH
"""

import argparse
import enum
import importlib
import inspect
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import sklearn

REFERENCE_VERSION = "1.9.1"

STATUSES = (
    "not_started",
    "in_progress",
    "api_implemented",
    "functionally_implemented",
    "verified",
    "unsupported",
)

ESTIMATOR_ROLES = (
    ("ClassifierMixin", "classifier"),
    ("RegressorMixin", "regressor"),
    ("ClusterMixin", "clusterer"),
    ("BiclusterMixin", "biclusterer"),
    ("OutlierMixin", "outlier_detector"),
    ("DensityMixin", "density_estimator"),
    ("TransformerMixin", "transformer"),
    ("MetaEstimatorMixin", "meta_estimator"),
)

SECTION_HEADER = re.compile(r"^\s*([A-Z][A-Za-z ]+)\n\s*-{3,}\s*$", re.MULTILINE)
ATTRIBUTE_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sklearn-src", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--status-file",
        type=Path,
        help="Hand-maintained JSON file with status, rust_equivalent and notes "
        "per symbol id or per module prefix.",
    )
    return parser.parse_args()


def source_commit(src):
    result = subprocess.run(
        ["git", "-C", str(src), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def load_api_reference(src):
    namespace = runpy.run_path(str(src / "doc" / "api_reference.py"))
    return namespace["API_REFERENCE"], namespace["DEPRECATED_API_REFERENCE"]


def resolve(module_name, entry):
    parts = entry.split(".")
    obj = importlib.import_module(module_name)
    for i, part in enumerate(parts):
        if hasattr(obj, part):
            obj = getattr(obj, part)
        else:
            obj = importlib.import_module(
                ".".join([module_name] + parts[: i + 1])
            )
    return obj


def first_line(doc):
    if not doc:
        return ""
    for line in inspect.cleandoc(doc).splitlines():
        if line.strip():
            return line.strip()
    return ""


def docstring_section(doc, title):
    if not doc:
        return ""
    text = inspect.cleandoc(doc)
    headers = list(SECTION_HEADER.finditer(text))
    for i, match in enumerate(headers):
        if match.group(1).strip() == title:
            end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
            return text[match.end() : end]
    return ""


def documented_attributes(doc):
    names = []
    for line in docstring_section(doc, "Attributes").splitlines():
        match = ATTRIBUTE_LINE.match(line)
        if match and match.group(1) == "":
            names.append({"name": match.group(2), "type": match.group(3).strip()})
    return names


def format_default(value):
    if value is inspect.Parameter.empty:
        return None
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if inspect.isclass(value) or inspect.isfunction(value):
        return f"{value.__module__}.{value.__qualname__}"
    text = repr(value)
    return re.sub(r" at 0x[0-9a-f]+", "", text)


def parameters_of(func):
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return None
    params = []
    for param in signature.parameters.values():
        if param.name == "self":
            continue
        params.append(
            {
                "name": param.name,
                "kind": param.kind.name.lower(),
                "required": param.default is inspect.Parameter.empty
                and param.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ),
                "default": format_default(param.default),
            }
        )
    return params


def mro_names(cls):
    return {base.__name__ for base in inspect.getmro(cls)}


def classify(obj):
    if inspect.ismodule(obj):
        return "module", []
    if inspect.isclass(obj):
        if issubclass(obj, Warning):
            return "warning", []
        if issubclass(obj, BaseException):
            return "exception", []
        bases = mro_names(obj)
        if "BaseEstimator" in bases:
            roles = [role for mixin, role in ESTIMATOR_ROLES if mixin in bases]
            return "estimator", roles
        if obj.__name__.endswith("Mixin"):
            return "mixin", []
        if obj.__name__.endswith("Display"):
            return "display", []
        return "class", []
    if callable(obj):
        return "function", []
    return "object", []


def defining_class(cls, name):
    for base in inspect.getmro(cls):
        if name in base.__dict__:
            return base
    return None


def public_members(cls):
    # Members inherited from Python built-in types (dict for Bunch, Exception
    # for the exception classes) are excluded: their signatures and docstrings
    # change between Python versions and they are not scikit-learn API.
    methods, properties = [], []
    for name, member in inspect.getmembers(cls):
        if name.startswith("_"):
            continue
        owner = defining_class(cls, name)
        if owner is not None and owner.__module__ == "builtins":
            continue
        raw = inspect.getattr_static(cls, name, None)
        if isinstance(raw, property):
            properties.append(name)
        elif callable(member):
            methods.append(name)
    return sorted(methods), sorted(properties)


def method_details(cls, names):
    details = []
    for name in names:
        member = getattr(cls, name)
        details.append(
            {
                "name": name,
                "summary": first_line(member.__doc__),
                "parameters": parameters_of(member),
            }
        )
    return details


def collect_test_files(src):
    files = sorted((src / "sklearn").rglob("tests/test_*.py"))
    return {
        str(path.relative_to(src)): path.read_text(encoding="utf-8")
        for path in files
    }


def candidate_test_files(name, test_sources):
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    return sorted(path for path, text in test_sources.items() if pattern.search(text))


def build_entry(module_name, section_title, entry, test_sources):
    obj = resolve(module_name, entry)
    qualified = f"{module_name}.{entry}"
    short_name = entry.split(".")[-1]
    kind, roles = classify(obj)
    record = {
        "id": qualified,
        "module": module_name,
        "section": section_title,
        "symbol": entry,
        "kind": kind,
        "estimator_roles": roles,
        "summary": first_line(obj.__doc__),
        "parameters": None,
        "methods": [],
        "properties": [],
        "attributes": [],
        "candidate_test_files": candidate_test_files(short_name, test_sources),
        "rust_equivalent": None,
        "status": "not_started",
        "notes": "",
    }
    if kind in ("estimator", "class", "display", "mixin", "exception", "warning"):
        init = obj.__dict__.get("__init__") or getattr(obj, "__init__", None)
        record["parameters"] = parameters_of(init) if init else []
        methods, properties = public_members(obj)
        record["methods"] = method_details(obj, methods)
        record["properties"] = properties
        record["attributes"] = documented_attributes(obj.__doc__)
    elif kind == "function":
        record["parameters"] = parameters_of(obj)
    return record


def apply_status_overlay(entries, overlay):
    known_ids = {entry["id"] for entry in entries}
    known_modules = {entry["module"] for entry in entries}
    unknown = sorted(
        key for key in overlay if key not in known_ids and key not in known_modules
    )
    if unknown:
        sys.exit(f"status file references unknown symbols: {unknown}")
    for entry in entries:
        for key in (entry["module"], entry["id"]):
            for field, value in overlay.get(key, {}).items():
                if field not in ("status", "rust_equivalent", "notes"):
                    sys.exit(f"status file sets unknown field {field!r} on {key}")
                if field == "status" and value not in STATUSES:
                    sys.exit(f"status file sets unknown status {value!r} on {key}")
                entry[field] = value


def build_inventory(src):
    api_reference, deprecated = load_api_reference(src)
    test_sources = collect_test_files(src)
    entries = []
    for module_name, module_spec in api_reference.items():
        for section in module_spec["sections"]:
            for entry in section["autosummary"]:
                entry = entry.strip()
                if entry:
                    entries.append(
                        build_entry(module_name, section["title"], entry, test_sources)
                    )
    return {
        "reference": {
            "package": "scikit-learn",
            "version": REFERENCE_VERSION,
            "source_commit": source_commit(src),
            "api_reference_file": "doc/api_reference.py",
            "deprecated_api_reference": deprecated,
            "test_files_scanned": len(test_sources),
        },
        "statuses": list(STATUSES),
        "entries": entries,
    }


def markdown_cell(text):
    return (text or "").replace("|", "\\|")


def write_matrix(inventory, path):
    reference = inventory["reference"]
    lines = [
        "# Compatibility matrix",
        "",
        f"Reference: scikit-learn {reference['version']} "
        f"(commit `{reference['source_commit']}`).",
        "",
        "This file is generated by `tools/inventory/generate_inventory.py`. "
        "Do not edit it by hand.",
    ]
    current_module = None
    for entry in inventory["entries"]:
        if entry["module"] != current_module:
            current_module = entry["module"]
            lines += [
                "",
                f"## `{current_module}`",
                "",
                "| Symbol | Kind | Status | Rust equivalent | Candidate test files |",
                "|---|---|---|---|---|",
            ]
        lines.append(
            "| `{}` | {} | {} | {} | {} |".format(
                entry["symbol"],
                entry["kind"],
                entry["status"],
                markdown_cell(entry["rust_equivalent"]) or "-",
                len(entry["candidate_test_files"]),
            )
        )
    path.write_text("\n".join(lines).lstrip("\n") + "\n", encoding="utf-8")


def write_summary(inventory, path):
    counts = {}
    for entry in inventory["entries"]:
        module_counts = counts.setdefault(entry["module"], {})
        module_counts[entry["kind"]] = module_counts.get(entry["kind"], 0) + 1
    kinds = sorted({kind for module in counts.values() for kind in module})
    lines = [
        "| Module | " + " | ".join(kinds) + " | Total |",
        "|---|" + "---|" * (len(kinds) + 1),
    ]
    for module, module_counts in counts.items():
        row = [str(module_counts.get(kind, 0)) for kind in kinds]
        lines.append(
            f"| `{module}` | " + " | ".join(row) + f" | {sum(module_counts.values())} |"
        )
    total_row = [
        str(sum(m.get(kind, 0) for m in counts.values())) for kind in kinds
    ]
    lines.append(
        "| Total | " + " | ".join(total_row) + f" | {len(inventory['entries'])} |"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if sklearn.__version__ != REFERENCE_VERSION:
        sys.exit(
            f"scikit-learn {REFERENCE_VERSION} is required, "
            f"found {sklearn.__version__}"
        )
    inventory = build_inventory(args.sklearn_src.resolve())
    if args.status_file:
        overlay = json.loads(args.status_file.read_text(encoding="utf-8"))
        apply_status_overlay(inventory["entries"], overlay)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"sklearn-{REFERENCE_VERSION}.json"
    json_path.write_text(
        json.dumps(inventory, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_matrix(inventory, args.out_dir / "compatibility-matrix.md")
    write_summary(inventory, args.out_dir / "summary.md")


if __name__ == "__main__":
    main()
