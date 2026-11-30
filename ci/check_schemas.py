"""CI: meta-validate every bundled JSON Schema (Draft 2020-12) and validate the bundled catalog
and the example manifests with the reference `jsonschema` implementation.

Usage: python ci/check_schemas.py   (from the repository root; needs jsonschema)
"""
import glob
import json
import os
import sys

import jsonschema

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    schemas = sorted(glob.glob(os.path.join(ROOT, "rcsbench", "schema", "*.schema.json")))
    for p in schemas:
        jsonschema.Draft202012Validator.check_schema(load(p))
    sdir = os.path.join(ROOT, "rcsbench", "schema")
    jsonschema.validate(load(os.path.join(ROOT, "rcsbench", "catalog", "default-catalog.json")),
                        load(os.path.join(sdir, "model-catalog-1.0.0.schema.json")))
    examples = sorted(glob.glob(os.path.join(ROOT, "examples", "*.json")))
    for p in examples:
        doc = load(p)
        jsonschema.validate(doc, load(os.path.join(sdir, f"probe-manifest-{doc['schema_version']}.schema.json")))
    print(f"schemas meta-validated: {len(schemas)}; catalog: 1; example manifests: {len(examples)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
