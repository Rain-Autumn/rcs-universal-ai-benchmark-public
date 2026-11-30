"""Document validation without third-party dependencies.

`check_schema` implements only the JSON Schema keywords used by the bundled
schema (type, enum, const, required, properties, additionalProperties,
propertyNames, items, minLength, pattern, minimum, $ref to local $defs).
It is not a general JSON Schema validator; when the `jsonschema` package is
installed, the test suite also validates against it.
`check_document` adds the semantic rules a schema cannot express simply.
"""

from __future__ import annotations

import json
import math
import statistics
import re
from importlib import resources

from . import (INFERENCE_SCHEMA_FILE, INFERENCE_SCHEMA_ID, INVENTORY_SCHEMA_FILE,
               INVENTORY_SCHEMA_ID, PROBE_MANIFEST_SCHEMA_FILE, PROBE_MANIFEST_SCHEMA_ID,
               PROBE_SCHEMA_FILE, PROBE_SCHEMA_ID, RESULTS_SCHEMA_FILE, RESULTS_SCHEMA_ID)
from .model import SUCCESS

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    # JSON Schema: a number with a zero fractional part is an integer (5.0).
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool))
    or (isinstance(v, float) and v.is_integer()),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}
_SUPPORTED = {"$schema", "$id", "$defs", "$ref", "title", "description", "type", "enum", "const",
              "required", "properties", "additionalProperties", "propertyNames", "items",
              "minLength", "pattern", "minimum"}


def _json_eq(a, b) -> bool:
    """JSON equality: booleans never equal numbers (Python's True == 1 does)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def load_schema(name: str = INVENTORY_SCHEMA_FILE) -> dict:
    return json.loads(resources.files("rcsbench").joinpath("schema", name)
                      .read_text(encoding="utf-8"))


def check_schema(inst, schema: dict, root: dict | None = None, path: str = "$") -> list[str]:
    root = root or schema
    unknown = set(schema) - _SUPPORTED
    if unknown:
        raise ValueError(f"unsupported schema keyword(s) at {path}: {sorted(unknown)}")
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        return check_schema(inst, root["$defs"][name], root, path)
    errs: list[str] = []
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPES[t](inst) for t in types):
            return [f"{path}: expected {'/'.join(types)}, got {type(inst).__name__}"]
    if "enum" in schema and not any(_json_eq(inst, e) for e in schema["enum"]):
        errs.append(f"{path}: {inst!r} not in {schema['enum']}")
    if "const" in schema and not _json_eq(inst, schema["const"]):
        errs.append(f"{path}: expected {schema['const']!r}")
    if isinstance(inst, str):
        if len(inst) < schema.get("minLength", 0):
            errs.append(f"{path}: string too short")
        if "pattern" in schema and not re.search(schema["pattern"], inst):
            errs.append(f"{path}: does not match {schema['pattern']}")
    if _TYPES["number"](inst) and "minimum" in schema and inst < schema["minimum"]:
        errs.append(f"{path}: below minimum {schema['minimum']}")
    if isinstance(inst, dict):
        for k in schema.get("required", []):
            if k not in inst:
                errs.append(f"{path}: missing required key '{k}'")
        props = schema.get("properties", {})
        for k, v in inst.items():
            if "propertyNames" in schema:
                errs += check_schema(k, schema["propertyNames"], root, f"{path}.{k}(name)")
            if k in props:
                errs += check_schema(v, props[k], root, f"{path}.{k}")
            else:
                extra = schema.get("additionalProperties", True)
                if extra is False:
                    errs.append(f"{path}: unexpected key '{k}'")
                elif isinstance(extra, dict):
                    errs += check_schema(v, extra, root, f"{path}.{k}")
    if isinstance(inst, list) and "items" in schema:
        for i, v in enumerate(inst):
            errs += check_schema(v, schema["items"], root, f"{path}[{i}]")
    return errs


def check_document(doc) -> list[str]:
    kind = doc.get("schema") if isinstance(doc, dict) else None
    if kind == RESULTS_SCHEMA_ID:
        return check_results(doc)
    if kind == INFERENCE_SCHEMA_ID:
        return check_inference(doc)
    if kind == PROBE_SCHEMA_ID:
        return check_probe(doc)
    if kind == PROBE_MANIFEST_SCHEMA_ID:
        from .probe import manifest_rules
        name = PROBE_MANIFEST_SCHEMA_FILES.get(doc.get("schema_version"))
        if name is None:
            return [f"$.schema_version: unsupported {doc.get('schema_version')!r} for {kind}"]
        errs = check_schema(doc, load_schema(name))
        return errs or manifest_rules(doc)
    if kind != INVENTORY_SCHEMA_ID:
        return [f"$.schema: not an {INVENTORY_SCHEMA_ID}, {RESULTS_SCHEMA_ID}, "
                f"{INFERENCE_SCHEMA_ID}, {PROBE_SCHEMA_ID} or {PROBE_MANIFEST_SCHEMA_ID} document"]
    errs = check_schema(doc, load_schema())
    if errs:
        return errs
    for section, facts in doc["environment"].items():
        for name, f in facts.items():
            p = f"$.environment.{section}.{name}"
            if f["status"] == SUCCESS and (f["value"] is None or f["reason"] is not None):
                errs.append(f"{p}: success requires a value and no reason")
            if f["status"] != SUCCESS and (f["value"] is not None or not f["reason"]):
                errs.append(f"{p}: status '{f['status']}' requires value null and a reason")
    return errs


def _check_run(r: dict, p: str) -> list[str]:
    errs = []
    if r["status"] == SUCCESS:
        if r["executed"] != 1 or not r["metrics"] or r["reason_code"] is not None:
            errs.append(f"{p}: success requires executed=1, metrics and no reason_code")
    else:
        if not r["reason_code"] or not r["reason"]:
            errs.append(f"{p}: status '{r['status']}' requires reason_code and reason")
        if r["executed"] == 0 and r["status"] == "timeout":
            errs.append(f"{p}: a run that was not executed cannot time out")
    return errs


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def stats_errors(st: dict, values: list, path: str) -> list[str]:
    """Statistics must be those of the recorded individual measurements (recomputed)."""
    if not values:
        return [] if st.get("n") in (0, None) else [f"{path}: n={st.get('n')} without measurements"]
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n >= 2 else None
    want = {"n": n, "mean": mean, "median": statistics.median(values), "stdev": sd,
            "cv": (sd / mean) if sd is not None and mean else None, "min": min(values), "max": max(values)}
    bad = [k for k, v in want.items() if k in st and not (st[k] == v if k == "n" else _close(st[k], v))]
    return [f"{path}: {', '.join(bad)} inconsistent with the individual measurements"] if bad else []


def check_results(doc: dict) -> list[str]:
    errs = check_schema(doc, load_schema(RESULTS_SCHEMA_FILE))
    if errs:
        return errs
    errs += [f"$.inventory{e[1:]}" for e in check_document(doc["inventory"])]
    errs += _check_run(doc["storage"]["preparation"], "$.storage.preparation")
    for i, sc in enumerate(doc["scenarios"]):
        for j, r in enumerate(sc["runs"]):
            errs += _check_run(r, f"$.scenarios[{i}].runs[{j}]")
        if sc["status"] != SUCCESS and not sc["reason_code"]:
            errs.append(f"$.scenarios[{i}]: non-success scenario requires reason_code")
        measured = [r for r in sc["runs"] if r["role"] == "measure" and r["status"] == SUCCESS]
        for name, st in sc["stats"].items():
            vals = [r["metrics"][name]["value"] for r in measured if name in r["metrics"]]
            if st["n"] != len(vals):
                errs.append(f"$.scenarios[{i}].stats.{name}: n does not match successful runs")
            elif st.get("values") is not None and [float(v) for v in st["values"]] != [float(v) for v in vals]:
                errs.append(f"$.scenarios[{i}].stats.{name}: values do not match the measured runs")
            else:
                errs += stats_errors(st, vals, f"$.scenarios[{i}].stats.{name}")
    return errs


INFERENCE_SCHEMA_FILES = {"1.0.0": "inference-1.0.0.schema.json",
                          "1.1.0": "inference-1.1.0.schema.json",
                          "1.2.0": INFERENCE_SCHEMA_FILE}


def check_inference(doc: dict) -> list[str]:
    name = INFERENCE_SCHEMA_FILES.get(doc.get("schema_version"))
    if name is None:
        return [f"$.schema_version: unsupported {doc.get('schema_version')!r} for rcsbench.inference"]
    errs = check_schema(doc, load_schema(name))
    if errs:
        return errs
    errs += [f"$.inventory{e[1:]}" for e in check_document(doc["inventory"])]
    for name in ("model", "engine", "memory_check", "bench", "smoke"):
        part = doc[name]
        if part["status"] != SUCCESS and (not part["reason_code"] or not part["reason"]):
            errs.append(f"$.{name}: status '{part['status']}' requires reason_code and reason")
    o, tests = doc["outcome"], doc["tests"]
    kinds = {t["test"] for t in tests}
    if o["status"] == SUCCESS:
        if o["inference_ok"] != 1 or o["model_loaded"] != 1 or kinds != {"pp", "tg"}:
            errs.append("$.outcome: success requires model_loaded=1, inference_ok=1 and pp + tg tests")
    elif o["inference_ok"] == 1 or o["model_run_verified"] == 1 or not o["reason_code"]:
        errs.append("$.outcome: a non-success outcome cannot report inference_ok/model_run_verified "
                    "and requires a reason_code")
    if o["model_run_verified"] != o["inference_ok"]:
        errs.append("$.outcome: model_run_verified must equal inference_ok")
    acc = doc.get("accelerator")
    if acc:
        gpu = ("cuda", "hip", "vulkan")
        if acc["effective"] in gpu and acc["offload_verified"] != 1:
            errs.append("$.accelerator: a GPU effective backend requires offload_verified=1")
        if acc["offload_verified"] == 1 and not ((acc["layers_offloaded"] or 0) > 0
                                                 and (acc["engine_gpu_buffers_bytes"] or 0) > 0):
            errs.append("$.accelerator: offload_verified=1 requires offloaded layers and GPU memory in the evidence")
        if acc["mode"] in ("gpu", "hybrid") and acc["layers_offloaded"] is not None and acc["layers_total"] and                 acc["mode"] != ("gpu" if acc["layers_offloaded"] >= acc["layers_total"] else "hybrid"):
            errs.append("$.accelerator: mode inconsistent with the offloaded layer count")
        if acc["fallback"] == 1 and (acc["selected"] != "cpu" or not acc["reason"]):
            errs.append("$.accelerator: a fallback must select cpu and give a reason")
        if o["status"] == SUCCESS and acc["selected"] in gpu and acc["effective"] != acc["selected"]:
            errs.append("$.accelerator: a successful GPU run must have the selected backend as effective")
    shards = doc["model"].get("shards")
    if shards and doc["model"]["size_bytes"] != sum(x["size_bytes"] for x in shards):
        errs.append("$.model.size_bytes must equal the total size of model.shards")
    cfg = doc["config"]
    for i, t in enumerate(tests):
        st = t["stats"]
        if st["n"] != len(t["samples_ts"]) or st["values"] != t["samples_ts"]:
            errs.append(f"$.tests[{i}].stats: n/values do not match samples_ts")
        else:
            errs += stats_errors(st, t["samples_ts"], f"$.tests[{i}].stats")
        if t["complete"] != int(len(t["samples_ts"]) == t["expected_samples"]):
            errs.append(f"$.tests[{i}].complete inconsistent with expected_samples")
        if t["expected_samples"] != cfg["repetitions"]:
            errs.append(f"$.tests[{i}].expected_samples differs from config.repetitions")
        want = {"pp": (cfg["n_prompt"], 0), "tg": (0, cfg["n_gen"])}[t["test"]]
        if (t["n_prompt"], t["n_gen"]) != want:
            errs.append(f"$.tests[{i}]: executed n_prompt/n_gen {t['n_prompt']}/{t['n_gen']} "
                        f"differ from the configuration {want[0]}/{want[1]}")
        if t.get("n_threads") is not None and t["n_threads"] != cfg["threads"]:
            errs.append(f"$.tests[{i}]: executed n_threads {t['n_threads']} differs from config.threads")
    ngl = doc["bench"].get("engine_params", {}).get("n_gpu_layers")
    if ngl is not None and doc["bench"]["executed"] == 1:
        sel = (acc or {}).get("selected", "cpu")
        if sel == "cpu" and ngl != 0:
            errs.append(f"$.bench.engine_params.n_gpu_layers={ngl} on a CPU run")
        elif sel in ("cuda", "hip", "vulkan") and (
                ngl <= 0 or ngl != (acc.get("gpu_layers_requested") or ngl)):
            errs.append(f"$.bench.engine_params.n_gpu_layers={ngl} differs from the GPU layers requested")
    return errs


PROBE_SCHEMA_FILES = {"1.0.0": "probe-1.0.0.schema.json", "1.1.0": "probe-1.1.0.schema.json",
                      "1.2.0": PROBE_SCHEMA_FILE}
PROBE_MANIFEST_SCHEMA_FILES = {"1.0.0": "probe-manifest-1.0.0.schema.json",
                               "1.1.0": PROBE_MANIFEST_SCHEMA_FILE}


def check_probe(doc: dict) -> list[str]:
    name = PROBE_SCHEMA_FILES.get(doc.get("schema_version"))
    if name is None:
        return [f"$.schema_version: unsupported {doc.get('schema_version')!r} for rcsbench.probe"]
    errs = check_schema(doc, load_schema(name))
    if errs:
        return errs
    errs += [f"$.inventory{e[1:]}" for e in check_document(doc["inventory"])]
    ids = {m["id"]: m for m in doc["models"]}
    for i, m in enumerate(doc["models"]):
        p = f"$.models[{i}]"
        ms = m["measured"]
        if m["status"] == "succeeded" and (not ms or ms["inference_ok"] != 1 or m["reason_code"]):
            errs.append(f"{p}: succeeded requires measured.inference_ok=1 and no reason_code")
        if m["status"] != "succeeded" and not m["reason_code"]:
            errs.append(f"{p}: status '{m['status']}' requires a reason_code")
        if m["status"] == "not_tested" and (ms or {}).get("model_loaded") == 1:
            errs.append(f"{p}: a model that was loaded cannot be not_tested")
        if ms and ms.get("effective_backend") in ("cuda", "hip", "vulkan") and ms.get("offload_verified") != 1:
            errs.append(f"{p}.measured: a GPU effective backend requires offload_verified=1")
        if ms and ms.get("offload_verified") == 1 and not (ms.get("layers_offloaded") or 0) > 0:
            errs.append(f"{p}.measured: offload_verified=1 requires offloaded layers")
        for t in ("pp", "tg"):
            st = (ms or {}).get(t)
            if st and st["n"] != len(st["samples"]):
                errs.append(f"{p}.measured.{t}: n does not match samples")
            elif st:
                errs += stats_errors(st, st["samples"], f"{p}.measured.{t}")
    s = doc["summary"]
    for key, need in (("largest_completed", "succeeded"), ("first_failure", "failed")):
        if s[key] is not None and ids.get(s[key], {}).get("status") != need:
            errs.append(f"$.summary.{key} must name a '{need}' model")
    from .probe import RESOURCE_FAILURES
    if s["upper_limit_reached"] != int(any(m["status"] == "failed" and m["reason_code"] in RESOURCE_FAILURES
                                           for m in doc["models"])):
        errs.append("$.summary.upper_limit_reached must be 1 exactly when a resource-related "
                    "failure (memory or time) was observed")
    kinds = ("succeeded", "failed", "not_tested", "interrupted") + \
        (("pending",) if "pending" in doc["outcome"] else ())
    counts = {k: sum(m["status"] == k for m in doc["models"]) for k in kinds}
    if doc["outcome"]["completed"] == 1 and counts.get("pending"):
        errs.append("$.outcome: a completed probe document cannot contain pending models")
    for i, m in enumerate(doc["models"]):
        if m["status"] == "pending" and (m["measured"] is not None or m["infer"].get("executed") == 1):
            errs.append(f"$.models[{i}]: a pending model cannot have been executed")
    if any(doc["outcome"][k] != v for k, v in counts.items()):
        errs.append("$.outcome counts do not match the models")
    return errs
