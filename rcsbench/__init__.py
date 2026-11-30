"""RCS Universal Benchmark (rcsbench)."""

__version__ = "1.0.0"

#: Identifier and version of the inventory JSON format (see schema/).
INVENTORY_SCHEMA_ID = "rcsbench.inventory"
INVENTORY_SCHEMA_VERSION = "1.0.0"
INVENTORY_SCHEMA_FILE = "inventory-1.0.0.schema.json"

#: Version of the inventory collection protocol (what is read and how).
#: Bump it whenever a fact is added, removed or computed differently.
INVENTORY_PROTOCOL_VERSION = "1"

#: Hardware benchmark results format (milestone 2).
RESULTS_SCHEMA_ID = "rcsbench.results"
RESULTS_SCHEMA_VERSION = "1.0.0"
RESULTS_SCHEMA_FILE = "results-1.0.0.schema.json"

#: LLM inference results format (llama.cpp / llama-bench).
INFERENCE_SCHEMA_ID = "rcsbench.inference"
INFERENCE_SCHEMA_VERSION = "1.2.0"
INFERENCE_SCHEMA_FILE = "inference-1.2.0.schema.json"
INFERENCE_PROTOCOL_VERSION = "1"

#: Automated LLM limit search (rcsbench probe): results and manifest formats.
PROBE_SCHEMA_ID = "rcsbench.probe"
PROBE_SCHEMA_VERSION = "1.2.0"
PROBE_SCHEMA_FILE = "probe-1.2.0.schema.json"
PROBE_MANIFEST_SCHEMA_ID = "rcsbench.probe-manifest"
PROBE_MANIFEST_SCHEMA_VERSION = "1.1.0"
PROBE_MANIFEST_SCHEMA_FILE = "probe-manifest-1.1.0.schema.json"
