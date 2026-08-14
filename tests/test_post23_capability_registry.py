from __future__ import annotations

from llama_autotune.discovery.llama_cpp import parse_server_help
from llama_autotune.parameter_registry import audit_parameters


def test_post23_multiline_allowed_values_and_defaults():
    caps = parse_server_help("""\n-ctk, --cache-type-k TYPE              KV cache data type for K\n    allowed values: f16, q8_0, q4_0_rocmfp4,\n    q8_0_rocmfpx, turbo3, turbo4\n    (default: f16)\n--spec-draft-p-min, --draft-p-min P     minimum probability (default: 0.75)\n--spec-draft-threads, -td, --threads-draft N\n    number of threads (default: same as --threads)\n""")
    assert caps.enum_values["--cache-type-k"] == (
        "f16", "q8_0", "q4_0_rocmfp4", "q8_0_rocmfpx", "turbo3", "turbo4"
    )
    assert caps.defaults["--spec-draft-p-min"] == 0.75
    # flag mentioned in a description is not accidentally promoted to an alias
    assert caps.aliases["--spec-draft-threads"] == "--spec-draft-threads"


def test_post23_registry_is_fail_closed():
    caps = parse_server_help("""\n--batch-size N   batch (default: 2048)\n--mystery-fast-mode N experimental new fast thing (default: 0)\n--temperature N temperature (default: 0.8)\n""")
    audit = audit_parameters(caps)
    assert audit["unclassified"] == 0
    assert audit["fail_closed"] == "PASS"
    dispositions = {item["canonical"]: item["disposition"] for item in audit["parameters"]}
    assert dispositions["--batch-size"] == "adaptive"
    assert dispositions["--mystery-fast-mode"] == "guarded"
    assert dispositions["--temperature"] == "immutable"
