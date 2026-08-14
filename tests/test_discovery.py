from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from llama_autotune.discovery.host import _rocm_runtime_order
from llama_autotune.discovery.llama_cpp import parse_server_help
from llama_autotune.discovery.model import build_test_gguf, inspect_gguf
from llama_autotune.errors import DiscoveryError


class DiscoveryTests(unittest.TestCase):
    def test_parses_flags_aliases_and_enums(self) -> None:
        help_text = """
        -c, --ctx-size N       context size
        -sm, --split-mode {none,layer,row,tensor}   split mode
        -fa, --flash-attn [on|off|auto]             flash attention
        -np, --parallel N      slots
        --spec-type none,draft-simple,draft-mtp      speculative decoding
        """
        capabilities = parse_server_help(help_text)
        self.assertTrue(capabilities.supports("--ctx-size", "--parallel"))
        self.assertEqual(capabilities.aliases["-sm"], "--split-mode")
        self.assertEqual(
            capabilities.enum_values["--split-mode"],
            ("none", "layer", "row", "tensor"),
        )
        self.assertEqual(capabilities.enum_values["--flash-attn"], ("on", "off", "auto"))
        self.assertEqual(
            capabilities.enum_values["--spec-type"],
            ("none", "draft-simple", "draft-mtp"),
        )

    def test_rocm_runtime_order_matches_rocminfo_uuid_to_smi_card(self) -> None:
        devices = [
            {"runtime_key": "card0", "Unique ID": "0xe998"},
            {"runtime_key": "card1", "Unique ID": "0xfa37"},
            {"runtime_key": "card2", "Unique ID": "0x61f1"},
            {"runtime_key": "card3", "Unique ID": "0x4d1b"},
        ]
        rocminfo = """
*******
Agent 2
*******
  Uuid:                    GPU-61f1
  Marketing Name:          AMD Radeon RX 7900 XTX
  Node:                    1
  Device Type:             GPU
*******
Agent 3
*******
  Uuid:                    GPU-4d1b
  Marketing Name:          AMD Radeon RX 7900 XTX
  Node:                    2
  Device Type:             GPU
*******
Agent 4
*******
  Uuid:                    GPU-e998
  Marketing Name:          AMD Radeon RX 7900 XTX
  Node:                    3
  Device Type:             GPU
*******
Agent 5
*******
  Uuid:                    GPU-fa37
  Marketing Name:          AMD Radeon RX 7900 XTX
  Node:                    4
  Device Type:             GPU
"""
        mapping = _rocm_runtime_order(devices, rocminfo)
        self.assertEqual(
            [item["runtime_key"] for item in mapping],
            ["card2", "card3", "card0", "card1"],
        )
        self.assertTrue(all(item["matched"] for item in mapping))

    def test_reads_gguf_metadata(self) -> None:
        data = build_test_gguf(
            {
                "general.architecture": "qwen",
                "qwen.context_length": 262144,
                "qwen.block_count": 64,
                "tokenizer.chat_template": "{{ messages }}",
                "qwen.mtp.layers": 1,
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.gguf"
            path.write_bytes(data)
            inspection = inspect_gguf(path)
        self.assertEqual(inspection["summary"]["architecture"], "qwen")
        self.assertEqual(inspection["summary"]["context_length"], 262144)
        self.assertIn("tokenizer.chat_template", inspection["summary"]["chat_templates"])
        self.assertEqual(len(inspection["fingerprint"]["sha256"]), 64)

    def test_rejects_truncated_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.gguf"
            path.write_bytes(b"GGUF\x03")
            with self.assertRaises(DiscoveryError):
                inspect_gguf(path, hash_file=False)


if __name__ == "__main__":
    unittest.main()
