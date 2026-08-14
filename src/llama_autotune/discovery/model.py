from __future__ import annotations

import io
import struct
from collections import deque
from pathlib import Path
from typing import Any, BinaryIO

from ..errors import DiscoveryError
from ..util import chunked_file_fingerprint, json_fingerprint

_VALUE_FORMATS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_TYPE_NAMES = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}


def inspect_gguf(
    path: Path | str,
    *,
    hash_file: bool = True,
    max_metadata_items: int = 1_000_000,
    max_array_items: int = 10_000_000,
    max_string_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    model_path = Path(path).expanduser().resolve()
    if not model_path.is_file():
        raise DiscoveryError(f"GGUF model does not exist: {model_path}")
    with model_path.open("rb") as handle:
        magic = _read_exact(handle, 4)
        if magic != b"GGUF":
            raise DiscoveryError(f"not a GGUF file: {model_path}")
        version = _unpack(handle, "<I")
        if version not in {2, 3}:
            raise DiscoveryError(f"unsupported GGUF version {version}; expected 2 or 3")
        tensor_count = _unpack(handle, "<Q")
        metadata_count = _unpack(handle, "<Q")
        if metadata_count > max_metadata_items:
            raise DiscoveryError(f"unreasonable GGUF metadata count: {metadata_count}")
        metadata: dict[str, Any] = {}
        metadata_types: dict[str, str] = {}
        for _ in range(metadata_count):
            key = _read_string(handle, max_string_bytes)
            value_type = _unpack(handle, "<I")
            if value_type not in _TYPE_NAMES:
                raise DiscoveryError(f"unknown GGUF metadata type {value_type} for {key!r}")
            value = _read_value(
                handle,
                value_type,
                max_array_items=max_array_items,
                max_string_bytes=max_string_bytes,
            )
            metadata[key] = value
            metadata_types[key] = _TYPE_NAMES[value_type]

    selected = _select_metadata(metadata)
    result: dict[str, Any] = {
        "path": str(model_path),
        "gguf_version": version,
        "tensor_count": tensor_count,
        "metadata_count": metadata_count,
        "metadata": {key: _bounded_metadata_value(value) for key, value in metadata.items()},
        "metadata_types": metadata_types,
        "summary": selected,
        "chat_template_fingerprint": (
            json_fingerprint(selected["chat_templates"]) if selected["chat_templates"] else None
        ),
    }
    if hash_file:
        result["fingerprint"] = chunked_file_fingerprint(model_path)
    else:
        stat = model_path.stat()
        result["fingerprint"] = {
            "algorithm": "deferred",
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return result


def _select_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    architecture = metadata.get("general.architecture")
    prefix = f"{architecture}." if architecture else ""
    chat_templates = {
        key: value
        for key, value in metadata.items()
        if "chat_template" in key and isinstance(value, str)
    }
    tokenizer = {
        key: value
        for key, value in metadata.items()
        if key.startswith("tokenizer.") and not key.endswith((".tokens", ".merges", ".scores"))
    }
    mtp = {
        key: value
        for key, value in metadata.items()
        if any(marker in key.lower() for marker in ("mtp", "draft", "speculat"))
    }
    quantization = {
        key: value
        for key, value in metadata.items()
        if any(marker in key for marker in ("quantization", "file_type"))
    }
    return {
        "architecture": architecture,
        "name": metadata.get("general.name"),
        "parameter_count": metadata.get("general.size_label"),
        "file_type": metadata.get("general.file_type"),
        "quantization": quantization,
        "context_length": metadata.get(prefix + "context_length"),
        "embedding_length": metadata.get(prefix + "embedding_length"),
        "block_count": metadata.get(prefix + "block_count"),
        "attention_head_count": metadata.get(prefix + "attention.head_count"),
        "attention_head_count_kv": metadata.get(prefix + "attention.head_count_kv"),
        "rope": {key: value for key, value in metadata.items() if key.startswith(prefix + "rope.")},
        "tokenizer": tokenizer,
        "chat_templates": chat_templates,
        "mtp": mtp,
    }


def _bounded_metadata_value(value: Any, *, limit: int = 256) -> Any:
    if isinstance(value, list) and len(value) > limit:
        return {
            "kind": "large_array",
            "length": len(value),
            "first": value[:8],
            "last": value[-8:],
        }
    return value


def _read_value(
    handle: BinaryIO,
    value_type: int,
    *,
    max_array_items: int,
    max_string_bytes: int,
) -> Any:
    if value_type in _VALUE_FORMATS:
        return _unpack(handle, _VALUE_FORMATS[value_type])
    if value_type == 8:
        return _read_string(handle, max_string_bytes)
    if value_type == 9:
        element_type = _unpack(handle, "<I")
        length = _unpack(handle, "<Q")
        if element_type == 9:
            raise DiscoveryError("nested GGUF arrays are not valid")
        if element_type not in _TYPE_NAMES:
            raise DiscoveryError(f"unknown GGUF array element type {element_type}")
        if length > max_array_items:
            raise DiscoveryError(f"unreasonable GGUF array length: {length}")
        if length <= 256:
            return [
                _read_value(
                    handle,
                    element_type,
                    max_array_items=max_array_items,
                    max_string_bytes=max_string_bytes,
                )
                for _ in range(length)
            ]
        first: list[Any] = []
        last: deque[Any] = deque(maxlen=8)
        for index in range(length):
            item = _read_value(
                handle,
                element_type,
                max_array_items=max_array_items,
                max_string_bytes=max_string_bytes,
            )
            if index < 8:
                first.append(item)
            last.append(item)
        return {
            "kind": "large_array",
            "length": length,
            "first": first,
            "last": list(last),
        }
    raise DiscoveryError(f"unsupported GGUF metadata type {value_type}")


def _read_string(handle: BinaryIO, maximum: int) -> str:
    length = _unpack(handle, "<Q")
    if length > maximum:
        raise DiscoveryError(f"GGUF string exceeds safety limit: {length} bytes")
    return _read_exact(handle, length).decode("utf-8", "replace")


def _read_exact(handle: BinaryIO, length: int) -> bytes:
    value = handle.read(length)
    if len(value) != length:
        raise DiscoveryError("truncated GGUF metadata")
    return value


def _unpack(handle: BinaryIO, fmt: str) -> Any:
    size = struct.calcsize(fmt)
    return struct.unpack(fmt, _read_exact(handle, size))[0]


def build_test_gguf(metadata: dict[str, Any]) -> bytes:
    """Small GGUF builder used by tests; supports scalar/string metadata."""
    stream = io.BytesIO()
    stream.write(b"GGUF")
    stream.write(struct.pack("<IQQ", 3, 0, len(metadata)))
    for key, value in metadata.items():
        encoded_key = key.encode()
        stream.write(struct.pack("<Q", len(encoded_key)))
        stream.write(encoded_key)
        if isinstance(value, bool):
            stream.write(struct.pack("<I?", 7, value))
        elif isinstance(value, int):
            stream.write(struct.pack("<Iq", 11, value))
        elif isinstance(value, float):
            stream.write(struct.pack("<Id", 12, value))
        elif isinstance(value, str):
            encoded = value.encode()
            stream.write(struct.pack("<IQ", 8, len(encoded)))
            stream.write(encoded)
        else:
            raise TypeError(f"unsupported test GGUF value: {type(value).__name__}")
    return stream.getvalue()
