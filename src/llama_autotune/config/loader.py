from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from ..errors import ConfigurationError
from ..util import canonical_json, json_fingerprint
from .schema import StudyConfig


def load_study_config(path: Path | str) -> StudyConfig:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ConfigurationError(f"configuration does not exist: {source}")
    suffix = source.suffix.lower()
    try:
        if suffix == ".toml":
            with source.open("rb") as handle:
                raw = tomllib.load(handle)
        elif suffix == ".json":
            raw = json.loads(source.read_text(encoding="utf-8"))
        elif suffix in {".yaml", ".yml"}:
            raw = _load_yaml(source)
        else:
            raise ConfigurationError("configuration must be TOML, JSON, or YAML")
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError(f"cannot parse {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError("top-level configuration must be an object/table")
    try:
        return StudyConfig.from_mapping(raw, source_path=source)
    except ConfigurationError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ConfigurationError(f"invalid configuration value in {source}: {exc}") from exc


def config_fingerprint(config: StudyConfig) -> str:
    value = config.to_dict()
    value.pop("source_path", None)
    return json_fingerprint(value)


def canonical_config(config: StudyConfig) -> str:
    value = config.to_dict()
    value.pop("source_path", None)
    return canonical_json(value)


def _load_yaml(source: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ConfigurationError(
            "YAML support requires PyYAML; use TOML/JSON or install llama-autotune[yaml]"
        ) from exc
    value = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError("top-level YAML value must be a mapping")
    return value
