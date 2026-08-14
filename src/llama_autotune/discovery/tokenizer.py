from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
from typing import Any

from ..config.schema import StudyConfig, TokenizerSettings
from ..errors import DiscoveryError, EnvironmentChanged
from ..util import atomic_write_json, chunked_file_fingerprint, json_fingerprint, utc_now

_RELEVANT_NAMES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
}
_RELEVANT_SUFFIXES = {".vocab", ".model", ".tiktoken"}


def resolve_tokenizer_snapshot(
    config: StudyConfig,
    destination: Path,
) -> dict[str, Any]:
    settings = config.tokenizer
    destination.mkdir(parents=True, exist_ok=True)
    # The manifest records this choice because executable tokenizer code changes
    # the trust boundary.
    trust_remote_code = bool(settings.trust_remote_code)
    _recover_incomplete_snapshots(destination)
    if settings.source == "huggingface":
        revision = _resolve_huggingface_revision(settings)
        repository = settings.repository
        final = destination / f"hf-{settings.repository.replace('/', '--')}-{revision}"
        snapshot = _prepare_atomic_snapshot(
            destination,
            final,
            lambda temporary: _download_huggingface(
                settings,
                revision,
                temporary,
            ),
            trust_remote_code=trust_remote_code,
        )
    elif settings.source == "local":
        source = Path(settings.path).expanduser().resolve()
        if not source.is_dir():
            raise DiscoveryError(f"local tokenizer directory does not exist: {source}")
        source_manifest = _file_manifest(source)
        source_fingerprint = json_fingerprint(source_manifest)
        final = destination / f"local-{source_fingerprint[:16]}"

        def copy_local(temporary: Path) -> None:
            for relative in source_manifest:
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / relative, target)

        snapshot = _prepare_atomic_snapshot(
            destination,
            final,
            copy_local,
            trust_remote_code=trust_remote_code,
        )
        revision = source_fingerprint
        repository = ""
    elif settings.source in {"legacy", "auto"}:
        raise DiscoveryError(
            "tokenizer source is unresolved; configure [tokenizer] with "
            'source="huggingface" or source="local"'
        )
    else:
        raise DiscoveryError(f"unsupported tokenizer source {settings.source!r}")

    files = _file_manifest(snapshot)
    if not files:
        raise DiscoveryError(f"tokenizer snapshot contains no recognized files: {snapshot}")
    _reject_untrusted_custom_code(snapshot, trust_remote_code=trust_remote_code)
    self_test = _load_and_self_test(snapshot, trust_remote_code=trust_remote_code)
    libraries = {
        name: _distribution_version(name)
        for name in (
            "transformers",
            "tokenizers",
            "huggingface-hub",
            "sentencepiece",
            "protobuf",
        )
    }
    manifest: dict[str, Any] = {
        "manifest_schema_version": 2,
        "schema_version": 2,
        "created_at": utc_now(),
        "tokenizer_source": settings.source,
        "source": settings.source,
        "repository": repository,
        "configured_revision": settings.revision or None,
        "resolved_revision": revision,
        "local_snapshot": str(snapshot.resolve()),
        "files": files,
        "loading_options": {
            "local_files_only": True,
            "trust_remote_code": trust_remote_code,
        },
        "snapshot_path": str(snapshot.resolve()),
        "snapshot_file_hashes": files,
        "snapshot_fingerprint": json_fingerprint(files),
        "libraries": libraries,
        "transformers_version": libraries["transformers"],
        "tokenizers_version": libraries["tokenizers"],
        "huggingface_hub_version": libraries["huggingface-hub"],
        "sentencepiece_version": libraries["sentencepiece"],
        "protobuf_version": libraries["protobuf"],
        "trust_remote_code": trust_remote_code,
        "self_test_input": self_test.get("inputs"),
        "self_test_token_ids": self_test.get("token_ids"),
        "self_test_decoded_output": self_test.get("decoded_output"),
        "self_test_special_token_behavior": self_test.get("special_token_behavior"),
        "deterministic_self_test": self_test,
        "offline_after_discovery": settings.offline_after_discovery,
    }
    stable = dict(manifest)
    stable.pop("created_at", None)
    manifest["manifest_fingerprint"] = json_fingerprint(stable)
    atomic_write_json(
        destination / f"manifest-{manifest['manifest_fingerprint'][:16]}.json",
        manifest,
    )
    return {
        "configured": config.model.tokenizer,
        "resolved": True,
        "value": str(snapshot.resolve()),
        "kind": settings.source,
        "source": settings.source,
        "repository": repository or None,
        "revision": revision,
        "resolved_revision": revision,
        "local_cache_path": str(snapshot.resolve()),
        "local_snapshot": str(snapshot.resolve()),
        "fingerprint": {
            "algorithm": "sha256",
            "files": files,
            "identity": manifest["manifest_fingerprint"],
        },
        "manifest": manifest,
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        "self_test": self_test,
    }


def verify_tokenizer_manifest(
    policy: dict[str, Any],
    *,
    allow_library_version_change_with_identical_self_test: bool = False,
) -> dict[str, Any]:
    snapshot = Path(str(policy.get("local_snapshot") or policy.get("value") or ""))
    manifest = policy.get("manifest")
    if not snapshot.is_dir() or not isinstance(manifest, dict):
        raise EnvironmentChanged("resolved tokenizer snapshot or manifest is missing")
    if snapshot.is_symlink():
        raise EnvironmentChanged("tokenizer snapshot cannot be a symbolic link")
    raw_schema = manifest.get(
        "manifest_schema_version",
        manifest.get("schema_version", 0),
    )
    if not isinstance(raw_schema, (int, str)):
        raise EnvironmentChanged("tokenizer manifest schema version is invalid")
    schema = int(raw_schema)
    if schema < 2:
        raise EnvironmentChanged(
            "tokenizer manifest predates deterministic resume verification; "
            "treat its measurements as historical prior and rediscover"
        )
    completion = snapshot / ".llama-autotune-complete.json"
    if not completion.is_file() or completion.is_symlink():
        raise EnvironmentChanged("tokenizer snapshot is incomplete")
    current = _file_manifest(snapshot)
    if current != manifest.get("files"):
        raise EnvironmentChanged("tokenizer snapshot files changed after discovery")
    try:
        completion_evidence = json.loads(completion.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnvironmentChanged("tokenizer snapshot completion marker is invalid") from exc
    if not isinstance(completion_evidence, dict) or completion_evidence.get(
        "snapshot_fingerprint"
    ) != json_fingerprint(current):
        raise EnvironmentChanged("tokenizer snapshot completion fingerprint changed")
    embedded_path = snapshot / ".llama-autotune-snapshot-manifest.json"
    try:
        embedded = json.loads(embedded_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnvironmentChanged("tokenizer snapshot manifest is missing or invalid") from exc
    if (
        not isinstance(embedded, dict)
        or embedded.get("files") != current
        or completion_evidence.get("snapshot_manifest_fingerprint") != json_fingerprint(embedded)
    ):
        raise EnvironmentChanged("tokenizer atomic snapshot manifest changed")
    stable = dict(manifest)
    recorded = stable.pop("manifest_fingerprint", None)
    stable.pop("created_at", None)
    if recorded != json_fingerprint(stable):
        raise EnvironmentChanged("tokenizer manifest fingerprint changed unexpectedly")
    loading = manifest.get("loading_options")
    if not isinstance(loading, dict):
        raise EnvironmentChanged("tokenizer loading options are missing")
    if bool(loading.get("trust_remote_code")) != bool(manifest.get("trust_remote_code")):
        raise EnvironmentChanged("tokenizer trust_remote_code setting changed")
    current_self_test = _load_and_self_test(
        snapshot,
        trust_remote_code=bool(loading.get("trust_remote_code", False)),
    )
    recorded_test = manifest.get("deterministic_self_test")
    if not isinstance(recorded_test, dict):
        raise EnvironmentChanged("tokenizer deterministic self-test is missing")
    if current_self_test.get("token_ids") != recorded_test.get("token_ids"):
        raise EnvironmentChanged("tokenizer self-test token IDs changed")
    if current_self_test.get("decoded_output") != recorded_test.get("decoded_output"):
        raise EnvironmentChanged("tokenizer self-test decoded output changed")
    if current_self_test.get("special_token_behavior") != recorded_test.get(
        "special_token_behavior"
    ):
        raise EnvironmentChanged("tokenizer special-token behavior changed")
    if current_self_test.get("metadata") != recorded_test.get("metadata"):
        raise EnvironmentChanged("tokenizer metadata changed")
    recorded_libraries = manifest.get("libraries")
    if not isinstance(recorded_libraries, dict):
        raise EnvironmentChanged("tokenizer library versions are missing")
    current_libraries = {
        name: _distribution_version(name)
        for name in (
            "transformers",
            "tokenizers",
            "huggingface-hub",
            "sentencepiece",
            "protobuf",
        )
    }
    changed_libraries = {
        name: {"recorded": recorded_libraries.get(name), "current": version}
        for name, version in current_libraries.items()
        if recorded_libraries.get(name) != version
    }
    compatibility = "fully compatible"
    if changed_libraries:
        compatibility = "requires confirmation"
        if not allow_library_version_change_with_identical_self_test:
            raise EnvironmentChanged(
                "tokenizer library versions changed although the deterministic "
                "self-test is identical; explicit compatibility confirmation is required"
            )
    return {
        "compatibility": compatibility,
        "manifest_fingerprint": recorded,
        "snapshot_fingerprint": json_fingerprint(current),
        "resolved_revision": manifest.get("resolved_revision"),
        "snapshot_path": str(snapshot.resolve()),
        "library_version_compatibility": (
            "changed-identical-self-test" if changed_libraries else "identical"
        ),
        "changed_libraries": changed_libraries,
        "self_test_verified": True,
        "offline": True,
    }


def _resolve_huggingface_revision(settings: TokenizerSettings) -> str:
    if not settings.repository:
        raise DiscoveryError("tokenizer.repository is required for a Hugging Face source")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise DiscoveryError(
            'Hugging Face tokenizer resolution requires installation with ".[bench]"'
        ) from exc
    try:
        info = HfApi().model_info(
            settings.repository,
            revision=settings.revision or None,
        )
        revision = str(info.sha)
        if len(revision) < 20:
            raise DiscoveryError("Hugging Face did not return an immutable commit hash")
    except DiscoveryError:
        raise
    except Exception as exc:
        raise DiscoveryError(f"cannot resolve tokenizer {settings.repository!r}: {exc}") from exc
    return revision


def _download_huggingface(
    settings: TokenizerSettings,
    revision: str,
    destination: Path,
) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise DiscoveryError(
            'Hugging Face tokenizer resolution requires installation with ".[bench]"'
        ) from exc
    snapshot_download(
        repo_id=settings.repository,
        revision=revision,
        local_dir=destination,
        allow_patterns=[
            "tokenizer*",
            "*token*",
            "vocab*",
            "merges*",
            "*.model",
            "*.vocab",
            "*.tiktoken",
            "generation_config.json",
            "chat_template*",
            "*.py",
        ],
    )


def _prepare_atomic_snapshot(
    destination: Path,
    final: Path,
    populate: Any,
    *,
    trust_remote_code: bool,
) -> Path:
    if final.exists():
        if (
            final.is_dir()
            and not final.is_symlink()
            and (final / ".llama-autotune-complete.json").is_file()
            and (final / ".llama-autotune-snapshot-manifest.json").is_file()
        ):
            return final.resolve()
        quarantine = destination / f".incomplete-{final.name}-{uuid.uuid4().hex}"
        os.replace(final, quarantine)
    temporary = Path(tempfile.mkdtemp(prefix=".snapshot-tmp-", dir=str(destination)))
    try:
        populate(temporary)
        files = _file_manifest(temporary)
        if not files:
            raise DiscoveryError(f"tokenizer snapshot contains no recognized files: {temporary}")
        _reject_untrusted_custom_code(temporary, trust_remote_code=trust_remote_code)
        self_test = _load_and_self_test(temporary, trust_remote_code=trust_remote_code)
        snapshot_manifest = {
            "schema": 1,
            "files": files,
            "snapshot_fingerprint": json_fingerprint(files),
            "loading_options": {
                "local_files_only": True,
                "trust_remote_code": trust_remote_code,
            },
            "libraries": {
                name: _distribution_version(name)
                for name in (
                    "transformers",
                    "tokenizers",
                    "huggingface-hub",
                    "sentencepiece",
                    "protobuf",
                )
            },
            "deterministic_self_test": self_test,
        }
        atomic_write_json(
            temporary / ".llama-autotune-snapshot-manifest.json",
            snapshot_manifest,
        )
        atomic_write_json(
            temporary / ".llama-autotune-complete.json",
            {
                "schema": 1,
                "snapshot_fingerprint": json_fingerprint(files),
                "snapshot_manifest_fingerprint": json_fingerprint(snapshot_manifest),
                "completed_at": utc_now(),
            },
        )
        _fsync_tree(temporary)
        os.replace(temporary, final)
        _fsync_directory(destination)
        return final.resolve()
    except Exception:
        if temporary.exists() and not temporary.is_symlink():
            shutil.rmtree(temporary)
        raise


def _recover_incomplete_snapshots(destination: Path) -> None:
    root = destination.resolve()
    for child in destination.iterdir():
        if not child.name.startswith(".snapshot-tmp-"):
            continue
        if child.is_symlink():
            child.unlink()
            continue
        resolved = child.resolve()
        if resolved.parent != root:
            raise DiscoveryError("unsafe tokenizer temporary directory")
        if child.is_dir():
            shutil.rmtree(child)


def _fsync_tree(directory: Path) -> None:
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                _best_effort_fsync(stream.fileno())
    _fsync_directory(directory)


def _best_effort_fsync(descriptor: int) -> None:
    # Windows rejects fsync on read-only handles; production snapshot hosts are
    # POSIX, where the full durability guarantee applies.
    try:
        os.fsync(descriptor)
    except OSError:
        if os.name != "nt":
            raise


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _file_manifest(directory: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(directory)
        if (
            path.name in _RELEVANT_NAMES
            or path.name.startswith(("tokenizer", "vocab", "merges", "chat_template"))
            or path.suffix in _RELEVANT_SUFFIXES
            or path.suffix == ".py"
        ):
            files[str(relative)] = chunked_file_fingerprint(path)
    return files


def _reject_untrusted_custom_code(directory: Path, *, trust_remote_code: bool) -> None:
    python_files = list(directory.rglob("*.py"))
    auto_map = False
    config = directory / "tokenizer_config.json"
    if config.is_file():
        try:
            raw = json.loads(config.read_text(encoding="utf-8"))
            auto_map = isinstance(raw, dict) and bool(raw.get("auto_map"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DiscoveryError(f"invalid tokenizer_config.json: {exc}") from exc
    if (python_files or auto_map) and not trust_remote_code:
        raise DiscoveryError(
            "tokenizer snapshot requires custom code; set trust_remote_code=true "
            "only after reviewing the immutable snapshot"
        )


def _load_and_self_test(
    snapshot: Path,
    *,
    trust_remote_code: bool,
) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise DiscoveryError(
            'tokenizer verification requires installation with ".[bench]"'
        ) from exc
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot),
            local_files_only=True,
            trust_remote_code=trust_remote_code,
        )
        cases = [
            "",
            "Deterministic tokenizer self-test.",
            "Nederlands: efficiëntie, betrouwbaarheid en 262144 tokens.",
            '{"answer":4,"valid":true}',
        ]
        encoded = [tokenizer.encode(case, add_special_tokens=False) for case in cases]
        if not all(
            isinstance(tokens, list) and all(isinstance(token, int) for token in tokens)
            for tokens in encoded
        ):
            raise DiscoveryError("tokenizer self-test returned malformed token ids")
        evidence: dict[str, Any] = {
            "inputs": cases,
            "token_ids": encoded,
            "decoded_output": [
                tokenizer.decode(tokens, skip_special_tokens=False) for tokens in encoded
            ],
            "cases": [
                {
                    "text_sha256": json_fingerprint(case),
                    "token_count": len(tokens),
                    "token_ids_sha256": json_fingerprint(tokens),
                }
                for case, tokens in zip(cases, encoded, strict=True)
            ],
            "special_token_behavior": {
                "bos_token_id": getattr(tokenizer, "bos_token_id", None),
                "eos_token_id": getattr(tokenizer, "eos_token_id", None),
                "pad_token_id": getattr(tokenizer, "pad_token_id", None),
                "unk_token_id": getattr(tokenizer, "unk_token_id", None),
                "add_special_tokens_empty": tokenizer.encode("", add_special_tokens=True),
            },
            "metadata": {
                "class": type(tokenizer).__name__,
                "vocab_size": getattr(tokenizer, "vocab_size", None),
                "model_max_length": getattr(tokenizer, "model_max_length", None),
                "padding_side": getattr(tokenizer, "padding_side", None),
                "truncation_side": getattr(tokenizer, "truncation_side", None),
            },
            "passed": True,
        }
        template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, str) and template:
            rendered_raw = tokenizer.apply_chat_template(
                [{"role": "user", "content": "x"}],
                tokenize=True,
                add_generation_prompt=True,
            )
            rendered = _normalize_chat_template_token_ids(rendered_raw)
            evidence["chat_template_token_count"] = len(rendered)
            evidence["chat_template_token_ids_sha256"] = json_fingerprint(rendered)
        return evidence
    except DiscoveryError:
        raise
    except Exception as exc:
        raise DiscoveryError(f"tokenizer snapshot failed deterministic load test: {exc}") from exc


def _normalize_chat_template_token_ids(value: Any) -> list[int]:
    """Extract JSON-stable token IDs from Transformers chat-template results."""
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if hasattr(value, "tolist"):
        value = value.tolist()
    while (
        isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple))
    ):
        value = value[0]
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(token, Integral) and not isinstance(token, bool) for token in value
    ):
        raise DiscoveryError("chat template self-test returned malformed token ids")
    return [int(token) for token in value]


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
