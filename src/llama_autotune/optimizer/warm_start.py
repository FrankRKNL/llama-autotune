from __future__ import annotations

import json
import sqlite3
from typing import Any

from ..config.schema import StudyConfig
from ..search_space.constraints import CandidateValidator
from ..storage.database import StudyDatabase
from ..types import Candidate, Fidelity, ProposalReason
from ..util import json_fingerprint


def load_warm_start_candidates(
    config: StudyConfig,
    current_discovery: dict[str, Any],
    validator: CandidateValidator,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Load historical winners only as validated F0 priors."""
    evidence: dict[str, Any] = {
        "enabled": config.warm_start.enabled,
        "sources": [],
        "accepted": [],
        "rejected": [],
    }
    if not config.warm_start.enabled:
        return [], evidence
    current_model = current_discovery.get("model", {}).get("summary", {})
    current_backend = current_discovery.get("host", {}).get("gpu", {}).get("backend")
    proposals: list[tuple[float, float, Candidate]] = []
    seen: set[str] = set()
    for configured_path in config.warm_start.study_dirs:
        path = configured_path.expanduser().resolve()
        source: dict[str, Any] = {"path": str(path)}
        evidence["sources"].append(source)
        try:
            discovery_path = path / "discovery.json"
            database_path = path / "study.sqlite3"
            if not discovery_path.is_file() or not database_path.is_file():
                raise FileNotFoundError("missing discovery.json or study.sqlite3")
            previous = json.loads(discovery_path.read_text(encoding="utf-8"))
            compatibility = classify_environment_compatibility(
                current_discovery,
                previous,
            )
            source["compatibility"] = compatibility
            similarity = _similarity(
                current_model,
                previous.get("model", {}).get("summary", {}),
                current_backend,
                previous.get("host", {}).get("gpu", {}).get("backend"),
            )
            source["similarity"] = similarity
            if similarity < 0.5:
                source["decision"] = "skipped: model/backend similarity below 0.5"
                continue
            with StudyDatabase(database_path) as database:
                study = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
                if not study:
                    raise ValueError("historical database has no study")
                trials = [
                    trial
                    for trial in database.list_trials(str(study["id"]))
                    if trial.get("qualified") and trial.get("score") is not None
                ]
            trials.sort(key=lambda trial: float(trial["score"]), reverse=True)
            for trial in trials[: config.warm_start.max_candidates]:
                parameters = {
                    **dict(trial["parameters"]),
                    "_historical_source": {
                        "study_dir": str(path),
                        "trial_id": int(trial["id"]),
                        "environment_fingerprint": previous.get("environment_fingerprint"),
                    },
                }
                candidate = Candidate(
                    parameters=parameters,
                    reason=ProposalReason.HISTORICAL_PRIOR,
                    fidelity=Fidelity.SMOKE,
                )
                fingerprint = json_fingerprint(candidate.canonical_parameters())
                validation = validator.validate(candidate)
                if fingerprint in seen or not validation.valid:
                    evidence["rejected"].append(
                        {
                            "study_dir": str(path),
                            "trial_id": int(trial["id"]),
                            "reasons": list(validation.reasons),
                        }
                    )
                    continue
                seen.add(fingerprint)
                proposals.append((similarity, float(trial["score"]), candidate))
                evidence["accepted"].append(
                    {
                        "study_dir": str(path),
                        "trial_id": int(trial["id"]),
                        "historical_score": float(trial["score"]),
                        "similarity": similarity,
                        "compatibility": compatibility,
                    }
                )
            source["decision"] = "loaded as priors"
        except (OSError, ValueError, KeyError, json.JSONDecodeError, sqlite3.Error) as exc:
            source["decision"] = f"skipped: {type(exc).__name__}: {exc}"
    proposals.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return (
        [item[2] for item in proposals[: config.warm_start.max_candidates]],
        evidence,
    )


def classify_environment_compatibility(
    current: dict[str, Any],
    previous: dict[str, Any],
) -> str:
    if current.get("environment_fingerprint") and current.get(
        "environment_fingerprint"
    ) == previous.get("environment_fingerprint"):
        return "fully compatible"
    exact_keys = (
        ("model", "fingerprint"),
        ("image", "binary_sha256"),
        ("image", "image_id"),
        ("llama_benchy", "version"),
        ("chat_template_policy", "external_fingerprint"),
        ("tokenizer_policy", "fingerprint"),
    )
    comparable = 0
    equal = 0
    for section, key in exact_keys:
        left = current.get(section, {}).get(key)
        right = previous.get(section, {}).get(key)
        if left is None or right is None:
            continue
        comparable += 1
        if left == right:
            equal += 1
    if comparable >= 4 and equal == comparable:
        return "compatible after confirmation"
    current_summary = current.get("model", {}).get("summary", {})
    previous_summary = previous.get("model", {}).get("summary", {})
    current_backend = current.get("host", {}).get("gpu", {}).get("backend")
    previous_backend = previous.get("host", {}).get("gpu", {}).get("backend")
    if (
        _similarity(
            current_summary,
            previous_summary,
            current_backend,
            previous_backend,
        )
        >= 0.5
    ):
        return "historical prior only"
    return "incompatible"


def _similarity(
    current: Any,
    previous: Any,
    current_backend: Any,
    previous_backend: Any,
) -> float:
    if not isinstance(current, dict) or not isinstance(previous, dict):
        return 0.0
    weighted: tuple[tuple[str, float], ...] = (
        ("architecture", 0.35),
        ("block_count", 0.15),
        ("embedding_length", 0.1),
        ("attention_head_count", 0.1),
        ("file_type", 0.15),
        ("parameter_count", 0.05),
    )
    score = 0.0
    available = 0.1
    if current_backend is not None and previous_backend is not None:
        score += 0.1 if current_backend == previous_backend else 0.0
    for key, weight in weighted:
        left, right = current.get(key), previous.get(key)
        if left is None or right is None:
            continue
        available += weight
        if left == right:
            score += weight
    return score / available if available else 0.0
