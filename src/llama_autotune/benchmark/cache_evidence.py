from __future__ import annotations

import copy
import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

CACHE_EVIDENCE_CLASSIFICATION_PROTOCOL = "cache-evidence-v2"


class CacheReuseStatus(StrEnum):
    """Truthful semantic state of a cached-prefix measurement."""

    CONFIRMED = "confirmed"
    INFERRED = "inferred"
    UNCONFIRMED = "unconfirmed"
    FALLBACK = "fallback"
    PROTOCOL_FAILURE = "protocol_failure"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class ServerCacheEvent:
    kind: str
    line_number: int
    excerpt: str
    timestamp: str | None = None
    lcp_tokens: int | None = None
    cached_tokens: int | None = None
    request_tokens: int | None = None
    reuse_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TIMESTAMP = re.compile(r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\S+Z)\s")
_PARTIAL_ROLLBACK = re.compile(
    r"partial-prefix rollback:.*?\blcp\s*=\s*(?P<lcp>\d+)"
    r".*?\bcached_tokens\s*=\s*(?P<cached>\d+)"
    r".*?\brequest_tokens\s*=\s*(?P<request>\d+)",
    re.IGNORECASE,
)
_FULL_REPROCESSING = (
    re.compile(
        r"forcing full prompt re-processing due to lack of cache data",
        re.IGNORECASE,
    ),
    re.compile(r"cache (?:reuse )?fallback.*?full prompt", re.IGNORECASE),
    re.compile(r"full prompt re-?processing.*?cache (?:miss|unavailable)", re.IGNORECASE),
)
_CONFIRMED_REUSE = (
    re.compile(
        r"\b(?:reused|reusing)\s+(?P<tokens>\d+)\s+"
        r"(?:cached\s+)?(?:prefix\s+)?tokens\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:prefix[_ -]?cache|cache)\s+hit(?:[_ -]?tokens)?"
        r"\s*[=:]\s*(?P<tokens>\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcache[_ -]?hit[_ -]?tokens\s*[=:]\s*(?P<tokens>\d+)\b",
        re.IGNORECASE,
    ),
)


def parse_server_cache_events(log_text: str) -> tuple[ServerCacheEvent, ...]:
    """Parse only explicit cache outcomes from a llama.cpp server log.

    A partial-prefix rollback is context, not proof of failure by itself. When a
    subsequent full-reprocessing message occurs, its nearest rollback supplies
    request-token scope for deterministic historical attribution.
    """

    events: list[ServerCacheEvent] = []
    latest_rollback: tuple[int, re.Match[str]] | None = None
    for line_number, raw_line in enumerate(str(log_text or "").splitlines(), start=1):
        line = raw_line.strip()
        timestamp_match = _TIMESTAMP.match(line)
        timestamp = timestamp_match.group("timestamp") if timestamp_match else None
        rollback_match = _PARTIAL_ROLLBACK.search(line)
        if rollback_match:
            latest_rollback = (line_number, rollback_match)
            events.append(
                ServerCacheEvent(
                    kind="partial_rollback",
                    line_number=line_number,
                    excerpt=_bounded_excerpt(line),
                    timestamp=timestamp,
                    lcp_tokens=int(rollback_match.group("lcp")),
                    cached_tokens=int(rollback_match.group("cached")),
                    request_tokens=int(rollback_match.group("request")),
                )
            )
        if any(pattern.search(line) for pattern in _FULL_REPROCESSING):
            rollback = (
                latest_rollback[1]
                if latest_rollback is not None and line_number - latest_rollback[0] <= 4
                else None
            )
            events.append(
                ServerCacheEvent(
                    kind="fallback",
                    line_number=line_number,
                    excerpt=_bounded_excerpt(line),
                    timestamp=timestamp,
                    lcp_tokens=(int(rollback.group("lcp")) if rollback else None),
                    cached_tokens=(int(rollback.group("cached")) if rollback else None),
                    request_tokens=(int(rollback.group("request")) if rollback else None),
                )
            )
        for pattern in _CONFIRMED_REUSE:
            reuse_match = pattern.search(line)
            if reuse_match:
                events.append(
                    ServerCacheEvent(
                        kind="confirmed_reuse",
                        line_number=line_number,
                        excerpt=_bounded_excerpt(line),
                        timestamp=timestamp,
                        reuse_tokens=int(reuse_match.group("tokens")),
                    )
                )
                break
    return tuple(events)


def reclassify_cache_evidence(
    existing_evidence: Mapping[str, Any],
    *,
    server_log_text: str | None = None,
    log_scope_is_workload: bool = False,
    policy: str | None = None,
) -> dict[str, Any]:
    """Return a deterministic derived classification without mutating evidence.

    ``server_log_text`` may be a workload-scoped slice. For a whole-trial log,
    leave ``log_scope_is_workload`` false; events are then attributed only when
    their request/LCP token counts match the cached workload contract.
    """

    result = copy.deepcopy(dict(existing_evidence))
    requested = bool(result.get("prefix_cache_protocol_requested"))
    selected_policy = str(policy or result.get("cache_evidence_policy") or "protocol")
    prefix_tokens = _nonnegative_int(
        result.get("cached_prefix_tokens_requested", result.get("requested_cached_depth"))
    )
    new_tokens = _nonnegative_int(result.get("new_prompt_tokens_requested"))
    protocol_completed = bool(
        result.get("prefix_cache_protocol_completed", result.get("cache_protocol_completed"))
    )
    direct_hit = _nonnegative_int(
        result.get("direct_cache_hit_tokens", result.get("actual_cache_hit_tokens"))
    )
    newly_processed = _nonnegative_int(result.get("newly_processed_prompt_tokens"))
    direct_source = str(result.get("cache_direct_source") or "")
    direct_available = direct_hit is not None or newly_processed is not None

    parsed_events = parse_server_cache_events(server_log_text or "")
    matched_events = _events_for_workload(
        parsed_events,
        prefix_tokens=prefix_tokens,
        new_prompt_tokens=new_tokens,
        scoped=log_scope_is_workload,
    )
    fallback_events = tuple(event for event in matched_events if event.kind == "fallback")
    reuse_events = tuple(
        event for event in matched_events if event.kind == "confirmed_reuse"
    )

    tolerance = _token_tolerance(prefix_tokens, new_tokens)
    expected_total = (
        prefix_tokens + new_tokens
        if prefix_tokens is not None and new_tokens is not None
        else None
    )
    explicit_zero_hit = direct_hit == 0
    direct_full_reprocessing = bool(
        newly_processed is not None
        and expected_total is not None
        and newly_processed >= max(1, expected_total - tolerance)
    )
    explicit_fallback = bool(fallback_events or explicit_zero_hit or direct_full_reprocessing)
    sufficient_direct_hit = bool(
        direct_hit is not None
        and prefix_tokens is not None
        and direct_hit >= max(1, prefix_tokens - tolerance)
    )
    sufficient_log_hit = any(
        event.reuse_tokens is not None
        and prefix_tokens is not None
        and event.reuse_tokens >= max(1, prefix_tokens - tolerance)
        for event in reuse_events
    )
    small_direct_evaluation = bool(
        newly_processed is not None
        and new_tokens is not None
        and newly_processed <= new_tokens + tolerance
        and not explicit_zero_hit
    )
    legacy_server_signal = bool(result.get("cache_reuse_confirmed")) and str(
        result.get("cache_evidence_source") or ""
    ) in {"server-metrics", "server-logs"}

    if not requested:
        status = CacheReuseStatus.NOT_APPLICABLE
        reason = "workload does not request cached-prefix reuse"
    elif explicit_fallback:
        status = CacheReuseStatus.FALLBACK
        reason = _fallback_reason(
            fallback_events,
            explicit_zero_hit=explicit_zero_hit,
            direct_full_reprocessing=direct_full_reprocessing,
        )
    elif not protocol_completed:
        status = CacheReuseStatus.PROTOCOL_FAILURE
        reason = str(result.get("failure_reason") or "cache request protocol did not complete")
    elif sufficient_direct_hit or sufficient_log_hit:
        status = CacheReuseStatus.CONFIRMED
        reason = "direct evidence confirms reuse of the requested cached prefix"
    elif small_direct_evaluation or legacy_server_signal or bool(reuse_events):
        status = CacheReuseStatus.INFERRED
        reason = "direct runtime evidence strongly implies prefix reuse"
    else:
        status = CacheReuseStatus.UNCONFIRMED
        reason = "cache protocol completed, but runtime reuse telemetry is unavailable"

    semantic_valid = status in {CacheReuseStatus.CONFIRMED, CacheReuseStatus.INFERRED}
    full_context_valid = bool(status == CacheReuseStatus.FALLBACK and protocol_completed)
    policy_satisfied = _policy_satisfied(
        selected_policy,
        status=status,
        direct_source=direct_source,
        matched_events=matched_events,
        sufficient_direct_hit=sufficient_direct_hit,
    )
    if status == CacheReuseStatus.NOT_APPLICABLE:
        policy_satisfied = True

    evidence_source = _evidence_source(
        status,
        direct_source=direct_source,
        sufficient_direct_hit=sufficient_direct_hit,
        small_direct_evaluation=small_direct_evaluation,
        matched_events=matched_events,
    )
    disposition = {
        CacheReuseStatus.CONFIRMED: "cache_specific",
        CacheReuseStatus.INFERRED: "cache_specific",
        CacheReuseStatus.FALLBACK: "ordinary_full_context_only",
        CacheReuseStatus.NOT_APPLICABLE: "not_applicable",
    }.get(status, "exclude")

    previous_failure = str(result.get("failure_reason") or "").strip()
    failure_reason = None
    if requested and not policy_satisfied:
        failure_reason = reason
        if status == CacheReuseStatus.PROTOCOL_FAILURE and previous_failure:
            failure_reason = previous_failure
        elif selected_policy not in {"protocol", "server_metrics", "server_logs", "strict_direct"}:
            failure_reason = f"unknown cache evidence policy {selected_policy!r}"
        elif semantic_valid:
            failure_reason = f"cache evidence policy {selected_policy!r} was not satisfied"
        elif status == CacheReuseStatus.UNCONFIRMED and selected_policy != "protocol":
            failure_reason = (
                f"cache evidence policy {selected_policy!r} was not satisfied: {reason}"
            )

    result.update(
        {
            "classification_protocol": CACHE_EVIDENCE_CLASSIFICATION_PROTOCOL,
            "cache_reuse_status": status.value,
            "cache_semantic_valid": semantic_valid,
            "ordinary_full_context_semantic_valid": full_context_valid,
            "scoring_disposition": disposition,
            "fallback_full_reprocessing_detected": status == CacheReuseStatus.FALLBACK,
            "cache_observability_available": bool(direct_available or matched_events),
            "cache_reuse_inferred": semantic_valid,
            "cache_reuse_confirmed": status == CacheReuseStatus.CONFIRMED,
            "cache_evidence_source": evidence_source,
            "cache_evidence_policy": selected_policy,
            "evidence_policy_satisfied": policy_satisfied,
            "classification_reason": reason,
            "failure_reason": failure_reason,
            "classification_provenance": {
                "protocol": CACHE_EVIDENCE_CLASSIFICATION_PROTOCOL,
                "input_evidence_protocol": existing_evidence.get("classification_protocol"),
                "server_log_supplied": server_log_text is not None,
                "server_log_scope": "workload" if log_scope_is_workload else "token-matched",
                "server_log_sha256": (
                    hashlib.sha256(server_log_text.encode("utf-8")).hexdigest()
                    if server_log_text is not None
                    else None
                ),
                "parsed_event_count": len(parsed_events),
                "matched_events": [event.to_dict() for event in matched_events],
                "direct_cache_hit_tokens": direct_hit,
                "newly_processed_prompt_tokens": newly_processed,
                "token_match_tolerance": tolerance,
            },
        }
    )
    return result


def cache_semantic_valid(evidence: Mapping[str, Any] | None) -> bool:
    """Scoring-facing predicate for cache-specific workload evidence."""

    return bool(
        isinstance(evidence, Mapping)
        and evidence.get("cache_reuse_status")
        in {CacheReuseStatus.CONFIRMED.value, CacheReuseStatus.INFERRED.value}
        and evidence.get("cache_semantic_valid") is True
    )


def _events_for_workload(
    events: tuple[ServerCacheEvent, ...],
    *,
    prefix_tokens: int | None,
    new_prompt_tokens: int | None,
    scoped: bool,
) -> tuple[ServerCacheEvent, ...]:
    if scoped:
        return tuple(event for event in events if event.kind != "partial_rollback")
    if prefix_tokens is None:
        return ()
    tolerance = _token_tolerance(prefix_tokens, new_prompt_tokens)
    expected_request = (
        prefix_tokens + new_prompt_tokens if new_prompt_tokens is not None else None
    )
    matched: list[ServerCacheEvent] = []
    for event in events:
        if event.kind == "partial_rollback":
            continue
        if event.kind == "confirmed_reuse" and event.reuse_tokens is not None:
            if event.reuse_tokens >= max(1, prefix_tokens - tolerance):
                matched.append(event)
            continue
        if event.request_tokens is None or expected_request is None:
            continue
        request_matches = abs(event.request_tokens - expected_request) <= tolerance
        lcp_matches = event.lcp_tokens is None or abs(event.lcp_tokens - prefix_tokens) <= tolerance
        if request_matches and lcp_matches:
            matched.append(event)
    return tuple(matched)


def _policy_satisfied(
    policy: str,
    *,
    status: CacheReuseStatus,
    direct_source: str,
    matched_events: tuple[ServerCacheEvent, ...],
    sufficient_direct_hit: bool,
) -> bool:
    semantic_valid = status in {CacheReuseStatus.CONFIRMED, CacheReuseStatus.INFERRED}
    if policy == "protocol":
        # "protocol" now means a valid protocol plus positive runtime evidence;
        # structural completion alone is deliberately insufficient.
        return semantic_valid
    if policy == "server_metrics":
        return semantic_valid and direct_source == "server_metrics"
    if policy == "server_logs":
        return semantic_valid and (
            direct_source == "server_logs"
            or any(event.kind == "confirmed_reuse" for event in matched_events)
        )
    if policy == "strict_direct":
        return status == CacheReuseStatus.CONFIRMED and sufficient_direct_hit
    return False


def _evidence_source(
    status: CacheReuseStatus,
    *,
    direct_source: str,
    sufficient_direct_hit: bool,
    small_direct_evaluation: bool,
    matched_events: tuple[ServerCacheEvent, ...],
) -> str:
    if status == CacheReuseStatus.FALLBACK:
        if any(event.kind == "fallback" for event in matched_events):
            return "server-logs-fallback"
        return "direct-token-fields-fallback"
    if sufficient_direct_hit:
        return direct_source or "llama-benchy-direct-token-field"
    if any(event.kind == "confirmed_reuse" for event in matched_events):
        return "server-logs"
    if small_direct_evaluation:
        return direct_source or "direct-newly-processed-token-field"
    if status == CacheReuseStatus.PROTOCOL_FAILURE:
        return "protocol-structure"
    return "unavailable"


def _fallback_reason(
    events: tuple[ServerCacheEvent, ...],
    *,
    explicit_zero_hit: bool,
    direct_full_reprocessing: bool,
) -> str:
    if events:
        return "server log explicitly reports full prompt reprocessing"
    if explicit_zero_hit:
        return "direct cache telemetry reports zero cached-prefix hit tokens"
    if direct_full_reprocessing:
        return "direct token telemetry reports full prompt reprocessing"
    return "cache reuse fell back to full prompt processing"


def _token_tolerance(prefix_tokens: int | None, new_tokens: int | None) -> int:
    total = max(0, int(prefix_tokens or 0)) + max(0, int(new_tokens or 0))
    # Allows tokenizer/chat-wrapper bookkeeping without matching a distinct
    # prefix-only request. At 32K this is 64 tokens.
    return max(8, min(256, math.ceil(total * 0.002)))


def _nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return int(number) if math.isfinite(number) and number >= 0 else None


def _bounded_excerpt(line: str, *, limit: int = 320) -> str:
    normalized = " ".join(line.split())
    return normalized if len(normalized) <= limit else normalized[: limit - 3] + "..."
