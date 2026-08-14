from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

LLAMA_BENCHY_040_REQUEST_PROTOCOL = "llama-benchy-0.4.0-request-sequence-v1"
CONTENT_PROBE_REQUEST_PROTOCOL = "llama-autotune-content-probe-bounded-retry-v1"
CORRECTNESS_SENTINEL_REQUEST_PROTOCOL = "llama-autotune-correctness-sentinel-bounded-retry-v1"


class ProtocolChargeScope(StrEnum):
    """How often a protocol request is charged by the workload planner."""

    PER_INVOCATION = "per_invocation"
    PER_WORKLOAD = "per_workload"


@dataclass(frozen=True)
class ProtocolTokenLeg:
    """A resolved inference request used for physical admission accounting.

    ``prompt_tokens`` must come from the effective chat template/tokenizer (or
    authoritative observed usage), rather than a guessed characters-per-token
    conversion. ``generation_tokens`` is the request's admission maximum.
    """

    name: str
    scope: ProtocolChargeScope
    prompt_tokens: int
    generation_tokens: int
    request_count: int = 1
    source_protocol: str = "caller-specified"
    reserve_reason: str = "mandatory"
    conditional_reserve: bool = False
    template_mode: str = "default"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("protocol token leg name cannot be empty")
        object.__setattr__(self, "scope", ProtocolChargeScope(str(self.scope)))
        _validate_token_count("prompt_tokens", self.prompt_tokens)
        _validate_token_count("generation_tokens", self.generation_tokens)
        if (
            isinstance(self.request_count, bool)
            or not isinstance(self.request_count, int)
            or self.request_count < 1
        ):
            raise ValueError("request_count must be a positive integer")
        if not self.template_mode.strip():
            raise ValueError("template_mode cannot be empty")

    @property
    def tokens_per_request(self) -> int:
        return self.prompt_tokens + self.generation_tokens

    @property
    def total_tokens(self) -> int:
        return self.tokens_per_request * self.request_count

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["scope"] = self.scope.value
        result["tokens_per_request"] = self.tokens_per_request
        result["total_tokens"] = self.total_tokens
        return result


@dataclass(frozen=True)
class ProtocolRequestSpec:
    """Unresolved request shape whose exact prompt count is caller supplied."""

    name: str
    scope: ProtocolChargeScope
    messages: tuple[tuple[str, str], ...]
    generation_tokens: int
    request_count: int = 1
    source_protocol: str = "caller-specified"
    reserve_reason: str = "mandatory"
    conditional_reserve: bool = False
    template_mode: str = "default"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("protocol request name cannot be empty")
        object.__setattr__(self, "scope", ProtocolChargeScope(str(self.scope)))
        if not self.messages or any(not role for role, _ in self.messages):
            raise ValueError("protocol requests need at least one role/content message")
        _validate_token_count("generation_tokens", self.generation_tokens)
        if (
            isinstance(self.request_count, bool)
            or not isinstance(self.request_count, int)
            or self.request_count < 1
        ):
            raise ValueError("request_count must be a positive integer")
        if not self.template_mode.strip():
            raise ValueError("template_mode cannot be empty")

    @property
    def prompt_fingerprint(self) -> str:
        payload = json.dumps(
            {"messages": self.messages, "template_mode": self.template_mode},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def resolve(self, prompt_tokens: int) -> ProtocolTokenLeg:
        _validate_token_count(f"prompt token count for {self.name!r}", prompt_tokens)
        return ProtocolTokenLeg(
            name=self.name,
            scope=self.scope,
            prompt_tokens=prompt_tokens,
            generation_tokens=self.generation_tokens,
            request_count=self.request_count,
            source_protocol=self.source_protocol,
            reserve_reason=self.reserve_reason,
            conditional_reserve=self.conditional_reserve,
            template_mode=self.template_mode,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "scope": self.scope.value,
            "message_roles": [role for role, _ in self.messages],
            "message_character_counts": [len(content) for _, content in self.messages],
            "prompt_fingerprint": self.prompt_fingerprint,
            "generation_tokens": self.generation_tokens,
            "request_count": self.request_count,
            "source_protocol": self.source_protocol,
            "reserve_reason": self.reserve_reason,
            "conditional_reserve": self.conditional_reserve,
            "template_mode": self.template_mode,
        }


@dataclass(frozen=True)
class BenchmarkProtocolContract:
    """Resolved per-invocation and once-per-workload physical request contract."""

    protocol: str
    main_warmup_runs: int
    token_legs: tuple[ProtocolTokenLeg, ...] = ()
    cache_prefill_probe_tokens: int | None = None
    workload_prompt_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.protocol.strip():
            raise ValueError("benchmark protocol name cannot be empty")
        if (
            isinstance(self.main_warmup_runs, bool)
            or not isinstance(self.main_warmup_runs, int)
            or self.main_warmup_runs < 0
        ):
            raise ValueError("main_warmup_runs cannot be negative")
        if self.cache_prefill_probe_tokens is not None:
            _validate_token_count(
                "cache_prefill_probe_tokens", self.cache_prefill_probe_tokens
            )
        if self.workload_prompt_tokens is not None:
            _validate_token_count("workload_prompt_tokens", self.workload_prompt_tokens)
        names = [leg.name for leg in self.token_legs]
        if len(names) != len(set(names)):
            raise ValueError("protocol token leg names must be unique")

    def components(self, scope: ProtocolChargeScope) -> dict[str, int]:
        return {leg.name: leg.total_tokens for leg in self.token_legs if leg.scope == scope}

    @property
    def per_invocation_tokens(self) -> int:
        return sum(self.components(ProtocolChargeScope.PER_INVOCATION).values())

    @property
    def per_workload_tokens(self) -> int:
        return sum(self.components(ProtocolChargeScope.PER_WORKLOAD).values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "main_warmup_runs": self.main_warmup_runs,
            "cache_prefill_probe_tokens": self.cache_prefill_probe_tokens,
            "workload_prompt_tokens": self.workload_prompt_tokens,
            "per_invocation_tokens": self.per_invocation_tokens,
            "per_workload_tokens": self.per_workload_tokens,
            "per_invocation_components": self.components(ProtocolChargeScope.PER_INVOCATION),
            "per_workload_components": self.components(ProtocolChargeScope.PER_WORKLOAD),
            "token_legs": [leg.to_dict() for leg in self.token_legs],
        }


@dataclass(frozen=True)
class ProtocolRequestSequence:
    """Audited request sequence awaiting exact chat-template prompt counts."""

    protocol: str
    main_warmup_runs: int
    request_specs: tuple[ProtocolRequestSpec, ...]
    cache_prefill_probe_text: str | None = None

    def __post_init__(self) -> None:
        names = [spec.name for spec in self.request_specs]
        if len(names) != len(set(names)):
            raise ValueError("protocol request names must be unique")
        if self.cache_prefill_probe_text is not None and not self.cache_prefill_probe_text:
            raise ValueError("cache_prefill_probe_text cannot be empty")

    @property
    def required_prompt_token_keys(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.request_specs)

    def resolve(
        self,
        prompt_tokens: Mapping[str, int],
        *,
        cache_prefill_probe_tokens: int | None = None,
        additional_legs: tuple[ProtocolTokenLeg, ...] = (),
        workload_prompt_tokens: int | None = None,
    ) -> BenchmarkProtocolContract:
        missing = [name for name in self.required_prompt_token_keys if name not in prompt_tokens]
        if missing:
            raise ValueError(
                "exact prompt token counts are required for protocol requests: "
                + ", ".join(missing)
            )
        resolved = tuple(spec.resolve(prompt_tokens[spec.name]) for spec in self.request_specs)
        if self.cache_prefill_probe_text is not None and cache_prefill_probe_tokens is None:
            raise ValueError(
                "exact raw token count is required for the cache context-load probe"
            )
        if self.cache_prefill_probe_text is None and cache_prefill_probe_tokens is not None:
            raise ValueError(
                "cache_prefill_probe_tokens were supplied for a sequence without a probe"
            )
        return BenchmarkProtocolContract(
            protocol=self.protocol,
            main_warmup_runs=self.main_warmup_runs,
            token_legs=resolved + tuple(additional_legs),
            cache_prefill_probe_tokens=cache_prefill_probe_tokens,
            workload_prompt_tokens=workload_prompt_tokens,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "main_warmup_runs": self.main_warmup_runs,
            "cache_prefill_probe_text_sha256": (
                hashlib.sha256(self.cache_prefill_probe_text.encode("utf-8")).hexdigest()
                if self.cache_prefill_probe_text is not None
                else None
            ),
            "required_prompt_token_keys": list(self.required_prompt_token_keys),
            "request_specs": [spec.to_dict() for spec in self.request_specs],
        }


def resolve_protocol_request_specs(
    specs: tuple[ProtocolRequestSpec, ...],
    prompt_tokens: Mapping[str, int],
) -> tuple[ProtocolTokenLeg, ...]:
    """Resolve request specs without silently defaulting a template overhead."""

    missing = [spec.name for spec in specs if spec.name not in prompt_tokens]
    if missing:
        raise ValueError(
            "exact prompt token counts are required for protocol requests: " + ", ".join(missing)
        )
    return tuple(spec.resolve(prompt_tokens[spec.name]) for spec in specs)


def content_probe_request_specs(
    prompt: str,
    generation_tokens: int,
    *,
    name_prefix: str = "content_probe",
) -> tuple[ProtocolRequestSpec, ...]:
    """Return the bounded primary-plus-retry admission sequence.

    ``run_content_probe`` can execute a second request after a 400/422 or an
    empty-content response. After empty content, that retry can itself reject the
    optional thinking keyword and cause the third request. Both retry prompt
    variants are therefore resolved and reserved. The retry's 256-token minimum
    is part of that function's explicit protocol, not a tokenization estimate.
    """

    if (
        isinstance(generation_tokens, bool)
        or not isinstance(generation_tokens, int)
        or generation_tokens < 1
    ):
        raise ValueError("generation_tokens must be a positive integer")
    prefix = name_prefix.strip()
    if not prefix:
        raise ValueError("name_prefix cannot be empty")
    retry_tokens = max(generation_tokens, 256)
    return (
        ProtocolRequestSpec(
            name=f"{prefix}.primary",
            scope=ProtocolChargeScope.PER_WORKLOAD,
            messages=(("user", prompt),),
            generation_tokens=generation_tokens,
            source_protocol=CONTENT_PROBE_REQUEST_PROTOCOL,
            reserve_reason="mandatory_primary",
            template_mode="enable_thinking_false",
        ),
        ProtocolRequestSpec(
            name=f"{prefix}.fallback_retry.thinking_disabled",
            scope=ProtocolChargeScope.PER_WORKLOAD,
            messages=(("user", f"{prompt}\n/no_think"),),
            generation_tokens=retry_tokens,
            source_protocol=CONTENT_PROBE_REQUEST_PROTOCOL,
            reserve_reason="empty_content_retry",
            conditional_reserve=True,
            template_mode="enable_thinking_false",
        ),
        ProtocolRequestSpec(
            name=f"{prefix}.fallback_retry.default_template",
            scope=ProtocolChargeScope.PER_WORKLOAD,
            messages=(("user", f"{prompt}\n/no_think"),),
            generation_tokens=retry_tokens,
            source_protocol=CONTENT_PROBE_REQUEST_PROTOCOL,
            reserve_reason="unsupported_thinking_kwarg_retry",
            conditional_reserve=True,
            template_mode="default",
        ),
    )



def correctness_sentinel_request_specs(
    *,
    structured: bool = False,
    name_prefix: str = "correctness_sentinel",
) -> tuple[ProtocolRequestSpec, ...]:
    """Return the exact primary and mutually-exclusive fallback request shapes.

    ``EndpointClient.correctness_sentinel`` always executes the primary request and
    can execute at most one fallback.  Both possible fallback template modes are
    represented here so the resolver can reserve the more expensive one without
    double charging two alternatives that can never both execute.
    """

    prefix = name_prefix.strip()
    if not prefix:
        raise ValueError("name_prefix cannot be empty")
    prompt = (
        "Return only a JSON object with an integer field named answer whose value is 4."
        if structured
        else "Reply with a short, valid UTF-8 sentence."
    )
    prompt += " Answer directly without analysis or reasoning."
    fallback_prompt = f"{prompt}\n/no_think"
    return (
        ProtocolRequestSpec(
            name=f"{prefix}.primary",
            scope=ProtocolChargeScope.PER_WORKLOAD,
            messages=(("user", prompt),),
            generation_tokens=64,
            source_protocol=CORRECTNESS_SENTINEL_REQUEST_PROTOCOL,
            reserve_reason="mandatory_primary",
            template_mode="enable_thinking_false",
        ),
        ProtocolRequestSpec(
            name=f"{prefix}.fallback_retry.thinking_disabled",
            scope=ProtocolChargeScope.PER_WORKLOAD,
            messages=(("user", fallback_prompt),),
            generation_tokens=256,
            source_protocol=CORRECTNESS_SENTINEL_REQUEST_PROTOCOL,
            reserve_reason="empty_or_length_retry",
            conditional_reserve=True,
            template_mode="enable_thinking_false",
        ),
        ProtocolRequestSpec(
            name=f"{prefix}.fallback_retry.default_template",
            scope=ProtocolChargeScope.PER_WORKLOAD,
            messages=(("user", fallback_prompt),),
            generation_tokens=256,
            source_protocol=CORRECTNESS_SENTINEL_REQUEST_PROTOCOL,
            reserve_reason="unsupported_optional_field_retry",
            conditional_reserve=True,
            template_mode="default",
        ),
    )

def _validate_token_count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
