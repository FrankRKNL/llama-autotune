from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..errors import (
    CorrectnessError,
    EffectiveStateMismatch,
    EndpointTransportError,
    StartupTimeout,
    VerificationError,
)


@dataclass(frozen=True)
class EndpointVerification:
    model_alias: str
    slot_count: int
    context_size: int
    slots: tuple[dict[str, Any], ...]
    health: dict[str, Any]
    models: dict[str, Any]


@dataclass(frozen=True)
class NearFullQualification:
    target_prompt_tokens: int
    minimum_qualifying_tokens: int
    actual_prompt_tokens: int
    actual_generation_tokens: int
    non_prompt_runtime_overhead: int
    utilization: float
    tolerance_tokens: int
    qualification_passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "near_full_target_tokens": self.target_prompt_tokens,
            "near_full_actual_tokens": self.actual_prompt_tokens,
            "near_full_utilization": self.utilization,
            "qualification_tolerance": self.tolerance_tokens,
            "qualification_passed": self.qualification_passed,
            "actual_generation_tokens": self.actual_generation_tokens,
            "non_prompt_runtime_overhead": self.non_prompt_runtime_overhead,
            "minimum_qualifying_tokens": self.minimum_qualifying_tokens,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class NearFullTokenPlan:
    """Authoritative near-full context token contract.

    Both budget planning and request construction must use this result.  The
    utilization target applies to prompt tokens, while output, template, special
    tokens, and the safety margin are independently reserved against the hard
    context limit.
    """

    context_size: int
    generation_tokens: int
    template_overhead: int
    special_tokens: int
    safety_margin: int
    target_utilization: float
    utilization_target_prompt_tokens: int
    hard_max_prompt_tokens: int
    target_prompt_tokens: int

    @property
    def planned_total_tokens(self) -> int:
        return self.target_prompt_tokens + self.generation_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": "near-full-token-contract-v1",
            "context_size": self.context_size,
            "generation_tokens": self.generation_tokens,
            "template_overhead": self.template_overhead,
            "special_tokens": self.special_tokens,
            "safety_margin": self.safety_margin,
            "target_utilization": self.target_utilization,
            "utilization_target_prompt_tokens": self.utilization_target_prompt_tokens,
            "hard_max_prompt_tokens": self.hard_max_prompt_tokens,
            "target_prompt_tokens": self.target_prompt_tokens,
            "planned_total_tokens": self.planned_total_tokens,
        }


class EndpointClient:
    def __init__(self, base_url: str, *, timeout: float = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=body, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                try:
                    parsed = json.loads(raw) if raw else None
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise EndpointTransportError(
                        f"{method} {path} returned malformed JSON"
                    ) from exc
                return response.status, parsed
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                parsed = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                parsed = raw.decode("utf-8", "replace")
            return exc.code, parsed
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EndpointTransportError(
                f"{method} {path} transport failed: {type(exc).__name__}: {exc}"
            ) from exc

    def wait_ready(
        self,
        timeout: float,
        *,
        poll_seconds: float = 1.0,
        liveness_check: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last_error = ""
        while time.monotonic() < deadline:
            if liveness_check is not None:
                liveness_check()
            try:
                status, payload = self.request_json("GET", "/health")
                if status == 200 and isinstance(payload, dict):
                    state = str(payload.get("status", "")).lower()
                    if not state or state in {"ok", "ready"}:
                        return payload
                last_error = f"HTTP {status}: {payload!r}"
            except (EndpointTransportError, OSError, TimeoutError, ValueError) as exc:
                last_error = str(exc)
            time.sleep(poll_seconds)
        raise StartupTimeout(f"endpoint did not become ready: {last_error}")

    def verify(
        self,
        *,
        alias: str,
        context_size: int,
        require_one_slot: bool = True,
        liveness_check: Callable[[], None] | None = None,
    ) -> EndpointVerification:
        health = self.wait_ready(self.timeout, liveness_check=liveness_check)
        models_status, models = self.request_json("GET", "/v1/models")
        if models_status != 200 or not isinstance(models, dict):
            raise EndpointTransportError(f"/v1/models failed: HTTP {models_status}")
        identifiers = {
            str(item.get("id"))
            for item in models.get("data", [])
            if isinstance(item, dict) and item.get("id") is not None
        }
        if alias not in identifiers:
            raise EffectiveStateMismatch(
                f"expected model alias {alias!r}, got {sorted(identifiers)!r}"
            )

        slot_status, slots = self.request_json("GET", "/slots")
        if slot_status != 200 or not isinstance(slots, list):
            raise EndpointTransportError(f"/slots unavailable: HTTP {slot_status}")
        if require_one_slot and len(slots) != 1:
            raise EffectiveStateMismatch(f"expected exactly one slot, got {len(slots)}")
        context_values = {
            int(slot["n_ctx"])
            for slot in slots
            if isinstance(slot, dict) and isinstance(slot.get("n_ctx"), (int, float))
        }
        if context_values != {context_size}:
            raise EffectiveStateMismatch(
                f"effective slot context must be {context_size}, got {sorted(context_values)}"
            )
        return EndpointVerification(
            model_alias=alias,
            slot_count=len(slots),
            context_size=context_size,
            slots=tuple(slots),
            health=health,
            models=models,
        )

    def tokenize(self, content: str, *, add_special: bool = False) -> list[int]:
        status, payload = self.request_json(
            "POST",
            "/tokenize",
            {"content": content, "add_special": add_special, "parse_special": True},
        )
        if status != 200 or not isinstance(payload, dict):
            raise EndpointTransportError(f"/tokenize failed: HTTP {status}")
        tokens = payload.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(token, int) for token in tokens):
            raise EndpointTransportError("/tokenize returned malformed tokens")
        return tokens

    def correctness_sentinel(
        self,
        *,
        model: str,
        seed: int,
        structured: bool = False,
    ) -> dict[str, Any]:
        prompt = (
            "Return only a JSON object with an integer field named answer whose value is 4."
            if structured
            else "Reply with a short, valid UTF-8 sentence."
        )
        prompt += " Answer directly without analysis or reasoning."
        primary: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64,
            "temperature": 0,
            "seed": seed,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if structured:
            primary["response_format"] = {"type": "json_object"}

        attempts: list[dict[str, Any]] = []
        status, payload = self.request_json("POST", "/v1/chat/completions", primary)
        attempts.append(_sentinel_attempt_diagnostics(status, payload))

        text, reasoning, finish = _sentinel_message(payload)
        retry_without_optional_fields = status in {400, 422}
        retry_empty_completion = status == 200 and (not isinstance(text, str) or not text.strip())
        retry_length_limited = status == 200 and str(finish).lower() == "length"
        if retry_without_optional_fields or retry_empty_completion or retry_length_limited:
            fallback = dict(primary)
            fallback["messages"] = [
                {
                    "role": "user",
                    "content": f"{prompt}\n/no_think",
                }
            ]
            fallback["max_tokens"] = 256
            if retry_without_optional_fields:
                fallback.pop("chat_template_kwargs", None)
            status, payload = self.request_json("POST", "/v1/chat/completions", fallback)
            attempts.append(_sentinel_attempt_diagnostics(status, payload))
            text, reasoning, finish = _sentinel_message(payload)

        if status != 200 or not isinstance(payload, dict):
            raise EndpointTransportError(
                "chat completion failed; "
                f"response_diagnostics={json.dumps(attempts, sort_keys=True)}"
            )
        try:
            payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise CorrectnessError(
                "malformed OpenAI-compatible response; "
                f"response_diagnostics={json.dumps(attempts, sort_keys=True)}"
            ) from exc
        if not isinstance(text, str) or not text.strip():
            raise CorrectnessError(
                "completion is empty or not text; "
                f"response_diagnostics={json.dumps(attempts, sort_keys=True)}"
            )
        text.encode("utf-8")
        if structured:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise CorrectnessError("structured sentinel did not return valid JSON") from exc
            if not isinstance(parsed, dict) or parsed.get("answer") != 4:
                raise CorrectnessError("structured sentinel returned the wrong schema/value")
        return {
            "text": text,
            "reasoning_content": reasoning,
            "finish_reason": finish,
            "usage": payload.get("usage", {}),
            "attempts": attempts,
        }

    def measure_chat_template_overhead(self, *, model: str, content: str = "x") -> int:
        """Measure effective chat-template/special-token overhead.

        `/apply-template` is preferred when exposed. A one-token completion with
        usage accounting is the controlled fallback.
        """
        status, payload = self.request_json(
            "POST",
            "/apply-template",
            {
                "messages": [{"role": "user", "content": content}],
                "add_generation_prompt": True,
            },
        )
        content_tokens = len(self.tokenize(content))
        if status == 200 and isinstance(payload, dict):
            prompt = payload.get("prompt")
            if isinstance(prompt, str):
                return max(0, len(self.tokenize(prompt)) - content_tokens)
        status, completion = self.request_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 1,
                "temperature": 0,
                "stream": False,
            },
        )
        if status != 200 or not isinstance(completion, dict):
            raise EndpointTransportError(
                f"cannot measure effective chat-template overhead: HTTP {status}"
            )
        usage = completion.get("usage")
        if not isinstance(usage, dict) or not isinstance(usage.get("prompt_tokens"), int):
            raise VerificationError("server did not report prompt token usage")
        return max(0, int(usage["prompt_tokens"]) - content_tokens)


def _sentinel_message(payload: Any) -> tuple[Any, Any, Any]:
    if not isinstance(payload, dict):
        return None, None, None
    try:
        choice = payload["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError):
        return None, None, None
    if not isinstance(choice, dict) or not isinstance(message, dict):
        return None, None, None
    reasoning = message.get("reasoning_content")
    if reasoning is None:
        reasoning = message.get("reasoning")
    return message.get("content"), reasoning, choice.get("finish_reason")


def _sentinel_attempt_diagnostics(status: int, payload: Any) -> dict[str, Any]:
    """Describe a sentinel response without persisting generated text."""

    diagnostic: dict[str, Any] = {
        "http_status": status,
        "payload_type": type(payload).__name__,
    }
    if not isinstance(payload, dict):
        return diagnostic
    diagnostic["response_keys"] = sorted(str(key) for key in payload)
    choices = payload.get("choices")
    diagnostic["choices_count"] = len(choices) if isinstance(choices, list) else None
    text, reasoning, finish = _sentinel_message(payload)
    diagnostic.update(
        {
            "finish_reason": finish,
            "content_type": type(text).__name__,
            "content_length": len(text) if isinstance(text, str) else None,
            "content_nonempty": bool(isinstance(text, str) and text.strip()),
            "reasoning_content_type": type(reasoning).__name__,
            "reasoning_content_length": (len(reasoning) if isinstance(reasoning, str) else None),
            "reasoning_content_nonempty": bool(isinstance(reasoning, str) and reasoning.strip()),
        }
    )
    usage = payload.get("usage")
    if isinstance(usage, dict):
        diagnostic["usage"] = {
            str(key): value
            for key, value in usage.items()
            if isinstance(value, (int, float, bool)) or value is None
        }
    return diagnostic


def calculate_near_full_prompt(
    *,
    context_size: int,
    generation_tokens: int,
    template_overhead: int,
    special_tokens: int,
    safety_margin: int,
    target_utilization: float,
) -> int:
    """Compatibility wrapper returning the authoritative plan's prompt target."""
    return calculate_near_full_token_plan(
        context_size=context_size,
        generation_tokens=generation_tokens,
        template_overhead=template_overhead,
        special_tokens=special_tokens,
        safety_margin=safety_margin,
        target_utilization=target_utilization,
    ).target_prompt_tokens


def calculate_near_full_token_plan(
    *,
    context_size: int,
    generation_tokens: int,
    template_overhead: int,
    special_tokens: int,
    safety_margin: int,
    target_utilization: float,
) -> NearFullTokenPlan:
    for name, value in (
        ("context_size", context_size),
        ("generation_tokens", generation_tokens),
        ("template_overhead", template_overhead),
        ("special_tokens", special_tokens),
        ("safety_margin", safety_margin),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
    if context_size <= 0:
        raise ValueError("context_size must be positive")
    reserves = (generation_tokens, template_overhead, special_tokens, safety_margin)
    if any(value < 0 for value in reserves):
        raise ValueError("near-full output and reserve token counts cannot be negative")
    if not 0 < target_utilization <= 1:
        raise ValueError("target_utilization must be in (0, 1]")
    hard_max = context_size - generation_tokens - template_overhead - special_tokens - safety_margin
    if hard_max <= 0:
        raise ValueError("overhead and output reserve consume the complete context")
    utilization_target = int(context_size * target_utilization)
    target = min(hard_max, utilization_target)
    return NearFullTokenPlan(
        context_size=context_size,
        generation_tokens=generation_tokens,
        template_overhead=template_overhead,
        special_tokens=special_tokens,
        safety_margin=safety_margin,
        target_utilization=float(target_utilization),
        utilization_target_prompt_tokens=utilization_target,
        hard_max_prompt_tokens=hard_max,
        target_prompt_tokens=target,
    )


def qualify_near_full_context(
    *,
    context_size: int,
    target_prompt_tokens: int,
    actual_prompt_tokens: int,
    actual_generation_tokens: int,
    non_prompt_runtime_overhead: int,
    absolute_tolerance_tokens: int,
    relative_tolerance: float,
    prompt_truncated: bool = False,
    context_shifted: bool = False,
) -> NearFullQualification:
    tolerance = max(
        int(absolute_tolerance_tokens),
        int(target_prompt_tokens * relative_tolerance),
    )
    minimum = target_prompt_tokens - tolerance
    reasons: list[str] = []
    if actual_prompt_tokens < minimum:
        reasons.append(
            f"actual prompt {actual_prompt_tokens} is below calculated minimum {minimum}"
        )
    occupancy = actual_prompt_tokens + actual_generation_tokens + non_prompt_runtime_overhead
    if occupancy > context_size:
        reasons.append(f"recorded context occupancy {occupancy} exceeds {context_size}")
    if actual_generation_tokens <= 0:
        reasons.append("generation did not succeed after near-full prefill")
    if prompt_truncated:
        reasons.append("prompt truncation was reported")
    if context_shifted:
        reasons.append("context shift invalidated the near-full workload")
    return NearFullQualification(
        target_prompt_tokens=target_prompt_tokens,
        minimum_qualifying_tokens=minimum,
        actual_prompt_tokens=actual_prompt_tokens,
        actual_generation_tokens=actual_generation_tokens,
        non_prompt_runtime_overhead=non_prompt_runtime_overhead,
        utilization=actual_prompt_tokens / context_size if context_size else 0.0,
        tolerance_tokens=tolerance,
        qualification_passed=not reasons,
        reasons=tuple(reasons),
    )
