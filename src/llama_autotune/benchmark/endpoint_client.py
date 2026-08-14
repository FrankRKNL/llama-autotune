from __future__ import annotations

import http.client
import json
import time
import urllib.parse
from dataclasses import asdict, dataclass
from typing import Any

from ..errors import CorrectnessError, EndpointTransportError


@dataclass(frozen=True)
class ContentProbeResult:
    prompt_tokens: int | None
    generated_tokens: int | None
    ttft_ms: float
    total_ms: float
    generation_tps: float | None
    chunk_count: int
    finish_reason: str | None
    text: str
    usage: dict[str, Any]
    timings: dict[str, Any]
    reasoning_fragment_count: int
    reasoning_character_count: int
    attempts: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _ProbeAttempt:
    http_status: int
    response_content_type: str | None
    error_body_length: int | None
    error_body_keys: tuple[str, ...]
    prompt_tokens: int | None
    generated_tokens: int | None
    ttft_ms: float
    total_ms: float
    generation_tps: float | None
    chunk_count: int
    finish_reason: str | None
    text: str
    usage: dict[str, Any]
    timings: dict[str, Any]
    content_fragment_count: int
    reasoning_fragment_count: int
    reasoning_character_count: int
    invalid_utf8: bool

    def diagnostics(self, *, thinking_kwarg: bool, no_think_suffix: bool) -> dict[str, Any]:
        """Describe the response shape without persisting generated content or reasoning."""

        return {
            "http_status": self.http_status,
            "response_content_type": self.response_content_type,
            "error_body_length": self.error_body_length,
            "error_body_keys": self.error_body_keys,
            "thinking_kwarg": thinking_kwarg,
            "no_think_suffix": no_think_suffix,
            "chunk_count": self.chunk_count,
            "content_fragment_count": self.content_fragment_count,
            "content_character_count": len(self.text),
            "reasoning_fragment_count": self.reasoning_fragment_count,
            "reasoning_character_count": self.reasoning_character_count,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "invalid_utf8": self.invalid_utf8,
            "usage": _scalar_diagnostics(self.usage),
            "timings": _scalar_diagnostics(self.timings),
        }


def run_content_probe(
    *,
    endpoint: str,
    model: str,
    prompt: str,
    generation_tokens: int,
    seed: int,
    timeout_seconds: int,
) -> ContentProbeResult:
    """Run a bounded SSE content probe with thinking disabled when supported.

    Some reasoning-capable chat templates can spend the complete output budget in
    ``reasoning_content``.  The benchmark needs ordinary response content, so the
    primary request disables thinking explicitly.  A bounded ``/no_think`` retry
    supports templates that ignore that keyword, while a 400/422 retry removes
    the optional keyword for older OpenAI-compatible servers.
    """

    parsed = urllib.parse.urlsplit(endpoint)
    if parsed.hostname is None:
        raise ValueError(f"endpoint has no hostname: {endpoint!r}")

    retry_tokens = max(generation_tokens, 256)
    plans: list[tuple[bool, bool, int]] = [(True, False, generation_tokens)]
    attempts: list[dict[str, Any]] = []
    plan_index = 0

    while plan_index < len(plans):
        thinking_kwarg, no_think_suffix, token_budget = plans[plan_index]
        plan_index += 1
        request_prompt = f"{prompt}\n/no_think" if no_think_suffix else prompt
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": request_prompt}],
            "max_tokens": token_budget,
            "temperature": 0,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if thinking_kwarg:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        attempt = _run_probe_attempt(
            parsed=parsed,
            payload=payload,
            timeout_seconds=timeout_seconds,
        )
        attempts.append(
            attempt.diagnostics(
                thinking_kwarg=thinking_kwarg,
                no_think_suffix=no_think_suffix,
            )
        )

        if attempt.http_status in {400, 422} and thinking_kwarg:
            fallback = (False, True, retry_tokens)
            if fallback not in plans:
                plans.append(fallback)
            continue
        if attempt.http_status != 200:
            raise EndpointTransportError(
                f"content probe failed; probe_diagnostics={json.dumps(attempts, sort_keys=True)}"
            )
        if attempt.invalid_utf8:
            raise CorrectnessError(
                "content probe received invalid UTF-8 SSE data; "
                f"probe_diagnostics={json.dumps(attempts, sort_keys=True)}"
            )
        if not attempt.text:
            fallback = (thinking_kwarg, True, retry_tokens)
            if not no_think_suffix and fallback not in plans:
                plans.append(fallback)
                continue
            raise CorrectnessError(
                "content probe returned no response content; "
                f"probe_diagnostics={json.dumps(attempts, sort_keys=True)}"
            )

        attempt.text.encode("utf-8")
        return ContentProbeResult(
            prompt_tokens=attempt.prompt_tokens,
            generated_tokens=attempt.generated_tokens,
            ttft_ms=attempt.ttft_ms,
            total_ms=attempt.total_ms,
            generation_tps=attempt.generation_tps,
            chunk_count=attempt.chunk_count,
            finish_reason=attempt.finish_reason,
            text=attempt.text,
            usage=attempt.usage,
            timings=attempt.timings,
            reasoning_fragment_count=attempt.reasoning_fragment_count,
            reasoning_character_count=attempt.reasoning_character_count,
            attempts=tuple(attempts),
        )

    raise CorrectnessError(
        "content probe exhausted its bounded retry plan; "
        f"probe_diagnostics={json.dumps(attempts, sort_keys=True)}"
    )


def _run_probe_attempt(
    *,
    parsed: urllib.parse.SplitResult,
    payload: dict[str, Any],
    timeout_seconds: int,
) -> _ProbeAttempt:
    hostname = parsed.hostname
    if hostname is None:
        raise ValueError("endpoint has no hostname")
    connection_class = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    connection = connection_class(hostname, parsed.port, timeout=timeout_seconds)
    encoded_payload = json.dumps(payload).encode("utf-8")
    path_prefix = parsed.path.rstrip("/")
    path = f"{path_prefix}/v1/chat/completions"
    started = time.perf_counter()
    try:
        connection.request(
            "POST",
            path,
            body=encoded_payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = connection.getresponse()
    except (http.client.HTTPException, OSError, TimeoutError) as exc:
        connection.close()
        raise EndpointTransportError(
            "content probe transport failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    response_content_type = response.getheader("Content-Type")
    if response.status != 200:
        try:
            body = response.read()
        except (http.client.HTTPException, OSError, TimeoutError) as exc:
            raise EndpointTransportError(
                "content probe response transport failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        finally:
            connection.close()
        error_body_keys: tuple[str, ...] = ()
        try:
            error_payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            error_payload = None
        if isinstance(error_payload, dict):
            error_body_keys = tuple(sorted(str(key) for key in error_payload))
        ended = time.perf_counter()
        return _ProbeAttempt(
            http_status=response.status,
            response_content_type=response_content_type,
            error_body_length=len(body),
            error_body_keys=error_body_keys,
            prompt_tokens=None,
            generated_tokens=None,
            ttft_ms=(ended - started) * 1000,
            total_ms=(ended - started) * 1000,
            generation_tps=None,
            chunk_count=0,
            finish_reason=None,
            text="",
            usage={},
            timings={},
            content_fragment_count=0,
            reasoning_fragment_count=0,
            reasoning_character_count=0,
            invalid_utf8=False,
        )

    first_content_at: float | None = None
    last_content_at: float | None = None
    fragments: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None
    chunks = 0
    content_fragment_count = 0
    reasoning_fragment_count = 0
    reasoning_character_count = 0
    invalid_utf8 = False
    try:
        while True:
            line = response.readline()
            if not line:
                break
            try:
                text_line = line.decode("utf-8").strip()
            except UnicodeDecodeError:
                invalid_utf8 = True
                break
            if not text_line.startswith("data:"):
                continue
            data = text_line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError as exc:
                raise CorrectnessError("content probe received malformed SSE JSON") from exc
            chunks += 1
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            if isinstance(event.get("timings"), dict):
                timings = event["timings"]
            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            fragment = delta.get("content")
            if isinstance(fragment, str) and fragment:
                now = time.perf_counter()
                first_content_at = first_content_at or now
                last_content_at = now
                content_fragment_count += 1
                fragments.append(fragment)
            reasoning = delta.get("reasoning_content")
            if reasoning is None:
                reasoning = delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                reasoning_fragment_count += 1
                reasoning_character_count += len(reasoning)
    except (http.client.HTTPException, OSError, TimeoutError) as exc:
        raise EndpointTransportError(
            "content probe stream transport failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    finally:
        ended = time.perf_counter()
        connection.close()

    text = "".join(fragments)
    generated = _optional_int(usage.get("completion_tokens"))
    prompt_tokens = _optional_int(usage.get("prompt_tokens"))
    generation_tps: float | None = None
    if generated and generated > 1 and first_content_at and last_content_at:
        duration = last_content_at - first_content_at
        if duration > 0:
            generation_tps = (generated - 1) / duration
    return _ProbeAttempt(
        http_status=response.status,
        response_content_type=response_content_type,
        error_body_length=None,
        error_body_keys=(),
        prompt_tokens=prompt_tokens,
        generated_tokens=generated,
        ttft_ms=((first_content_at or ended) - started) * 1000,
        total_ms=(ended - started) * 1000,
        generation_tps=generation_tps,
        chunk_count=chunks,
        finish_reason=finish_reason,
        text=text,
        usage=usage,
        timings=timings,
        content_fragment_count=content_fragment_count,
        reasoning_fragment_count=reasoning_fragment_count,
        reasoning_character_count=reasoning_character_count,
        invalid_utf8=invalid_utf8,
    )


def _optional_int(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) else None


def _scalar_diagnostics(values: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in values.items()
        if isinstance(value, (int, float, bool)) or value is None
    }
