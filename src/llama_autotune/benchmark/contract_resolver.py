from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

from ..errors import DiscoveryError
from ..types import Fidelity, Workload
from ..util import chunked_file_fingerprint
from .benchy_adapter import BenchyAdapter
from .protocol_cost import (
    BenchmarkProtocolContract,
    ProtocolRequestSpec,
    ProtocolTokenLeg,
    content_probe_request_specs,
    correctness_sentinel_request_specs,
    resolve_protocol_request_specs,
)
from .workloads import CONTENT_PROFILES, planned_workload_prompt_tokens, workloads_for_fidelity


def resolve_benchmark_protocol_contracts(
    config: Any,
    fidelity: Fidelity,
    *,
    discovery: Mapping[str, Any],
    benchy: BenchyAdapter,
    tokenizer_path: str | Path,
    include_content_probes: bool = True,
) -> dict[str, BenchmarkProtocolContract]:
    """Resolve every inference leg with the effective offline tokenizer/template.

    This is deliberately fail-closed. Physical admission must never substitute a
    characters-per-token estimate when the immutable tokenizer or external chat
    template cannot be verified on the machine that will execute the trial.
    """

    tokenizer, template = _load_effective_tokenizer(
        config,
        discovery=discovery,
        tokenizer_path=Path(tokenizer_path),
    )

    def content_count(text: str) -> int:
        value = tokenizer.encode(text, add_special_tokens=False)
        if not isinstance(value, list):
            value = list(value)
        return len(value)

    def message_count(spec: ProtocolRequestSpec) -> int:
        messages = [
            {"role": role, "content": content} for role, content in spec.messages
        ]
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if template is not None:
            kwargs["chat_template"] = template
        if spec.template_mode == "enable_thinking_false":
            kwargs["enable_thinking"] = False
        raw = tokenizer.apply_chat_template(messages, **kwargs)
        return len(_normalize_token_ids(raw))

    # This is the exact same effective tokenizer/chat-template contract used by
    # runtime near-full sizing. Keeping the value in each resolved workload
    # contract prevents cost planning from silently assuming zero template overhead.
    overhead_content = "x"
    overhead_spec = ProtocolRequestSpec(
        name="near_full.template_overhead",
        scope="per_workload",
        messages=(("user", overhead_content),),
        generation_tokens=0,
        template_mode="default",
    )
    template_overhead = max(
        0, message_count(overhead_spec) - content_count(overhead_content)
    )

    sequence = benchy.protocol_request_sequence(tokenizer_available=True)
    sequence_counts = {
        spec.name: message_count(spec) for spec in sequence.request_specs
    }
    cache_prefill_probe_tokens = (
        content_count(sequence.cache_prefill_probe_text)
        if sequence.cache_prefill_probe_text is not None
        else None
    )
    contracts: dict[str, BenchmarkProtocolContract] = {}
    for workload in workloads_for_fidelity(config.workloads, fidelity):
        additional: list[ProtocolTokenLeg] = []
        prompt_tokens = planned_workload_prompt_tokens(
            config, workload, template_overhead=template_overhead
        )
        if (
            include_content_probes
            and
            config.benchmark.run_content_probes
            and prompt_tokens <= config.benchmark.content_probe_max_prompt_tokens
        ):
            prompt, _ = _build_token_sized_text(
                workload,
                prompt_tokens,
                token_count=content_count,
            )
            specs = content_probe_request_specs(
                prompt,
                min(
                    workload.generation_tokens,
                    config.benchmark.content_probe_generation_tokens,
                ),
            )
            counts = {spec.name: message_count(spec) for spec in specs}
            additional.extend(resolve_protocol_request_specs(specs, counts))
        contracts[workload.name] = sequence.resolve(
            sequence_counts,
            cache_prefill_probe_tokens=cache_prefill_probe_tokens,
            additional_legs=tuple(additional),
            workload_prompt_tokens=prompt_tokens,
        )
    return contracts



def resolve_trial_auxiliary_protocol_legs(
    config: Any,
    *,
    discovery: Mapping[str, Any],
    tokenizer_path: str | Path,
    include_structured_sentinel: bool = False,
) -> tuple[ProtocolTokenLeg, ...]:
    """Resolve non-benchy inference that a normal trial performs.

    The startup correctness sentinel is mandatory for every physical trial.  A
    code/JSON workload additionally runs the structured sentinel.  Each sentinel
    can perform at most one fallback request; admission reserves the larger of the
    two mutually-exclusive fallback template variants instead of charging both.
    """

    tokenizer, template = _load_effective_tokenizer(
        config, discovery=discovery, tokenizer_path=Path(tokenizer_path)
    )

    def message_count(spec: ProtocolRequestSpec) -> int:
        messages = [{"role": role, "content": content} for role, content in spec.messages]
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
        if template is not None:
            kwargs["chat_template"] = template
        if spec.template_mode == "enable_thinking_false":
            kwargs["enable_thinking"] = False
        raw = tokenizer.apply_chat_template(messages, **kwargs)
        return len(_normalize_token_ids(raw))

    resolved: list[ProtocolTokenLeg] = []
    sentinel_shapes = [(False, "correctness_sentinel")]
    if include_structured_sentinel:
        sentinel_shapes.append((True, "structured_correctness_sentinel"))
    for structured, prefix in sentinel_shapes:
        specs = correctness_sentinel_request_specs(
            structured=structured, name_prefix=prefix
        )
        legs = resolve_protocol_request_specs(
            specs, {spec.name: message_count(spec) for spec in specs}
        )
        primary, *fallbacks = legs
        resolved.append(primary)
        if fallbacks:
            worst = max(fallbacks, key=lambda leg: leg.total_tokens)
            resolved.append(
                ProtocolTokenLeg(
                    name=f"{prefix}.fallback_retry.reserve",
                    scope=worst.scope,
                    prompt_tokens=worst.prompt_tokens,
                    generation_tokens=worst.generation_tokens,
                    request_count=worst.request_count,
                    source_protocol=worst.source_protocol,
                    reserve_reason="mutually_exclusive_worst_case_fallback",
                    conditional_reserve=True,
                    template_mode=f"worst_case:{worst.template_mode}",
                )
            )
    return tuple(resolved)

def _load_effective_tokenizer(
    config: Any,
    *,
    discovery: Mapping[str, Any],
    tokenizer_path: Path,
) -> tuple[Any, str | None]:
    if not tokenizer_path.is_dir():
        raise DiscoveryError(
            f"physical cost planning requires the immutable tokenizer directory: {tokenizer_path}"
        )
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise DiscoveryError(
            'physical cost planning requires installation with ".[bench]"'
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path),
        local_files_only=True,
        trust_remote_code=bool(config.tokenizer.trust_remote_code),
    )
    policy = discovery.get("chat_template_policy", {})
    if not isinstance(policy, Mapping) or policy.get("effective_mode") != "external":
        return tokenizer, None
    configured = policy.get("external_host_path")
    external = Path(str(configured)) if configured else _container_to_host(config)
    if external is None or not external.is_file():
        raise DiscoveryError(
            "physical cost planning cannot resolve the effective external chat template"
        )
    expected = policy.get("external_fingerprint")
    actual = chunked_file_fingerprint(external)
    if isinstance(expected, Mapping) and expected.get("sha256") != actual.get("sha256"):
        raise DiscoveryError("external chat template changed since discovery")
    try:
        return tokenizer, external.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DiscoveryError("external chat template is not valid UTF-8") from exc


def _container_to_host(config: Any) -> Path | None:
    target_value = config.model.chat_template.external_container_path
    if not target_value:
        return None
    for mount in config.container.mounts:
        target = str(mount.target).rstrip("/")
        if target_value == target or target_value.startswith(target + "/"):
            return Path(mount.source) / target_value[len(target) :].lstrip("/")
    return None


def _normalize_token_ids(value: Any) -> list[int]:
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if hasattr(value, "tolist"):
        value = value.tolist()
    while (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 1
        and isinstance(value[0], Sequence)
        and not isinstance(value[0], (str, bytes))
    ):
        value = value[0]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not all(
        isinstance(token, Integral) and not isinstance(token, bool) for token in value
    ):
        raise DiscoveryError("chat template returned malformed token ids")
    return [int(token) for token in value]


def _build_token_sized_text(
    workload: Workload,
    target_tokens: int,
    *,
    token_count: Callable[[str], int],
    tolerance: int = 2,
) -> tuple[str, int]:
    block = CONTENT_PROFILES.get(workload.content_profile)
    if block is None:
        raise KeyError(f"unknown content profile {workload.content_profile!r}")
    block_tokens = token_count(block)
    if block_tokens < 1:
        raise ValueError("content block tokenizes to zero tokens")
    low = max(1, target_tokens // block_tokens)
    high = max(2, low * 2)
    cache: dict[int, tuple[str, int]] = {}

    def measure(repetitions: int) -> tuple[str, int]:
        if repetitions not in cache:
            text = (block + "\n") * repetitions
            cache[repetitions] = (text, token_count(text))
        return cache[repetitions]

    while measure(high)[1] < target_tokens:
        low, high = high, high * 2
    best = measure(low)
    under: tuple[int, str, int] | None = None
    over: tuple[int, str, int] | None = None
    while low <= high:
        middle = (low + high) // 2
        current = measure(middle)
        if current[1] <= target_tokens and (under is None or current[1] > under[2]):
            under = (middle, current[0], current[1])
        if current[1] >= target_tokens and (over is None or current[1] < over[2]):
            over = (middle, current[0], current[1])
        if abs(current[1] - target_tokens) < abs(best[1] - target_tokens):
            best = current
        if abs(current[1] - target_tokens) <= tolerance:
            return current
        if current[1] < target_tokens:
            low = middle + 1
        else:
            high = middle - 1
    if under and over and under[0] < over[0]:
        suffix = over[1][len(under[1]) :]
        char_low, char_high = 0, len(suffix)
        while char_low <= char_high:
            middle = (char_low + char_high) // 2
            text = under[1] + suffix[:middle]
            current = (text, token_count(text))
            if abs(current[1] - target_tokens) < abs(best[1] - target_tokens):
                best = current
            if abs(current[1] - target_tokens) <= tolerance:
                return current
            if current[1] < target_tokens:
                char_low = middle + 1
            else:
                char_high = middle - 1
    return best
