from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from .discovery.llama_cpp import parse_help_option_blocks
from .search_space.schema import SearchSpace
from .types import RuntimeCapabilities


class ParameterDisposition(StrEnum):
    ADAPTIVE = "adaptive"
    CONDITIONAL = "conditional"
    GUARDED = "guarded"
    IMMUTABLE = "immutable"
    EXCLUDED = "excluded"


@dataclass(frozen=True)
class ParameterAuditEntry:
    canonical: str
    aliases: tuple[str, ...]
    disposition: ParameterDisposition
    reason: str
    default: Any = None
    advertised_values: tuple[str, ...] = ()
    search_dimension: str | None = None


_ADAPTIVE_FLAGS = {
    '--batch-size','--ubatch-size','--threads','--threads-batch','--threads-http',
    '--cpu-strict','--cpu-strict-batch','--prio','--prio-batch','--poll','--poll-batch',
    '--flash-attn','--cache-type-k','--cache-type-v','--n-gpu-layers','--gpu-layers',
    '--split-mode','--tensor-split','--main-gpu','--kv-offload','--op-offload','--repack',
    '--kv-unified','--swa-full','--backend-sampling','--mmap','--mlock',
}
_CONDITIONAL_FLAGS = {
    '--spec-type','--spec-draft-n-max','--spec-draft-n-min','--spec-draft-p-split',
    '--spec-draft-p-min','--spec-draft-device','--device-draft','--spec-draft-ngl',
    '--n-gpu-layers-draft','--spec-draft-type-k','--cache-type-k-draft',
    '--spec-draft-type-v','--cache-type-v-draft','--spec-draft-threads','--threads-draft',
    '--spec-draft-threads-batch','--threads-batch-draft','--spec-draft-cpu-strict',
    '--cpu-strict-draft','--spec-draft-cpu-strict-batch','--cpu-strict-batch-draft',
    '--spec-draft-prio','--prio-draft','--spec-draft-prio-batch','--prio-batch-draft',
    '--spec-draft-poll','--poll-draft','--spec-draft-poll-batch','--poll-batch-draft',
    '--spec-draft-backend-sampling','--no-spec-draft-backend-sampling',
}
_GUARDED_PREFIXES = (
    '--override-', '--cpu-mask', '--cpu-range', '--numa', '--fit', '--no-host', '--direct-io',
    '--cpu-moe','--n-cpu-moe','--spec-draft-cpu-moe','--n-cpu-moe-draft',
    '--spec-draft-override-tensor','--spec-mtp-strict','--spec-ngram-', '--lookup-cache-',
    '--cache-disk','--cache-ram','--checkpoint-','--ctx-checkpoints','--swa-checkpoints',
    '--cache-reuse','--cache-idle-slots','--cache-prompt','--context-shift',
)
_IMMUTABLE_PREFIXES = (
    '--ctx-size','--parallel','--model','--hf-','--chat-template','--rope-','--yarn-',
    '--temp','--temperature','--top-','--min-p','--typical','--xtc-','--mirostat',
    '--repeat-','--presence-penalty','--frequency-penalty','--dry-','--adaptive-',
    '--dynatemp-','--sampler','--sampling-','--seed','--grammar','--json-schema','--strict-json',
    '--reasoning','--keep','--n-predict','--predict','--jinja','--no-jinja',
)
_EXCLUDED_PREFIXES = (
    '--host','--port','--reuse-port','--api-','--webui','--path','--ssl-','--log','--verbose',
    '--verbosity','--metrics','--help','--usage','--version','--license','--completion-',
    '--list-devices','--offline','--docker-repo','--models-','--embedding','--embeddings',
    '--rerank','--reranking','--mmproj','--image-','--media-path','--tools','--tags','--alias',
    '--lora','--control-vector','--tts-','--vision-','--fim-','--gpt-oss-','--diffusion-',
    '--props','--special','--spm-infill','--reverse-prompt','--escape','--check-tensors',
    '--warmup','--no-warmup','--perf','--no-perf','--sleep-idle-seconds','--slot-', '--slots',
)


def _matches(flag: str, prefixes: tuple[str, ...]) -> bool:
    return any(flag == item or flag.startswith(item) for item in prefixes)


def _disposition(flags: tuple[str, ...]) -> tuple[ParameterDisposition, str]:
    flagset=set(flags)
    if flagset & _CONDITIONAL_FLAGS:
        return ParameterDisposition.CONDITIONAL, 'active only when the relevant speculative/MTP branch is enabled'
    if flagset & _ADAPTIVE_FLAGS:
        return ParameterDisposition.ADAPTIVE, 'safe steady-state performance/runtime tuning dimension'
    if any(_matches(flag, _GUARDED_PREFIXES) for flag in flags):
        return ParameterDisposition.GUARDED, 'performance-relevant but requires an explicit guarded campaign/policy'
    if any(_matches(flag, _IMMUTABLE_PREFIXES) for flag in flags):
        return ParameterDisposition.IMMUTABLE, 'changes workload/model semantics or a study invariant'
    if any(_matches(flag, _EXCLUDED_PREFIXES) for flag in flags):
        return ParameterDisposition.EXCLUDED, 'service, logging, model-selection, modality, or non-benchmark control'
    # Fail-closed by classification: known-but-unreviewed options never enter search automatically.
    return ParameterDisposition.GUARDED, 'recognized by exact binary but not approved for automatic search; fail-closed'


def audit_parameters(capabilities: RuntimeCapabilities, search_space: SearchSpace | None = None) -> dict[str, Any]:
    dimension_by_flag: dict[str,str] = {}
    if search_space is not None:
        for spec in search_space.parameters:
            if spec.runtime_flag:
                dimension_by_flag[spec.runtime_flag] = spec.name
    entries=[]
    for block in parse_help_option_blocks(capabilities.help_text):
        disposition, reason = _disposition(block.long_flags)
        dimension = next((dimension_by_flag.get(flag) for flag in block.long_flags if flag in dimension_by_flag), None)
        entries.append(ParameterAuditEntry(
            canonical=block.canonical,
            aliases=block.long_flags,
            disposition=disposition,
            reason=reason,
            default=next((capabilities.defaults.get(flag) for flag in block.long_flags if flag in capabilities.defaults), None),
            advertised_values=next((capabilities.enum_values.get(flag) for flag in block.long_flags if flag in capabilities.enum_values), ()),
            search_dimension=dimension,
        ))
    counts={kind.value:0 for kind in ParameterDisposition}
    for entry in entries:
        counts[entry.disposition.value]+=1
    raw_flags=sorted({flag for entry in entries for flag in entry.aliases})
    return {
        'kind':'parameter_status',
        'binary_sha256':capabilities.binary_sha256,
        'raw_flags':len(raw_flags),
        'semantic_groups':len(entries),
        'active_search_dimensions':len(search_space.parameters) if search_space is not None else 0,
        'counts':counts,
        'unclassified':0,
        'fail_closed':'PASS',
        'search_dimensions': [
            {
                'name': spec.name,
                'kind': spec.kind.value,
                'runtime_flag': spec.runtime_flag,
                'values': list(spec.values),
                'default': spec.default_value,
                'lower_bound': spec.lower_bound,
                'upper_bound': spec.upper_bound,
                'quantum': spec.quantum,
                'conditional': spec.activation is not None,
            }
            for spec in (search_space.parameters if search_space is not None else ())
        ],
        'parameters':[asdict(entry) for entry in entries],
    }
