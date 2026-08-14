from __future__ import annotations

from pathlib import Path
from dataclasses import replace

import pytest

from helpers import capabilities, config_mapping, fixture_path
from llama_autotune.config.schema import StudyConfig
from llama_autotune.errors import ConfigurationError
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.types import Candidate, ProposalReason


def fixed_mapping() -> dict:
    data = config_mapping(fixture_path('/tmp/model.gguf'))
    data['gpu_topology'] = {
        'policy': 'fixed',
        'devices': [0, 1],
        'allow_reordering': False,
        'split_modes': ['tensor', 'layer'],
        'tune_tensor_split': True,
        'minimum_tensor_split_share': 0.25,
        'tune_main_gpu': True,
        'tune_mtp_draft_device': True,
    }
    data['gpu_occupancy'] = {'policy': 'wait'}
    return data


def host4() -> dict:
    return {
        'cpu': {'logical_count': 24, 'thread_siblings': {}},
        'gpu': {'devices': [{}, {}, {}, {}]},
    }


def test_fixed_topology_search_space_never_exposes_other_gpu_membership() -> None:
    config = StudyConfig.from_mapping(fixed_mapping())
    caps = capabilities()
    caps = replace(caps, flags=frozenset({*caps.flags, '--main-gpu'}))
    space = build_search_space(config, caps, host4())
    gpu = space.get('gpu_subset')
    assert gpu.values == ((0, 1),)
    assert space.allowed_gpu_subsets == ((0, 1),)
    assert space.get('main_gpu').values == (0, 1)
    assert space.get('mtp_draft_device').values == ('ROCm0', 'ROCm1')
    assert set(space.get('split_mode').values) == {'tensor', 'layer'}
    assert all(len(value) == 2 for value in space.get('tensor_split').values)
    assert all(min(value) >= 0.25 - 1e-9 for value in space.get('tensor_split').values)


def test_fixed_topology_normalization_force_maps_to_exact_pair() -> None:
    config = StudyConfig.from_mapping(fixed_mapping())
    space = build_search_space(config, capabilities(), host4())
    normalized = space.normalize({**config.baseline, 'gpu_subset': (0, 1, 2)})
    assert normalized['gpu_subset'] == (0, 1)
    assert normalized['visible_device_indices'] == '0,1'
    assert normalized['llama_devices'] == ['ROCm0', 'ROCm1']
    assert len(normalized['tensor_split']) == 2


def test_validator_rejects_explicit_membership_escape_instead_of_silently_learning_it() -> None:
    config = StudyConfig.from_mapping(fixed_mapping())
    space = build_search_space(config, capabilities(), host4())
    validator = CandidateValidator(config, capabilities(), space)
    result = validator.validate(
        Candidate(
            {**config.baseline, 'gpu_subset': (0, 1, 2)},
            ProposalReason.BRANCH_SEED,
        )
    )
    assert result.valid is False
    assert result.classification == 'policy_ineligible'
    assert 'fixed gpu_topology' in result.reasons[0]


def test_fixed_topology_can_allow_order_only_without_changing_membership() -> None:
    data = fixed_mapping()
    data['gpu_topology']['allow_reordering'] = True
    config = StudyConfig.from_mapping(data)
    space = build_search_space(config, capabilities(), host4())
    assert space.get('gpu_subset').values == ((0, 1), (1, 0))
    assert all(set(value) == {0, 1} for value in space.get('gpu_subset').values)


def test_fixed_topology_rejects_exclude_busy_gpu_rewrite_policy() -> None:
    data = fixed_mapping()
    data['gpu_occupancy']['policy'] = 'exclude-busy-gpus'
    with pytest.raises(ConfigurationError, match='exclude-busy-gpus'):
        StudyConfig.from_mapping(data)


def test_fixed_topology_requires_baseline_visibility_to_match() -> None:
    data = fixed_mapping()
    data['baseline']['hip_visible_devices'] = '1,0'
    with pytest.raises(ConfigurationError, match='must match baseline'):
        StudyConfig.from_mapping(data)


def test_fixed_multi_gpu_rejects_none_split_mode() -> None:
    data = fixed_mapping()
    data['gpu_topology']['split_modes'] = ['tensor', 'none']
    with pytest.raises(ConfigurationError, match='cannot include none'):
        StudyConfig.from_mapping(data)


def test_search_include_exclude_filters_runtime_dimensions_but_preserves_fixed_topology_guard() -> None:
    data = fixed_mapping()
    data['search'] = {
        'include_parameters': ['batch_size', 'ubatch_size'],
        'exclude_parameters': [],
    }
    config = StudyConfig.from_mapping(data)
    space = build_search_space(config, capabilities(), host4())
    names = {spec.name for spec in space.parameters}
    assert names == {'gpu_subset', 'batch_size', 'ubatch_size'}
    assert space.get('gpu_subset').values == ((0, 1),)


def test_search_filter_overlap_is_rejected() -> None:
    data = fixed_mapping()
    data['search'] = {
        'include_parameters': ['batch_size'],
        'exclude_parameters': ['batch_size'],
    }
    with pytest.raises(ConfigurationError, match='overlap'):
        StudyConfig.from_mapping(data)


def test_fixed_topology_branch_seeds_never_leave_pair() -> None:
    config = StudyConfig.from_mapping(fixed_mapping())
    space = build_search_space(config, capabilities(), host4())
    validator = CandidateValidator(config, capabilities(), space)
    optimizer = RacingOptimizer(config, space, validator)
    # Initial queue is deliberately broad in proposal types; every topology seed
    # must nevertheless retain the fixed membership.
    branch = [c for c in optimizer.queue if c.reason == ProposalReason.BRANCH_SEED]
    assert branch
    assert all(tuple(c.parameters['gpu_subset']) == (0, 1) for c in branch)
    assert {c.parameters['split_mode'] for c in branch} <= {'tensor', 'layer'}


def test_adaptive_tensor_split_non_anchor_is_valid_inside_fixed_safe_region() -> None:
    config = StudyConfig.from_mapping(fixed_mapping())
    space = build_search_space(config, capabilities(), host4())
    validator = CandidateValidator(config, capabilities(), space)
    candidate = Candidate(
        {**config.baseline, 'gpu_subset': (0, 1), 'tensor_split': (0.62, 0.38), 'mtp_enabled': True, 'spec_type': 'draft-mtp'},
        ProposalReason.TENSOR_SPLIT_REFINEMENT,
    )
    result = validator.validate(candidate)
    assert result.valid, result.reasons


def test_fixed_tensor_split_refinement_rejects_below_configured_share() -> None:
    config = StudyConfig.from_mapping(fixed_mapping())
    space = build_search_space(config, capabilities(), host4())
    validator = CandidateValidator(config, capabilities(), space)
    candidate = Candidate(
        {**config.baseline, 'gpu_subset': (0, 1), 'tensor_split': (0.80, 0.20), 'mtp_enabled': True, 'spec_type': 'draft-mtp'},
        ProposalReason.TENSOR_SPLIT_REFINEMENT,
    )
    result = validator.validate(candidate)
    assert result.valid is False
    assert any('minimum_tensor_split_share' in reason for reason in result.reasons)


def test_expected_physical_ids_authenticate_fixed_runtime_indices() -> None:
    data = fixed_mapping()
    data['gpu_topology']['expected_physical_ids'] = ['GPU-aaaa', '0xbbbb']
    config = StudyConfig.from_mapping(data)
    host = host4()
    host['gpu']['runtime_order'] = [
        {'runtime_index': 0, 'uuid': 'GPU-AAAA', 'unique_id': '0xaaaa'},
        {'runtime_index': 1, 'uuid': 'GPU-BBBB', 'unique_id': '0xbbbb'},
        {'runtime_index': 2, 'uuid': 'GPU-CCCC', 'unique_id': '0xcccc'},
        {'runtime_index': 3, 'uuid': 'GPU-DDDD', 'unique_id': '0xdddd'},
    ]
    space = build_search_space(config, capabilities(), host)
    assert space.allowed_gpu_subsets == ((0, 1),)


def test_expected_physical_ids_fail_closed_on_mapping_change() -> None:
    data = fixed_mapping()
    data['gpu_topology']['expected_physical_ids'] = ['GPU-aaaa', 'GPU-bbbb']
    config = StudyConfig.from_mapping(data)
    host = host4()
    host['gpu']['runtime_order'] = [
        {'runtime_index': 0, 'uuid': 'GPU-AAAA'},
        {'runtime_index': 1, 'uuid': 'GPU-CCCC'},
    ]
    with pytest.raises(ConfigurationError, match='physical identity mismatch'):
        build_search_space(config, capabilities(), host)


def test_explicit_include_parameter_fails_closed_when_runtime_cannot_offer_it() -> None:
    data = fixed_mapping()
    data['search'] = {'include_parameters': ['definitely_missing_dimension']}
    config = StudyConfig.from_mapping(data)
    with pytest.raises(ConfigurationError, match='unavailable'):
        build_search_space(config, capabilities(), host4())
