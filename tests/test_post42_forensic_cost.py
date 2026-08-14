from __future__ import annotations

from llama_autotune.benchmark.forensic_cost import parse_server_request_usage


def test_server_request_usage_parser_counts_prompt_and_generation_once() -> None:
    text = """
2026-08-13T12:00:00Z slot print_timing: id 0 | task 1 |
2026-08-13T12:00:00Z prompt eval time = 10.0 ms /  4098 tokens (1.0 ms per token)
2026-08-13T12:00:01Z        eval time = 20.0 ms /   512 tokens (1.0 ms per token)
2026-08-13T12:00:02Z slot print_timing: id 0 | task 2 |
2026-08-13T12:00:02Z prompt eval time = 10.0 ms /    30 tokens (1.0 ms per token)
2026-08-13T12:00:03Z        eval time = 20.0 ms /    10 tokens (1.0 ms per token)
"""
    rows = parse_server_request_usage(text)
    assert [(row.prompt_tokens, row.generation_tokens) for row in rows] == [
        (4098, 512),
        (30, 10),
    ]
    assert sum(row.total_tokens for row in rows) == 4650


def test_server_request_usage_parser_does_not_attach_unrelated_eval_before_prompt() -> None:
    text = """
2026-08-13T12:00:00Z eval time = 1.0 ms / 99 tokens
2026-08-13T12:00:01Z prompt eval time = 1.0 ms / 12 tokens
2026-08-13T12:00:02Z eval time = 1.0 ms / 3 tokens
"""
    rows = parse_server_request_usage(text)
    assert len(rows) == 1
    assert rows[0].prompt_tokens == 12
    assert rows[0].generation_tokens == 3
