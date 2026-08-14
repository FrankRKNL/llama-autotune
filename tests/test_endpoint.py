from __future__ import annotations

import http.client
import json
import unittest
from unittest.mock import patch

from fake_server import FakeLlamaHandler, FakeServer

from llama_autotune.benchmark.endpoint_client import run_content_probe
from llama_autotune.benchmark.workloads import build_token_sized_text
from llama_autotune.errors import (
    CommandError,
    CorrectnessError,
    EndpointTransportError,
    VerificationError,
)
from llama_autotune.runtime.endpoint import EndpointClient


class ReasoningThenContentHandler(FakeLlamaHandler):
    requests: list[dict[str, object]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.__class__.requests.append(body)
        if len(self.__class__.requests) == 1:
            self._json(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "hidden reasoning",
                            },
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 64},
                },
            )
            return
        self._json(
            200,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Direct answer."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 13, "completion_tokens": 3},
            },
        )


class UnsupportedThinkingKwargHandler(FakeLlamaHandler):
    requests: list[dict[str, object]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.__class__.requests.append(body)
        if "chat_template_kwargs" in body:
            self._json(400, {"error": {"message": "unsupported field"}})
            return
        self._json(
            200,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Fallback answer."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 13, "completion_tokens": 3},
            },
        )


class EmptyReasoningHandler(FakeLlamaHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        json.loads(self.rfile.read(length) or b"{}")
        self._json(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "sensitive hidden chain",
                        },
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 256},
            },
        )


class ReasoningOnlyStreamThenContentHandler(FakeLlamaHandler):
    requests: list[dict[str, object]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.__class__.requests.append(body)
        if len(self.__class__.requests) == 1:
            self._sse(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"reasoning_content": "private chain"},
                                "finish_reason": "length",
                            }
                        ]
                    },
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 64},
                    },
                ]
            )
            return
        self._sse(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Direct answer."},
                            "finish_reason": "stop",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 102, "completion_tokens": 3},
                },
            ]
        )

    def _sse(self, events: list[dict[str, object]]) -> None:
        payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        payload += "data: [DONE]\n\n"
        encoded = payload.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class UnsupportedStreamingThinkingKwargHandler(ReasoningOnlyStreamThenContentHandler):
    requests: list[dict[str, object]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.__class__.requests.append(body)
        if "chat_template_kwargs" in body:
            self._json(400, {"error": {"message": "unsupported field"}})
            return
        self._sse(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Fallback answer."},
                            "finish_reason": "stop",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 102, "completion_tokens": 3},
                },
            ]
        )


class AlwaysReasoningOnlyStreamHandler(ReasoningOnlyStreamThenContentHandler):
    requests: list[dict[str, object]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.__class__.requests.append(body)
        self._sse(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"reasoning_content": "sensitive private chain"},
                            "finish_reason": "length",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 64},
                },
            ]
        )


class EndpointTests(unittest.TestCase):
    def test_readiness_aborts_immediately_when_container_exits(self) -> None:
        calls = 0

        def dead_container() -> None:
            nonlocal calls
            calls += 1
            raise CommandError("llama-server exited before readiness", exit_code=139)

        client = EndpointClient("http://127.0.0.1:9", timeout=30)
        with self.assertRaisesRegex(CommandError, "exited before readiness"):
            client.wait_ready(30, liveness_check=dead_container)
        self.assertEqual(calls, 1)

    def test_verification_template_and_correctness(self) -> None:
        with FakeServer() as server:
            client = EndpointClient(server.url, timeout=2)
            verification = client.verify(alias="test-model", context_size=262144)
            self.assertEqual(verification.slot_count, 1)
            self.assertEqual(client.measure_chat_template_overhead(model="test-model"), 3)
            sentinel = client.correctness_sentinel(model="test-model", seed=42)
            self.assertIn("valid", sentinel["text"])
            structured = client.correctness_sentinel(model="test-model", seed=42, structured=True)
            self.assertEqual(structured["text"], '{"answer":4}')

    def test_reasoning_only_completion_retries_with_bounded_budget(self) -> None:
        ReasoningThenContentHandler.requests = []
        with FakeServer(ReasoningThenContentHandler) as server:
            result = EndpointClient(server.url, timeout=2).correctness_sentinel(
                model="test-model",
                seed=42,
            )
        self.assertEqual(result["text"], "Direct answer.")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertTrue(result["attempts"][0]["reasoning_content_nonempty"])
        self.assertEqual(ReasoningThenContentHandler.requests[0]["max_tokens"], 64)
        self.assertEqual(ReasoningThenContentHandler.requests[1]["max_tokens"], 256)
        self.assertEqual(
            ReasoningThenContentHandler.requests[0]["chat_template_kwargs"],
            {"enable_thinking": False},
        )
        self.assertIn(
            "/no_think",
            str(ReasoningThenContentHandler.requests[1]["messages"]),
        )

    def test_unsupported_thinking_kwarg_falls_back_without_optional_field(self) -> None:
        UnsupportedThinkingKwargHandler.requests = []
        with FakeServer(UnsupportedThinkingKwargHandler) as server:
            result = EndpointClient(server.url, timeout=2).correctness_sentinel(
                model="test-model",
                seed=42,
            )
        self.assertEqual(result["text"], "Fallback answer.")
        self.assertEqual(len(UnsupportedThinkingKwargHandler.requests), 2)
        self.assertNotIn(
            "chat_template_kwargs",
            UnsupportedThinkingKwargHandler.requests[1],
        )

    def test_empty_reasoning_failure_records_only_redacted_diagnostics(self) -> None:
        with (
            FakeServer(EmptyReasoningHandler) as server,
            self.assertRaises(CorrectnessError) as caught,
        ):
            EndpointClient(server.url, timeout=2).correctness_sentinel(
                model="test-model",
                seed=42,
            )
        message = str(caught.exception)
        self.assertIn('"reasoning_content_nonempty": true', message)
        self.assertIn('"reasoning_content_length": 22', message)
        self.assertNotIn("sensitive hidden chain", message)

    def test_rejects_more_than_one_slot(self) -> None:
        class TwoSlotHandler(FakeLlamaHandler):
            slot_count = 2

        with (
            FakeServer(TwoSlotHandler) as server,
            self.assertRaisesRegex(VerificationError, "exactly one slot"),
        ):
            EndpointClient(server.url, timeout=2).verify(alias="test-model", context_size=262144)

    def test_natural_content_sizing_and_stream_probe(self) -> None:
        with FakeServer() as server:
            client = EndpointClient(server.url, timeout=2)
            text, tokens = build_token_sized_text(client, "dutch", 50, tolerance=10)
            self.assertTrue(text)
            self.assertLessEqual(abs(tokens - 50), 10)
            result = run_content_probe(
                endpoint=server.url,
                model="test-model",
                prompt=text,
                generation_tokens=2,
                seed=42,
                timeout_seconds=2,
            )
            self.assertEqual(result.text, "hello world")
            self.assertEqual(result.generated_tokens, 2)
            self.assertGreater(result.chunk_count, 1)

    def test_stream_probe_disables_thinking_and_retries_reasoning_only_response(self) -> None:
        ReasoningOnlyStreamThenContentHandler.requests = []
        with FakeServer(ReasoningOnlyStreamThenContentHandler) as server:
            result = run_content_probe(
                endpoint=server.url,
                model="test-model",
                prompt="Natural content",
                generation_tokens=64,
                seed=42,
                timeout_seconds=2,
            )
        requests = ReasoningOnlyStreamThenContentHandler.requests
        self.assertEqual(result.text, "Direct answer.")
        self.assertEqual(len(requests), 2)
        self.assertEqual(
            requests[0]["chat_template_kwargs"],
            {"enable_thinking": False},
        )
        self.assertNotIn("/no_think", str(requests[0]["messages"]))
        self.assertIn("/no_think", str(requests[1]["messages"]))
        self.assertEqual(requests[1]["max_tokens"], 256)
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(result.attempts[0]["reasoning_fragment_count"], 1)
        self.assertEqual(result.attempts[0]["content_character_count"], 0)

    def test_stream_probe_falls_back_when_thinking_kwarg_is_unsupported(self) -> None:
        UnsupportedStreamingThinkingKwargHandler.requests = []
        with FakeServer(UnsupportedStreamingThinkingKwargHandler) as server:
            result = run_content_probe(
                endpoint=server.url,
                model="test-model",
                prompt="Natural content",
                generation_tokens=64,
                seed=42,
                timeout_seconds=2,
            )
        requests = UnsupportedStreamingThinkingKwargHandler.requests
        self.assertEqual(result.text, "Fallback answer.")
        self.assertEqual(len(requests), 2)
        self.assertIn("chat_template_kwargs", requests[0])
        self.assertNotIn("chat_template_kwargs", requests[1])
        self.assertIn("/no_think", str(requests[1]["messages"]))

    def test_stream_probe_failure_redacts_reasoning_and_reports_shape(self) -> None:
        AlwaysReasoningOnlyStreamHandler.requests = []
        with (
            FakeServer(AlwaysReasoningOnlyStreamHandler) as server,
            self.assertRaises(CorrectnessError) as caught,
        ):
            run_content_probe(
                endpoint=server.url,
                model="test-model",
                prompt="Natural content",
                generation_tokens=64,
                seed=42,
                timeout_seconds=2,
            )
        message = str(caught.exception)
        self.assertEqual(len(AlwaysReasoningOnlyStreamHandler.requests), 2)
        self.assertIn("returned no response content", message)
        self.assertIn('"reasoning_fragment_count": 1', message)
        self.assertIn('"reasoning_character_count": 23', message)
        self.assertNotIn("sensitive private chain", message)

    def test_stream_probe_http_500_is_transport_failure(self) -> None:
        class TemporaryFailureHandler(FakeLlamaHandler):
            def do_POST(self) -> None:
                self._json(500, {"error": "temporary"})

        with (
            FakeServer(TemporaryFailureHandler) as server,
            self.assertRaises(EndpointTransportError),
        ):
            run_content_probe(
                endpoint=server.url,
                model="test-model",
                prompt="Natural content",
                generation_tokens=2,
                seed=42,
                timeout_seconds=2,
            )

    def test_stream_probe_network_timeout_is_transport_failure(self) -> None:
        with (
            patch.object(http.client.HTTPConnection, "request", side_effect=TimeoutError()),
            self.assertRaisesRegex(EndpointTransportError, "transport failed"),
        ):
            run_content_probe(
                endpoint="http://127.0.0.1:8080",
                model="test-model",
                prompt="Natural content",
                generation_tokens=2,
                seed=42,
                timeout_seconds=2,
            )


if __name__ == "__main__":
    unittest.main()
