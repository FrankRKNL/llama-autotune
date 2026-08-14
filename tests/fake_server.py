from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class FakeLlamaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    slot_count = 1
    context_size = 262144
    model = "test-model"

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": self.model}]})
        elif self.path == "/slots":
            self._json(
                200,
                [
                    {
                        "id": index,
                        "n_ctx": self.context_size,
                        "speculative": True,
                        "is_processing": False,
                    }
                    for index in range(self.slot_count)
                ],
            )
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/tokenize":
            content = str(body.get("content", ""))
            self._json(200, {"tokens": list(range(len(content.split())))})
        elif self.path == "/apply-template":
            content = str(body["messages"][0]["content"])
            self._json(200, {"prompt": f"<bos> user {content} assistant"})
        elif self.path == "/v1/chat/completions" and body.get("stream"):
            self._stream(body)
        elif self.path == "/v1/chat/completions":
            structured = body.get("response_format") == {"type": "json_object"}
            text = '{"answer":4}' if structured else "This is a valid response."
            prompt_tokens = len(str(body["messages"][0]["content"]).split()) + 3
            self._json(
                200,
                {
                    "id": "fake",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(text.split()),
                    },
                },
            )
        else:
            self._json(404, {"error": "not found"})

    def _stream(self, body: dict[str, Any]) -> None:
        prompt_tokens = len(str(body["messages"][0]["content"]).split()) + 3
        events = [
            {"choices": [{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 2},
                "timings": {"predicted_per_second": 50.0},
            },
        ]
        payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        payload += "data: [DONE]\n\n"
        encoded = payload.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)
        self.wfile.flush()

    def _json(self, status: int, payload: Any) -> None:
        encoded = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class FakeServer:
    def __init__(self, handler: type[FakeLlamaHandler] = FakeLlamaHandler) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host = str(self.server.server_address[0])
        port = int(self.server.server_address[1])
        return f"http://{host}:{port}"

    def __enter__(self) -> FakeServer:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.thread.join(5)
        self.server.server_close()
