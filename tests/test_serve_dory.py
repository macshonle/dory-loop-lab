"""Exercise the chat protocol over loopback with a CPU-only token iterator."""

import json
import socket
import tempfile
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock, patch

from looplab import serve_dory as serve

CHAT = "/v1/chat/completions"
REQUEST = {"model": "dory-k4", "messages": [{"role": "user", "content": "Go"}]}


class TestRequest(unittest.TestCase):
    def test_multiturn_chatml(self):
        messages = [
            {"role": "system", "content": "Policy"},
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "<think>old</think>Answer"},
            {"role": "user", "content": "Prime\n"},
            {"role": "user", "content": "Go"},
        ]
        prefix = (
            "<|im_start|>system\nPolicy<|im_end|>\n"
            "<|im_start|>user\nFirst<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Answer<|im_end|>\n"
            "<|im_start|>user\nPrime\n<|im_end|>\n"
            "<|im_start|>user\nGo"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>"
        self.assertEqual(serve.render_chat(messages), prefix + suffix + "</think>")
        messages[2]["content"] = "Answer"
        self.assertEqual(
            serve.render_chat(messages, thinking=True),
            prefix + "\n\n{reasoning effort: efficient}" + suffix + "\n",
        )
        self.assertEqual(
            serve.render_chat(REQUEST["messages"]),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nGo"
            + suffix
            + "</think>",
        )

    def test_options_and_limits(self):
        def parse(**options):
            return serve.parse_request({**REQUEST, **options})

        self.assertEqual(parse().max_tokens, 512)
        self.assertEqual(parse(max_tokens=11).max_tokens, 11)
        self.assertEqual(parse(max_tokens=9000).max_tokens, 2048)
        thinking = parse(model="dory-k4-thinking", max_completion_tokens=9000)
        self.assertEqual((thinking.k, thinking.max_tokens), (4, 8192))
        self.assertEqual(
            thinking.prompt, serve.render_chat(REQUEST["messages"], thinking=True)
        )
        req = parse(
            model="dory-k2",
            max_completion_tokens=7,
            max_tokens=3,
            stream=True,
            n=1,
            temperature=0.5,
            top_p=0.8,
            presence_penalty=0.4,
            seed=0,
        )
        self.assertEqual((req.k, req.max_tokens, req.stream), (2, 7, True))
        self.assertEqual(
            (req.temperature, req.top_p, req.presence_penalty, req.seed),
            (0.5, 0.8, 0.4, 0),
        )
        for bad in (
            {"n": 2},
            {"max_tokens": 0},
            {"stream": "true"},
            {"seed": True},
            {"temperature": float("nan")},
            {"top_p": 1.1},
            {"presence_penalty": "invalid"},
            {"messages": []},
            {"messages": [{"role": "tool", "content": "x"}]},
            {"messages": [{"role": "user", "content": "\udfff"}]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(**bad)

    def test_loopback_only(self):
        for host in ("0.0.0.0", "::", "192.0.2.1"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                serve.ChatServer(host, 0, None).server_close()

    def test_s0_serving_export(self):
        import numpy as np
        from safetensors.numpy import save_file

        from looplab.pointers import S0_SITES, load_s0

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapted.safetensors"
            states = {f"p{i}": np.zeros((96, 32, 64), np.float32) for i in S0_SITES}
            save_file(states, path)
            with self.assertRaises(FileNotFoundError):
                load_s0(path)  # A pointer evaluation still requires the original fit.
            sha, loaded = load_s0(path, require_original_fit=False)
            self.assertEqual(set(loaded), set(states))
            path.with_suffix(".json").write_text(json.dumps({"sha": sha}))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                load_s0(path, require_original_fit=False)


class TestServer(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.backend.encode.return_value = [1, 2, 3]
        self.backend.generate.side_effect = lambda req, tokens, disconnected: iter(
            ("α", "\nβ", None)
        )
        self.server = self.enterContext(serve.ChatServer("127.0.0.1", 0, self.backend))
        thread = Thread(target=self.server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def send(self, path=CHAT, **options):
        client = HTTPConnection(*self.server.server_address, timeout=3)
        self.addCleanup(client.close)
        if path == CHAT:
            client.request(
                "POST",
                CHAT,
                json.dumps({**REQUEST, **options}),
                {"Content-Type": "application/json"},
            )
        else:
            client.request("GET", path)
        return client

    def test_routes(self):
        self.assertEqual(
            json.load(self.send("/health").getresponse()),
            {"status": "ok", "model": "dory-k4", "k": 4},
        )
        models = json.load(self.send("/v1/models").getresponse())
        self.assertCountEqual(
            [m["id"] for m in models["data"]],
            ["dory-k2", "dory-k4", "dory-k4-thinking"],
        )
        with self.send(model="unknown").getresponse() as response:
            self.assertEqual(response.status, 404)
            self.assertIn("error", json.load(response))
        self.backend.generate.assert_not_called()

    def test_json_stop(self):
        body = json.load(self.send().getresponse())
        (choice,) = body["choices"]
        self.assertEqual(choice["message"], {"role": "assistant", "content": "α\nβ"})
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(
            body["usage"],
            {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6},
        )
        self.backend.encode.assert_called_once_with(
            serve.render_chat(REQUEST["messages"])
        )

    def test_invalid_or_oversized_request_never_decodes(self):
        self.backend.encode.return_value = [1] * serve.CONTEXT
        for options in ({"n": 2}, {"max_tokens": -1}, {"max_tokens": 1}):
            with self.subTest(options=options), self.send(**options).getresponse() as r:
                self.assertEqual(r.status, 400)
                self.assertIn("error", json.load(r))
        self.backend.generate.assert_not_called()

    def test_sse_delivers_text_before_eos(self):
        resume = Event()

        def generate(req, tokens, disconnected):
            yield ""
            yield "live"
            if resume.wait(3):
                yield None
            else:
                yield "buffered"

        self.backend.generate.side_effect = generate
        with self.send(stream=True).getresponse() as response:

            def frame():
                line = response.readline()
                self.assertEqual(response.readline(), b"\n")
                return json.loads(line.removeprefix(b"data: "))

            frame()  # Role
            self.assertEqual(frame()["choices"][0]["delta"], {"content": "live"})
            resume.set()
            self.assertEqual(frame()["choices"][0]["finish_reason"], "stop")
            self.assertEqual(frame()["usage"]["completion_tokens"], 3)
            self.assertEqual(response.read(), b"data: [DONE]\n\n")

    def test_sse_length(self):
        with self.send(stream=True, max_tokens=2).getresponse() as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            frames = response.read().decode().split("\n\n")
        self.assertEqual(frames[-2:], ["data: [DONE]", ""])
        self.assertTrue(all(f.startswith("data: ") for f in frames[:-2]))
        chunks = [json.loads(f[6:]) for f in frames[:-2]]
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(
            chunks[-1]["usage"],
            {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )
        choices = [c["choices"][0] for c in chunks[:-1]]
        self.assertEqual(choices[0]["delta"]["role"], "assistant")
        self.assertEqual([c["delta"]["content"] for c in choices[1:-1]], ["α", "\nβ"])
        self.assertEqual(choices[-1]["finish_reason"], "length")

    def test_disconnect_stops_before_next_token(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.check_disconnect(stream)

    def check_disconnect(self, stream):
        started, stopped = Event(), Event()
        steps = []

        def generate(req, tokens, disconnected):
            try:
                started.set()
                # Wait for TCP to deliver the FIN before finishing the
                # in-flight token. A mock can outrun the loopback interface.
                deadline = time.monotonic() + 3
                while not disconnected() and time.monotonic() < deadline:
                    time.sleep(0.001)
                for i in range(10):
                    steps.append(i)
                    yield "x"
            finally:
                stopped.set()

        self.backend.generate.side_effect = generate
        client = self.send(stream=stream)
        self.assertTrue(started.wait(3))
        client.sock.shutdown(socket.SHUT_RDWR)
        client.close()
        self.assertTrue(stopped.wait(3))
        self.assertEqual(steps, [0])

    def test_canceled_waiter_never_enters_generation(self):
        active, parsed, resume, raced = Event(), Event(), Event(), Event()
        parse = serve.parse_request

        def observe(data):
            req = parse(data)
            if req.k == 2:
                parsed.set()
            return req

        def generate(req, tokens, disconnected):
            if req.k == 2:
                raced.set()
            active.set()
            resume.wait(3)
            yield None

        self.backend.generate.side_effect = generate
        first = self.send()
        self.assertTrue(active.wait(3))
        with patch.object(serve, "parse_request", observe):
            waiter = self.send(model="dory-k2")
            self.assertTrue(parsed.wait(3))
            self.assertFalse(raced.wait(0.05))
            waiter.close()
        resume.set()
        with first.getresponse() as response:
            self.assertEqual(response.status, 200)
            response.read()
        first.close()
        self.doCleanups()
        self.backend.generate.assert_called_once()
