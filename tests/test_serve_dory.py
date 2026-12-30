"""Loopback protocol tests and opt-in locked MLX checks on the pinned weights."""

import json
import os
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

    def test_offset_serving_export(self):
        import hashlib

        import numpy as np
        from safetensors.numpy import save_file

        from looplab.pointers import S0_SITES, load_s_offset

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "o.safetensors"
            meta = path.with_suffix(".json")
            states = {
                f"offsets.{i}": np.zeros((96, 32, 64), np.float32) for i in S0_SITES
            }
            save_file(states, path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            meta.write_text(json.dumps({"sha": sha}))
            digest, checked = load_s_offset(path)
            self.assertEqual(digest, sha)
            self.assertEqual(set(checked), {f"p{i}" for i in S0_SITES})
            meta.write_text(json.dumps({"sha": "wrong"}))
            with self.assertRaisesRegex(ValueError, "hash"):
                load_s_offset(path)
            meta.unlink()
            for bad in (
                np.zeros((96, 64, 32), np.float32),
                np.zeros((96, 32, 64), np.float16),
                np.full((96, 32, 64), np.nan, np.float32),
            ):
                save_file({**states, "offsets.15": bad}, path)
                with self.assertRaisesRegex(ValueError, "tensors"):
                    load_s_offset(path)
            del states["offsets.15"]
            save_file(states, path)
            with self.assertRaisesRegex(ValueError, "tensors"):
                load_s_offset(path)

    def test_offset_groups_adjacent_value_heads(self):
        import numpy as np

        from looplab.mac_offset import read_offset

        q = np.arange(2 * 3 * 2 * 4, dtype=np.float32).reshape(2, 3, 2, 4)
        offset = np.arange(24 * 5 * 4, dtype=np.float32).reshape(24, 5, 4)
        expected = np.einsum("bthk,hvk->bthv", np.repeat(q, 12, axis=2), offset)
        np.testing.assert_array_equal(read_offset(q, offset), expected)

    def test_named_adapters(self):
        self.assertEqual(
            serve.adapter_spec("o_kl=o.safetensors"),
            ("o_kl", "s_offset", Path("o.safetensors")),
        )
        self.assertEqual(
            serve.adapter_spec("short=s0:s.safetensors"),
            ("short", "s0", Path("s.safetensors")),
        )
        model = "dory-k4-thinking:o_kl"
        r = serve.parse_request({**REQUEST, "model": model}, ("o_kl",))
        self.assertEqual((r.adapter, r.k, r.thinking), ("o_kl", 4, True))
        self.assertTrue(r.prompt.endswith("<think>\n"))
        with self.assertRaises(serve.UnknownModel):
            serve.parse_request({**REQUEST, "model": model})


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.backend.encode.return_value = [1, 2, 3]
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


class TestServer(ServerCase):
    def setUp(self):
        super().setUp()

        def generate(lanes, tokens):
            for lane in lanes:
                for delta in ("α", "\nβ", None)[: lane.request.max_tokens]:
                    lane.emit(delta)

        self.backend.generate_batch.side_effect = generate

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
        self.backend.generate_batch.assert_not_called()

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
        self.backend.generate_batch.assert_not_called()

    def test_sse_delivers_text_before_eos(self):
        resume = Event()

        def generate(lanes, tokens):
            (lane,) = lanes
            lane.emit("")
            lane.emit("live")
            lane.emit(None if resume.wait(3) else "buffered")

        self.backend.generate_batch.side_effect = generate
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

        def generate(lanes, tokens):
            (lane,) = lanes
            try:
                started.set()
                # Wait for TCP to deliver the FIN before finishing the
                # in-flight token. A mock can outrun the loopback interface.
                deadline = time.monotonic() + 3
                while not lane.disconnected() and time.monotonic() < deadline:
                    time.sleep(0.001)
                for i in range(10):
                    steps.append(i)
                    lane.emit("x")
                    if lane.disconnected():
                        break
            finally:
                stopped.set()

        self.backend.generate_batch.side_effect = generate
        client = self.send(stream=stream)
        self.assertTrue(started.wait(3))
        client.sock.shutdown(socket.SHUT_RDWR)
        client.close()
        self.assertTrue(stopped.wait(3))
        self.assertEqual(steps, [0])

    def test_canceled_waiter_never_enters_generation(self):
        active, parsed, resume, raced = Event(), Event(), Event(), Event()
        parse = serve.parse_request

        def observe(*args):
            req = parse(*args)
            if req.k == 2:
                parsed.set()
            return req

        def generate(lanes, tokens):
            (lane,) = lanes
            if lane.request.k == 2:
                raced.set()
            active.set()
            resume.wait(3)
            lane.emit(None)

        self.backend.generate_batch.side_effect = generate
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
        self.backend.generate_batch.assert_called_once()


class TestBatchServer(ServerCase):
    def launch(self, generate, *options):
        from threading import Barrier

        # Let all HTTP threads finish parsing before the grouping window starts.
        ready = Barrier(len(options), timeout=3)
        parse = serve.parse_request

        def together(*args, **kwargs):
            request = parse(*args, **kwargs)
            ready.wait()
            return request

        self.enterContext(patch.object(serve, "parse_request", together))
        self.backend.generate_batch.side_effect = generate
        return [self.send(seed=i, **opts) for i, opts in enumerate(options)]

    def test_pair_shares_prompt_with_independent_limits(self):
        def generate(lanes, tokens):
            for lane in lanes:
                lane.emit(str(lane.request.seed))
                if lane.request.max_tokens > 1:
                    lane.emit(None)

        pair = self.launch(generate, {"max_tokens": 1}, {"max_tokens": 2})
        for seed, client in enumerate(pair):
            body = json.load(client.getresponse())
            choice = body["choices"][0]
            self.assertEqual(choice["message"]["content"], str(seed))
            self.assertEqual(choice["finish_reason"], ("length", "stop")[seed])
            self.assertEqual(body["usage"]["completion_tokens"], seed + 1)
        self.backend.encode.assert_called_once_with(
            serve.render_chat(REQUEST["messages"])
        )
        self.backend.generate_batch.assert_called_once()

    def test_four_lanes_drop_only_disconnected_client(self):
        started = Event()
        canceled = []

        def generate(lanes, tokens):
            for lane in lanes:
                lane.emit(str(lane.request.seed))
            started.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                if any(lane.disconnected() for lane in lanes):
                    break
                time.sleep(0.001)
            for lane in lanes:
                if lane.disconnected():
                    canceled.append(lane.request.seed)
                    continue
                lane.emit("!")
                lane.emit(None)

        drop, first, second, stream = self.launch(
            generate, {}, {}, {}, {"stream": True}
        )
        self.assertTrue(started.wait(3))
        drop.sock.shutdown(socket.SHUT_RDWR)
        drop.close()
        for seed, client in enumerate((first, second), 1):
            body = json.load(client.getresponse())
            self.assertEqual(body["choices"][0]["message"]["content"], f"{seed}!")
            self.assertEqual(body["usage"]["completion_tokens"], 3)
        with stream.getresponse() as response:
            frames = response.read().split(b"\n\n")
        self.assertEqual(frames[-2:], [b"data: [DONE]", b""])
        chunks = [json.loads(f.removeprefix(b"data: ")) for f in frames[:-2]]
        self.assertEqual(
            [c["choices"][0]["delta"]["content"] for c in chunks[1:-2]], ["3", "!"]
        )
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 3)
        self.assertEqual(canceled, [0])
        self.backend.encode.assert_called_once()
        self.backend.generate_batch.assert_called_once()

    def test_other_models_adapters_and_prompts_never_share_a_prefill(self):
        self.server.adapters = ("o_kl",)

        def generate(lanes, tokens):
            for lane in lanes:
                lane.emit(None)

        clients = self.launch(
            generate,
            {},
            {"model": "dory-k2"},
            {"model": "dory-k4:o_kl"},
            {"messages": [{"role": "user", "content": "Other"}]},
        )
        for client in clients:
            body = json.load(client.getresponse())
            self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(self.backend.generate_batch.call_count, 4)

    def assert_batch_sizes(self, count, sizes):
        def generate(lanes, tokens):
            for lane in lanes:
                lane.emit(None)

        clients = self.launch(generate, *[{} for _ in range(count)])
        for client in clients:
            with client.getresponse() as response:
                self.assertEqual(response.status, 200)
                response.read()
        calls = self.backend.generate_batch.call_args_list
        self.assertEqual([len(c.args[0]) for c in calls], sizes)

    def test_lane_cap(self):
        self.assert_batch_sizes(5, [4, 1])

    def test_serial_fifo_decodes_singletons(self):
        self.server.serial = {}
        self.assert_batch_sizes(4, [1, 1, 1, 1])

    def test_invalid_serial_order(self):
        import argparse

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "order.json"
            for seeds in ([7, 7], [True], ["7"], None):
                path.write_text(json.dumps({"dory-k4": seeds}))
                with self.assertRaises(argparse.ArgumentTypeError):
                    serve.serial_order(path)

    def test_serial_replays_seed_order_and_skips_closed_sibling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "order.json"
            path.write_text(json.dumps({"dory-k4:o_kl": [2, 0]}))
            self.server.serial = serve.serial_order(path)
        self.server.adapters = ("o_kl",)
        ready, resume = Event(), Event()
        seen = []

        def generate(lanes, tokens):
            (lane,) = lanes
            seen.append(lane.request.seed)
            if lane.request.seed == 2:
                ready.set()
                resume.wait(3)
            lane.emit(None)

        clients = self.launch(generate, *[{"model": "dory-k4:o_kl"}] * 4)
        self.assertTrue(ready.wait(3))
        clients[1].sock.shutdown(socket.SHUT_RDWR)
        clients[1].close()
        resume.set()
        for i in (2, 0, 3):
            with clients[i].getresponse() as response:
                self.assertEqual(response.status, 200)
                response.read()
        self.assertEqual(seen, [2, 0, 3])

    def test_half_context_fits_two_rows(self):
        self.backend.encode.return_value = [0] * (serve.CONTEXT // 2 - 512)
        self.assert_batch_sizes(4, [2, 2])


@unittest.skipUnless(os.getenv("DORY_TEST_METAL") == "1", "Requires pinned MLX Dory")
class TestMetalServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from safetensors.numpy import save_file

        from looplab.pointers import S0_SITES
        from looplab.ptc import confirm, greedy

        cls.enterClassContext(greedy.exclusive(serve.ROOT / confirm.LOCK))
        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        zero, delta = folder / "zero.safetensors", folder / "delta.safetensors"
        rng = np.random.default_rng(42)
        arrays = {f"offsets.{i}": np.zeros((96, 32, 64), np.float32) for i in S0_SITES}
        save_file(arrays, zero)
        for tensor in arrays.values():
            tensor[:] = rng.normal(0, 0.001, tensor.shape)
        save_file(arrays, delta)
        cls.backend = serve.Dory(
            s_offset_path=zero, adapters=[("edit", "s_offset", delta)]
        )
        cls.addClassCleanup(delattr, cls, "backend")

    def test_k4_offset_prefill_and_cached_logits(self):
        import mlx.core as mx
        import numpy as np

        from looplab.mac_offset import readout_offsets

        engine = self.backend.engine
        engine.net.set_loops(4)
        tokens = engine.encode("The capital of France is")

        def logits(offset):
            with readout_offsets(engine.net, offset):
                cache = engine.net.make_cache()
                rows = []
                for ids in (tokens, [42]):
                    h = engine.net(mx.array([ids]), cache=cache)
                    rows.append(np.asarray(engine.head(h[:, -1]).astype(mx.float32)))
                return np.concatenate(rows)

        frozen = logits(None)
        zero = logits(self.backend.default[1])
        self.assertEqual(np.max(np.abs(frozen - zero)), 0)
        self.assertEqual(frozen.tobytes(), zero.tobytes())
        changed = logits(self.backend.adapters["edit"][1])
        self.assertTrue(np.isfinite(changed).all())
        self.assertTrue((np.max(np.abs(frozen - changed), axis=1) > 0).all())
        self.assertEqual(frozen.tobytes(), logits(None).tobytes())

    def test_shared_prefill_and_lane_compaction(self):
        import mlx.core as mx

        from looplab.mac_decode import decode

        engine = self.backend.engine
        prompt = engine.encode("A list of colors:\n1.")
        shapes = []

        class TraceNet:
            def __call__(self, inputs, cache):
                shapes.append(inputs.shape)
                return engine.net(inputs, cache=cache)

            def __getattr__(self, name):
                return getattr(engine.net, name)

        def run(width, cancel):
            from types import SimpleNamespace

            shapes.clear()
            results = [[] for _ in range(width)]
            lanes = []
            for i, result in enumerate(results):
                request = serve.parse_request(
                    dict(
                        REQUEST,
                        seed=10 + i,
                        temperature=1.3,
                        top_p=0.95,
                        presence_penalty=0.2,
                        max_tokens=5,
                    )
                )
                lane = serve.Lane(
                    request, lambda i=i, row=result: i in cancel and len(row) >= 2
                )
                lane.emit = result.append
                lanes.append(lane)
            # Force a fixed horizon independent of any sampled EOS.
            traced = SimpleNamespace(
                net=TraceNet(), tok=engine.tok, eos=set(), head=engine.head
            )
            decode(traced, lanes, prompt, None)
            self.assertLess(mx.get_peak_memory(), 11 * 2**30)
            return results

        pair = run(2, set())
        self.assertEqual(shapes, [(1, len(prompt))] + [(2, 1)] * 4)
        self.assertNotEqual(pair[0], pair[1])
        complete = run(4, set())
        group = run(4, {1})
        self.assertEqual(shapes, [(1, len(prompt)), (4, 1)] + [(3, 1)] * 3)
        self.assertEqual(list(map(len, group)), [5, 2, 5, 5])
        self.assertEqual(group[0], pair[0])
        self.assertEqual(group[1], pair[1][:2])
        self.assertEqual(group[2:], complete[2:])  # Both rows changed indices.
        self.assertEqual(run(2, {0, 1}), [r[:2] for r in pair])
        self.assertEqual(shapes, [(1, len(prompt)), (2, 1)])
