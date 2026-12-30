"""Local Dory chat API. Run ../ouro/.venv/bin/python -B -m looplab.serve_dory."""

import argparse
import ipaddress
import json
import logging
import queue
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)
MODELS = {"dory-k4": 4, "dory-k2": 2, "dory-k4-thinking": 4}
THINKING = "dory-k4-thinking"
# Bound the per-visit KV caches in addition to limiting individual prefills.
CONTEXT = 16384
MAX_BATCH = 4
COALESCE = 0.04


def render_chat(messages, thinking=False):
    """Text-only path of Dory's chat_template.jinja, with history truncation."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array")
    last_user = -1
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in (
            "system",
            "user",
            "assistant",
        ):
            raise ValueError("Expected system, user or assistant messages")
        if not isinstance(m.get("content"), str):
            raise ValueError("Expected text content")  # noqa: TRY004
        if m["role"] == "user":
            last_user = i

    parts = []
    if messages[0]["role"] != "system":
        parts.append("<|im_start|>system\n<|im_end|>\n")
    for i, m in enumerate(messages):
        role, content = m["role"], m["content"]
        if role == "assistant":
            reasoning = m.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                content = f"<think>\n{reasoning}</think>{content}"
            elif "<think>" not in content and "</think>" not in content:
                content = "<think></think>" + content
            if i < last_user and "<think>" in content and "</think>" in content:
                content = "<think></think>" + content.rsplit("</think>", 1)[1]
            content = content.strip()
        elif thinking and i == last_user:
            content += "\n\n{reasoning effort: efficient}"
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append(
        "<|im_start|>assistant\n" + ("<think>\n" if thinking else "<think></think>")
    )
    return "".join(parts)


@dataclass(frozen=True)
class Request:
    model: str
    k: int
    prompt: str
    max_tokens: int
    stream: bool
    temperature: float
    top_p: float
    presence_penalty: float
    seed: int | None

    @property
    def adapter(self):
        return self.model.partition(":")[2]

    @property
    def thinking(self):
        return self.model.partition(":")[0] == THINKING


class UnknownModel(ValueError):
    pass


def parse_request(body, adapters=()):
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")  # noqa: TRY004
    model = body.get("model")
    if not isinstance(model, str):
        raise UnknownModel("Unknown model")
    base, sep, adapter = model.partition(":")
    if base not in MODELS or (sep and adapter not in adapters):
        raise UnknownModel("Unknown model")
    n, stream = body.get("n", 1), body.get("stream", False)
    if type(n) is not int or n != 1 or type(stream) is not bool:
        raise ValueError("Expected n=1 and boolean stream")
    limit = body.get("max_completion_tokens", body.get("max_tokens", 512))
    if type(limit) is not int or limit < 1:
        raise ValueError("Token limit must be a positive integer")
    seed = body.get("seed")
    if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**63):
        raise ValueError("Expected an integer seed")

    def number(name, default, low, high):
        value = body.get(name, default)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"Invalid {name}")
        return float(value)

    thinking = base == THINKING
    prompt = render_chat(body.get("messages"), thinking)
    prompt.encode("utf-8")  # Reject lone JSON surrogates before calling the tokenizer.
    return Request(
        model,
        MODELS[base],
        prompt,
        min(limit, 8192 if thinking else 2048),
        stream,
        number("temperature", 0, 0, 2),
        number("top_p", 1, 0, 1),
        max(0.0, number("presence_penalty", 0, -2, 2)),
        seed,
    )


def adapter_spec(value):
    name, sep, spec = value.partition("=")
    if not sep or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise argparse.ArgumentTypeError("Expected NAME=[s0:|s_offset:]PATH")
    kind, colon, path = spec.partition(":")
    if not colon:
        kind, path = "s_offset", spec
    if kind not in ("s0", "s_offset") or not path:
        raise argparse.ArgumentTypeError("Expected s0:PATH or s_offset:PATH")
    return name, kind, Path(path)


def serial_order(path):
    """Read per-model seed order for replaying a serialized comparison."""
    try:
        orders = json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(orders, dict) or any(
        not isinstance(seeds, list)
        or any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != len(seeds)
        for seeds in orders.values()
    ):
        raise argparse.ArgumentTypeError(
            "Expected model IDs mapped to unique integer seeds"
        )
    return {
        model: {seed: i for i, seed in enumerate(seeds)}
        for model, seeds in orders.items()
    }


class Dory:
    """Construct and use only under the shared Metal file lock."""

    def __init__(self, s0_path=None, s_offset_path=None, adapters=()):
        import mlx.core as mx

        mx.set_memory_limit(11 * 2**30)
        from looplab.pointers import load_s0, load_s_offset
        from looplab.ptc import confirm, greedy

        def load(kind, path):
            if path is None:
                return None
            if kind == "s0":
                sha, states = load_s0(path, require_original_fit=False)
            else:
                sha, states = load_s_offset(path)
            arrays = {k: mx.array(v) for k, v in states.items()}
            mx.eval(arrays)
            logger.info("%s sha256=%s", kind, sha)
            return arrays

        self.default = (load("s0", s0_path), load("s_offset", s_offset_path))
        self.adapters = {}
        for name, kind, path in adapters:
            if name in self.adapters:
                raise ValueError(f"Duplicate adapter name: {name}")
            data = load(kind, path)
            self.adapters[name] = (data, None) if kind == "s0" else (None, data)

        # Greedy verifies the pinned weights and model code before loading.
        self.engine = greedy.Greedy(ROOT / confirm.MODEL)
        logger.info(
            "revision=%s load_peak_bytes=%d",
            confirm.SPEC["revision"],
            mx.get_peak_memory(),
        )

    def encode(self, prompt):
        return self.engine.encode(prompt)

    def generate_batch(self, lanes, tokens):
        import mlx.core as mx

        from looplab.mac_decode import decode
        from looplab.mac_offset import readout_offsets

        request = lanes[0].request
        s0, offsets = (
            self.adapters[request.adapter] if request.adapter else self.default
        )
        mx.reset_peak_memory()
        start = time.monotonic()
        try:
            with readout_offsets(self.engine.net, offsets):
                decode(self.engine, lanes, tokens, s0)
        finally:
            logger.info(
                "model=%s seeds=%s batch_size=%d wall_ms=%d peak_bytes=%d",
                request.model,
                ",".join(str(lane.request.seed) for lane in lanes),
                len(lanes),
                round((time.monotonic() - start) * 1000),
                mx.get_peak_memory(),
            )


def loopback(host):
    address = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
    if not address.is_loopback:
        raise ValueError("Only loopback addresses are allowed")
    return address


class Lane:
    """One HTTP response. Only the handler writes to the socket."""

    def __init__(self, request, probe):
        self.request = request
        self.probe = probe
        self.closed = threading.Event()
        self.events = queue.SimpleQueue()
        self.arrival = time.monotonic()

    def disconnected(self):
        return self.closed.is_set() or self.probe()

    def emit(self, delta):
        self.events.put(delta)

    def receive(self):
        while not self.disconnected():
            try:
                return self.events.get(timeout=0.1)
            except queue.Empty:
                continue
        raise ConnectionAbortedError


class ChatServer(ThreadingHTTPServer):
    # Join all request threads and the sole MLX worker before unlocking Metal.
    daemon_threads = False

    def __init__(self, host, port, backend, adapters=(), *, serial=None):
        address = loopback(host)
        self.address_family = (
            socket.AF_INET6 if address.version == 6 else socket.AF_INET
        )
        self.backend = backend
        self.adapters = tuple(adapters)
        self.serial = serial
        self.stopping = threading.Event()
        self.ready = threading.Condition()
        self.pending = []
        super().__init__((str(address), port), Handler)
        self.worker = threading.Thread(target=self._work, name="dory")
        self.worker.start()

    def server_close(self):
        self.stopping.set()
        with self.ready:
            self.ready.notify_all()
        super().server_close()
        if hasattr(self, "worker"):
            self.worker.join()

    def submit(self, lane):
        with self.ready:
            self.pending.append(lane)
            self.ready.notify()

    def _group(self):
        with self.ready:
            while not self.stopping.is_set():
                if not self.pending:
                    self.ready.wait()
                    continue
                first = self.pending[0]
                req = first.request
                if self.serial is not None and req.model not in self.serial:
                    return [self.pending.pop(0)]
                # The full model ID includes the adapter name.
                group = [
                    lane
                    for lane in self.pending
                    if lane.arrival <= first.arrival + COALESCE
                    and lane.request.model == req.model
                    and lane.request.prompt == req.prompt
                ][:MAX_BATCH]
                remaining = first.arrival + COALESCE - time.monotonic()
                if remaining > 0 and len(group) < MAX_BATCH:
                    self.ready.wait(remaining)
                    continue
                for lane in group:
                    self.pending.remove(lane)
                if self.serial is not None:
                    # Reproduce which sibling runs first, never its verdict.
                    # Unrecorded seeds follow the observed ones in numeric order.
                    rank = self.serial[req.model]
                    group.sort(
                        key=lambda lane: (
                            rank.get(lane.request.seed, len(rank)),
                            lane.request.seed or 0,
                        )
                    )
                return group
        return []

    def _work(self):
        while not self.stopping.is_set():
            self._serve_group(self._group())

    def _serve_group(self, group):
        if self.serial is None:
            self._serve_batch(group)
            return
        for lane in group:
            self._serve_batch([lane])
            # As in the original generation lock, flush the HTTP
            # response before starting a fresh cache for the next lane.
            lane.closed.wait()

    def _serve_batch(self, group):
        try:
            self._dispatch([lane for lane in group if not lane.disconnected()])
        except Exception:
            logger.exception("Generation failed")
            for lane in group:
                lane.emit(RuntimeError("Generation failed"))
        finally:
            # Wake any reader waiting on a canceled or incomplete stream.
            for lane in group:
                lane.emit(None)

    def _dispatch(self, lanes):
        if not lanes:
            return
        tokens = self.backend.encode(lanes[0].request.prompt)
        valid = []
        for lane in lanes:
            if len(tokens) + lane.request.max_tokens > CONTEXT:
                lane.emit(
                    ValueError(f"Prompt and generation must fit in {CONTEXT} tokens")
                )
            else:
                valid.append(lane)

        # Bound total KV capacity by the existing single-request envelope.
        # Long requests still work by splitting a group into smaller batches.
        while valid:
            length = len(tokens) + max(lane.request.max_tokens for lane in valid)
            width = CONTEXT // ((length + 255) // 256 * 256)
            batch = [lane for lane in valid[:width] if not lane.disconnected()]
            valid = valid[width:]
            if batch:
                for lane in batch:
                    lane.emit(len(tokens))
                self.backend.generate_batch(batch, tokens)


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def _json(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, message, status=400):
        self._json(
            {"error": {"message": message, "type": "invalid_request_error"}}, status
        )

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok", "model": "dory-k4", "k": 4})
        elif self.path == "/v1/models":
            names = list(MODELS)
            for adapter in self.server.adapters:
                names.extend(f"{base}:{adapter}" for base in MODELS)
            models = [
                {"id": name, "object": "model", "owned_by": "local", "created": 0}
                for name in names
            ]
            self._json({"object": "list", "data": models})
        else:
            self._error("Unknown endpoint", 404)

    def _disconnected(self):
        # JSON responses write nothing until the last token. Check for FIN/RST
        # even while waiting for the worker or suppressing thinking tokens.
        if self.server.stopping.is_set():
            return True
        conn = self.connection
        try:
            return bool(select.select([conn], [], [], 0)[0]) and not conn.recv(
                1, socket.MSG_PEEK
            )
        except (OSError, ValueError):
            return True

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._error("Unknown endpoint", 404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2**20:
                return self._error("Expected a JSON body up to 1 MiB")
            request = parse_request(
                json.loads(self.rfile.read(size)), self.server.adapters
            )
        except UnknownModel as exc:
            return self._error(str(exc), 404)
        except (ValueError, RecursionError) as exc:
            return self._error(str(exc))

        lane = Lane(request, self._disconnected)
        self.server.submit(lane)
        try:
            self._complete(lane)
        except (ConnectionError, TimeoutError):
            return
        finally:
            lane.closed.set()

    def _complete(self, lane):
        request = lane.request
        prompt_count = lane.receive()
        if isinstance(prompt_count, ValueError):
            return self._error(str(prompt_count))
        if isinstance(prompt_count, RuntimeError):
            return self._error(str(prompt_count), 500)
        meta = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "created": int(time.time()),
            "model": request.model,
            "object": "chat.completion",
        }

        def event(choices, **extra):
            frame = json.dumps(dict(meta, choices=choices, **extra))
            self.wfile.write(f"data: {frame}\n\n".encode())

        def chunk(delta, reason=None):
            event([{"index": 0, "delta": delta, "finish_reason": reason}])

        if request.stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            meta["object"] = "chat.completion.chunk"
            chunk({"role": "assistant"})

        text = []
        reason = "length"
        for count in range(1, request.max_tokens + 1):
            delta = lane.receive()
            if isinstance(delta, RuntimeError):
                if request.stream:
                    return  # Close without sending a successful [DONE] frame.
                return self._error(str(delta), 500)
            if delta is None:
                reason = "stop"
                break
            if request.stream:
                if delta:
                    chunk({"content": delta})
            else:
                text.append(delta)
        if self._disconnected():
            return
        usage = {
            "prompt_tokens": prompt_count,
            "completion_tokens": count,
            "total_tokens": prompt_count + count,
        }
        if request.stream:
            chunk({}, reason)
            event([], usage=usage)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            message = {"role": "assistant", "content": "".join(text)}
            choice = {"index": 0, "message": message, "finish_reason": reason}
            self._json(dict(meta, choices=[choice], usage=usage))


def main():
    from looplab.ptc import confirm, greedy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", type=loopback)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument(
        "--serial",
        nargs="?",
        const={},
        type=serial_order,
        metavar="ORDER_JSON",
        help="Generate one request at a time. Optional JSON maps model IDs to "
        "seed lists for ordering simultaneous requests with identical prompts.",
    )
    parser.add_argument(
        "--s0-path",
        type=Path,
        help="S0 .safetensors (checks adjacent JSON digest if present)",
    )
    parser.add_argument(
        "--s-offset-path",
        type=Path,
        help="Stage B1 readout O .safetensors (optional adjacent JSON digest)",
    )
    parser.add_argument(
        "--adapters",
        action="append",
        type=adapter_spec,
        default=[],
        metavar="NAME=[s0:|s_offset:]PATH",
        help="Repeat for named models, e.g. dory-k4:o_kl. Defaults to s_offset. "
        "Named adapters replace both default paths.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with greedy.exclusive(ROOT / confirm.LOCK):
            backend = Dory(args.s0_path, args.s_offset_path, args.adapters)
            with ChatServer(
                args.host, args.port, backend, backend.adapters, serial=args.serial
            ) as server:
                logger.info("Listening on %s", server.server_address)
                server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopped")


if __name__ == "__main__":
    main()
