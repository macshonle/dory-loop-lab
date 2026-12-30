"""Local Dory chat API. Run ../ouro/.venv/bin/python -B -m looplab.serve_dory."""

import argparse
import ipaddress
import json
import logging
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


class UnknownModel(ValueError):
    pass


def parse_request(body):
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")  # noqa: TRY004
    model = body.get("model")
    if not isinstance(model, str) or model not in MODELS:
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

    thinking = model == THINKING
    prompt = render_chat(body.get("messages"), thinking)
    prompt.encode("utf-8")  # Reject lone JSON surrogates before calling the tokenizer.
    return Request(
        model,
        MODELS[model],
        prompt,
        min(limit, 8192 if thinking else 2048),
        stream,
        number("temperature", 0, 0, 2),
        number("top_p", 1, 0, 1),
        max(0.0, number("presence_penalty", 0, -2, 2)),
        seed,
    )


class Dory:
    """Construct and use only under the shared Metal file lock."""

    def __init__(self, s0_path=None):
        import mlx.core as mx

        mx.set_memory_limit(11 * 2**30)
        from looplab.ptc import confirm, greedy

        # Greedy checks every checkpoint digest, including the reviewed Python
        # implementation, before loading. It separates the final vocabulary head.
        self.engine = greedy.Greedy(ROOT / confirm.MODEL)
        self.s0 = None
        if s0_path is not None:
            from looplab.pointers import load_s0

            sha, states = load_s0(s0_path, require_original_fit=False)
            self.s0 = {k: mx.array(v) for k, v in states.items()}
            mx.eval(self.s0)
            logger.info("S0 sha256=%s", sha)
        logger.info(
            "revision=%s load_peak_bytes=%d",
            confirm.SPEC["revision"],
            mx.get_peak_memory(),
        )

    def encode(self, prompt):
        return self.engine.encode(prompt)

    def generate(self, request, tokens, disconnected):
        """Yield one delta per sampled token, including empty deltas and EOS."""
        import mlx.core as mx
        from mlx_lm.sample_utils import apply_top_p
        from tokenizers.decoders import DecodeStream

        mx.reset_peak_memory()
        engine = self.engine
        net = engine.net
        net.set_loops(request.k)
        cache = net.make_cache()
        if self.s0 is not None:
            from looplab.pointers import seed_s0

            seed_s0(net, cache, self.s0, 1, broadcast_to=mx.broadcast_to)
        if request.seed is not None:
            mx.random.seed(request.seed % 2**64)

        decoder = DecodeStream(skip_special_tokens=False)
        # Match the lab's thinking evaluations. Only publish the final answer.
        thinking = request.model == THINKING
        end_think = engine.tok.token_to_id("</think>") if thinking else None
        seen = set()
        chunk = 512
        try:
            for i in range(0, len(tokens), chunk):
                if disconnected():
                    return
                hidden = net(mx.array([tokens[i : i + chunk]]), cache=cache)
                if i + chunk < len(tokens):
                    mx.eval([slot.state for slot in cache])
            for step in range(request.max_tokens):
                logits = engine.head(hidden[:, -1])
                if seen:
                    logits = logits.astype(mx.float32)
                    logits[:, mx.array(list(seen))] -= request.presence_penalty
                if request.temperature == 0 or request.top_p == 0:
                    ids = mx.argmax(logits, axis=-1)
                else:
                    scaled = logits.astype(mx.float32) / request.temperature
                    if request.top_p < 1:
                        logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
                        scaled = apply_top_p(logp, request.top_p)
                    ids = mx.random.categorical(scaled, axis=-1)
                token = ids.item()
                if token in engine.eos:
                    yield None
                    return
                if request.presence_penalty > 0:
                    seen.add(token)
                if thinking:
                    thinking = token != end_think
                    yield ""
                else:
                    yield decoder.step(engine.tok, token) or ""
                # The HTTP handler checks the socket before resuming us.
                if step + 1 < request.max_tokens:
                    hidden = net(ids[:, None], cache=cache)
        finally:
            logger.info(
                "model=%s seed=%s peak_bytes=%d",
                request.model,
                request.seed,
                mx.get_peak_memory(),
            )


def loopback(host):
    address = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
    if not address.is_loopback:
        raise ValueError("Only loopback addresses are allowed")
    return address


class ChatServer(ThreadingHTTPServer):
    # Join all request threads before releasing the Metal lock.
    daemon_threads = False

    def __init__(self, host, port, backend):
        address = loopback(host)
        self.address_family = (
            socket.AF_INET6 if address.version == 6 else socket.AF_INET
        )
        self.backend = backend
        self.generation = threading.Lock()
        self.stopping = threading.Event()
        super().__init__((str(address), port), Handler)

    def server_close(self):
        self.stopping.set()
        super().server_close()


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
            models = [
                {"id": name, "object": "model", "owned_by": "local", "created": 0}
                for name in MODELS
            ]
            self._json({"object": "list", "data": models})
        else:
            self._error("Unknown endpoint", 404)

    def _disconnected(self):
        # JSON responses write nothing until the last token. Check for FIN/RST
        # even while waiting for the lock or suppressing thinking tokens.
        if self.server.stopping.is_set():
            return True
        conn = self.connection
        try:
            return bool(select.select([conn], [], [], 0)[0]) and not conn.recv(
                1, socket.MSG_PEEK
            )
        except OSError:
            return True

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._error("Unknown endpoint", 404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2**20:
                return self._error("Expected a JSON body up to 1 MiB")
            request = parse_request(json.loads(self.rfile.read(size)))
        except UnknownModel as exc:
            return self._error(str(exc), 404)
        except (ValueError, RecursionError) as exc:
            return self._error(str(exc))

        while not self.server.generation.acquire(timeout=0.1):
            if self._disconnected():
                return
        try:
            if not self._disconnected():
                self._complete(request)
        except (ConnectionError, TimeoutError):
            # A winning sibling can cancel a lane between poll and write.
            return
        finally:
            self.server.generation.release()

    def _complete(self, request):
        backend = self.server.backend
        tokens = backend.encode(request.prompt)
        if len(tokens) + request.max_tokens > CONTEXT:
            return self._error(f"Prompt and generation must fit in {CONTEXT} tokens")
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
        steps = backend.generate(request, tokens, self._disconnected)
        try:
            for count in range(1, request.max_tokens + 1):
                if self._disconnected():
                    return
                delta = next(steps, None)
                if delta is None:
                    reason = "stop"
                    break
                if request.stream:
                    if delta:
                        chunk({"content": delta})
                else:
                    text.append(delta)
        finally:
            if hasattr(steps, "close"):
                steps.close()
        if self._disconnected():
            return
        usage = {
            "prompt_tokens": len(tokens),
            "completion_tokens": count,
            "total_tokens": len(tokens) + count,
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
        "--s0-path",
        type=Path,
        help="S0 .safetensors (checks adjacent JSON digest if present)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with (
            greedy.exclusive(ROOT / confirm.LOCK),
            ChatServer(args.host, args.port, Dory(args.s0_path)) as server,
        ):
            logger.info("Listening on %s", server.server_address)
            server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopped")


if __name__ == "__main__":
    main()
