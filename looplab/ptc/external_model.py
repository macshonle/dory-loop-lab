"""Pinned single-pass Qwen text inference, plus independent K2 comparison runs."""

import json
import time
from pathlib import Path

from ..fetch import digest
from ..pointers import forced
from . import confirm, decode_panel, greedy

QWEN = Path("../qwen35-4b")
REPO = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
FILES = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
}
DEPTH = {"qwen": 1, "dory2": 2}


def check_weights():
    if {p.name for p in QWEN.glob("*.safetensors")} != {
        k for k in FILES if k.endswith(".safetensors")
    }:
        raise ValueError("Expected exactly the two official shards")
    for name, sha in FILES.items():
        if digest(QWEN / name) != sha:
            raise ValueError(f"Unexpected bytes for {name}")
    cfg = json.loads((QWEN / "config.json").read_text())
    if cfg["text_config"]["dtype"] != "bfloat16" or "quantization" in cfg:
        raise ValueError("Expected official BF16 text weights")


def native(text, model, thinking=False):
    """Only replace the native assistant opening. Preserve a forced-choice prefix."""
    end = decode_panel.END
    prefix, sep, suffix = text.rpartition(end)
    if not sep or suffix not in ("", "Answer:\n") or (thinking and suffix):
        raise ValueError("Unexpected Dory framing")
    if model == "dory2":
        return decode_panel.thinking(text) if thinking else text
    if model != "qwen":
        raise ValueError("Unknown model")
    opening = "<think>\n" if thinking else "<think>\n\n</think>\n\n"
    return prefix + end.removesuffix("<think></think>") + opening + suffix


def verify_template(texts):
    """Compare the fast framing adapter to the actual pinned Jinja chat template."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string((QWEN / "chat_template.jinja").read_text())
    for text, thinking in texts:
        start = "<|im_start|>system\n"
        middle = "<|im_end|>\n<|im_start|>user\n"
        body, sep, suffix = text.rpartition(decode_panel.END)
        if not sep or not body.startswith(start):
            raise ValueError("Expected system and user messages")
        system, user = body[len(start) :].split(middle)
        rendered = template.render(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            enable_thinking=thinking,
            add_generation_prompt=True,
        )
        if rendered + suffix != native(text, "qwen", thinking):
            raise ValueError("Native rendering changed message content")


class _SinglePass:
    """Expose final hidden states to the same prefix-sharing driver as Dory."""

    def __init__(self, net):
        self.language = net.language_model

    def set_loops(self, k):
        if k != 1:
            raise ValueError("Qwen has no loop setting")

    def make_cache(self):
        return self.language.make_cache()

    def __call__(self, tokens, cache):
        return self.language.model(tokens, cache=cache)


class Engine(greedy.Greedy):
    def __init__(self, model):
        self.k = DEPTH[model]
        if model == "dory2":
            super().__init__(confirm.MODEL)
            return
        import mlx.core as mx
        from mlx_lm.utils import load_model
        from tokenizers import Tokenizer

        check_weights()
        self.tok = Tokenizer.from_file(str(QWEN / "tokenizer.json"))
        self.eos = tuple(
            self.tok.token_to_id(x) for x in ("<|endoftext|>", "<|im_end|>")
        )
        cfg = json.loads((QWEN / "tokenizer_config.json").read_text())
        if (
            cfg["bos_token"] is not None
            or cfg["add_bos_token"]
            or self.eos[0]
            != json.loads((QWEN / "config.json").read_text())["text_config"][
                "eos_token_id"
            ]
            or cfg["eos_token"] != "<|im_end|>"
            or len(set(self.eos)) != 2
            or None in self.eos
        ):
            raise ValueError(f"Unexpected tokenizer boundaries {self.eos}")
        mx.set_cache_limit(192 * 1024**2)
        net, _ = load_model(QWEN, strict=True, trust_remote_code=False)
        net.eval()
        mx.eval(net.parameters())
        if (
            net.model.embed_tokens.weight.dtype != mx.bfloat16
            or not net.language_model.args.tie_word_embeddings
        ):
            raise ValueError("Expected a frozen BF16 tied embedding")
        self.net = _SinglePass(net)
        self.head = net.model.embed_tokens.as_linear

    def check_batch(self):
        """Compare shared and padded cache decoding with per-prompt inference."""
        import mlx.core as mx
        import numpy as np

        seq = [
            self.encode("A test of cached arithmetic. " * 12 + "Compute " + s + " =")
            for s in ("1 + 2", "3 + 1 + 2 + 4")
        ]

        def two(rows):
            logits, cache, _ = self.prefill(self.k, rows)
            nxt = mx.argmax(logits, axis=-1)
            more = self.head(self.net(nxt[:, None], cache=cache)[:, -1])
            return np.stack([np.asarray(t.astype(mx.float32)) for t in (logits, more)])

        single = np.concatenate([two([r]) for r in seq], axis=1)
        batch = two(seq)
        return {
            "greedy_matches": int((single.argmax(-1) == batch.argmax(-1)).sum()),
            "n": 4,
            "max_abs": float(np.abs(single - batch).max()),
        }

    def choices(self, texts, seq):
        import mlx.core as mx
        import numpy as np

        forms = [s for c in "ABCDE" for s in (c, " " + c)]
        codes = {s: self.encode(s) for s in forms}
        if any(len(t) != 1 for t in codes.values()) or any(
            self.encode(s + end) != t + codes[end]
            for s, t in zip(texts, seq, strict=True)
            for end in forms
        ):
            raise ValueError("Choice token boundary moved")
        mapping = {c: sorted({codes[c][0], codes[" " + c][0]}) for c in "ABCDE"}
        start = time.perf_counter()
        z, _, n = self.prefill(self.k, seq)
        elapsed = time.perf_counter() - start
        outputs = []
        for vector in np.asarray(z.astype(mx.float32)):
            choice, scores = forced(vector, mapping, with_scores=True)
            outputs.append({"choice": choice, "scores": scores})
        return outputs, {"prefill_s": elapsed, "wall_s": elapsed, "shared_prefix": n}

    def respond(self, mode, texts, cap):
        seq = list(map(self.encode, texts))
        if mode == "forced":
            rows, cost = self.choices(texts, seq)
        elif mode.startswith("sample"):
            rows, cost = self.sample(mode, seq, cap)
        else:
            rows, cost = self.decode(self.k, seq, cap)
            if mode == "thinking":
                rows = list(map(decode_panel.finish, rows))
        for row, tokens in zip(rows, seq, strict=True):
            row["n_in"] = len(tokens)
        return rows, cost

    def sample(self, mode, seq, limit):
        """Same draw seeding, temperature-before-nucleus and EOS accounting as A4."""
        import mlx.core as mx
        from mlx_lm.sample_utils import apply_top_p

        seed = int(greedy.fingerprint([decode_panel.SEED, mode, seq])[:8], 16)
        mx.random.seed(seed)
        start = time.perf_counter()
        z, cache, n = self.prefill(self.k, seq)
        pref = time.perf_counter() - start
        tokens = [[] for _ in seq]
        ended = {}
        for step in range(limit):
            scaled = z.astype(mx.float32) / 0.6
            logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
            ids = mx.random.categorical(apply_top_p(logp, 0.95), axis=-1)
            for i, v in enumerate(ids.tolist()):
                if i in ended:
                    continue
                if v in self.eos:
                    ended[i] = step + 1
                else:
                    tokens[i].append(v)
            if len(ended) == len(seq) or step + 1 == limit:
                break
            z = self.head(self.net(ids[:, None], cache=cache)[:, -1])
        elapsed = time.perf_counter() - start
        return [
            {
                "text": self.tok.decode(t, skip_special_tokens=False),
                "tokens": t,
                "stop": "eos" if i in ended else "cap",
                "emitted": ended.get(i, limit),
            }
            for i, t in enumerate(tokens)
        ], {
            "shared_prefix": n,
            "wall_s": elapsed,
            "prefill_s": pref,
            "steps": step + 1,
            "seed": seed,
            "peak_bytes": mx.get_peak_memory(),
        }
