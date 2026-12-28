"""The binding control changes public instructions only."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from looplab.ptc import hateoas as v1
from looplab.ptc import hateoas_v2 as v2


class Capped:
    def encode(self, text):
        return list(text.encode())

    def decode(self, k, rows, limit):
        if (k, limit) != (4, 320):
            raise AssertionError("K or limit changed")
        return [{"text": "", "emitted": limit, "stop": "cap"} for _ in rows], {
            "prefill_s": 0.1,
            "wall_s": 1,
            "peak_bytes": 1,
        }


class BindingControl(unittest.TestCase):
    def test_only_binding_changes(self):
        panel = v2.worlds()
        self.assertEqual(len(panel), 54)
        for key, task in v1.worlds().items():
            for prior in (None, {"events": [], "value": "sample"}):
                new = v2.prompt(panel[key], key[-1], prior)
                self.assertEqual(new.count(v2.BINDING), 1)
                self.assertEqual(
                    new.replace(v2.BINDING, ""), v1.prompt(task, key[-1], prior)
                )

    def test_setup_is_public_and_separate(self):
        for (family, _, arm), task in v2.worlds().items():
            if family != "partial":
                continue
            request = v2.prompt(task, arm)
            self.assertIn(v1.feedback(task.initial), request)
            self.assertNotIn("Final attempt", request)
            self.assertEqual("whyBlocked" in request, arm == "page")
            retry = v2.prompt(task, arm, {"events": [], "error": {}, "score": "hidden"})
            self.assertIn("Final attempt", retry)
            self.assertNotIn("hidden", retry)
            self.assertNotIn("[truncated]", request)

    def test_capped_replay_fails_closed(self):
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(d)
            result = v2.evaluate(root, Capped())
            self.assertEqual(result, v2.evaluate(root))
            group = result["summary"]["partial"]["page"]
            self.assertEqual(
                (group["turns"], group["forced_blocked"], group["calls"]), (18, 9, 0)
            )
            with self.assertRaisesRegex(ValueError, "Replay changed"):
                (root / "traces.jsonl").write_bytes(b"")
                v2.evaluate(root)
            m = root / "turn-1" / "manifest.json"
            m.write_text(json.dumps({**json.loads(m.read_text()), "batch": 1}))
            with self.assertRaisesRegex(ValueError, "contract"):
                v2.evaluate(root)
