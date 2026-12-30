"""Read-only compatibility and paired denominators for the hardened graph scorer."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looplab.ptc import logic_probe as probe


class LogicJournal(unittest.TestCase):
    def test_historical_exception_is_pinned_and_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest, journal = root / "manifest.json", root / "trials.jsonl"
            manifest.write_bytes(b"{}")
            journal.write_bytes(b"")
            saved = probe.contract()
            with patch.multiple(
                probe,
                LEGACY_MANIFEST=probe.digest(manifest),
                LEGACY_TRIALS=probe.digest(journal),
                LEGACY_BATCHES=probe.greedy.fingerprint({}),
            ):
                self.assertEqual(
                    probe.source_contract(root),
                    {**saved, "logic_probe.py": probe.LEGACY_PROBE},
                )
                self.assertEqual(probe.source_contract(root, write=True), saved)
                journal.write_bytes(b"drift")
                with self.assertRaisesRegex(ValueError, "historical"):
                    probe.source_contract(root)
                journal.write_bytes(b"")
                (root / "batch-0001.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "historical"):
                    probe.source_contract(root)
                manifest.write_bytes(b"changed")
                self.assertEqual(probe.source_contract(root), saved)

    def test_separate_audit_keeps_discordant_pairs(self):
        rows = [
            {
                "id": i,
                "family": "join",
                "hop": 3,
                "original": {"bucket": a, "evidence": "off_root"},
                "reversed": {"bucket": b},
                "pass_invariant": False,
            }
            for i, (a, b) in enumerate(
                [("pass", "pass"), ("pass", "wrong_answer"), ("wrong_answer", "pass")]
            )
        ]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("manifest.json", "trials.jsonl"):
                (root / name).write_bytes(b"frozen")
            with self.assertRaisesRegex(ValueError, "Preserve"):
                probe.publish_audit(root, root, rows)
            out = root / "audit"
            report = probe.publish_audit(root, out, rows)
            self.assertEqual(report, probe.publish_audit(root, out, rows))
            self.assertEqual(
                report["summary"]["joins"],
                {
                    "n": 3,
                    "original": 2,
                    "reversed": 2,
                    "both": 1,
                    "lost": 1,
                    "gained": 1,
                    "neither": 0,
                    "pass_invariant": 0,
                },
            )
            with self.assertRaisesRegex(ValueError, "replay"):
                probe.publish_audit(root, out, rows[:-1])
            self.assertEqual((root / "trials.jsonl").read_bytes(), b"frozen")
