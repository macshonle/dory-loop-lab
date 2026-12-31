"""Offline checks of the joint fits' B2b document pairing, replays and intervals."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from looplab import b3_horizon as horizon
from looplab import b2b_stats, ctx_state, paper_controls
from looplab.fetch import SPEC, digest


class JointHorizonTests(unittest.TestCase):
    def test_replay_starts_and_unbroken_long_rows(self):
        rows = torch.arange(8 * 2049).reshape(8, 2049)
        shifts = [0, 0, 26, 1160, 0, 1455, 0, 0]
        panel = dict(shifts=shifts, indices=[1, 5, 11, 13, 15, 16, 23, 30])
        original = torch.zeros((32, 512))
        for row, index, shift in zip(rows, panel["indices"], shifts, strict=True):
            original[index] = row[shift+1:shift+513]
        text = dict(bands=dict(bare=paper_controls.bands(original),
                               bos=paper_controls.bands(original + 1)))

        def fake_loss(net, edit, ids, bos):
            return ids[:, 1:].float() + int(bos)

        with patch.object(horizon.previous, "losses", side_effect=fake_loss) as loss:
            actual, replay = horizon.score_rows(None, None, rows, panel, text)
            self.assertEqual(loss.call_count, 32)
            np.testing.assert_array_equal(actual["bare"], rows[:, 1:].numpy())
            np.testing.assert_array_equal(actual["bos"], rows[:, 1:].numpy()+1)
            for value in replay.values():
                self.assertEqual(value, dict(replayed=8, same_start=5, max_abs_mean_gap=0.))
            text["bands"]["bos"]["first4"][panel["indices"][2]] += 1
            with self.assertRaisesRegex(ValueError, "bos replay"):
                horizon.score_rows(None, None, rows, panel, text)

    def test_paired_intervals_and_selected_extension(self):
        base = np.arange(8)[:, None] + np.zeros((8, 2048))
        data = {name: dict(bare=base.copy(), bos=base.copy())
                for name in (*b2b_stats.LABELS, "od", "odlow", "j")}
        data["od"]["bos"] += 3
        data["odlow"]["bos"][:, 1024:] += 1
        data["j"]["bos"][:, 1024:] += 2
        data["o"]["bos"][:, 1024:] += 1
        outcome = horizon.summarize(data, dict(od="odlow", j="j"))
        original = b2b_stats.analyze({k: data[k] for k in b2b_stats.LABELS})
        for name in horizon.CONTROLS:
            self.assertEqual(outcome["arms"][name], original["arms"][name])
        delta = outcome["arms"]["odlow"]["bos"]
        self.assertEqual(delta["513-1024"]["delta"]["ci95"], [0., 0.])
        self.assertEqual(delta["1025-2048"]["delta"]["ci95"], [1., 1.])
        self.assertEqual(delta["1-2048"]["delta"]["ci95"], [.5, .5])
        self.assertEqual(outcome["contrasts"]["odlow-j"]["bos"]["1025-2048"]["ci95"], [-1., -1.])
        self.assertEqual(outcome["contrasts"]["od-o"]["bos"]["1025-2048"]["mean"], 2.)
        data["j"]["bare"] = base[:-1]
        with self.assertRaisesRegex(ValueError, "eight paired"):
            horizon.summarize(data, dict(od="odlow", j="j"))

    def test_archive_checks_document_order_and_hash(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(horizon.previous, "ROOT", root))
        panel = dict(documents=8, indices=list(range(8)))
        archive = root / "losses.npz"
        values = {f"{a}_{m}": np.zeros((8, 2048)) for a in horizon.CONTROLS for m in horizon.MODES}
        np.savez(archive, **values)
        jobs = {name: dict(checkpoint=None) for name in horizon.CONTROLS}
        ctx_state.write(root / "run.json", dict(
            revision=SPEC["revision"], panel=panel, jobs=jobs, passes=4, losses=digest(archive),
            torch=str(torch.__version__), cuda=torch.version.cuda, sources={}))
        with patch.object(horizon.previous, "endpoint", return_value=(None, dict(checkpoint=None))):
            self.assertEqual(tuple(horizon.references(panel)), horizon.CONTROLS)
            with self.assertRaisesRegex(ValueError, "B2b"):
                horizon.references(dict(panel, indices=[*reversed(range(8))]))
            archive.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "B2b"):
                horizon.references(panel)
