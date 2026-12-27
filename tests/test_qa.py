import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from looplab import qa, train
from looplab.backbone import Dory


class QATests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.path = Path(tmp.name)
        self.rows = [
            {"id": "1", "task": "a", "ids": [1, 5, 4], "letters": [2, 5, 7], "gold": 0},
            {"id": "2", "task": "a", "ids": [2], "letters": [5, 2, 7], "gold": 1},
            {"id": "1", "task": "b", "ids": [5, 7], "letters": [6, 3], "gold": 1},
        ]
        self.q = self.path / "questions.jsonl"
        self.q.write_text("".join(json.dumps(r) + "\n" for r in self.rows))

    def test_paired(self):
        got = qa.paired(self.rows, {"K2": [0, 0, 1], "K4": [1, 2, 1], "run": [0, 0, 0]})
        self.assertEqual(got["total"]["K2_correct_K4_wrong"], 1)
        self.assertEqual(got["tasks"]["a"]["scores"]["run"]["recovered"], 1)
        self.assertEqual(got["tasks"]["b"]["scores"]["run"]["recovered"], 0)
        self.assertEqual(
            got["total"]["scores"]["run"]["vs_K4"],
            {"gains": 1, "losses": 1, "answer_changes": 3},
        )

    def test_timing_sample(self):
        self.assertEqual(qa.sample_indices(self.rows, None), [0, 1, 2])
        ix = qa.sample_indices(self.rows, 1)
        self.assertEqual([self.rows[i]["task"] for i in ix], ["a", "b"])
        changed = [row | {"gold": 1 - row["gold"]} for row in self.rows]
        self.assertEqual(qa.sample_indices(changed, 1), ix)
        with self.assertRaisesRegex(ValueError, "fewer"):
            qa.sample_indices(self.rows, 2)

    def test_batched_matches_single(self):
        model = Dory.tiny()
        pred = qa.score(model, self.rows, 2, batch=3)
        expected = [
            model(torch.tensor([row["ids"]]), passes=2)[0, -1, row["letters"]]
            .argmax()
            .item()
            for row in self.rows
        ]
        self.assertEqual(pred, expected)

    def test_validation(self):
        self.assertEqual(qa.questions(self.q, True), self.rows)
        self.q.write_text(self.q.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            qa.questions(self.q, True)
        for changes in (
            {"gold": -1},
            {"ids": []},
            {"letters": [1, 1]},
            {"ids": [128]},
        ):
            self.q.write_text(json.dumps(self.rows[0] | changes))
            with self.assertRaisesRegex(ValueError, "Invalid"):
                qa.questions(self.q, True)

    def test_evaluate_and_reject_changed_source(self):
        run = self.path / "rank"
        report = self.path / "report.json"
        with redirect_stdout(io.StringIO()):
            train.run(
                train.parse(
                    [
                        "--tiny",
                        "--out",
                        str(run),
                        "--mode",
                        "rank",
                        "--steps",
                        "1",
                        "--rank",
                        "2",
                    ]
                )
            )
            qa.main(
                [
                    "--questions",
                    str(self.q),
                    "--tiny",
                    "--batch",
                    "3",
                    "--runs",
                    str(run),
                    "--out",
                    str(report),
                ]
            )
        data = json.loads(report.read_text())
        self.assertEqual(data["total"]["count"], 3)
        self.assertEqual(
            set(data["total"]["scores"]), {"K1", "K2", "K3", "K4", "adapted/rank"}
        )
        summary = run / "summary.json"
        raw = json.loads(summary.read_text())
        raw["config"]["source"]["updates.py"] = "invalid"
        summary.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "source"):
            qa.check_run(run, True)
