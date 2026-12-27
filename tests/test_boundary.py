"""CPU-only paired target alignment and saved-update tests."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from looplab import boundary, train
from looplab.backbone import Dory


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_shapes_and_target_alignment(self):
        model = Dory.tiny()
        rows = torch.tensor([[2, 7, 3, 4, 6, 8, 9], [8, 1, 3, 9, 2, 5, 4]])
        shapes = []
        hook = model.register_forward_pre_hook(lambda m, a: shapes.append(a[0].shape))
        ordinary = boundary.token_losses(model, rows, False)
        shifted = boundary.token_losses(model, rows, True)
        hook.remove()
        self.assertEqual(shapes, [rows.shape, rows.shape])
        prefixed = torch.cat([torch.ones_like(rows[:, :1]), rows], dim=1)
        torch.testing.assert_close(ordinary, train.losses(model, rows))
        torch.testing.assert_close(shifted, train.losses(model, prefixed)[:, 1:])
        parts = boundary.score(model, rows, "cpu", 2)["bos"]
        self.assertEqual(parts.shape, (2, 4))
        torch.testing.assert_close(parts[:, 0], shifted[:, 0].double())
        torch.testing.assert_close(parts[:, 1], shifted[:, 1:4].double().mean(1))
        torch.testing.assert_close(parts[:, 2], shifted[:, 4:].double().mean(1))

    def test_fitted_and_integrity(self):
        with tempfile.TemporaryDirectory() as path, redirect_stdout(io.StringIO()):
            out = Path(path) / "diagnostic.json"
            run = Path(path) / "static"
            saved = train.run(
                train.parse(
                    ["--tiny", "--mode", "static", "--steps", "1", "--out", str(run)]
                )
            )
            args = [
                "--tiny",
                "--runs",
                str(run),
                "--out",
                str(out),
                "--valid-windows",
                "2",
            ]
            boundary.main(args)
            report = json.loads(out.read_text())
            fitted = report["runs"]["static"]
            self.assertEqual(report["valid_windows"], 2)
            self.assertEqual(fitted["training_targets"], 6)
            regular = fitted["nll"]["regular"]["rows"]["all"]
            for a, b in zip(regular, saved["valid"]["all"][:2], strict=True):
                self.assertAlmostEqual(a, b, places=5)
            deltas = fitted["vs_frozen"]
            self.assertNotEqual(deltas["regular"]["mean"]["all"], 0)
            for col in boundary.METRICS:
                self.assertAlmostEqual(
                    deltas["interaction"]["mean"][col],
                    deltas["bos"]["mean"][col] - deltas["regular"]["mean"][col],
                )
            with self.assertRaises(FileExistsError):
                boundary.main(args)
            out.unlink()
            saved["config"]["data_sha256"] = "wrong"
            (run / "summary.json").write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "manifest"):
                boundary.main(args)
            saved["config"]["source"]["train.py"] = "wrong"
            (run / "summary.json").write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "source"):
                boundary.main(args)

    def test_input_loader_limit(self):
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(
                boundary, "data_arrays", side_effect=ValueError("bad array")
            ) as loader,
        ):
            with self.assertRaisesRegex(ValueError, "bad array"):
                boundary.main(
                    [
                        "--runs",
                        "unused",
                        "--data",
                        path,
                        "--valid-windows",
                        "3",
                        "--out",
                        str(Path(path) / "out"),
                    ]
                )
            loader.assert_called_once_with(Path(path), 3)
