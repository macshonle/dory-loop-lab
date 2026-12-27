"""S0, per-visit attention and their checkpointed combinations."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from looplab import qa, train
from looplab.backbone import Dory
from looplab.pointers import torch_runner
from looplab.updates import Update


class RecurrentControls(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.net = Dory.tiny()
        self.rows = torch.arange(65).view(1, -1)

    def test_state_and_attention_sites_and_gradients(self):
        model = self.net
        edit = Update("static", model.width, model.hidden, s0=True,
                      attention_rank=8, shape=model.shape, rslora=True)
        self.assertEqual(len(edit.initial_states), 11)
        self.assertEqual(set(edit.attention), {
            f"p{site}_pass{cycle}" for site in (20, 27, 34) for cycle in range(1, 5)
        })
        self.assertEqual(edit.attention["p20_pass1"]["k"].b.shape, (8, 8))
        train.parity(model, edit, self.rows, bos=True)
        loss = train.losses(model, self.rows, edit, checkpoint=True, bos=True)
        loss.mean().backward()
        for state in edit.initial_states.values():
            self.assertGreater(state.grad.abs().sum().item(), 0)
        for bank in edit.attention.values():
            for proj in bank.values():
                self.assertEqual(proj.a.grad.count_nonzero(), 0)
                self.assertGreater(proj.b.grad.abs().sum().item(), 0)
        self.assertFalse(any(p.grad is not None for p in model.parameters()))
        valid = train.validate(model, edit, self.rows, 1, "cpu", bos=True)
        self.assertEqual(valid["last32"], loss.detach()[:, 32:].mean(1).tolist())

    def test_only_s0_is_seed_independent_and_shared_per_site(self):
        model = self.net
        edit = Update("s0", model.width, model.hidden, shape=model.shape)
        self.assertEqual(len(list(edit.parameters())), 11)
        train.parity(model, edit, self.rows, bos=True)
        with torch.no_grad():
            edit.initial_states["p15"].fill_(0.25)
            x = self.rows[:, :12]
            for k in (2, 4):
                y = model(x, passes=k, intervention=edit)
                self.assertFalse(torch.equal(model(x, passes=k), y))
                self.assertTrue(torch.equal(y, model(x, passes=k, intervention=edit)))
                batch = model(x.expand(2, -1), passes=k, intervention=edit)
                torch.testing.assert_close(batch, y.expand_as(batch))

    def test_stacked_checkpoint_loads_at_both_depths(self):
        with tempfile.TemporaryDirectory() as path, redirect_stdout(io.StringIO()):
            out = Path(path) / "run"
            flags = [
                "--tiny", "--mode", "pass_router", "--checkpoint", "--s0",
                "--attention-rank", "8", "--balance-mode", "bias", "--bos",
                "--rslora", "--schedule", "cosine", "--steps", "3", "--out", str(out),
            ]
            summary = train.run(train.parse(flags))
            self.assertEqual(qa.check_run(out, True), summary)
            edit = qa.load_update(out, summary, self.net, "cpu")
            self.assertTrue(edit.bias_p16_pass1.count_nonzero())
            self.assertTrue(edit.initial_states["p15"].count_nonzero())
            self.assertTrue(edit.attention["p20_pass1"]["q"].b.count_nonzero())
            run = torch_runner(None, "cpu", out / "last.pt", eos=(), max_tokens=1)
            for k in (2, 4):
                x = self.rows[:, :9]
                edit.reset()
                h = self.net(x, passes=k, intervention=edit, hidden=True)
                expected = self.net.lm_head(h[:, -1])
                actual, _ = run(k, x.tolist())
                self.assertTrue(torch.equal(expected, torch.from_numpy(actual)))
