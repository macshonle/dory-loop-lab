"""Pre-fit gates for both joint adapters, on a CPU fixture and the real B4 CUDA row."""

import math
import unittest

import torch

from looplab import aim_dory, b3_fit as b3, ctx_cache, ctx_loss, ctx_pack, ctx_state
from looplab.backbone import Dory


class JointFitTests(unittest.TestCase):
    def check_arm(self, net, key, row, teacher, fast):
        arm, rates = b3.FITS[key]
        edit = aim_dory.make(net, arm, 421, 4)
        self.assertEqual(len(edit.offsets), 11 if key == "od" else 0)
        self.assertEqual(len(getattr(edit, "initial_states", {})), 11 if key == "j" else 0)
        initial = b3.zero(net, edit, row, fast)
        opt = aim_dory.optimizer(edit, rates)
        self.assertEqual(len(opt.param_groups), 2)
        for g in opt.param_groups:
            self.assertEqual((g["weight_decay"], g["betas"], g["eps"]), (.1, (.9, .95), 1e-8))
            self.assertEqual(len(g["params"]), 256 if g["name"] == "d" else 11)
        with aim_dory.mixers(net, edit, fast):
            info = b3.step(net, edit, opt, row, teacher, 1)
        self.assertEqual(info["rates"], rates)
        self.assertGreater(info["loss"], 0)
        self.assertEqual((info["state_sites"], info["output_factors"], info["zero_input_factors"]),
                         (11, 128, 128))
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        for name, p in edit.named_parameters():
            if not name.rsplit(".", 1)[-1].startswith("a"):
                self.assertTrue(0 < p.grad.norm().item() < math.inf)
        self.check_schedule(opt, rates)
        return initial, info

    def check_schedule(self, opt, rates):
        previous = rates
        for i in range(1, 704):
            actual = b3.schedule(opt, i)
            self.assertEqual(set(actual), set(rates))
            for k, peak in rates.items():
                self.assertAlmostEqual(actual[k], peak * (1 + math.cos(math.pi*(i-1)/702))/2)
                self.assertLessEqual(actual[k], previous[k])
            previous = actual
        self.assertTrue(all(g["lr"] == 0. for g in opt.param_groups))

    def test_cpu_zero_and_first_step(self):
        net = Dory.tiny()
        row = ([1, 7, 2, 5, 8], [-100, 2, 5, -100, 9])
        gen = torch.Generator().manual_seed(421)
        teacher = ctx_loss.compress(torch.randn(3, 128, generator=gen))
        results = [self.check_arm(net, key, row, teacher, False) for key in ("od", "j")]
        self.assertEqual(results[0][0], results[1][0])
        self.assertEqual(results[0][1]["loss"], results[1][1]["loss"])

    def test_all_rate_pairs(self):
        net = Dory.tiny()
        for key, (arm, rates) in b3.FITS.items():
            with self.subTest(key=key):
                self.check_schedule(aim_dory.optimizer(aim_dory.make(net, arm, 421, 4), rates), rates)

    @unittest.skipUnless(torch.cuda.is_available() and ctx_cache.CACHE.is_file(),
                         "Requires CUDA and the local B1 cache")
    def test_real_cuda_zero_and_first_step(self):
        rows, _, audit = ctx_pack.load_pack()
        net, _ = ctx_state.setup()
        train, _ = b3.cache(audit)
        results = [self.check_arm(net, key, rows[0], train[0], True) for key in ("od", "j")]
        self.assertEqual(results[0][0], results[1][0])
        self.assertEqual(results[0][1]["loss"], results[1][1]["loss"])
