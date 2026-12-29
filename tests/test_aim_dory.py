import unittest

import torch

from looplab import aim_dory as d, aim_dory_gate as gate


class Offsets(unittest.TestCase):
    def test_zero_write_layout_and_finite_difference(self):
        self.assertLess(gate.layout("cpu"), 3e-7)
        self.assertLess(max(gate.finite_difference("cpu")), 1e-8)

    def test_shared_and_depth(self):
        net = d.Dory.tiny()
        x = torch.tensor([[1, 12, 22]])
        for k in (1, 4):
            frozen = net(x, passes=k)
            for arm in d.ARMS:
                edit = d.make(net, arm, 421, k)
                self.assertEqual(len(edit.offsets), 11 if "offset" in arm else 0)
                self.assertEqual(len(getattr(edit, "attention", {})), 3*k if "D" in arm else 0)
                with d.mixers(net, edit, False):
                    y = net(x, passes=k, intervention=edit)
                    self.assertTrue(torch.equal(y, frozen))
                    y.square().mean().backward()
                    for p in edit.offsets.values():
                        self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)
                self.assertIsInstance(net.layers[14].mixer, d._GDP)

    def test_offset_is_not_a_state_write(self):
        q = torch.ones(1, 2, 1, 2)
        k = torch.zeros(1, 2, 3, 1, 2)
        v = torch.zeros(1, 2, 3, 1, 1)
        decay = torch.full((1, 2, 1), 0.5)
        state = torch.tensor([[[2., 4.]]])
        y = d.literal(q, k, v, decay, v, state)
        self.assertEqual(y.flatten().tolist(), [3., 1.5])
        self.assertEqual(d.read_offset(q, state).flatten().tolist(), [6., 6.])

    def test_components(self):
        net = d.Dory.tiny()
        edit = d.make(net, "offset-D", 421, 1)
        with self.assertRaises(ValueError):
            d.optimizer(edit, {"d": 0.001})
        opt = d.optimizer(edit, {"offset": 1e-5, "d": 1e-3})
        self.assertEqual({g["name"]: g["lr"] for g in opt.param_groups},
                         {"offset": 1e-5, "d": 1e-3})
