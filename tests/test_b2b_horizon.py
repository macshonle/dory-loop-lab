"""Offline checks of the full-context input and CUDA reference conventions."""

import unittest
from unittest.mock import Mock

import torch

from looplab import b2b_horizon as horizon, b2b_parity as parity


class HorizonInputTests(unittest.TestCase):
    def test_one_unbroken_k4_forward_for_each_boundary(self):
        # Empty layers let the real cache context wrap a synthetic predictor on CPU.
        row = (torch.arange(2049)[None] * 3 + 7) % 19
        for bos in (False, True):
            with self.subTest(bos=bos):
                ids = torch.cat((torch.ones(1, 1, dtype=torch.long), row[:, :-1]), 1) if bos else row[:, :-1]
                edit = Mock(offsets={})
                net = Mock(layers=[])
                logits = torch.nn.functional.one_hot((ids + 3) % 19, 19).float() * 8
                logits[0, -1] = 0  # a distinctive final loss checks the last retained label
                net.return_value = logits
                actual = horizon.losses(net, edit, row, bos)
                edit.reset.assert_called_once_with(bos=bos)
                self.assertEqual(net.call_count, 1)
                self.assertTrue(torch.equal(net.call_args.args[0], ids))
                self.assertEqual(net.call_args.kwargs, dict(passes=4, intervention=edit))
                self.assertEqual(actual.shape, (1, 2048))
                self.assertTrue((actual[0, :-1] < .01).all())
                self.assertAlmostEqual(actual[0, -1].item(), torch.tensor(19.).log().item())

    def test_stable_fp32_top_ten_and_invalid_logits(self):
        x = torch.tensor([[0., 0., 3., 2., 3., 1., 5., 5., 4., 1., 3., 1.]], dtype=torch.bfloat16)
        result = parity.top10(x)
        self.assertEqual(result["ids"], [6, 7, 8, 2, 4, 10, 3, 5, 9, 11])
        self.assertEqual(result["logits"], [5., 5., 4., 3., 3., 3., 2., 1., 1., 1.])
        x[0, 0] = float("-inf")
        with self.assertRaises(ValueError):
            parity.top10(x)
