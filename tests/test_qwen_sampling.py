import math
import unittest

import torch

from looplab.qwen_sampling import _Cache, Preset, Sampler, uniforms


class SamplingTest(unittest.TestCase):
    def test_seeded_draws_against_scalar_reference(self):
        # Treat ID 0 as occurring repeatedly in the *prompt*. At step zero
        # there must still be no penalty. Repeated generated IDs cost only once.
        logits = [2.0, 1.8, 1.15, 0.96, 0.52, 0.39, 0.11]
        p = Preset(0.6, 1.5, top_k=4, top_p=0.88)
        scores = torch.tensor([logits])
        stream = uniforms()[0, :96]
        self.assertTrue(torch.equal(stream, uniforms()[0, :96]))
        expected = []
        truncated = set()
        for u in stream.tolist():
            z = [(x - (p.presence_penalty if i in expected else 0)) / p.temperature
                 for i, x in enumerate(logits)]
            top = sorted(range(len(z)), key=z.__getitem__, reverse=True)[:p.top_k]
            total = sum(math.exp(z[i]) for i in top)
            cum = []
            for i in top:
                cum.append((cum[-1] if cum else 0) + math.exp(z[i]))
                if cum[-1] >= p.top_p * total:
                    break
            truncated.add(len(cum))
            expected.append(next(i for i, v in zip(top, cum) if u * cum[-1] < v))
        self.assertGreater(len(truncated), 1)
        for _ in range(2):
            sampler = Sampler(scores, p)
            self.assertEqual(sampler.penalties.count_nonzero(), 0)
            self.assertEqual([sampler.draw(scores, u).item() for u in stream], expected)
            self.assertLessEqual(sampler.penalties.max(), p.presence_penalty)

    def test_independent_histories(self):
        scores = torch.tensor([[3., 2., 0.], [3., 2., 0.]])
        s = Sampler(scores, Preset(1., 1.5, top_k=2, top_p=1.))
        self.assertEqual(s.draw(scores, torch.tensor([0., .9])).tolist(), [0, 1])
        self.assertEqual(s.draw(scores, torch.zeros(2)).tolist(), [1, 0])

    def test_long_kv_visibility(self):
        c = _Cache([[1, 2], [3]], 32768, "cpu")
        x = torch.ones(2, 1, 2, 1)
        c.attention(0, x, x)
        c.prefill = False
        for position, width in [(2047, 2048), (2048, 4096), (32768, c.cap)]:
            c.cursor.fill_(position)
            c.window = width
            c.begin()
            k, _ = c.attention(0, x[:, :, :1], x[:, :, :1])
            self.assertEqual(k.size(2), width)
            self.assertEqual(c.mask.sum(-1).flatten().tolist(), [position+1, position])
            self.assertEqual(c.positions().flatten().tolist(), [position, position-1])
        with self.assertRaises(ValueError):
            _Cache([[1]] * 3, 32768, "cpu")
        with self.assertRaises(ValueError):
            _Cache([[1]], 32769, "cpu")
