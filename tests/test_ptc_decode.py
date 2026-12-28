"""Check per-visit FP32 state, ragged KV masks and incremental positions."""

import unittest

import torch
from torch import nn

from looplab.backbone import _Attention, _GDP, _Shape
from looplab.gdp_cuda import _CudaGDP
from looplab.ptc_decode import _Cache, _CachedAttention, _CachedGDP


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda
                     and hasattr(torch.cuda, "_compile_kernel"), "CUDA with NVRTC required")
class CacheTests(unittest.TestCase):
    @torch.inference_mode()
    def test_ragged_prefill_and_continuation(self):
        shape = _Shape(hidden_size=128, linear_num_key_heads=2, linear_num_value_heads=4,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(421)
            gdp = _GDP(shape).eval().cuda()
            attn = _Attention(shape).eval().cuda()
            adapters = nn.ModuleDict({k: nn.Linear(m.in_features, m.out_features, bias=False)
                                      for k, m in zip("qkvo", (attn.q_proj, attn.k_proj,
                                                               attn.v_proj, attn.o_proj))}).cuda()
        gen = torch.Generator(device="cuda").manual_seed(422)
        x = torch.randn((3, 15, 128), device="cuda", generator=gen)
        initial = torch.randn((4, 32, 64), device="cuda", generator=gen)
        lengths = [1, 5, 11]
        cache = _Cache(lengths, 15, x.device)
        g, a = _CachedGDP(gdp, cache), _CachedAttention(attn, cache)
        ref = [_CudaGDP(gdp)(x, initial), _CudaGDP(gdp)(x), attn(x, adapters)]

        def check(ids, rows, ends):
            cache.begin(rows)
            actual = [g(ids, initial), g(ids), a(ids, adapters)]
            for got, full in zip(actual, ref, strict=True):
                pred = got[torch.arange(len(ids)), ends] if cache.prefill else got[:, 0]
                expected = full[rows][torch.arange(len(ids)), ends]
                torch.testing.assert_close(pred, expected, atol=1e-5, rtol=1e-4)

        check(x[:2, :5], slice(0, 2), [0, 4])
        check(x[2:, :11], slice(2, 3), [10])
        self.assertEqual(len(cache.slots), 3)
        cache.prefill = False
        for i in range(4):
            idx = [n+i for n in lengths]
            check(x[torch.arange(3), idx, None], slice(None), idx)
            cache.cursor.add_(1)
