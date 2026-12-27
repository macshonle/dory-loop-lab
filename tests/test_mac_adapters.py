"""Offline Mac adapter layout checks. No MLX, network or GPU needed."""

import unittest

import numpy as np

from looplab import mac_adapters as adapters


class MacAdapterTests(unittest.TestCase):
    def test_pass_specific_parameter_counts(self):
        self.assertEqual(adapters.ATTN_SITES, (20, 27, 34))
        self.assertEqual(adapters.FFN_SITES, (16, 18, 21, 23, 25, 28, 30, 32, 35, 37))
        attention = 4 * 3 * 8 * sum(d + e for d, e in adapters.PROJECTIONS.values())
        self.assertEqual(attention, 1_966_080)
        for arm in ("C", "D", "placement"):
            layout = list(adapters.ffn_layout(arm))
            self.assertEqual(tuple(site for site, _, _ in layout), adapters.FFN_SITES)
            count = 0 if arm == "placement" else attention
            for site, experts, rank in layout:
                if arm == "placement":
                    self.assertEqual(experts, 1)
                    self.assertEqual(rank, 9 if site in (18, 23, 30, 35) else 10)
                else:
                    self.assertEqual((experts, rank), (16, 4) if arm == "C" else (1, 8))
                factors = 2 * (3072 + 12288) * rank * experts
                router = 3072 * experts if experts > 1 else 0
                count += 4 * (factors + router)
            self.assertEqual(count, 82_575_360 if arm == "C" else 11_796_480)
            self.assertEqual(count, adapters.COUNTS[arm])

    def test_load_balancing_excludes_every_bos(self):
        # The two assignment columns and all 16 pre-softmax logit columns
        # must include exactly the same real tokens in row-major order.
        for width in (2, 16):
            rows = np.arange(12 * width).reshape(12, width)
            expected = rows[[1, 2, 3, 5, 6, 7, 9, 10, 11]]
            np.testing.assert_array_equal(adapters._without_bos(rows, 4), expected)
