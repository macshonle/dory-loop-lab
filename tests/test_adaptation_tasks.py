"""Independent task oracles and leakage checks for the Mac transfer pilot."""

import re
import unittest
from collections import Counter

from looplab import adaptation_tasks as tasks


def oracle(task, prompt):
    line = prompt.splitlines()[1]
    if task == "field":
        value = line.split()[1].split("=")[1]
        return {"green": 0, "white": 1, "blue": 2, "red": 3}[value]
    if task == "threshold":
        weight = int(re.findall(r"\d+", line)[0])
        return sum(weight >= k for k in (32, 54, 76))
    if task == "order":
        scores = list(map(int, re.findall(r"\d+", line)))
        assert len(set(scores)) == 4
        return next(i for i, v in enumerate(scores) if sum(j > v for j in scores) == 1)
    if task == "filter":
        active, verified, _ = map(int, re.findall(r"\d+", line))
        return 2 * verified + (1 - active)
    raise ValueError(task)


class AdaptationTasks(unittest.TestCase):
    def test_support_and_query(self):
        seen = set()
        for task in tasks.TASKS:
            support, query = tasks.records(task)
            self.assertEqual((support, query), tasks.records(task))
            self.assertEqual((64, 24), (len(support), len(query)))
            for p, y in support + query:
                self.assertNotIn(p, seen)
                seen.add(p)
                self.assertTrue(p.endswith("\nCode:"))
                self.assertEqual(y, oracle(task, p))
            for group in (support[:4], support[:16], support, query):
                self.assertEqual(
                    Counter(k for _, k in group), {i: len(group) // 4 for i in range(4)}
                )

    def test_threshold_boundary(self):
        for value, expected in [(31, 0), (32, 1), (53, 1), (54, 2), (75, 2), (76, 3)]:
            self.assertEqual(tasks.label("threshold", (value,)), expected)
