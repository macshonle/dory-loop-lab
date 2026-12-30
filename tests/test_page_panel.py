import unittest
from collections import Counter

from looplab.ptc import confirm_pages as panel
from looplab.ptc import page_panel as runner


class TestFreshPages(unittest.TestCase):
    def test_locked_seeds(self):
        seeds = panel.seeds()
        self.assertEqual(len(set().union(*seeds.values())), 60)
        self.assertEqual([len(s) for s in seeds.values()], [20] * 3)
        public = Counter(
            panel.task("planner", s, "flat").prompt for s in seeds["planner"]
        )
        self.assertEqual(sorted(public.values()), [2] * 7 + [3] * 2)
        self.assertEqual(
            sorted(Counter(s % 3 for s in seeds["partial"]).values()), [6, 7, 7]
        )

    def test_no_advice_at_any_surface(self):
        for f in panel.TYPES:
            for seed in (10, 11, 12):
                world = panel.task(f, seed, "page_no_hints")
                self.assertFalse(any(t["name"] == "whyBlocked" for t in world.tools))
                with self.assertRaises(ValueError):
                    world.call("whyBlocked", {"action": "schedule"})
                before = panel.render(world, "page_no_hints")
                if f == "planner":
                    blocked = world.call(
                        "filter", {"refs": [], "room": "Aster", "free": True}
                    )
                    success = world.call("day", {})
                else:
                    blocked = world.call("publish", {"check": "stale"})
                    success = world.call("source", {"project": world.project})
                self.assertEqual(blocked, {"blocked": True})
                after = panel.render(
                    world, "page_no_hints", {"value": blocked, "events": []}
                )
                for payload in (before, after, str(success)):
                    for name in ("whyBlocked", "producers", "Missing "):
                        self.assertNotIn(name, payload)

    def test_block_channels(self):
        flat, bare, index = [panel.task("partial", 16, a) for a in panel.ARMS]
        self.assertEqual(flat.prompt, bare.prompt)
        self.assertEqual(bare.prompt, index.prompt)
        self.assertFalse(flat.initial["ok"])
        self.assertEqual(bare.initial["value"], {"blocked": True})
        self.assertTrue(index.initial["value"]["producers"])
        self.assertEqual(
            index.call("whyBlocked", {"action": "publish"}), index.initial["value"]
        )
        for world in (flat, bare, index):
            self.assertEqual((world.blocked, world.commits), (0, 0))

    def test_retry_filter(self):
        key = ("partial", 17, "page_no_hints")
        pool = {key: panel.task(*key)}
        requests, _ = runner.schedule(pool, {key: [{"bucket": "pass"}]})
        self.assertFalse(requests)
        requests, _ = runner.schedule(
            pool,
            {
                key: [
                    {
                        "bucket": "wrong_answer",
                        "outcome": {"events": [], "value": "missing"},
                    }
                ]
            },
        )
        self.assertIn("Final attempt", requests[key])
        self.assertIn("missing", requests[key])
        self.assertNotIn("wrong_answer", requests[key])
