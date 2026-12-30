"""Synthetic, CPU-only checks for the Aim 2 execution tables."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from looplab import aim_pairs as pairs


def fixture():
    flags = dict(ptc=[], logic=[], a1=[])
    for split, n in (("counterfactual", 20), ("popqa_tail", 20), ("post_cutoff", 24)):
        worlds = ("original", "edited") if split == "counterfactual" else ("original",)
        for i in range(n):
            for world in worlds:
                keys = dict(split=split, pid=f"property-{i%10}", qid=f"{split}-{i}", world=world)
                flags["ptc"].append(dict(**keys, family="store", template=None, seed=None, renamed=None))
                flags["a1"].append(dict(**keys, passed=True, stop="eos"))
    for family, split, size in (("knowledge", "train", 32), ("knowledge", "heldout", 24),
                                ("workflow", "train", 16), ("workflow", "heldout", 16)):
        for i in range(size):
            flags["ptc"].append(dict(
                family=family, split=split, template=f"{split}-{i//8}", seed=i//2, renamed=bool(i%2),
                qid=None, pid=None, world="original",
            ))
    for r in flags["ptc"]:
        r.update(passed=True, bucket="pass", stop="eos", spacing_passed=True, spacing_bucket="pass",
                 spacing_edited=False)
    for family in ("reach", "join"):
        for i in range(40):
            flags["logic"].append(dict(
                id=f"{family}-private-{i}", family=family, hop=i//10+3, stop="eos",
                normal="pass", reversed="pass", passed=True, equals_sites=0,
                equals_fault_normal=False, equals_fault_reversed=False,
                grounded_normal=True, grounded_reversed=True,
            ))
    supplied = [dict(r, trial={"ok": True}) for r in flags["a1"]]
    summary = {k: dict(n=len(v), passed=len(v)) for k, v in flags.items()}
    summary.update(spacing=dict(passed=172, scripts=0, edited_trials=0, gained=0, lost=0))
    return flags, supplied, summary


class PairTests(TestCase):
    def test_trial_and_site_logic(self):
        flags, receipts, summary = fixture()
        _, ref = pairs.program_data(flags, receipts, summary)
        for r in flags["logic"][-4:]:
            r.update(passed=False, normal="runtime_or_budget", equals_sites=2, equals_fault_normal=True)
        summary["logic"]["passed"] -= 4
        flags["ptc"][0].update(passed=False, bucket="schema_or_grounding", spacing_edited=True)
        summary["ptc"]["passed"] -= 1
        summary["spacing"].update(scripts=1, edited_trials=1, gained=1)
        flags["a1"][1].update(passed=False, stop="cap")
        receipts[1].update(passed=False, trial={"ok": False, "failure": "cap"})
        summary["a1"]["passed"] -= 1
        stats, new = pairs.program_data(flags, receipts, summary)
        self.assertEqual(stats["orders"], {"normal": 76, "reversed": 80})
        self.assertEqual(stats["equals"]["programs"], 4)
        self.assertEqual(stats["equals"]["sites"], 8)
        self.assertEqual(stats["equals"]["equals_fault_normal"], 4)
        self.assertEqual(stats["failure"]["A1"]["runtime_or_budget"], 1)
        self.assertEqual(stats["switches"], 19)
        self.assertEqual(stats["spacing"]["totals"]["switches"], 20)
        cmp = pairs.compare(ref, new)
        self.assertEqual(cmp["logic"]["item"]["wins"], 4)
        self.assertEqual(cmp["logic"]["item"]["p"], .125)
        self.assertEqual(cmp["logic"]["family_hop"]["wins"], 1)
        self.assertEqual(cmp["logic"]["family_hop"]["p"], 1)
        self.assertEqual(cmp["ptc"]["template"]["n"], 12)
        self.assertEqual(cmp["ptc"]["split"]["n"], 5)
        self.assertEqual(cmp["a1"]["property"]["n"], 10)
        self.assertEqual(cmp["switches"]["item"]["wins"], 1)
        self.assertEqual(cmp["diagnostic"]["switches"]["item"]["wins"], 0)

    def test_screen_and_matched_seed_coverage(self):
        names = [*pairs.execution.DORY, "O421-3e-4", "O421-1e-4", "O422",
                 "SO421", "SO422", "OD421", "OD422"]
        comparisons = list(pairs.contrasts("k4", "1e-4", names))
        self.assertEqual(len(set(comparisons)), 7*6 + 4)
        for pair in (("O421-3e-4", "D422"), ("SO421", "O421-1e-4"), ("OD422", "O422")):
            self.assertIn(pair, comparisons)
        with self.assertRaises(ValueError):
            list(pairs.contrasts("k4", "1e-4", names[:-1]))

    def test_reject_mismatch(self):
        flags, receipts, summary = fixture()
        flags["logic"][0]["normal"] = "wrong_answer"
        with self.assertRaisesRegex(ValueError, "Both result orders"):
            pairs.program_data(flags, receipts, summary)
        with self.assertRaises(ValueError):
            pairs.margin({"left": 1}, {"right": 1})

    def test_aggregate_only_markdown(self):
        stats, data = pairs.program_data(*fixture())
        data.update(manifest="fixture", text={"bare": [2.] * 32, "bos": [2.] * 32})
        stats["masked"] = .2
        names = (*pairs.K1, "O421-1e-4", "OD421")
        block = dict(selected="1e-4", screening={"1e-4": True},
                     endpoints={n: {"drift": {"bare": 0., "bos": 0.}} for n in names})
        with patch.object(pairs, "endpoint", side_effect=lambda *a: deepcopy((stats, data))):
            result = pairs.analyze("k1", block)
        self.assertIn("J421 vs Frozen", result["pairs"])
        self.assertIn("OD421 vs S0421", result["pairs"])
        text = pairs.markdown({"k1": result})
        self.assertIn("S0-421 vs Frozen", text)
        self.assertNotIn("private", text)
        self.assertNotIn("property-0", text)
        self.assertNotIn("Four hops /100", text)
        self.assertNotIn("runs/", text)
        self.assertEqual(pairs.margin({"x": 2.}, {"x": 1.})["ci95"], [1., 1.])

    def test_depth_pairs_align_s0_and_match_the_rate(self):
        _, data = pairs.program_data(*fixture())
        records = {"k1": {"S0421": data, "OD421": data},
                   "k4": {"S0": dict(data, pointers={}), "OD421": data}}
        index = {"k1": {"selected": "1e-5"}, "k4": {"selected": "3e-6"}}
        result = pairs.depth_pairs(index, records)
        self.assertEqual(list(result), ["S0421"])
        self.assertNotIn("pointers", result["S0421"])
        self.assertEqual(result["S0421"]["ptc"]["item"]["ties"], 172)
        index["k1"]["selected"] = "3e-6"
        self.assertIn("OD421", pairs.depth_pairs(index, records))

    def test_sealed_qwen_endpoint_and_pointer_rows(self):
        flags, supplied, summary = fixture()
        with TemporaryDirectory() as temp:
            root = Path(temp)

            def write(name, value):
                f = root / name
                f.parent.mkdir(exist_ok=True)
                f.write_text(json.dumps(value), encoding="utf8")
                return pairs.digest(f)

            sha = write("text.json", dict(bare=[1.] * 32, eot=[2.] * 32,
                                          manifest="fixture", checkpoint=None))
            summary.update(replays=2, trials=write("trials.json", dict(a1=supplied)),
                           flags=write("flags.json", flags),
                           inputs=write("inputs.json", dict(checkpoint=None, text=sha)))
            write("summary.json", summary)
            manifest = write("pointers/manifest.json", dict(kind="qwen", k=1, checkpoint=None))
            questions = [
                dict(id=i, k=1, hop=4, gold="A", generated="A", forced="A", text="A",
                     scores=dict(A=2, B=1, C=0, D=0, E=0), outcome=None,
                     capped=False, explicit=False, refused=False) for i in range(100)
            ]
            write("pointers/summary.json",
                  dict(n=100, forced=100, generated=100, unparsed=0, margin=1.,
                       manifest=manifest, trials=write("pointers/trials.json", questions)))
            item = dict(path=temp, checkpoint=None,
                        counts={k: len(rows) for k, rows in flags.items()})
            with patch.object(pairs, "_masked", return_value=.5):
                stats, data = pairs.endpoint("qwen", "Frozen", item)
                self.assertEqual(stats["pointers"]["margin"], 1.)
                self.assertEqual(len(data["pointers"]["forced"]), 100)
                write("flags.json", {})
                with self.assertRaisesRegex(ValueError, "Changed flags"):
                    pairs.endpoint("qwen", "Frozen", item)
