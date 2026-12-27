"""Offline checks for the frozen Dory pointer-chain benchmark."""

import hashlib
import unittest
from collections import Counter

import numpy as np

from looplab import pointers


class TestPointers(unittest.TestCase):
    def test_panel_identity(self):
        # Matched independently against upstream E02 plus the Dory 2.0 template.
        text = "\n".join(r["prompt"] for r in pointers.items())
        self.assertEqual(
            hashlib.sha256(text.encode()).hexdigest(),
            "fd0b6909cf52a27fcde0fd2c3e7d145232a6ef2cb55194fe0de7e64cd46c3012",
        )
        for row in pointers.items():
            turns = row["prompt"].split("<|im_start|>user\n")[1:]
            self.assertEqual(len(turns), 3)
            for i, part in enumerate(turns):
                self.assertEqual(part.index("From ") < part.index("Table A"), i != 1)
            self.assertTrue(turns[-1].endswith("<think></think>Answer:"))

    def test_independent_eos(self):
        outputs = [[], []]
        self.assertFalse(pointers.collect(outputs, [2, 13], (2, 11)))
        self.assertTrue(pointers.collect(outputs, [14, 11], (2, 11)))
        self.assertEqual(outputs, [[2], [13, 11]])

    def test_replay_chains(self):
        panel = pointers.items()
        self.assertEqual(panel, pointers.items())
        self.assertEqual(Counter(x["hop"] for x in panel), {3: 50, 4: 50})
        self.assertEqual(len({x["id"] for x in panel}), 100)
        self.assertEqual(len({x["prompt"] for x in panel}), 100)
        for hop in (3, 4):
            gold = Counter(x["gold"] for x in panel if x["hop"] == hop)
            self.assertEqual(gold, dict.fromkeys("ABCDE", 10))
        for x in panel:
            with self.subTest(item=x["id"]):
                self.assertEqual(len(x["tables"]), x["hop"])
                path = [x["chain"][0]]
                for rows in x["tables"]:
                    self.assertEqual(len(rows), 20)
                    self.assertEqual(len(dict(rows)), 20)
                    path.append(dict(rows)[path[-1]])
                self.assertEqual(path, x["chain"])
                options = x["options"]
                self.assertEqual(set(options), set("ABCDE"))
                self.assertEqual(len(set(options.values())), 5)
                self.assertEqual(options[x["gold"]], path[-1])
                self.assertTrue(x["prompt"].endswith("Answer:"))

    def test_query_precedes_printed_tables(self):
        for item in pointers.items():
            turns = item["prompt"].split("<|im_start|>user\n")
            self.assertEqual(len(turns), 4)
            for demo in turns[1:3]:
                self.assertRegex(demo, r"Answer: [A-E]<\|im_end\|>\s*$")
            task = turns[-1].split("<|im_end|>")[0]
            question, *tables = task.split("\nTable ")
            self.assertEqual(len(tables), item["hop"])
            value = item["chain"][0]
            self.assertIn(f"From {value} in A", question)
            for table, expected in zip(tables, item["tables"], strict=True):
                rows = table.splitlines()[1:6]
                pairs = [tuple(s.split(": ")) for row in rows for s in row.split("; ")]
                self.assertEqual(pairs, list(map(tuple, expected)))
                value = dict(pairs)[value]
            choices = task.splitlines()[-1].split(": ", 1)[-1].split("  ")
            self.assertEqual(len(choices), 5)
            self.assertIn(f"{item['gold']}. {value}", choices)

    def test_forced_combines_probability_mass(self):
        mapping = {c: [i, i + 5] for i, c in enumerate("ABCDE")}
        # A has the strongest single token. E has more mass across variants.
        # The unrelated last token can dominate generation but is never a choice.
        scores = np.array([0, -5, -4, -3, -0.5, -7, -6, -5, -4, -0.5, 20])
        for shift in (0, 10000, -10000):
            self.assertEqual(pointers.forced(scores + shift, mapping), "E")
        scores[9] = -10
        self.assertEqual(pointers.forced(scores, mapping), "A")
        scores[0] = np.inf
        with self.assertRaises(ValueError):
            pointers.forced(scores, mapping)

    def test_parse_answers_and_refusals(self):
        for text, result in [
            (" A.", ("A", None)),
            ("B", ("B", None)),
            ("A\nC", ("A", None)),
            ("F", (None, "out_of_range")),
            ("A <think>", (None, "leaked_think")),
            ("", (None, "no_letter")),
            ("Answer: B", (None, "no_letter")),
            ("I cannot answer.", (None, "explicit")),
            ("Sorry, I cannot determine the answer.", (None, "explicit")),
        ]:
            with self.subTest(text=text):
                self.assertEqual(pointers.parse(text), result)


def panel_rows():
    """Create different error sets for the two readouts and the two depths."""
    rows = []
    for x in pointers.items():
        gold = x["gold"]
        wrong = "B" if gold == "A" else "A"
        for k in range(1, 5):
            rows.append(
                {
                    "id": x["id"],
                    "hop": x["hop"],
                    "gold": gold,
                    "k": k,
                    "forced": wrong,
                    "generated": wrong,
                    "refused": False,
                    "explicit": False,
                }
            )
    return rows


class TestPointerSummary(unittest.TestCase):
    def test_paired_flips_by_id(self):
        rows = panel_rows()
        for k in (2, 4):
            group = [r for r in rows if r["hop"] == 3 and r["k"] == k]
            for i in [0, 1] if k == 2 else [1, 2, 3]:
                group[i]["forced"] = group[i]["gold"]
            for i in [0, 1] if k == 2 else [2]:
                group[i]["generated"] = group[i]["gold"]
            if k == 4:
                group[0].update(generated=None, refused=True, explicit=True)
                group[1].update(generated=None, refused=True)
        np.random.default_rng(421).shuffle(rows)
        result = pointers.summarize(rows)
        self.assertEqual(result[3]["flips"], {"forced": [2, 1], "generated": [1, 2]})
        self.assertEqual(
            result[3][4],
            {"n": 50, "forced": 3, "generated": 1, "refused": 2, "explicit": 1},
        )
        for k in range(1, 5):
            self.assertEqual(
                result[4][k],
                {"n": 50, "forced": 0, "generated": 0, "refused": 0, "explicit": 0},
            )

    def test_reject_broken_pairs(self):
        rows = panel_rows()
        wrong_gold = rows[0]["forced"]
        for bad in (
            rows[:-1],
            rows + [rows[0]],
            [rows[1], *rows[1:]],
            [dict(rows[0], gold=wrong_gold), *rows[1:]],
            [dict(rows[0], k=5), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                pointers.summarize(bad)


class TestPointerTorchRunner(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.seq = [[3, 5, 9], [4, 2, 7]]

    def test_k2_and_k4_checkpoint_panel(self):
        import io
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path

        from looplab import train

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            for mode in ("static", "shared", "pass_router", "replay", "separate"):
                with self.subTest(mode=mode):
                    folder = Path(tmp) / mode
                    args = train.parse(
                        [
                            "--out",
                            str(folder),
                            "--tiny",
                            "--steps",
                            "1",
                            "--mode",
                            mode,
                            "--mask-first",
                            "4",
                            "--balance-mode",
                            "none" if mode == "static" else "bias",
                            "--valid-windows",
                            "1",
                        ]
                    )
                    train.run(args)
                    runner = pointers.torch_runner(
                        None, "cpu", folder / "last.pt", eos=set(), max_tokens=1
                    )
                    lo = runner(2, self.seq)[0]
                    hi = runner(4, self.seq)[0]
                    self.assertTrue(np.isfinite(lo).all() and np.isfinite(hi).all())
                    self.assertFalse(np.array_equal(lo, hi))
                    np.testing.assert_array_equal(lo, runner(2, self.seq)[0])

    def test_tiny_checkpoint_independent_depth_and_decode(self):
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path

        import torch

        from looplab import qa, train
        from looplab.backbone import Dory

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / "replay"
        args = train.parse(
            [
                "--out",
                str(folder),
                "--tiny",
                "--steps",
                "1",
                "--valid-windows",
                "1",
                "--mode",
                "replay",
                "--balance-mode",
                "bias",
                "--bos",
                "--rslora",
            ]
        )
        with redirect_stdout(io.StringIO()):
            train.run(args)
        path = folder / "last.pt"
        run = pointers.torch_runner(None, "cpu", path, eos=set(), max_tokens=2)
        net = Dory.tiny()
        summary = qa.check_run(folder, tiny=True)
        update = qa.load_update(folder, summary, net, "cpu")
        with torch.inference_mode():
            # Repeat K2 after other budgets to detect stale routing or state.
            for k in (4, 2, 1, 3, 2):
                actual, output = run(k, self.seq)
                x = torch.tensor(self.seq)
                expected = []
                for step in range(2):
                    update.reset()
                    h = net(x, passes=k, intervention=update, hidden=True)
                    z = net.lm_head(h[:, -1])
                    if step == 0:
                        np.testing.assert_array_equal(actual, z.numpy())
                    token = z.argmax(1, keepdim=True)
                    expected.append(token)
                    x = torch.cat((x, token), dim=1)
                self.assertEqual(output, torch.cat(expected, dim=1).tolist())
        frozen = pointers.torch_runner(None, "cpu", eos=set(), max_tokens=1)
        self.assertFalse(np.array_equal(actual, frozen(2, self.seq)[0]))

        # A stale summary must not silently turn the run into a frozen baseline.
        summary["config"]["source"]["train.py"] = "changed"
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf8")
        with self.assertRaises(ValueError):
            pointers.torch_runner(None, "cpu", path, eos=set())

    def test_frozen_custom_eos_and_token_limit(self):
        run = pointers.torch_runner(None, "cpu", eos=set())
        logits, output = run(2, self.seq)
        self.assertEqual([len(row) for row in output], [4, 4])
        first = logits.argmax(1).tolist()
        stop = pointers.torch_runner(None, "cpu", eos=set(first))
        self.assertEqual(stop(2, self.seq)[1], [[i] for i in first])
        with self.assertRaises(ValueError):
            pointers.torch_runner(None, "cpu", eos=set(), max_tokens=0)


class TestPointerPosthoc(unittest.TestCase):
    def test_geometry_by_reverse_lookup(self):
        # Independently invert each option through every bijection. A single
        # neighboring slip is possible exactly when its unique predecessor
        # path and the correct one use consecutive rows in the same table.
        for item in pointers.items():
            positions, slips = pointers._lookup_geometry(item)
            self.assertTrue(
                set(item["chain"][:-1]).isdisjoint(item["options"].values())
            )
            for letter, word in item["options"].items():
                matches = []
                for step in reversed(range(item["hop"])):
                    table = item["tables"][step]
                    index = [dst for _, dst in table].index(word)
                    word = table[index][0]
                    if letter == item["gold"]:
                        self.assertEqual(index, positions[step])
                    if abs(index - positions[step]) == 1:
                        matches.append(step)
                self.assertEqual(slips[letter], matches[::-1])

    def test_multiple_matches_count_once_and_no_letter_is_separate(self):
        import json

        rows = panel_rows()
        for r in rows:
            r["forced"] = r["generated"] = r["gold"]
            if r["id"] == "rows20-h3-002" and r["k"] == 2:
                # D is compatible with a slip at any of the three lookups.
                r.update(forced="D", generated=None)
        result = pointers.posthoc(reversed(rows))
        cell = result[3][2]
        forced = cell["forced"]
        self.assertEqual(forced["by_hop"], [1, 1, 1])
        self.assertEqual(forced["off_by_one_row"], 1)
        self.assertEqual(forced["both"], 1)
        self.assertEqual(forced["expected"], 0.25)
        self.assertIsNone(forced["early_stop"])
        self.assertEqual(cell["generated"]["missing"], 1)
        self.assertEqual(cell["generated"]["wrong"], 0)
        self.assertEqual(cell["generated"]["expected"], 0)
        for step, positions in enumerate(cell["positions"]):
            self.assertEqual(len(positions), 20)
            self.assertEqual(sum(v["n"] for v in positions), 50)
            self.assertEqual(sum(v["correct"] for v in positions), 49)
            self.assertEqual(
                [i for i, v in enumerate(positions) if v["correct"] < v["n"]],
                [[19], [16], [13]][step],
            )
        report = pointers.posthoc_markdown(result)
        self.assertEqual(
            report, pointers.posthoc_markdown(json.loads(json.dumps(result)))
        )
        self.assertEqual(report.count("\n| 0 |"), 2)

    def test_posthoc_rejects_foreign_or_incomplete_rows(self):
        rows = panel_rows()
        for bad in (
            rows[:-1],
            [rows[1], *rows[1:]],
            [dict(rows[0], id="unknown"), *rows[1:]],
            [dict(rows[0], forced=None), *rows[1:]],
            [dict(rows[0], generated="Z"), *rows[1:]],
            [dict(rows[0], gold=rows[0]["forced"]), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                pointers.posthoc(bad)


class TestPointerRetention(unittest.TestCase):
    def test_margins_and_paired_wins(self):
        rows = [r for r in panel_rows() if r["k"] in (2, 4)]
        frozen = [dict(r) for r in rows]
        for r in frozen:
            if r["k"] == 2:
                r["forced"] = r["gold"]
        for r in rows:
            score = 1000 if r["k"] == 4 else -1000
            s = {c: score - 10 for c in pointers.LABELS}
            s[r["gold"]] = score + (1 if r["k"] == 4 else -3)
            s[r["forced"]] = score
            r["scores"] = s
            r["forced"] = max(s, key=s.get)
        np.random.default_rng(12).shuffle(rows)
        report = pointers.summarize(rows, (2, 4), list(reversed(frozen)))
        for h in (3, 4):
            self.assertEqual(report[h][2]["mean_margin"], -3.0)
            self.assertEqual(report[h][4]["mean_margin"], 1.0)
            self.assertEqual(report[h]["margin_delta"]["ci95"], [4.0, 4.0])
            self.assertEqual(report[h][2]["against_frozen"][2]["forced"], [0, 50])
            self.assertEqual(report[h][4]["against_frozen"][4]["forced"], [50, 0])
        rows[0].pop("scores")
        with self.assertRaisesRegex(ValueError, "legacy"):
            pointers.summarize(rows, (2, 4))
        self.assertIsNone(pointers.summarize(frozen, (2, 4))[3]["margin_delta"])

    def test_non_answers_and_cap(self):
        for text, cap, reason in [
            ("I can't", True, "explicit"),
            ("A <think>", True, "leaked_think"),
            ("<think>B", False, "leaked_think"),
            ("That's", False, "no_letter"),
            ("Z", True, "out_of_range"),
            ("a long response", True, "hit_token_cap"),
        ]:
            self.assertEqual(pointers.parse(text, cap), (None, reason))
        self.assertEqual(pointers.parse(" C", True), ("C", None))

    def test_resume_retains_every_score_and_skips_completed_calls(self):
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        tok = MagicMock()
        tok.token_to_id.side_effect = {"</s>": 71, "<|im_end|>": 87}.get
        tok.encode.side_effect = lambda s, **_: SimpleNamespace(
            ids=[tok.token_to_id(s)]
        )
        tok.decode.return_value = " A"
        pairs = [(item, [j]) for j, item in enumerate(pointers.items())]
        mapping = {c: [j, j + 5] for j, c in enumerate("ABCDE")}
        calls = []

        def fake(k, seq):
            calls.extend((k, j) for (j,) in seq)
            return np.zeros((len(seq), 10)), [[9, 87] for _ in seq]

        with (
            tempfile.TemporaryDirectory() as td,
            redirect_stdout(io.StringIO()),
            patch("looplab.pointers.verify"),
            patch("tokenizers.Tokenizer") as factory,
            patch("looplab.pointers.encode", return_value=(pairs, mapping)),
            patch("looplab.pointers.torch_runner", return_value=fake) as runner,
        ):
            factory.from_file.return_value = tok
            args = SimpleNamespace(
                model=Path(td),
                out=Path(td),
                batch=17,
                backend="cpu",
                updates=None,
                passes=(2, 4),
                frozen=None,
            )
            result = pointers.evaluate(args)
            self.assertEqual(len(calls), 200)
            self.assertEqual(runner.call_args.kwargs["eos"], (71, 87))
            saved = args.out / "k2.json"
            obj = json.loads(saved.read_bytes())
            self.assertEqual(
                obj["rows"][0]["scores"], dict.fromkeys("ABCDE", np.log(2))
            )
            self.assertEqual(result[4]["margin_delta"]["mean"], 0)
            calls.clear()
            obj["rows"] = obj["rows"][:-3]
            saved.write_text(json.dumps(obj))
            self.assertEqual(pointers.evaluate(args), result)
            self.assertEqual(calls, [(2, 97), (2, 98), (2, 99)])
            runner.reset_mock()
            self.assertEqual(pointers.evaluate(args), result)
            runner.assert_not_called()
            args.frozen = args.out
            with self.assertRaisesRegex(ValueError, "frozen reference"):
                pointers.evaluate(args)
            args.out = args.out / "second"
            frozen = pointers.evaluate(args)
            self.assertEqual(frozen[4][4]["against_frozen"][2]["forced"], [0, 0])
            damaged = json.loads(saved.read_bytes())
            damaged["rows"][0]["forced"] = "C"
            saved.write_text(json.dumps(damaged))
            with self.assertRaisesRegex(ValueError, "scores"):
                pointers.evaluate(args)
            obj["spec"]["updates"] = "adapted"
            saved.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, "baseline"):
                pointers.evaluate(args)

    def test_cli_defaults_and_missing_mlx_source(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with patch.object(pointers, "evaluate") as evaluate:
            pointers.main([])
            self.assertEqual(evaluate.call_args.args[0].backend, "cuda")
        with (
            tempfile.TemporaryDirectory() as td,
            self.assertRaisesRegex(FileNotFoundError, "dory2.py"),
        ):
            pointers.mlx_runner(Path(td), eos=set())

    def test_parity_uses_the_same_inputs_and_all_variants(self):
        import json
        import tempfile
        from pathlib import Path

        panel = {
            f"{k}-{h}-{i}": {
                "k": k,
                "hop": h,
                "ids": str(i),
                "letters": [1, 0, 0, 0, 0],
                "raw": [0] * 10,
            }
            for k in (1, 4)
            for h in (3, 4)
            for i in range(5)
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "parity-mlx.json").write_text(json.dumps(panel))
            panel["4-3-0"]["raw"][-1] = -5.0
            panel["4-3-0"]["letters"][-1] = 2.0
            path = out / "parity-cpu.json"
            path.write_text(json.dumps(panel))
            result = pointers.parity_summary(out, "cpu")
            self.assertEqual(
                result["K4-hop3"],
                {"n": 5, "max_raw": 5.0, "max_letter": 2.0, "agree": 4},
            )
            self.assertEqual(result["K1-hop3"]["agree"], 5)
            panel["1-4-4"]["ids"] = "changed"
            path.write_text(json.dumps(panel))
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                pointers.parity_summary(out, "cpu")
