"""Check the manuscript, its pinned report excerpts and the local TeX build."""

import argparse
import math
import re
import subprocess
from decimal import Decimal
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DORY = "c29c46317d596816557f8a3175d34817e06d81cd"
QWEN = "f014fe58941e91ed9a9f40983e79ec1e04def452"
REPORTS = {
    "R03": (DORY, "RAZER-UPDATE-03"),
    "R04": (DORY, "RAZER-UPDATE-04"),
    "R05": (DORY, "RAZER-UPDATE-05"),
    "PACK": (DORY, "PTC-PACK"),
    "R06": (QWEN, "RAZER-UPDATE-06"),
    "R07": (QWEN, "RAZER-UPDATE-07"),
    "S": (QWEN, "RAZER-UPDATE-07-SPACING"),
    "U": (QWEN, "RAZER-UPDATE-07-SPACING-UNIFORM"),
}
FIGURES = {
    "prefill": ("R05",),
    "context": ("R05", "R06"),
    "rates": ("R06", "R07"),
    "transfer": ("R04", "R05", "R06", "R07", "S", "U"),
}


def location(key):
    rev, name = REPORTS[key]
    return f"{rev}:reports/{name}.md"


def uncomment(source):
    return re.sub(r"(?m)(?<!\\)%.*$", "", source)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def balanced(text, name):
    depth = 0
    for char in re.sub(r"\\.", "", text):
        depth += (char == "{") - (char == "}")
        require(depth >= 0, f"Unexpected closing brace in {name}")
    require(depth == 0, f"Unclosed braces in {name}")


def bibliography():
    bib = (ROOT.parent / "refs.bib").read_text(encoding="utf-8")
    # Classic BibTeX still scans for entry markers inside percent comments.
    require(not re.search(r"(?m)^\s*%.*@", bib), "Remove @ from bibliography comments")
    bib = re.sub(r"(?m)^\s*%.*$", "", bib)
    keys = set()
    for entry in re.split(r"(?m)(?=^@)", bib.strip()):
        if not entry.strip():
            continue
        head = re.match(r"@(\w+)\{([\w-]+),", entry)
        require(head is not None, f"Malformed entry {entry[:60]}")
        kind, key = head.groups()
        require(key not in keys, f"Duplicate entry {key}")
        keys.add(key)
        balanced(entry, key)
        names = re.findall(r"(?m)^\s*(\w+)\s*=\s*\{", entry)
        require(len(names) == len(set(names)), f"Repeated field in {key}")
        mandatory = {"title", "author", "year", "url"}
        if kind == "article":
            mandatory.add("journal")
        if kind == "inproceedings":
            mandatory.add("booktitle")
        require(mandatory <= set(names), f"Missing fields in {key}")
        require(re.search(r"year\s*=\s*\{\d{4}\}", entry), f"Invalid year in {key}")
        ids = set(
            re.findall(r"(?:arXiv:|arxiv.org/abs/|eprint\s*=\s*\{)(\d{4}\.\d+)", entry)
        )
        require(len(ids) <= 1, f"Inconsistent arXiv ID in {key}")
    return keys


def structure(source):
    text = uncomment(source)
    balanced(text, "main.tex")
    stack = []
    for op, env in re.findall(r"\\(begin|end)\{([^}]+)\}", text):
        if op == "begin":
            stack.append(env)
        else:
            require(stack and stack.pop() == env, f"Mismatched environment {env}")
    require(not stack, f"Open environments {stack}")
    labels = re.findall(r"\\label\{([^}]+)\}", text)
    refs = set(re.findall(r"\\(?:eqref|ref|pageref)\{([^}]+)\}", text))
    require(len(set(labels)) == len(labels), "Duplicate labels")
    require(
        not refs.difference(labels), f"Unresolved references {refs.difference(labels)}"
    )
    cited = {
        key.strip()
        for group in re.findall(r"\\cite[pt]?(?:\[[^]]*\]){0,2}\{([^}]+)\}", text)
        for key in group.split(",")
    }
    keys = bibliography()
    require(cited and cited <= keys, f"Check cited keys {cited - keys}")
    require(
        re.findall(r"\\bibliography\{([^}]+)\}", text) == ["../refs"], "Use ../refs"
    )
    for rev, macro in ((DORY, "ctrl"), (QWEN, "peer")):
        require(f"/blob/{rev}/reports/" in text, "Missing pinned report URL")
        linked = set(re.findall(r"\\" + macro + r"\{([\w-]+)\}", text))
        require(
            linked == {name for pin, name in REPORTS.values() if pin == rev},
            "Check report links",
        )
    figures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)
    require(figures == [f"figures/{key}.pdf" for key in FIGURES], "Check figure set")
    for path, keys in zip(figures, FIGURES.values(), strict=True):
        pdf = (ROOT / path).read_bytes()
        require(
            pdf.startswith(b"%PDF-")
            and pdf.rstrip().endswith(b"%%EOF")
            and not re.search(rb"/Subtype\s*/Image\b", pdf),
            f"Check vector PDF {path}",
        )
        require(
            all(location(k).encode() in pdf for k in keys),
            f"Check provenance in {path}",
        )
    print(
        f"{len(cited)} citations, {len(labels)} labels, {len(figures)} vector figures"
    )


@cache
def report(key):
    if key == "LIT":
        # External facts transcribed from the linked works for offline checks.
        ledger = (ROOT / "README.md").read_text(encoding="utf-8")
        entries = ledger.split("## External evidence\n\n", 1)[1].split("\n\n", 1)[0]
        return [
            re.sub(r"\(https?://[^)]+\)", "", line) for line in entries.splitlines()
        ]
    return subprocess.check_output(
        ["git", "show", location(key)], cwd=ROOT, encoding="utf-8"
    ).splitlines()


def excerpt(spec):
    key, ranges = spec.split(":")
    lines = report(key)
    chosen = []
    for span in ranges.split(","):
        first, _, last = span.partition("-")
        a, b = int(first), int(last or first)
        require(1 <= a <= b <= len(lines), f"Invalid report range {spec}")
        if key == "R05":
            require(b < 284 or a >= 395, "Out-of-scope interface results")
        chosen.extend(lines[a - 1 : b])
    return "\n".join(chosen)


NUMBER = r"[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?%?"
LITERAL = re.compile(rf"(?<![\w.])({NUMBER})(?!\w|\.\d)")
INTERVAL = re.compile(rf"\[\s*({NUMBER}),\s*({NUMBER})\]")
PIN = re.compile(r"\\(?:revision|digest)\{([a-f0-9]+)\}")
PAIR = re.compile(rf"\\paired\{{(\d+)/(\d+)\}}\{{({NUMBER})\}}")


def normalize(text):
    text = (
        text.replace("−", "-")
        .replace("–", " to ")
        .replace("---", "—")
        .replace("--", " to ")
    )
    text = re.sub(r"\b(16|64)k\b", r"\1,000", text)
    return text.replace("**", "").replace("×", " ").replace("√", " ")


def measurements(raw):
    clean = uncomment(raw).replace(r"\%", "%").replace(r"\(", "").replace(r"\)", "")
    clean = PIN.sub("", clean)
    clean = re.sub(r"\\(?:sci|rate)\{([\d.]+)\}\{(-?\d+)\}", r"\1e\2", clean)
    clean = re.sub(r"\\(?:label|ref|cite[pt]?|ctrl|peer|href)\{[^}]+\}", "", clean)
    clean = re.sub(r"\\(?:begin\{tabular\*?\}|cmidrule|includegraphics).*", "", clean)
    clean = re.sub(r"\\multicolumn\{\d+\}|\\times\s*", " ", clean)
    clean = re.sub(
        r"\b(?:Dory 2\.0 4B|Qwen3\.5-(?:4|0\.8)B|B5\.\d[a-b]?|LOGIC-V2|SHA-256)\b",
        "",
        clean,
    )
    return normalize(clean)


def value(number):
    return Decimal(number.rstrip("%").replace(",", ""))


def rounds_to(actual, displayed):
    target = value(displayed)
    if target in (0, 1):
        return actual == target
    return abs(actual - target) <= Decimal("0.5").scaleb(target.as_tuple().exponent)


def exact_probability(wins, losses):
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(Decimal(1), Decimal(2 * tail) / 2**n)


def exact_test(wins, losses, p):
    require(
        rounds_to(exact_probability(wins, losses), p),
        f"Bad exact p for {wins}/{losses}: {p}",
    )


def row(key, line):
    cells = report(key)[line - 1]
    require(cells.startswith("|"), f"Expected table at {key}:{line}")
    return [normalize(s.strip()) for s in cells.strip("|").split("|")]


def tex_rows(source, label):
    table = source.split(r"\label{tab:" + label + "}")[0].rsplit(r"\begin{table}", 1)[1]
    body = table.split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
    for line in body.strip().splitlines():
        if "&" in line:
            line = re.sub(r"\\textbf\{([^}]+)\}", r"\1", line)
            yield [c.strip() for c in measurements(line.rstrip("\\")).split("&")]


def hop_totals(line):
    scores = tuple(map(int, row("R05", line)[1:5]))
    graph = row("R05", line - 27)
    require(sum(scores) == int(graph[5]) and graph[6] == "40", "Dory hop margins")
    return scores


def check_test(cell, counts, reported=None):
    """Check the counts against the right comparator, then recompute the test."""
    pair = PAIR.fullmatch(cell)
    require(pair and counts == f"{pair[1]}/{pair[2]}", f"Expected {counts}, got {cell}")
    w, lost = map(int, counts.split("/"))
    if reported is not None:
        require(rounds_to(value(reported), pair[3]), f"Check {cell} vs {reported}")
    exact_test(w, lost, pair[3])
    return w - lost


def graph_tables(source):
    graph = list(tex_rows(source, "graphs"))
    items = list(tex_rows(source, "items"))
    require(len(items) == 10, "Check item test rows")
    tests = 0
    for n, (cells, key, i) in enumerate(
        zip(
            graph,
            ["R05"] * 5 + ["R06"] * 5 + ["R07"] * 4,
            [*range(239, 244), *range(239, 244), *range(152, 156)],
            strict=True,
        )
    ):
        if key == "R05":
            name, _, _, _, _, total, reach, join, result = row(key, i)
            caps = row(key, i + 12)[2]
            # Every reach group ties. Hop totals therefore suffice for signs
            # against S0, but cannot recover individual joint/S0 overlaps.
            delta = [
                a - b for a, b in zip(hop_totals(i + 27), hop_totals(267), strict=True)
            ]
            grouped = f"{sum(d > 0 for d in delta)}/{sum(d < 0 for d in delta)}"
            comparator = "S0"
            shown = {"Frozen": "Dory"}.get(name, "")
        elif key == "R06":
            name, _, _, total, reach, join, _, result, grouped = row(key, i)
            caps = row(key, 293 + 2 * (i - 239))[2]
            comparator = "Frozen"
            shown = {"Frozen": "Qwen", "S0-421": "Common"}.get(name, "")
        else:
            name, reach, join, _, _, total, _, result, _ = row(key, i)
            caps = row(key, 210 + 2 * (i - 150))[2]
            grouped = row(key, i + 11)[5]
            comparator = "Frozen"
            shown = {152: "Qwen", 153: "Lower S0"}.get(i, "")
        label = (
            name.removesuffix("-3e-6")
            if name.startswith("Joint")
            else name.replace("S0-421-", "S0 ")
        )
        label = (
            label.replace("Joint-", "Joint ")
            .replace("S0-421", "S0")
            .replace("D-421", "D")
        )
        require(
            cells[:6] == [shown, label, reach, join, total, caps],
            f"Check graph row {cells}",
        )
        require(int(reach) + int(join) == int(total), f"Check graph total {name}")
        if label == comparator:
            require(cells[6:] == ["—"] * 3, "Unexpected reference contrast")
        else:
            require(
                len(cells) == 8 and cells[6] == comparator, f"Graph comparator {label}"
            )
            check_test(cells[7], *grouped.split(", "))
            tests += 1
        if name == "Frozen":
            frozen = int(total)
            continue
        # Table 9 has paired Dory and Qwen columns, with the last two
        # Dory rows using a different comparator.
        index, col = (n - 1, 1) if key == "R05" else (n - 6, -2)
        item = items[index]
        require(
            item[0] == ("Frozen" if index in (0, 4) else "") and item[col] == label,
            f"Check graph item label {item}",
        )
        net = check_test(item[col + 1], *result.split(", "))
        require(net == int(total) - frozen, f"Check net change {name}")
        tests += 1
    for n in (0, 1):
        item = items[8 + n]
        require(
            item[:2] == ["Reasoning" if n == 0 else "", f"Joint {421 + n}"],
            "Reasoning label",
        )
        net = check_test(item[2], *row("R05", 269 + n)[-1].split(", "))
        graph_row = row("R05", 242 + n)
        require(net == int(graph_row[5]) - int(graph_row[2]), "Reasoning contrast")
        tests += 1
    return tests


def transfer_subtotals(source):
    """Reconcile the mutually exclusive PTC strata to the main text and tables."""
    graph = list(tex_rows(source, "graphs"))
    rows = list(tex_rows(source, "subtotals"))
    for n, (cells, model) in enumerate(zip(rows, graph, strict=True)):
        require(cells[:2] == model[:2], f"PTC model order {cells}")
        catalog, lookup, flow, held_lookup, held_flow, total = map(int, cells[2:])
        dev = lookup + flow
        held = held_lookup + held_flow
        require(total == catalog + dev + held, f"PTC sum {cells}")
        if n < 5:
            detail = row("R04", (156, 160, 161, 162, 164)[n])
            k4 = [sum(map(int, x.split("→")[1].split("·"))) for x in detail[1:5]]
            require(
                k4 == [held_lookup, held_flow, lookup, flow], f"Dory K4 split {cells}"
            )
            summary = row("R04", (133, 137, 138, 139, 141)[n])
            require(
                [catalog, lookup, flow, held] == list(map(int, summary[1:5])),
                f"Dory strata {cells}",
            )
            require(
                total == int(row("R04", (115, 119, 120, 121, 123)[n])[2]),
                f"Dory K4 total {cells}",
            )
            continue
        # U lists the two shared controls first. Use the official, pre-edit counts.
        u = row("U", (13, 15, 14, 16, 17, 18, 19, 20, 21)[n - 5])
        original = [int(x.split("→")[0]) for x in u[3:]]
        require(
            original
            == [
                total,
                dev,
                catalog + held,
                catalog,
                lookup + held_lookup,
                flow + held_flow,
            ],
            f"Qwen uniform {cells}",
        )
        if n < 10:
            r = row("R06", 198 + n - 5)
            require(
                list(map(int, r[2:8]))
                == original[4:] + [catalog, dev, catalog + held, total],
                f"Qwen common {cells}",
            )
            require(
                held_lookup == 0 and "zero on held-out lookups" in report("R06")[205],
                "Common lookup",
            )
        if n in (5, 7) or n >= 10:
            i = {5: 124, 7: 125}.get(n, 126 + n - 10)
            r = row("R07", i)
            _, pop, usgs, edit, dl, hl, df, hf = row("R07", i + 9)
            require(
                [catalog, lookup, flow, held_lookup, held_flow]
                == [
                    int(pop) + int(usgs) + int(edit),
                    int(dl),
                    int(df),
                    int(hl),
                    int(hf),
                ]
                and list(map(int, r[2:5])) == [dev, catalog + held, total],
                f"Qwen follow-up {cells}",
            )
    section = measurements(
        source.split(r"\section{New instances", 1)[1].split(r"\newpage", 1)[0]
    )
    # A block can contain multiple correct counts in the wrong order. Match
    # each headline breakdown to the corresponding rows of Tables 5 and 10.
    _, overview, dory, qwen = section.split(r"\lead{")

    def integers(block):
        return [int(x) for x in LITERAL.findall(block) if x.isdigit()]

    scores = [int(r[-1]) for r in rows]
    graphs = [int(graph[i][4]) for i in (3, 4, 1)]
    held = [int(r[5]) + int(r[6]) for r in rows[2:5]]
    require(
        integers(overview)[:7] == graphs + [40] + held, "Instance and procedure results"
    )
    prompts, trials, dev, evaluation, catalog, lookups, flows = integers(overview)[7:]
    require(
        trials == dev + evaluation == dev + catalog + lookups + flows
        and lookups + flows == 40
        and f"{prompts} saved responses per endpoint" in report("U")[26],
        "Section 7 denominators",
    )
    dory_numbers = integers(dory)
    require(
        dory_numbers[:5] == [scores[i] for i in (3, 4, 2, 1, 0)]
        and dory_numbers[9:13] == [int(rows[3][6]), flows, int(rows[4][6]), flows]
        and dory_numbers[-2:] == [int(row("R04", i)[1]) for i in (121, 123)],
        "Dory PTC totals",
    )
    store, lookup, flow, _, held_flow, total = map(int, rows[7][2:])
    require(
        integers(qwen)[:8]
        == [total, store, lookup + flow, held_flow, *scores[8:10], *scores[12:14]],
        "Qwen D decomposition and Joint scores",
    )
    abstract = measurements(
        source.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    )
    graph_scores = [int(graph[i][4]) for i in (8, 9, 5, 12, 13)]
    common1, common2, frozen, lower1, lower2 = graph_scores
    require(
        integers(abstract)
        == [
            graphs[0],
            graphs[1],
            80,
            graphs[2],
            40,
            *held,
            common1,
            common2,
            422,
            common2 - frozen,
            frozen,
            lower1,
            lower2,
        ],
        "Check abstract comparisons",
    )


def score_tables(source):
    """Tie small, repeated numbers to their own model, condition and column."""

    def check(label, expected):
        actual = list(tex_rows(source, label))
        require(
            actual == expected, f"Review {label} rows\n{actual}\nexpected\n{expected}"
        )

    parameters = row("R06", 15)
    check(
        "models",
        [
            ["", arch, *counts.split(" / ")]
            for arch, counts in zip(
                ("Looped Gated DeltaProduct", "Single-pass Gated DeltaNet"),
                parameters[1:],
                strict=True,
            )
        ],
    )

    dory = []
    for i in range(3):
        name, *scores = row("R05", 26 + i)
        dory.append(
            [
                name,
                row("R05", 18 + i)[-1],
                *scores[3:5],
                row("R05", 186 + i)[4].split("/")[0],
                row("R05", (177, 180, 183)[i])[4].split("/")[0],
            ]
        )
    check("dory", dory)

    grid = []
    for model, key, start in (("Dory BOS", "R05", 18), ("Qwen EOT", "R06", 65)):
        for i in range(3):
            cells = row(key, start + i)
            grid.append(
                [model if not i else "", cells[0], *[x.split()[0] for x in cells[1:5]]]
            )
    grid.append(["", "", *[row("R07", i)[0] for i in range(40, 44)]])
    grid.append(["Qwen bare", "S0", *[row("R07", i)[1] for i in range(40, 44)]])
    check("grid", grid)

    for line, (train, score, key, start, col, contrast) in zip(
        tex_rows(source, "boundary"),
        (
            ("EOT", "EOT", "R06", 75, 4, 96),
            ("EOT", "Bare", "R06", 347, 1, 349),
            ("Bare", "Bare", "R07", 50, 4, 63),
        ),
        strict=True,
    ):
        expect = [train, score, *[row(key, start + i)[col] for i in range(3)]]
        diff = row(key, contrast)[3 if start == 347 else 1]
        require(
            line[:5] == expect
            and LITERAL.findall(line[-1]) == LITERAL.findall(diff)[:3],
            f"Check boundary scores or contrast {line}",
        )

    drift = []
    for name, rate, old, new in (
        ("S0", "1e-4", 338, None),
        ("S0", "1e-5", None, 98),
        ("S0", "3e-6", None, 99),
        ("D", "---", None, 97),
        ("Joint 421", "1e-4", 340, None),
        ("Joint 421", "3e-6", None, 100),
        ("Joint 422", "1e-4", 341, None),
        ("Joint 422", "3e-6", None, 101),
    ):
        if old:
            a1 = row("R06", old - 72)[3]
            bare = row("R06", old)[4]
            eot = row("R06", old - 62)[6]
        else:
            a1 = row("R07", new + 11)[3]
            _, _, bare, _, eot, _ = row("R07", new)
        drift.append(
            [
                name,
                normalize(rate),
                a1,
                eot.split()[0],
                *bare.replace(", ", ",").split(" ", 1),
            ]
        )
    check("drift", drift)

    tests = graph_tables(source)
    transfer_subtotals(source)

    # The Dory PTC report supplies W/L only. Derive exact p, without
    # pretending to have independently re-executed the individual scripts.
    for cells, name, nll, ptc, task in zip(
        tex_rows(source, "ptc"),
        ("Frozen", "S0", "D", "Joint 421", "Joint 422"),
        (75, 82, 83, 84, 86),
        (115, 119, 120, 121, 123),
        (133, 137, 138, 139, 141),
        strict=True,
    ):
        loss = (
            row("R04", nll)[2]
            if nll != 75
            else re.search(r"\d+\.\d+", report("R04")[74])[0]
        )
        _, k2, k4, _, counts, *_ = row("R04", ptc)
        _, store, _, _, held, _ = row("R04", task)
        require(
            cells[:6] == [name, loss, k2, k4, store, held],
            f"Check masked loss or PTC scores for {name}",
        )
        if name == "Frozen":
            frozen = int(k4)
            continue
        pair = PAIR.fullmatch(cells[-1])
        require(
            pair and counts == f"{pair[1]}/{pair[2]}", f"Check PTC pairs for {name}"
        )
        w, lost = map(int, counts.split("/"))
        require(w - lost == int(k4) - frozen, f"Check PTC net change for {name}")
        exact_test(w, lost, pair[3])
        tests += 1

    spacing = [row("S", i) for i in (9, 11, 12, 16)]
    check(
        "space",
        [
            [label, *[r[i] for r in spacing]]
            for i, label in enumerate(
                (
                    "Joint 421, official",
                    "Joint 421, diagnostic",
                    "Joint 422, official",
                    "D, official",
                ),
                1,
            )
        ],
    )
    return tests


def identities(source):
    keys = (
        ("R05", 399),
        ("R07", 230),
        ("PACK", 568),
        ("R07", 231),
        ("R07", 236),
        ("R03", 273),
        ("R04", 357),
        ("R04", 357),
        ("R05", 397),
        ("R06", 371),
        ("R07", 226),
    )
    pins = PIN.findall(source)
    expected = [
        re.findall(r"\b[a-f0-9]{40,64}\b", report(key)[line - 1]) for key, line in keys
    ]
    for i, (pin, candidates) in enumerate(zip(pins, expected, strict=True)):
        require(
            pin in candidates and len(pin) == (64 if i in (2, 3, 4) else 40),
            f"Check pin {pin}",
        )
    require(
        pins[6:8] == expected[6]
        and pins[8] == expected[8][-2]
        and pins[9] == expected[9][-1]
        and pins[10] == expected[10][-1],
        "Check implementation revisions",
    )
    return len(pins)


def derived(specs, records):
    """Derived quantities absent verbatim from the cited paragraphs."""
    numbers = set()
    if "R07:" in specs and "1e-5" in records and "3e-4" in records:
        state = min((row("R07", i) for i in range(40, 44)), key=lambda r: value(r[1]))[
            0
        ]
        weight = row("R06", 66)[5]
        numbers.add(str(value(weight) / value(state)))
    if "S:" in specs and "51 of 54" in records:
        gains, total = map(
            int, re.search(r"(\d+) of (\d+) failed trials", records).groups()
        )
        numbers.add(f"{100 * gains / total:.1f}%")
    if normalize(report("R05")[18]) in records:
        for i in (18, 19, 20):
            losses = list(map(value, row("R05", i)[1:5]))
            numbers.add(f"{losses[1] - min(losses):.4f}")
    if normalize(report("R04")[83]) in records:
        best = value(row("R04", 84)[2])
        for i in (82, 86):
            numbers.add(str(value(row("R04", i)[2]) - best))
    if normalize(report("R06")[242]) in records:
        numbers.add(str(int(row("R06", 243)[3]) - int(row("R06", 239)[3])))
    if normalize(report("R06")[337]) in records:
        numbers.add(f"{value(row('R06', 338)[4].split()[0]):.1f}")
    if normalize(report("R05")[269]) in records:
        for wins, losses, p in graph_bounds():
            numbers.update((str(wins), str(losses), p))
    return numbers


def graph_bounds():
    """Minimum losses given only totals, then given each hop margin."""
    joint, state = hop_totals(270), hop_totals(267)
    net = sum(joint) - sum(state)
    forced = sum(max(b - a, 0) for a, b in zip(joint, state, strict=True))
    for lost in (0, forced):
        won = net + lost
        yield won, lost, str(exact_probability(won, lost))


def prose_tests(source):
    sections = [measurements(s) for s in source.split(r"\section{")[1:]]

    def probabilities(text):
        return re.findall(rf"\bp=({NUMBER})", text)

    transfer, graphs, appendix = sections[6], sections[7], sections[11]
    # The report describes 422 before 421. The paper orders seeds increasingly.
    grouped = re.findall(r"(\d+)/(\d+) \(p = ([.\d]+)\)", report("R07")[141])[::-1]
    raw = [re.split(r"/|, ", row("R07", i)[7]) for i in (128, 129)]

    def qwen_pairs(part, expected):
        counts = re.findall(r"(\d+)/(\d+) and\s+(\d+)/(\d+)", part)
        require(len(counts) == 1, "Check paired trial counts")
        for w, losses, p, reference in zip(
            counts[0][::2], counts[0][1::2], probabilities(part), expected, strict=True
        ):
            require((w, losses, p) == tuple(reference), f"Check {w}/{losses}, p={p}")
            exact_test(int(w), int(losses), p)

    qwen_pairs(transfer.split("grouping by family")[-1].replace("\n", " "), grouped)
    qwen_pairs(appendix.split(r"\noindent")[-1], raw)
    for p, cells in zip(
        probabilities(graphs), list(tex_rows(source, "graphs"))[3:5], strict=True
    ):
        require(PAIR.fullmatch(cells[-1])[3] == p, "Check Joint vs S0 sign test")
    hops = LITERAL.findall(appendix.split("From ", 1)[0])
    require(
        hops
        == [
            *row("R05", 267)[1:5],
            "421",
            *row("R05", 269)[1:5],
            "422",
            *row("R05", 270)[1:5],
        ],
        "Check hop margins",
    )
    bounds = re.findall(
        rf"(\d+) wins and\s+(\d+) loss(?:es)?\s+\((?:two-sided McNemar )?p=({NUMBER})",
        appendix,
    )
    require(
        [(int(w), int(l), p) for w, l, p in bounds] == list(graph_bounds()),
        "Check McNemar bounds",
    )
    require(
        sum(len(probabilities(s)) for s in sections) == 8, "Check inline test coverage"
    )
    return len(grouped) + len(raw) + len(bounds)


def evidence(source):
    body = source.split(r"\begin{document}", 1)[1]
    groups = re.split(r"(?m)^% evidence: (.+)$", body)
    require(
        len(groups) > 1 and len(groups) // 2 == body.count("% evidence:"),
        "Missing evidence blocks",
    )
    require(
        not LITERAL.search(measurements(groups[0])), "Unannotated opening measurements"
    )
    used = set()
    checked = intervals = 0
    for specs, raw in zip(groups[1::2], groups[2::2], strict=True):
        used.update(s.split(":")[0] for s in specs.split())
        records = normalize("\n".join(excerpt(s) for s in specs.split()))
        for pin in PIN.findall(uncomment(raw)):
            require(pin in records, f"Check {pin} against {specs}")
        block = measurements(raw)
        for pair in INTERVAL.findall(block):
            require(
                pair in INTERVAL.findall(records),
                f"Check signed interval {pair} in {specs}",
            )
            intervals += 1
        available = set(LITERAL.findall(records)) | derived(specs, records)
        # Only the four tests in this table are computed from unsummarized
        # discordance counts. score_tables binds each to its source row.
        if r"\label{tab:ptc}" in raw:
            for wins, losses, p in PAIR.findall(block):
                require(f"{wins}/{losses}" in records, "Missing PTC discordances")
                exact_test(int(wins), int(losses), p)
                available.add(p)
        if r"\begin{abstract}" in raw:
            # The abstract describes the magnitudes of the two reductions.
            for index, column in ((36, 1), (128, 2)):
                delta = row("R05", index)[column].split()[0]
                require(
                    delta.startswith("-") and delta in records and delta[1:] in block,
                    f"Check reduction from R05:{index}",
                )
                available.add(delta[1:])
        for match in LITERAL.finditer(block):
            s = match[0]
            candidates = [
                value(x) for x in available if x.endswith("%") == s.endswith("%")
            ]
            if value(s) not in candidates:
                is_time = block.startswith(r"\,ms", match.end())
                is_p = any(t.start(3) == match.start() for t in PAIR.finditer(block))
                require(
                    ((is_time or is_p) and any(rounds_to(x, s) for x in candidates)),
                    f"Check {s!r} against {specs}",
                )
            checked += 1
    require(used == set(REPORTS) | {"LIT"}, "Review source coverage")
    tests = score_tables(uncomment(body))
    require(
        len(PAIR.findall(measurements(body))) == tests,
        "Unexpected paired table cell",
    )
    tests += prose_tests(uncomment(body))
    pins = identities(uncomment(body))
    print(
        f"Verified {checked} literals in {len(groups) // 2} blocks, {intervals} signed intervals, "
        f"{tests} exact paired tests or bounds, {pins} revisions and digests"
    )


def check_build():
    log = (ROOT / "main.log").read_text(errors="replace")
    blg = (ROOT / "main.blg").read_text(errors="replace")
    require(
        not re.search(
            r"(?im)^!|(?<!/)\bwarning\b|error\s*:|undefined|multiply defined|"
            r"overfull|underfull|missing character|emergency stop",
            log,
        ),
        "Review main.log",
    )
    require(
        "plainnat.bst" in blg
        and "../refs.bib" in blg
        and not re.search(r"(?i)warning|error message|skipping|couldn't open", blg),
        "Review main.blg",
    )
    pdf = (ROOT / "main.pdf").read_bytes()
    require(
        pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF"), "Invalid main.pdf"
    )
    pages = re.search(r"Output written on main\.(?:pdf|xdv) \((\d+) pages", log)
    require(pages, "Missing final TeX page count")
    result = subprocess.run(
        ["pdftotext", "-layout", "main.pdf", "-"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    require(not result.stderr, result.stderr)
    rendered = result.stdout
    require(
        len(rendered.rstrip("\f").split("\f")) == int(pages[1]), "Check PDF page count"
    )
    require(
        "??" not in rendered
        and not re.search(r"\b(TBD|TODO|FIXME|PLACEHOLDER)\b", rendered, re.IGNORECASE)
        and "\ufffd" not in rendered
        and all(
            s in rendered
            for s in (
                "Joint State and Weight Adaptation",
                "References",
                "Provenance and numerical checks",
                "LOGIC-V2",
                "Paired outcomes and transfer subtotals",
                "Retention recovery",
                "Deprecated EOT",
                "Joint 421, diagnostic",
                "Qwen3.5-4B",
            )
        ),
        "Check PDF text and references",
    )
    require(
        all(
            pin in rendered
            for pin in PIN.findall(uncomment((ROOT / "main.tex").read_text()))
        ),
        "Missing provenance digest in the PDF",
    )
    print(f"Checked {pages[1]} PDF pages and clean TeX/BibTeX logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", action="store_true", help="also check pinned Git reports"
    )
    parser.add_argument(
        "--build", action="store_true", help="also check PDF and retained logs"
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="regenerate and compare all vector PDFs offline with uv",
    )
    args = parser.parse_args()
    source = (ROOT / "main.tex").read_text(encoding="utf-8")
    structure(source)
    if args.sources:
        evidence(source)
    if args.figures:
        subprocess.run(
            [
                "uv",
                "run",
                "--offline",
                "--python",
                "3.11",
                "generate_figures.py",
                "--check",
            ],
            cwd=ROOT,
            check=True,
        )
    if args.build:
        check_build()
