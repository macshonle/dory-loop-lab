"""Check the manuscript, its pinned report excerpts and the local TeX build."""

import argparse
import math
import re
import subprocess
import sys
from decimal import Decimal
from functools import cache
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REV = "9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952"
PRIMARY = "LIFTED-CAPS-V1"
THINKING = "QWEN-THINKING-A4"
THINK_REV = "81ca9688477a7fbab97fb66e8355d6c5729e1401"
THINK_SHA = "68b8559a9a6adb7573b726065f583f4b99d9844f0b92f23671895d8c79d1fc5b"
BUDGET_SHA = "5fcf700cbe3dcafdd459c676e48d968978e5be8ef291812426d489ab7870e57b"
REPORTS = {
    PRIMARY,
    "PLAN",
    "DEPTH-PTC-AUDIT",
    "EXTERNAL-QWEN35-4B",
    "LOGIC-V2",
    "PTC",
    "PTC-BASELINE",
    "STORE",
    "STORE-CONTROL",
}
SOURCES = REPORTS | {"TRIAL-AUDIT", "QWEN-CARD", THINKING}
PROMPT_SHA = "97f0c9ebcb92a58a8b87ec2176815db1deaf3c57f54f5be485618234ec258d97"
AUDIT_SHA = "d81f5f99791622cba5649fa21c565de0ad269572c383aa01dd0c8f3ee0f9a6fb"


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
    require(
        not re.search(r"\b(?:A3|HATEOAS|S0|PEFT)\b", text, re.IGNORECASE),
        "Paper A covers frozen A1, A2, A4 and A5 only",
    )
    require(
        f"/blob/{THINK_REV}/reports/{THINKING}.md" in text
        and r"\thinkingreport{}" in text,
        "Check the Qwen thinking report link",
    )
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
    require(f"/blob/{REV}/reports/" in text, "Check the report permalink")
    require(
        set(re.findall(r"\\reportlink\{([\w-]+)\}", text)) == REPORTS,
        "Check the source ledger",
    )
    require(
        r"\lstinputlisting" in text
        and "]{prompt.txt}" in text
        and sha256((ROOT / "prompt.txt").read_bytes()).hexdigest() == PROMPT_SHA,
        "Check the exact one-shot prompt",
    )
    figures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)
    require(
        sorted(figures)
        == ["figures/budgets.pdf", "figures/compute.pdf", "figures/depth.pdf"],
        "Check the figure set",
    )
    for path in figures:
        pdf = (ROOT / path).read_bytes()
        require(
            pdf.startswith(b"%PDF-")
            and pdf.rstrip().endswith(b"%%EOF")
            and not re.search(rb"/Subtype\s*/Image\b", pdf),
            f"Check vector PDF {path}",
        )
        require(
            f"{REV}:reports/{PRIMARY}.md".encode() in pdf, f"Check provenance of {path}"
        )
        if path == "figures/budgets.pdf":
            require(
                f"{THINK_REV}:reports/{THINKING}.md".encode() in pdf
                and sha256(pdf).hexdigest() == BUDGET_SHA,
                "Check the verified two-report budget figure",
            )
    print(
        f"{len(cited)} citations, {len(labels)} labels, {len(figures)} vector figures"
    )


@cache
def report(name):
    if name == "TRIAL-AUDIT":
        raw = (ROOT / "trial-audit.md").read_bytes()
        require(
            sha256(raw).hexdigest() == AUDIT_SHA, "Check the archived trial summary"
        )
        return raw.decode().splitlines()
    if name == "QWEN-CARD":
        notes = (ROOT / "README.md").read_text(encoding="utf-8")
        return (
            notes.split("## Model card guidance\n\n")[1].split("\n\n")[0].splitlines()
        )
    if name == THINKING:
        raw = subprocess.check_output(
            ["git", "show", f"{THINK_REV}:reports/{name}.md"], cwd=ROOT
        )
        require(
            sha256(raw).hexdigest() == THINK_SHA, "Check the pinned thinking report"
        )
        return raw.decode("utf-8").splitlines()
    require(name in REPORTS, f"Unexpected report {name}")
    return subprocess.check_output(
        ["git", "show", f"{REV}:reports/{name}.md"], cwd=ROOT, encoding="utf-8"
    ).splitlines()


def excerpt(spec):
    """Resolve a report and one-based, inclusive line ranges at the Git pin."""
    name, ranges = spec.split(":")
    lines = report(name)
    result = []
    for span in ranges.split(","):
        a, _, b = span.partition("-")
        first, last = int(a), int(b or a)
        require(1 <= first <= last <= len(lines), f"Bad range {spec}")
        result.extend(lines[first - 1 : last])
    return "\n".join(result)


# Do not split decimals, thousands, signed exponents, versions or percentages.
NUMBER = r"[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)*|\.\d+)(?:[eE][+-]?\d+)?%?"
LITERAL = re.compile(rf"(?<![\w.])({NUMBER})(?!\w|\.\d)")
INTERVAL = re.compile(rf"\[({NUMBER}),\s*({NUMBER})\]")
PAIR = re.compile(rf"\\paired\{{(\d+)/(\d+)\}}\{{({NUMBER})\}}")
HASH = r"[a-f0-9]{64}"


def report_text(text):
    text = text.replace("−", "-").replace("–", " to ")
    text = re.sub(r"\bP(?=\d)", "", text)  # physical layer numbers
    return re.sub(
        r" × 10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: "e" + m[1].translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")),
        text,
    )


def measurements(text):
    """Remove TeX layout and identifiers, preserving even numbers in captions."""
    text = uncomment(text).replace(r"\%", "%").replace("--", " to ")
    text = text.replace(r"\(", "").replace(r"\)", "")
    text = re.sub(r"\\to(?![a-zA-Z])\s*", " → ", text)
    text = re.sub(r"\\sci\{([\d.]+)\}\{(-?\d+)\}", r"\1e\2", text)
    text = re.sub(
        r"\\(?:label|ref|cite[pt]?|reportlink|revision|digest)\{[^}]+\}", "", text
    )
    text = re.sub(r"\\lstinputlisting\[[^]]*\]\{prompt.txt\}", "", text)
    text = re.sub(r"\\href\{[^}]*\}", "", text)
    text = re.sub(r"\\(?:begin\{tabular\*?\}|cmidrule|includegraphics).*", "", text)
    text = re.sub(
        r"\\multicolumn\{\d+\}|\\renewcommand\{\\arraystretch\}\{[^}]+\}", "", text
    )
    text = re.sub(
        r"\b(?:Dory 2\.0 4B|Qwen3\.5-4B|K4@2|K2-as-K4-tail|SHA-256)\b", "", text
    )
    return text


def value(s):
    return Decimal(s.replace(",", "").rstrip("%"))


def rounds_to(actual, printed):
    target = value(printed)
    if target in (0, 1):
        return actual == target
    return abs(actual - target) <= Decimal("0.5").scaleb(target.as_tuple().exponent)


def exact_p(wins, losses):
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(Decimal(1), Decimal(2 * tail) / (2**n))


def paired_tests(block, records):
    """Check the signed discordances together with the reported and exact p."""
    tests = PAIR.findall(block)
    require(len(tests) == block.count(r"\paired{"), "Malformed paired result")
    for wins, losses, p in tests:
        matches = re.findall(rf"(?<!\d){wins}/{losses}(?:, | \| )({NUMBER})", records)
        require(
            any(rounds_to(value(x), p) for x in matches),
            f"Missing W/L and p: {wins}/{losses}, {p}",
        )
        wins, losses = int(wins), int(losses)
        exact = exact_p(wins, losses)
        require(rounds_to(exact, p), f"Incorrect exact p: {wins}/{losses}, {p}")
    # Check the A4 policy order as well as the marginal totals. Several
    # comparisons share a score or test statistic in the same excerpt.
    for line in block.splitlines():
        scores = re.search(r"(\d+) → (\d+)", line)
        if scores:
            first, second, *_ = (cell.strip() for cell in line.split("&"))
            paired = PAIR.findall(line)
            candidates = []
            for row in records.splitlines():
                cells = [s.strip() for s in row.strip("|").split("|")]
                if cells[:2] == [first, second]:
                    # The archive audit additionally displays the task count.
                    candidates.append(cells[-3:])
            require(
                len(candidates) == 1 and len(paired) == 2,
                f"Check policy pair: {line}",
            )
            totals, *columns = candidates[0]
            require(
                totals == scores[0]
                and int(scores[2]) - int(scores[1])
                == int(paired[0][0]) - int(paired[0][1]),
                f"Check pass totals: {line}",
            )
            for (wins, losses, p), column in zip(paired, columns, strict=True):
                discordances, reported = column.split(", ")
                require(
                    discordances == f"{wins}/{losses}"
                    and rounds_to(value(reported), p),
                    f"Check policy test against {column}: {line}",
                )
    return len(tests)


def score_tables(source):
    """Check common small counts by model and column as well as by literal."""

    def rows(first, last):
        result = {}
        for line in report(PRIMARY)[first - 1 : last]:
            model, *cells = [s.strip() for s in line.strip("|").split("|")]
            result[model] = cells
        return result

    def table(label):
        before = source.split(r"\label{tab:" + label + "}")[0]
        body = before.rsplit(r"\midrule", 1)[1].split(r"\bottomrule")[0]
        scores = {}
        for row in body.strip().splitlines():
            model, *cells = [s.strip() for s in row.rstrip("\\").split("&")]
            scores[model] = [s for s in cells if not s.startswith(r"\paired")]
        return scores

    supplied = rows(222, 226)
    require(
        table("store")
        == {
            key: [s.replace(" ", "") for s in cells[:4]]
            for key, cells in supplied.items()
        },
        "Check supplied and hidden scores",
    )
    outcomes = rows(279, 285)
    require(
        table("outcomes")
        == {key: cells[:6] + [cells[6].split()[0]] for key, cells in outcomes.items()},
        "Check one-shot outcomes",
    )
    graphs, split = rows(125, 131), rows(137, 143)
    expected = {}
    for model in supplied:
        direct, written, _, _, both = graphs[model][:5]
        joins, caps = split[model][2].split(" / ")
        expected[model] = [
            direct,
            written,
            joins,
            caps,
            both,
            split[model][3].split()[0],
        ]
    require(table("graphs") == expected, "Check graph scores or caps")

    schedules = rows(66, 71)
    require(
        table("schedule")
        == {
            name: [v.replace("—", "---") for v in visits]
            for name, visits in schedules.items()
        },
        "Check cycle, budget and exit conditions",
    )


def markdown_rows(name, first, last):
    for line in report(name)[first - 1 : last]:
        require(line.startswith("|"), f"Expected {name} table at {line}")
        yield [part.strip().strip("*") for part in line.strip("|").split("|")]


def tex_table(source, label):
    before = source.split(r"\label{tab:" + label + "}")[0]
    header, rows = before.rsplit(r"\begin{table}", 1)[1].split(r"\midrule", 1)
    cells = [
        [part.strip() for part in line.rstrip("\\").split("&")]
        for line in rows.split(r"\bottomrule")[0].strip().splitlines()
    ]
    return header, cells


def thinking_curve(source):
    """Check every cutoff, including absent Mac data, and reconcile the strata."""
    mac = {}
    for model, budget, *scores in markdown_rows(PRIMARY, 367, 375):
        mac[model, int(budget)] = tuple(int(cell.split("/")[0]) for cell in scores)
    header, table = tex_table(source, "thinking")
    require(
        "New tokens & Qwen & Dory K4 & General & Precise coding" in header,
        "Check the thinking column order",
    )
    curve = {}
    limits = (2048, 4096, 8192, 16384, 32768)
    for budget, row, tex in zip(
        limits, markdown_rows(THINKING, 44, 48), table, strict=True
    ):
        limit, general, coding, greedy, k4 = row
        expected = [limit, greedy, k4, general, coding]
        require(
            limit == f"{budget:,}"
            and tex == [cell.replace("—", "---") for cell in expected],
            f"Check pass/cap/closure cells at {budget}",
        )
        for name, cell in zip(
            ("Qwen", "K4", "General", "Precise coding"), expected[1:], strict=True
        ):
            if name in ("K4", "Qwen") and budget > 8192:
                require(cell == "—", "Mac runs stop at 8,192")
                continue
            counts = tuple(map(int, cell.split(" / ")))
            if name in ("K4", "Qwen"):
                require(
                    counts == mac[name, budget],
                    f"Mac disagreement for {name} at {budget}",
                )
            passed, capped, closed = counts
            require(
                0 <= passed <= closed <= 40 and 0 <= capped <= 40 - passed,
                f"Bad cell {cell}",
            )
            curve[name, budget] = counts
    require(
        max(limits) == 4 * max(b for model, b in curve if model == "K4"),
        "Check token ratio",
    )

    # Reconcile the four disjoint strata and both seven-way failure ledgers.
    for col, (preset, start) in enumerate((("General", 13), ("Precise coding", 18)), 1):
        *parts, total = markdown_rows(THINKING, start, start + 4)
        require(
            [r[1] for r in parts]
            == ["Store /10", "Counterfactual /10", "Workflow /10", "Logic joins /10"]
            and all(r[0] == preset for r in [*parts, total]),
            "Check A4 strata",
        )
        for i in range(2, 8):
            require(
                sum(value(r[i]) for r in parts) == value(total[i]),
                f"{preset} subtotal column {i}",
            )
        counts = tuple(map(int, total[2:5]))
        require(
            curve[preset, 32768] == curve[preset, 16384] == counts
            and tuple(map(int, parts[-1][2:4])) == counts[:2],
            f"Check {preset} plateau, join passes and caps",
        )
        outcomes = [int(r[col]) for r in markdown_rows(THINKING, 28, 34)]
        require(
            sum(outcomes) == 40 and tuple(outcomes[:2]) == counts[:2],
            f"Check outcomes for {preset}",
        )

    return curve, mac


def claim_numbers(body, key, expected):
    """Check a marked paragraph without coupling verification to its prose or heading."""
    paragraphs = re.findall(
        rf"(?ms)^% claim: {re.escape(key)}\n(.*?)(?=\n\n|^% |^\\end|\Z)", body
    )
    require(len(paragraphs) == 1, f"Expected one claim: {key}")
    actual = [value(v) for v in LITERAL.findall(measurements(paragraphs[0]))]
    require(actual == expected, f"Check {key} numbers {actual} against {expected}")


def join_results(body):
    """Bound the overlap from margins and separate normal returns from passes."""
    split = {r[0]: r for r in markdown_rows(PRIMARY, 137, 143)}
    normal = {r[0]: int(r[2]) for r in markdown_rows("TRIAL-AUDIT", 33, 39)}
    tail = "K2-as-K4-tail"
    models = ("K2", "K4", tail)
    n = 40
    # Each correct reachability program necessarily returned normally.
    require(
        f"Each family has {n} graphs" in report(PRIMARY)[132]
        and all(split[m][2] == f"{n} / 0" for m in models),
        "Cannot infer normal join returns without perfect reachability",
    )
    k2, k4 = (int(split[m][3].split()[0]) for m in models[:2])
    before, after, shortcut = (int(split[m][4].split()[0]) for m in models)
    require(before == shortcut == 0, "Check K2 and Tail join baselines")
    min_overlap = max(0, after - (n - k2))
    claim_numbers(
        body, "joins", [n, n, k2, n, before, n, k4, n, after, n, after, min_overlap]
    )
    claim_numbers(
        body,
        "returns",
        [n, normal[tail], normal[tail] - n, normal["K4"] - n, normal["K4"], after],
    )
    trace = report("TRIAL-AUDIT")[43]
    require(
        f"on {after - 1} items" in trace and "Another 1 failed parsing" in trace,
        "Check K2 argument errors among K4 join gains",
    )
    p = exact_p(after, 0).quantize(Decimal("0.000001"))
    claim_numbers(body, "arguments", [after - 1, after, after, after, p])
    claim_numbers(body, "abstract-joins", [k2, n, k4, after, after - 1, after])
    return {
        "joins": {str(min_overlap)},
        "returns": {str(normal[m] - n) for m in (tail, "K4")},
    }


def thinking_results(body):
    """Bind the item tests and repeated summary counts to their policies."""
    source = uncomment(body)
    curve, mac = thinking_curve(source)
    scores = {}
    for block in (markdown_rows(PRIMARY, 403, 417), markdown_rows(PRIMARY, 466, 525)):
        for stratum, model, policy, correct, *_ in block:
            scores[stratum, model, policy] = int(correct.split("/")[0])

    def passes(model, policy):
        parts = [
            scores[k, model, policy]
            for k in ("Store", "Counterfactual", "Workflow", "Logic")
        ]
        total = scores["All", model, policy]
        require(sum(parts) == total, f"Check {model} {policy} strata")
        return total

    for model in ("Qwen", "K4", "K2"):
        require(
            passes(model, "thinking") == mac[model, 8192][0], f"Mac total for {model}"
        )
    for policy in ("greedy", "pass@4"):
        require(
            passes("Qwen", policy) == scores["Logic", "Qwen", policy],
            "Check non-thinking Qwen joins",
        )

    # paired_tests recomputes p. Here also bind each W/L to its preset, cutoff
    # and baseline. Both Mac references always use the 8,192-token result.
    header, comparisons = tex_table(source, "thinkingpairs")
    require(
        header.index("Qwen greedy") < header.index("Dory K4"), "Reversed comparators"
    )
    for row, tex in zip(markdown_rows(THINKING, 60, 63), comparisons, strict=True):
        require(row[:2] == tex[:2] and len(tex) == 4, f"Check paired row {row[:2]}")
        name, limit = row[:2]
        for i, baseline in enumerate(("Qwen", "K4")):
            pair = PAIR.fullmatch(tex[i + 2])
            require(
                pair
                and f"{pair[1]}/{pair[2]}" == row[2 + 2 * i]
                and value(pair[3]) == value(row[3 + 2 * i]),
                f"Check {name} at {limit} vs {baseline}",
            )
            net = curve[name, int(value(limit))][0] - mac[baseline, 8192][0]
            require(
                int(pair[1]) - int(pair[2]) == net,
                f"Check {name} signed wins vs {baseline}",
            )

    # Repeated numbers in prose can be individually legal yet reversed.
    g8 = curve["General", 8192][0]
    c8 = curve["Precise coding", 8192][0]
    g32, c32 = (curve[k, 32768][0] for k in ("General", "Precise coding"))
    greedy, k4 = (mac[k, 8192][0] for k in ("Qwen", "K4"))
    q4, d4 = passes("Qwen", "pass@4"), passes("K4", "pass@4")
    claim_numbers(body, "abstract", [g32, 40, 16384, 32768])
    claim_numbers(body, "backend", [greedy, 40, 8192, g8, c8, 4090])
    claim_numbers(
        body,
        "conclusion",
        [greedy, 40, 8192, g32, 40, c32, 40, 16384, 32768, 4, d4, k4, q4, g32],
    )
    qgreedy = passes("Qwen", "greedy")
    claim_numbers(
        body, "direct", [qgreedy, 40, q4, 40, 4, g32, 40, qgreedy, 10, q4, 10]
    )
    # The paragraph gives the higher-scoring policy first within each family.
    strata = []
    for family, first, second in (
        ("Store", "pass@4", "thinking"),
        ("Counterfactual", "pass@4", "thinking"),
        ("Logic", "thinking", "pass@4"),
    ):
        higher = scores[family, "K4", first]
        lower = scores[family, "K4", second]
        require(higher > lower, f"Check K4 policy ordering for {family}")
        strata.extend([higher, 10, lower, 10])
    require(
        all(scores["Workflow", "K4", p] == 0 for p in ("pass@4", "thinking")),
        "Check K4 workflow comparison",
    )
    claim_numbers(body, "strata", strata)
    preset_values = re.search(
        r"top-p ([\d.]+), top-k (\d+), .*?temperature ([\d.]+) and presence penalty (\d\.\d).*?temperature ([\d.]+) and presence penalty (\d+)",
        report(THINKING)[79],
    )
    require(preset_values and "seed 421" in report(THINKING)[83], "Check preset source")
    claim_numbers(body, "presets", [*map(value, preset_values.groups()), 421])
    general_pair = next(markdown_rows(THINKING, 62, 62))
    require(
        "gained five and lost one" in report(THINKING)[64] and g32 - c32 == 5 - 1,
        "Check general vs precise coding discordances",
    )
    claim_numbers(
        body,
        "thinking-pairs",
        [k4, 40, g32, 40, value(general_pair[5]), 32768, 5, 1, exact_p(5, 1)],
    )
    claim_numbers(body, "plateau", [40, 16384, g32, 10, c32, 10, 32768, 16384, 30])
    tokens = [value(r[6]) for r in markdown_rows(THINKING, 13, 22) if r[1] == "All /40"]
    require(
        tokens[0] == tokens[1] == value(next(markdown_rows(PRIMARY, 414, 414))[6]),
        "Thinking prompt tokens",
    )
    claim_numbers(body, "pairing", [tokens[0], k4])
    other = k4 - scores["Logic", "K4", "thinking"]
    claim_numbers(
        body,
        "greedy",
        [
            mac["K2", 4096][0],
            mac["K4", 4096][0],
            4096,
            mac["K4", 4096][2],
            40,
            40,
            8192,
            mac["Qwen", 8192][2],
            40,
            k4,
            30,
            other,
            greedy,
            other,
            greedy,
            exact_p(other, greedy),
        ],
    )
    return 2


def identities(source):
    """Bind each printed identifier to its own report and artifact."""
    hashes = re.findall(r"\\digest\{([^}]+)\}", source)
    revisions = re.findall(r"\\revision\{([^}]+)\}", source)
    require(
        len(revisions) == 3 and len(hashes) == 6 and revisions[-1] == THINK_REV,
        "Check the Qwen report commit or provenance table",
    )
    for pin, (name, line) in zip(
        hashes + revisions[:-1],
        (
            (PRIMARY, 91),
            (PRIMARY, 93),
            (PRIMARY, 89),
            (THINKING, 114),
            (THINKING, 118),
            (THINKING, 119),
            (PRIMARY, 90),
            (PRIMARY, 92),
        ),
        strict=True,
    ):
        size = 64 if pin in hashes else 40
        require(
            re.fullmatch(rf"[a-f0-9]{{{size}}}", pin) and pin in report(name)[line - 1],
            f"Check identifier at {name}:{line}",
        )
    require(
        hashes[1] in report(THINKING)[111] and revisions[1] in report(THINKING)[82],
        "Qwen model or tokenizer mismatch",
    )
    return len(hashes)


def evidence(source):
    """Transcription guard, not an inference run or a regrade of private trials."""
    body = source.split(r"\begin{document}", 1)[1]
    groups = re.split(r"(?m)^% evidence: (.+)$", body)
    require(len(groups) > 1, "Missing evidence annotations")
    require(
        not LITERAL.search(measurements(groups[0])),
        "Measurements before first annotation",
    )
    require(
        len(groups) // 2 == body.count("% evidence:"), "Malformed evidence annotation"
    )
    derived = join_results(body)
    tests = 1  # K2 vs K4 on joins, recomputed in join_results.
    checked = intervals = 0
    used = set()
    for specs, raw in zip(groups[1::2], groups[2::2], strict=True):
        used.update(spec.split(":")[0] for spec in specs.split())
        records = report_text("\n".join(excerpt(spec) for spec in specs.split()))
        for pin in re.findall(r"\\(?:digest|revision)\{([^}]+)\}", uncomment(raw)):
            require(
                pin in records or (pin == THINK_REV and f"{THINKING}:" in specs),
                f"Check {pin} against {specs}",
            )
        block = measurements(raw)
        for pair in INTERVAL.findall(block):
            require(
                pair in INTERVAL.findall(records),
                f"Check signed interval {pair} in {specs}",
            )
            intervals += 1
        tests += paired_tests(block, records)
        available = set(LITERAL.findall(records))
        for key, counts in derived.items():
            if f"% claim: {key}\n" in raw:
                available.update(counts)
        # Accept conventional leading zeros and thousands separators. Rounding
        # is limited to reported probabilities and elapsed seconds.
        normalized = {s.replace(",", "").lstrip("+") for s in available}
        for match in LITERAL.finditer(block):
            s = match[0]
            unit = s.endswith("%")
            if s.replace(",", "") not in normalized:
                is_time = block.startswith(r"\,s", match.end())
                is_p = block[: match.start()].endswith("p=") or any(
                    t.start(3) == match.start() for t in PAIR.finditer(block)
                )
                candidates = [
                    value(x)
                    for x in available
                    if x.count(".") <= 1 and x.endswith("%") == unit
                ]
                require(
                    s.count(".") <= 1
                    and any(
                        value(s) == x or ((is_p or is_time) and rounds_to(x, s))
                        for x in candidates
                    ),
                    f"Check {s!r} against {specs}",
                )
            checked += 1
    require(used == SOURCES, f"Missing sources {SOURCES - used}")
    score_tables(uncomment(body))
    tests += thinking_results(body)
    hashes = identities(uncomment(body))
    print(
        f"Verified {checked} literals in {len(groups) // 2} blocks, {tests} exact paired tests, "
        f"{intervals} intervals, {hashes} SHA-256 digests, two model revisions and report {THINK_REV[:7]}"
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
        and not re.search(
            r"\b(?:A3|HATEOAS|S0|PEFT|TBD|TODO|FIXME)\b", rendered, re.IGNORECASE
        )
        and "\ufffd" not in rendered
        and all(
            s in rendered
            for s in (
                "Auditing Programmatic Tool Calls",
                "References",
                "Provenance and replay",
                "A complete one-shot prompt",
                "Finch 17741",
                "K2-as-K4-tail",
                "Precise coding",
                "32,768",
                "0.03906",
                THINK_REV,
            )
        ),
        "Check PDF text and references",
    )
    require(
        all(
            pin in rendered for pin in re.findall(HASH, (ROOT / "main.tex").read_text())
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
        "--archive",
        type=Path,
        help="recompute the aggregate audit from local lifted-cap journals",
    )
    args = parser.parse_args()
    tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    structure(tex)
    if args.sources:
        evidence(tex)
    if args.build:
        check_build()
    if args.archive:
        result = subprocess.check_output(
            [sys.executable, "-B", str(ROOT / "audit_trials.py"), str(args.archive)]
        )
        require(
            result == (ROOT / "trial-audit.md").read_bytes(),
            "Archived measurements differ from trial-audit.md",
        )
        print("Both replay receipts for all 17 jobs and the aggregate CPU audit match")
