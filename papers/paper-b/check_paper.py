"""Check the manuscript, its pinned report excerpts and the local TeX build."""

import argparse
import math
import re
import subprocess
from decimal import Decimal
from functools import cache
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DORY = "c29c46317d596816557f8a3175d34817e06d81cd"
QWEN = "f014fe58941e91ed9a9f40983e79ec1e04def452"
REVIEW = "172c06826ee7c41f6e608ba8d1e2dfd44bf80ee3"
REVIEW_CODE = "797ca91e305fc09c23bcfa1c9ae158701777a738"
REVIEW_SHA = "ca331bc27d0e1a4eba8595e549ad92c2d7e331c33aa62e5d5f3f7e69915f0d32"
REPORTS = {
    "R03": (DORY, "RAZER-UPDATE-03"),
    "R04": (DORY, "RAZER-UPDATE-04"),
    "R05": (DORY, "RAZER-UPDATE-05"),
    "PACK": (DORY, "PTC-PACK"),
    "R06": (QWEN, "RAZER-UPDATE-06"),
    "R07": (QWEN, "RAZER-UPDATE-07"),
    "S": (QWEN, "RAZER-UPDATE-07-SPACING"),
    "U": (QWEN, "RAZER-UPDATE-07-SPACING-UNIFORM"),
    "R08": (REVIEW, "RAZER-UPDATE-08"),
}
FIGURES = {
    "prefill": ("R05",),
    "context": ("R05", "R08"),
    "rates": ("R06", "R07", "R08"),
    "transfer": ("R04", "R05", "R06", "R07", "S", "U", "R08"),
}
FIGURE_SHA = {
    "prefill": "82c98f73e3335458637a8d01071501b40c9786e0e2214dc8945bc0efd20bce20",
    "context": "03ce03286ccce4eaf62714c298bc688d91435c9ae35115f75f21a54cfac88068",
    "rates": "a7af2c10d651a613b0e140deee711151f7206c6a417815c5bbe85e49867670a4",
    "transfer": "393baa159d655238596b7eae07b7c62cc1bbc080a6d7d9b7d737e3d0bbe6c3a7",
}
OUT_OF_SCOPE = re.compile(r"\b(?:A3|HATEOAS)\b", re.IGNORECASE)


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
    require(not OUT_OF_SCOPE.search(text), "Out-of-scope interface results")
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
    for rev, macro in ((DORY, "ctrl"), (QWEN, "peer"), (REVIEW, "review")):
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
        require(
            sha256(pdf).hexdigest() == FIGURE_SHA[Path(path).stem],
            f"Unexpected vector figure contents in {path}",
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
    data = subprocess.check_output(["git", "show", location(key)], cwd=ROOT)
    if key == "R08":
        require(sha256(data).hexdigest() == REVIEW_SHA, "Check review report digest")
        history = subprocess.check_output(
            ["git", "rev-parse", f"{REVIEW}^", f"{REVIEW_CODE}^"], cwd=ROOT, text=True
        )
        require(
            history.splitlines() == [REVIEW_CODE, QWEN],
            "Review and implementation commits",
        )
    return data.decode("utf-8").splitlines()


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
    clean = re.sub(
        r"\\(?:label|ref|cite[pt]?|ctrl|peer|review|href)\{[^}]+\}", "", clean
    )
    clean = re.sub(r"\\(?:begin\{tabular\*?\}|cmidrule|includegraphics).*", "", clean)
    clean = re.sub(r"\\multicolumn\{\d+\}|\\times\s*", " ", clean)
    clean = re.sub(r"\\renewcommand\{\\arraystretch\}\{[\d.]+\}", "", clean)
    clean = re.sub(
        r"\\(?:setlength|addtolength)\{\\\w+\}\{[+-]?[\d.]+[a-z]+\}", "", clean
    )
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


def review_test(cell, reported):
    """Read a review 'W/L (p)' cell and check the two rounded probabilities."""
    source_pair = re.fullmatch(rf"(\d+)/(\d+) \(({NUMBER})\)", reported)
    require(source_pair, f"Missing review test: {reported}")
    exact_test(int(source_pair[1]), int(source_pair[2]), source_pair[3])
    return check_test(cell, f"{source_pair[1]}/{source_pair[2]}")


def graph_tables(source):
    graph = list(tex_rows(source, "graphs"))
    items = list(tex_rows(source, "items"))
    # The review adds a second Dory D and two higher-rate Qwen Joint fits.
    # Only the earlier runs have per-hop margins and per-procedure subtotals.
    require(len(graph) == 17, "Check LOGIC-V2 rows")
    dory = row("R08", 30)
    arm, total, reach, join = dory[:4]
    extra = graph.pop(3)
    caps = sum(int(row("R08", i)[2]) for i in (422, 424))
    require(
        arm == "D422"
        and extra[:7] == ["", "D 422", reach, join, total, str(caps), "S0"]
        and int(total) == int(reach) + int(join),
        f"Check D422 LOGIC-V2 {extra}",
    )
    # The source reports S0 vs D422, the manuscript reports D422 vs S0.
    reversed_test = re.sub(r"^(\d+)/(\d+)", r"\2/\1", row("R08", 47)[4])
    review_test(extra[7], reversed_test)
    for i, cells in enumerate(graph[-2:]):
        r = row("R08", 135 + i)
        group = row("R08", 209 + i * 5)
        require(
            cells[0] == ("1e-5" if i == 0 else "")
            and group[0] == f"{r[0]} vs Frozen"
            and cells[1:7]
            == [f"Joint {421 + i}", *r[6:9], row("R08", 237 + i * 2)[2], "Frozen"]
            and int(r[6]) + int(r[7]) == int(r[8]),
            f"Check Qwen Joint LOGIC-V2 {cells}",
        )
        review_test(cells[-1], group[2])
    # Check the updated seed and rate labels, then restore the historical
    # table names for comparison with the original breakdowns.
    del graph[-2:]
    for idx, current, historical in (
        (2, ["", "D 421"], ["", "D"]),
        (6, ["1e-4", "S0"], ["Common", "S0"]),
        (11, ["", "S0 3e-6"], ["Lower S0", "S0 3e-6"]),
        (12, ["3e-6", "Joint 421"], ["", "Joint 421"]),
    ):
        require(graph[idx][:2] == current, f"Check seed and rate on {current}")
        graph[idx][:2] = historical
    require(len(items) == 10, "Check item test rows")
    tests = 3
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
            # Independently infer grouped signs from the shared reachability
            # ceiling and the original per-hop totals.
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
    return graph, tests


def transfer_subtotals(source, graph):
    """Reconcile the mutually exclusive PTC strata to the main text and tables."""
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
    return rows


def review_tables(source):
    """Reconcile each R08 W/L, p with its row and column, then with margins."""
    dory = {r[0]: r for r in (row("R08", i) for i in range(28, 33))}
    qwen = {r[0]: r for r in (row("R08", i) for i in range(129, 137))}
    diagnostics = {r[0]: r for r in (row("R08", i) for i in range(178, 186))}
    for name, r in dory.items():
        require(
            int(r[1]) == int(r[2]) + int(r[3])
            and int(r[4]) == int(r[5]) + int(r[6]) + int(r[9])
            and int(r[6]) == int(r[7]) + int(r[8]),
            f"Dory subtotals: {name}",
        )
    for name, r in qwen.items():
        diag = diagnostics[name]
        require(
            int(r[8]) == int(r[6]) + int(r[7])
            and r[2] == diag[1]
            and int(diag[8]) == int(diag[1]) + int(diag[6]) - int(diag[7]),
            f"Qwen subtotals: {name}",
        )
    for name in ("J421", "J422"):
        require(diagnostics[name][2:8] == ["0"] * 6, f"Spacing edit on {name}")

    # Source tables use the same ordered contrast list within each backbone.
    # Each column below names (first report line, index within that row).
    def contrasts(label, n, blocks, models=None, margins=None):
        rows = list(tex_rows(source, label))
        require(len(rows) == n * len(blocks), f"Missing rows in {label}")
        tests = 0
        for index, (name, *cells) in enumerate(rows):
            block, offset = divmod(index, n)
            for col, (cell, (start, column)) in enumerate(
                zip(cells, blocks[block], strict=True)
            ):
                ref = row("R08", start + offset)
                require(
                    ref[0] == name,
                    f"Review {label} comparison {name} at {start + offset}",
                )
                net = review_test(cell, ref[column])
                if margins is not None:
                    left, right = name.split(" vs ")
                    i = margins[col]
                    scores = diagnostics if i is None else models
                    i = 8 if i is None else i
                    require(
                        net == int(scores[left][i]) - int(scores[right][i]),
                        f"Check {name} marginal difference in {label}, column {col + 1}",
                    )
                tests += 1
        return tests

    def cols(start, first, last):
        return [(start, i) for i in range(first, last + 1)]

    # All reachability comparisons tie, so the overall graph test is also
    # the join-only test, both on items and on net changes by hop count.
    for i in range(40, 48):
        name, total, reach, join, grouped, by_hop = row("R08", i)
        require(
            reach == "0/0 (1)" and total == join and grouped == by_hop,
            f"Reach and join decomposition for {name}",
        )
    group_starts = (70, 83, 99, 112)
    tests = contrasts(
        "dorygroups", 8, [[(40, 4), *((start, 1) for start in group_starts)]]
    )
    tests += contrasts("subsetgroups", 8, [cols(start, 2, 4) for start in group_starts])
    tests += contrasts("qgroups", 10, [cols(209, 1, 3)])
    tests += contrasts(
        "doryitems", 8, [[(40, 1), *cols(55, 1, 4)]], dory, [1, 4, 6, 9, 10]
    )
    tests += contrasts("qitems", 10, [cols(161, 1, 4)], qwen, [2, 8, 9, None])
    tests += contrasts("qsubitems", 10, [cols(196, 1, 4)], qwen, [4, 5, 6, 7])

    pointer_rows = list(tex_rows(source, "pointers"))
    for cells, i in zip(pointer_rows, range(435, 443), strict=True):
        r = row("R08", i)
        require(
            len(cells) == 9
            and cells[:4] == r[:4]
            and cells[5:7] == r[5:7]
            and LITERAL.findall(cells[8]) == LITERAL.findall(r[10]),
            f"Check pointer scores and signed margin interval for {r[0]}",
        )
        for index in (4, 7):
            require(
                review_test(cells[index], r[index])
                == int(r[index - 1]) - int(r[index - 2]),
                f"Check pointer discordances {r[0]}",
            )
            tests += 1
    # The new four-hop panel adds questions only to the four-hop half of
    # the mixed panel. Its scores and discordances must reconstruct exactly.
    first, extra, combined = pointer_rows[-3:]
    for i in (1, 2, 3, 5, 6):
        require(int(first[i]) + int(extra[i]) == int(combined[i]), "Four-hop totals")
    for i in (4, 7):
        for j in (1, 2):
            a, b, c = (int(PAIR.fullmatch(r[i])[j]) for r in (first, extra, combined))
            require(a + b == c, "Four-hop discordances")

    d = dory["D422"]
    require("84/84 A1" in report("R08")[377], "D422 retention result")
    expected = [["Dory D422", row("R08", 376)[1], d[9], d[5], d[6], d[4], d[1], "84"]]
    for name in ("J421", "J422"):
        r = qwen[name]
        dev = int(r[2]) - int(r[3]) - int(r[4])
        expected.append([f"Qwen {name}", r[1], r[4], str(dev), r[3], r[2], r[8], r[9]])
    require(list(tex_rows(source, "review")) == expected, "Review program subtotals")
    return tests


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

    gate = re.search(
        r"A1 ≥ (\d+) and both mean drifts ≤ (\+[\d.]+)\.", report("R08")[154]
    )
    require(gate, "Missing retention thresholds")
    drift = []
    for name, rate, old, new in (
        ("S0", "1e-4", 338, None),
        ("S0", "1e-5", None, 98),
        ("S0", "3e-6", None, 99),
        ("D", "---", None, 97),
        ("Joint 421", "1e-4", 340, None),
        ("Joint 421", "1e-5", None, 152),
        ("Joint 421", "3e-6", None, 100),
        ("Joint 422", "1e-4", 341, None),
        ("Joint 422", "1e-5", None, 153),
        ("Joint 422", "3e-6", None, 101),
    ):
        if old:
            a1 = row("R06", old - 72)[3]
            bare = row("R06", old)[4]
            eot = row("R06", old - 62)[6]
        elif new in (152, 153):
            key, _, bare, _, eot = row("R08", new)
            r = row("R08", new - 17)
            a1 = r[9]
            clears = int(a1) >= int(gate[1]) and max(
                value(x.split()[0]) for x in (bare, eot)
            ) <= value(gate[2])
            require(
                key == r[0] and clears == (key == "J422"),
                "Check higher-rate Qwen Joint retention gate",
            )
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

    graph, tests = graph_tables(source)
    transfer = transfer_subtotals(source, graph)
    tests += review_tables(source)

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
    expected = [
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
    ]
    for i in range(2):
        r = row("R08", 135 + i)
        require(r[3] == "0", "Higher-rate Qwen held-out results")
        expected.append([f"Joint {421 + i}, 1e-5", r[2], r[4], r[4], r[5]])
    check("space", expected)
    prose_scores(source, graph, transfer)
    return tests


def identities(source):
    """Check printed model, data, checkpoint, report and code pins in order."""

    def pin(key, line, index=0):
        return re.findall(r"\b[a-f0-9]{40,64}\b", report(key)[line - 1])[index]

    expected = [
        pin("R05", 399),
        pin("R07", 230),
        pin("PACK", 568),
        pin("R07", 231),
        pin("R07", 236),
        *(pin("R08", line) for line in (488, 489, 490)),
        pin("R03", 273),
        pin("R04", 357),
        pin("R04", 357, 1),
        pin("R05", 397, -2),
        pin("R06", 371, -1),
        pin("R07", 226, -1),
    ]
    require(
        [expected[i] for i in (0, 1, 4, 8)]
        == [pin("R08", i) for i in (480, 481, 487, 482)]
        and [pin("R08", 476), pin("R08", 476, 1)] == [QWEN, REVIEW_CODE],
        "Check common report revisions",
    )
    pins = PIN.findall(source)
    require(
        pins == [*expected, REVIEW, REVIEW_CODE],
        "Check model, data, implementation and review pins",
    )
    for kind, token in re.findall(r"\\(revision|digest)\{([^}]+)\}", source):
        require(len(token) == (64 if kind == "digest" else 40), f"Check {kind} size")
    return len(pins)


def derived(specs, records):
    """Derived quantities absent verbatim from the cited paragraphs."""
    numbers = set()
    if "R08:" in specs:
        # A review row's D422/J422 suffix identifies the seed in the prose.
        numbers.update(re.findall(r"\b[DJL](42[12])\b", records))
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
    # Dory stores learned state as FP32. A BF16 deployment copy uses two bytes.
    if normalize(report("R03")[181]) in records:
        count = int(value(row("R03", 182)[2]))
        require(count == 11 * 96 * 32 * 64, "Dory state dimensions")
        numbers.add(str(round(2 * count / 1_000_000)))
    if normalize(report("R07")[192]) in records:
        last = int(row("R07", 190)[-1].split()[-1])
        numbers.add(str(round(last, -2)))
    for i in (135, 136):
        if normalize(report("R08")[i - 1]) in records:
            r = row("R08", i)
            numbers.add(str(int(r[2]) - int(r[3]) - int(r[4])))
    if normalize(report("R08")[377]) in records:
        numbers.add(dory_seed_tests()[0][0])
    return numbers


def prose_scores(source, graph, transfer):
    """Catch swapped arms and seeds even if both values occur in one excerpt."""
    prose = re.sub(
        r"\\begin\{(table|figure)\}.*?\\end\{\1\}", "", source, flags=re.DOTALL
    )
    sections = [
        LITERAL.findall(measurements(part)) for part in prose.split(r"\section{")
    ]

    def sequence(section, expected):
        numbers = sections[section]
        require(
            any(
                numbers[i : i + len(expected)] == expected for i in range(len(numbers))
            ),
            f"Check numeric order in section {section}: {expected}",
        )

    dory = [row("R08", i) for i in range(28, 33)]
    qwen = [row("R08", i) for i in range(129, 137)]
    dg = [dory[i][1] for i in (3, 4, 0)]
    qg = [qwen[i][8] for i in (6, 7, 2, 1)]
    qp = [qwen[i][2] for i in (6, 7)]
    # Match Joint runs across rates by their initialization, then bind the
    # two before-and-after comparisons to the order in the abstract.
    low, high = qwen[4:6], qwen[6:8]
    q_before_after = []
    for i, (before, after) in enumerate(zip(low, high, strict=True)):
        seed = str(421 + i)
        require(
            (before[0], after[0]) == ("L" + seed, "J" + seed),
            f"Match Qwen initialization {seed} across state rates",
        )
        q_before_after.extend([before[8], after[8]])
        comparison = row("R08", 162 + 5 * i)
        require(
            comparison[0] == f"J{seed} vs D" and comparison[1].startswith("0/"),
            f"Qwen Joint {seed} PTC successes must be a subset of D's",
        )
    best_qwen = max(int(r[8]) for r in qwen[1:4])
    best_dory = max(int(r[1]) for r in dory[:3])
    require(
        best_qwen == int(qg[2])
        and best_dory == int(dg[2])
        and max(int(r[8]) for r in low) < best_qwen < min(int(r[8]) for r in high)
        and best_dory < min(int(r[1]) for r in dory[3:]),
        "Graph scores relative to the best standalone fit",
    )
    sequence(
        0,
        ["80", *q_before_after, qwen[2][8], *dg, qwen[1][2], "172", "257", "512"],
    )
    frozen, state = row("R06", 265), row("R06", 266)
    choices = [frozen[1], state[1]]
    programs = [frozen[3], state[3]]
    sequence(1, [*programs, *choices, "10.8", "3e-6", "1e-5", "1e-4"])
    sequence(6, ["1e-4", *choices, *programs, "66"])
    first, second = (row("R08", i) for i in (385, 388))
    for counts, scores in zip((first, second), dory[1:3], strict=True):
        require(
            counts[1] == scores[3]
            and int(counts[1]) + int(counts[3]) == 40
            and counts[3] == counts[4]
            and counts[5] == counts[6]
            and counts[7:] == ["40", "40"],
            f"Check join execution and grounding for {scores[0]}",
        )
    require(
        first[3] == first[5] and int(second[3]) - int(second[5]) == 4,
        "Check earlier undefined-name failures",
    )

    sequence(
        3,
        [
            "3e-3",
            row("R08", 353)[4],
            row("R08", 355)[4],
            *LITERAL.findall(row("R08", 360)[1]),
            "1e-3",
        ],
    )
    sequence(
        4,
        [row("R08", i)[4] for i in (271, 270)]
        + [v for i in (280, 291, 281, 305) for v in LITERAL.findall(row("R08", i)[4])],
    )
    sequence(5, ["500", row("R07", 193)[5], "257", "512", row("R07", 192)[5]])
    sequence(
        6,
        [
            "1e-5",
            "422",
            qwen[7][9],
            "421",
            qwen[6][9],
            "84",
            row("R08", 152)[2].split()[0],
        ],
    )
    mixed, four = row("R08", 439), row("R08", 442)
    require(mixed[3] == mixed[6] and mixed[1] == four[1], "D422 pointer panels")
    sequence(
        6,
        [
            row("R08", 440)[1],
            row("R08", 441)[1],
            "422",
            mixed[3],
            mixed[1],
            "422",
            *four[2:4],
            *four[5:7],
        ],
    )
    sequence(6, [v for r in (mixed, four) for v in LITERAL.findall(r[10])])
    sequence(7, ["40", "136", "172", "48", "84", "24", "16"])
    require("136 saved responses per endpoint" in report("U")[26], "PTC denominator")
    sequence(7, [dory[i][4] for i in (3, 4, 1, 2)])
    sequence(
        7,
        [
            dory[1][6],
            dory[2][6],
            "422",
            dory[3][6],
            dory[4][6],
            *[row("R04", i)[1] for i in (121, 123)],
        ],
    )
    store, lookup, flow, _, held_flow, total = transfer[7][2:]
    sequence(
        7,
        [
            total,
            store,
            str(int(lookup) + int(flow)),
            held_flow,
            "1e-5",
            *qp,
            "3e-6",
            transfer[12][-1],
            transfer[13][-1],
        ],
    )
    sequence(8, [*dg, "1e-4", "1e-5", *qg, qwen[0][8]])
    sequence(8, ["40", "421", first[3], "40", "422", second[3], "40", second[5]])
    join_groups = int(row("R08", 38)[5].split("/")[-1])
    sequence(8, ["421", "422", str(exact_probability(join_groups, 0))])
    sequence(
        8,
        [
            graph[8][4],
            graph[9][4],
            "3e-6",
            qwen[4][8],
            qwen[5][8],
            "1e-5",
            "40",
            qwen[6][7],
            qwen[7][7],
        ],
    )
    change = int(qwen[6][2]) - int(qwen[4][2])
    sequence(9, [row("R08", 182)[6], str(change), "421", "4"])
    sequence(10, ["1e-5", "1e-4", "422", qwen[1][2], "172", "257", "512"])


def dory_seed_tests():
    """Obtain the two standalone D422 vs D421 comparisons from prose."""
    audit = re.search(
        r"gained four PTC passes and lost (\d+) \(p = ([.\d]+), template (\d+)/(\d+), p = ([.\d]+)\)",
        report("R08")[377],
    )
    require(audit, "D422 PTC discordances")
    losses, item_p, wins_t, losses_t, template_p = audit.groups()
    require(
        int(row("R08", 30)[4]) - int(row("R08", 29)[4]) == 4 - int(losses),
        "D422 PTC difference",
    )
    return ("4", losses, item_p), (wins_t, losses_t, template_p)


def prose_tests(source):
    """Check the tests reported inline separately from the paired tables."""
    text = measurements(source)
    main, appendix = text.split(r"\appendix")
    # The historical report lists 422 before 421; the paper uses seed order.
    grouped = re.findall(r"(\d+)/(\d+) \(p = ([.\d]+)\)", report("R07")[141])[::-1]
    raw = [re.split(r"/|, ", row("R07", i)[7]) for i in (128, 129)]
    item, template = dory_seed_tests()

    def check_inline(part, batches):
        matches = list(re.finditer(rf"\bp\s*=\s*({NUMBER})", part))
        require(
            len(matches) == sum(map(len, batches)),
            f"Check inline test coverage: {matches}",
        )
        index = 0
        for cases in batches:
            first = matches[index].start()
            pairs = re.findall(r"\b(\d+/\d+)\b", part[max(0, first - 130) : first])
            require(
                pairs[-len(cases) :] == [f"{w}/{lost}" for w, lost, _ in cases],
                f"Check discordant counts before {matches[index].group()}",
            )
            for w, lost, ref in cases:
                p = matches[index][1]
                require(rounds_to(value(ref), p), f"Check inline {w}/{lost}, p={p}")
                exact_test(int(w), int(lost), p)
                index += 1
        return len(matches)

    return check_inline(main, [[template], grouped]) + check_inline(
        appendix, [raw, [item]]
    )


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
            require(
                pin in records or (pin == REVIEW and "R08:" in specs),
                f"Check {pin} against {specs}",
            )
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
        for match in LITERAL.finditer(block):
            s = match[0]
            candidates = [
                value(x) for x in available if x.endswith("%") == s.endswith("%")
            ]
            if value(s) not in candidates:
                is_time = block.startswith(r"\,ms", match.end())
                is_p = block[: match.start()].endswith("p=") or any(
                    t.start(3) == match.start() for t in PAIR.finditer(block)
                )
                require(
                    ((is_time or is_p) and any(rounds_to(x, s) for x in candidates)),
                    f"Check {s!r} against {specs}",
                )
            checked += 1
    require(used == set(REPORTS) | {"LIT"}, "Review source coverage")
    tests = score_tables(uncomment(body))
    require(
        len(PAIR.findall(measurements(body)))
        == tests
        == uncomment(body).count(r"\paired{"),
        "Unexpected paired table cell",
    )
    tests += prose_tests(uncomment(body))
    pins = identities(uncomment(body))
    print(
        f"Verified {checked} literals in {len(groups) // 2} blocks, {intervals} signed intervals, "
        f"{tests} exact paired tests, {pins} revisions and digests"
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
        and not re.search(
            r"(?i)warning|error message|skipping|couldn't open",
            # Classic BibTeX lists built-in function counts, including zero calls.
            re.sub(r"(?m)^warning\$ -- 0$", "", blg),
        ),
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
        and not OUT_OF_SCOPE.search(rendered)
        and not re.search(r"\b(TBD|TODO|FIXME|PLACEHOLDER)\b", rendered, re.IGNORECASE)
        and "\ufffd" not in rendered
        and all(
            s in rendered
            for s in (
                "Joint State and Weight Adaptation",
                "References",
                "Provenance and numerical checks",
                "LOGIC-V2",
                "Bare, separate rates",
                "Matched reset",
                "Shaded fits pass the gate",
                "One-space diagnostic",
                "2.50475",
                "3.05796",
                ".equals()",
                REVIEW,
                REVIEW_CODE,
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
