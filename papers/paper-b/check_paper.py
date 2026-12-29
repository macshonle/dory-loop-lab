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
    "transfer": ("R04", "R05", "R07", "S", "U"),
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
    clean = re.sub(r"\\(?:label|ref|cite[pt]?|ctrl|peer)\{[^}]+\}", "", clean)
    clean = re.sub(r"\\(?:begin\{tabular\*?\}|cmidrule|includegraphics).*", "", clean)
    clean = re.sub(r"\\multicolumn\{\d+\}|\\times\s*", " ", clean)
    clean = re.sub(
        r"\b(?:Dory 2\.0 4B|Qwen3\.5-4B|B5\.\d[a-b]?|LOGIC-V2|SHA-256)\b", "", clean
    )
    return normalize(clean)


def value(number):
    return Decimal(number.rstrip("%").replace(",", ""))


def rounds_to(actual, displayed):
    target = value(displayed)
    if target in (0, 1):
        return actual == target
    return abs(actual - target) <= Decimal("0.5").scaleb(target.as_tuple().exponent)


def exact_test(wins, losses, p):
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    require(
        rounds_to(min(Decimal(1), Decimal(2 * tail) / 2**n), p),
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

    graph = list(tex_rows(source, "graphs"))
    tests = 0
    for cells, i in zip(
        graph, [239, 240, 241, 242, 243, 150, 152, 153, 151, 154, 155], strict=True
    ):
        if i >= 239:
            name, _, _, _, _, total, reach, join, result = row("R05", i)
            caps = row("R05", i + 12)[2]
            model = "Dory"
        else:
            name, reach, join, _, _, total, _, result, _ = row("R07", i)
            caps = row("R07", 210 + 2 * (i - 150))[2]
            model = "Qwen"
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
            cells[:6]
            == [model if name == "Frozen" else "", label, reach, join, total, caps],
            f"Check {model} graph row {cells}",
        )
        require(int(reach) + int(join) == int(total), f"Check graph totals {name}")
        if name == "Frozen":
            frozen = int(total)
            continue
        pair = PAIR.fullmatch(cells[-1])
        require(pair, f"Missing paired test {name}")
        wins, losses, p = pair.groups()
        counts, reported = result.split(", ")
        require(
            counts == f"{wins}/{losses}"
            and rounds_to(value(reported), p)
            and int(wins) - int(losses) == int(total) - frozen,
            f"Check {model} {name} vs frozen",
        )
        exact_test(int(wins), int(losses), p)
        tests += 1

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
    return numbers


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
    require(used == set(REPORTS), "Review source coverage")
    tests = score_tables(uncomment(body))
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
        and "\ufffd" not in rendered
        and all(
            s in rendered
            for s in (
                "Joint State and Weight Adaptation",
                "References",
                "Provenance and numerical checks",
                "LOGIC-V2",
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
    args = parser.parse_args()
    source = (ROOT / "main.tex").read_text(encoding="utf-8")
    structure(source)
    if args.sources:
        evidence(source)
    if args.build:
        check_build()
