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
REPORTS = {
    PRIMARY,
    "DEPTH-PTC-AUDIT",
    "EXTERNAL-QWEN35-4B",
    "LOGIC-V2",
    "PTC",
    "PTC-BASELINE",
    "STORE",
    "STORE-CONTROL",
}
SOURCES = REPORTS | {"TRIAL-AUDIT", "QWEN-CARD"}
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


def paired_tests(block, records):
    """Check the signed discordances together with the reported and exact p."""
    tests = PAIR.findall(block)
    require(len(tests) == block.count(r"\paired{"), "Malformed paired result")
    for wins, losses, p in tests:
        matches = re.findall(rf"(?<!\d){wins}/{losses}, ({NUMBER})", records)
        require(
            any(rounds_to(value(x), p) for x in matches),
            f"Missing W/L and p: {wins}/{losses}, {p}",
        )
        wins, losses = int(wins), int(losses)
        n = wins + losses
        tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
        exact = min(Decimal(1), Decimal(2 * tail) / (2**n))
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


def identities(source):
    """Bind model revisions, tokenizer identifiers and seal to the pinned ledger."""
    hashes = re.findall(r"\\digest\{([^}]+)\}", source)
    revisions = re.findall(r"\\revision\{([^}]+)\}", source)
    require(len(hashes) == 3 and len(revisions) == 2, "Missing provenance entries")
    for label, pin in zip(
        (
            "Dory tokenizer",
            "Qwen tokenizer",
            "pre-inference seal",
            "Dory BF16",
            "Qwen BF16",
        ),
        hashes + revisions,
        strict=True,
    ):
        size = 64 if pin in hashes else 40
        require(
            re.fullmatch(rf"[a-f0-9]{{{size}}}", pin)
            and any(label in row and pin in row for row in report(PRIMARY)),
            f"Check {label} pin",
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
    checked = tests = intervals = 0
    used = set()
    for specs, raw in zip(groups[1::2], groups[2::2], strict=True):
        used.update(spec.split(":")[0] for spec in specs.split())
        records = report_text("\n".join(excerpt(spec) for spec in specs.split()))
        for pin in re.findall(r"\\(?:digest|revision)\{([^}]+)\}", uncomment(raw)):
            require(pin in records, f"Check {pin} against {specs}")
        block = measurements(raw)
        for pair in INTERVAL.findall(block):
            require(
                pair in INTERVAL.findall(records),
                f"Check signed interval {pair} in {specs}",
            )
            intervals += 1
        tests += paired_tests(block, records)
        available = set(LITERAL.findall(records))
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
    hashes = identities(uncomment(body))
    print(
        f"Verified {checked} literals in {len(groups) // 2} blocks, {tests} exact paired tests, "
        f"{intervals} intervals, {hashes} SHA-256 digests and two model revisions"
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
                "Auditing Programmatic Tool Calls",
                "References",
                "Provenance and replay",
                "A complete one-shot prompt",
                "Finch 17741",
                "K2-as-K4-tail",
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
