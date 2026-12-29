"""Lightweight source and evidence checks for the draft, without third-party packages."""

import argparse
import re
import subprocess
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPRINT = "e7f4f57d10b129287c4bbef90a03fbc09067296b"
CUDA = "581c60272a6fd2ab0c0b2bd32910166bbd751b0d"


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
    # Strip full-line BibTeX comments so annotated section headers parse cleanly.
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
    text = re.sub(r"(?m)(?<!\\)%.*$", "", source)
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
        for group in re.findall(r"\\cite[pt]?\{([^}]+)\}", text)
        for key in group.split(",")
    }
    keys = bibliography()
    missing = cited - keys
    require(not missing, f"Missing BibTeX keys {missing}")
    figures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)
    require(len(figures) == 3 and len(set(figures)) == 3, "Expected three figures")
    for path in figures:
        pdf = (ROOT / path).read_bytes()
        require(
            pdf.startswith(b"%PDF-") and b"/Subtype /Image" not in pdf, f"Check {path}"
        )
    require(
        text.count(r"\todo{RAZER-UPDATE-03.md") == 3 and r"\todo{Phase 2 PTC" in text,
        "Keep the missing study results visible in this draft",
    )
    print(
        f"{len(cited)} citations, {len(labels)} labels, {len(figures)} vector figures"
    )


@cache
def report(name):
    rev = CUDA if name == "RAZER-UPDATE-02" else SPRINT
    return subprocess.check_output(
        ["git", "show", f"{rev}:reports/{name}.md"], cwd=ROOT, encoding="utf-8"
    ).replace("−", "-")


def evidence(source):
    """Check literal measurements within their declared report groups.

    This is a transcription guard. Interpretation, row identity and whether
    a denominator describes questions, attempts or worlds need human review.
    """
    groups = re.split(r"(?m)^% evidence: (.+)$", source)
    require(len(groups) > 1, "Missing evidence annotations")
    total = 0
    digests = []
    intervals = 0
    for names, block in zip(groups[1::2], groups[2::2], strict=True):
        reports = "\n".join(report(name) for name in names.split())
        for value in re.findall(r"\\digest\{([^}]+)\}", block):
            require(
                re.fullmatch("[0-9a-f]{64}", value) and value in reports,
                f"Unknown SHA-256 {value} in {names}",
            )
            digests.append(value)
        # Check lower and upper endpoints together, including their signs.
        plain = block.replace(r"\(", "").replace(r"\)", "")
        for lo, hi in re.findall(r"\[([+-]?\d+\.\d+),\s*([+-]?\d+\.\d+)\]", plain):
            require(f"[{lo}, {hi}]" in reports, f"Check [{lo}, {hi}] against {names}")
            intervals += 1
        # Skip typesetting, identifiers and planned comparisons.
        block = re.sub(
            r"\\(?:begin|end)\{tabular\*?\}.*|\\(?:includegraphics|cmidrule).*",
            "",
            block,
        )
        block = re.sub(r"\\(?:label|ref|cite[pt]?|href)\{[^}]+\}", "", block)
        block = re.sub(
            r"\\todo\{.*?(?:\}\\(?:tabularnewline|\\)|\}\n\n)",
            "",
            block,
            flags=re.DOTALL,
        )
        block = re.sub(r"\\(?:texttt|textsc)\{[^{}]+\}", "", block)
        block = re.sub(
            r"\bQwen3\.5-[49]B|\bPhase 2\b|\bMamba-2\b|\bSprint 04\b", "", block
        )
        # A comma followed by exactly three digits is a thousands separator.
        block = block.replace(r"\%", "%")
        numbers = re.findall(
            r"(?<![A-Za-z0-9_.])(?:[+-]?\d+\.\d+(?:\.\d+)?%?|\d{1,3}(?:,\d{3})+|\d+%?)(?![a-zA-Z0-9])",
            block,
        )
        for number in numbers:
            pattern = r"(?<![\d.])" + re.escape(number) + r"(?!\d|\.\d)"
            require(re.search(pattern, reports), f"Check {number!r} against {names}")
        total += len(numbers)
    require(
        len(digests) == len(set(digests)) and digests, "Missing or duplicated digests"
    )
    print(
        f"Checked {total} numeric literals, {intervals} intervals and {len(digests)} digests by report group"
    )


def check_build():
    log = (ROOT / "main.log").read_text(errors="replace")
    blg = (ROOT / "main.blg").read_text(errors="replace")
    require((ROOT / "main.pdf").read_bytes().startswith(b"%PDF-"), "Missing paper PDF")
    require(
        not re.search(
            r"(?im)^!|undefined|multiply defined|overfull|missing character", log
        ),
        "Review main.log",
    )
    require(not re.search(r"(?i)warning--|error message", blg), "Review main.blg")
    print("PDF and TeX/BibTeX logs checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", action="store_true", help="also check pinned Git reports"
    )
    parser.add_argument("--build", action="store_true", help="also inspect build logs")
    args = parser.parse_args()
    tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    structure(tex)
    if args.sources:
        evidence(tex)
    if args.build:
        check_build()
