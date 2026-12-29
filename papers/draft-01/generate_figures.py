# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab==4.4.10"]
# ///
"""Run `uv run --python 3.11 paper/generate_figures.py` in a clone with Sprint 04 history."""

import re
import subprocess
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

REV = "e7f4f57d10b129287c4bbef90a03fbc09067296b"
HERE = Path(__file__).resolve().parent
WIDTH = 6.45 * inch
INK, MUTED, GRID = "#182F43", "#43576A", "#D4DEE5"
BLUE, ORANGE, TEAL = "#125F8D", "#B54815", "#006B63"


def table(report, header):
    """Select one committed Markdown table by exact column names."""
    text = subprocess.check_output(
        ["git", "show", f"{REV}:reports/{report}.md"], cwd=HERE, encoding="utf8"
    )
    lines = text.splitlines()
    start = lines.index("| " + " | ".join(header) + " |")
    result = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [s.strip() for s in line.strip("|").split("|")]
        if len(cells) != len(header) or cells[0] in result:
            raise ValueError(f"Malformed row in {report}")
        result[cells[0]] = dict(zip(header, cells, strict=True))
    return result


class Figure(Canvas):
    def __init__(self, name, height, title):
        super().__init__(
            str(HERE / "figures" / f"{name}.pdf"),
            pagesize=(WIDTH, height * inch),
            invariant=1,
            pageCompression=1,
            initialFontName="Vera",
        )
        self.setTitle(title)
        self.setAuthor("")
        self.setCreator("paper/generate_figures.py")
        self.setSubject("Dory Loop Lab reports, commit " + REV)

    def label(self, x, y, text, size=8.5, color=INK, align="center", bold=False):
        self.setFillColor(HexColor(color))
        self.setFont("VeraBd" if bold else "Vera", size)
        draw = {
            "left": self.drawString,
            "right": self.drawRightString,
            "center": self.drawCentredString,
        }
        draw[align](x, y - size * 0.35, str(text))

    def rule(self, x1, y1, x2, y2, color=GRID, width=0.55, dash=()):
        self.setStrokeColor(HexColor(color))
        self.setLineWidth(width)
        self.setDash(dash)
        self.line(x1, y1, x2, y2)

    def box(self, x, y, w, h, color):
        self.setFillColor(HexColor(color))
        self.rect(x, y, w, h, stroke=0, fill=1)

    def scale(self, left, base, top, maximum, fmt):
        for i in range(6):
            y = base + i * (top - base) / 5
            self.rule(left, y, WIDTH - 3, y, GRID if i else MUTED)
            self.label(left - 7, y, fmt(maximum * i / 5), 8, MUTED, "right")
        return lambda value: base + value * (top - base) / maximum


def gain(cell):
    # The report gives arm minus D-bos. Negate the paired differences and
    # swap the interval endpoints instead of subtracting rounded arm means.
    mean, lower, upper = map(
        float, re.fullmatch(r"(-\d+\.\d+) \[(-\d+\.\d+), (-\d+\.\d+)\]", cell).groups()
    )
    if not lower <= mean <= upper:
        raise ValueError("Inconsistent NLL contrast")
    return -mean, -upper, -lower


def decay():
    bands = ["5–64", "65–128", "129–256", "257–512"]
    data = table("S0-DECAY", ["Arm or difference", *bands])
    c = Figure("decay", 2.43, "Paired NLL reductions by target position")
    c.label(2, 167, "NLL gain over D-bos (nats per prediction)", 9, align="left")
    c.label(WIDTH - 3, 167, "Paired 95% intervals", 8.5, MUTED, "right")
    y = c.scale(61, 54, 151, 0.10, lambda n: f"{n:.2f}")
    xs = [111 + i * 100 for i in range(4)]
    c.label(2, 41, "Position", 8.5, MUTED, "left")
    for x, band in zip(xs, bands, strict=True):
        c.label(x, 41, band.replace("–", "-"), 8.5, MUTED)
    c.rule(2, 32, WIDTH - 3, 32)
    for i, (label, color, dash) in enumerate(
        [("S0", BLUE, ()), ("S0-bos", ORANGE, (4, 2))]
    ):
        row = data[label.lower() + " − D-bos"]
        baseline = 21 - i * 14

        def mark(x, center, i=i, color=color):
            if i:
                c.box(x - 2.65, center - 2.65, 5.3, 5.3, color)
            else:
                c.setFillColor(HexColor(color))
                c.circle(x, center, 2.8, stroke=0, fill=1)

        c.rule(2, baseline, 22, baseline, color, 1.2, dash)
        mark(12, baseline)
        c.label(27, baseline, label, 8.6, color, "left", True)
        prior = None
        for center, band in zip(xs, bands, strict=True):
            mean, low, high = gain(row[band])
            c.label(center, baseline, f"{mean:.5f}", 8.8, color)
            x = center + (-5 if not i else 5)
            if prior:
                c.rule(*prior, x, y(mean), color, 1.2, dash)
            c.rule(x, y(low), x, y(high), color, 1)
            for bound in (low, high):
                c.rule(x - 3.3, y(bound), x + 3.3, y(bound), color, 1)
            mark(x, y(mean))
            prior = x, y(mean)
    c.save()


def failures():
    labels = [
        "Extract / syntax",
        "Runtime / budget",
        "Schema / grounding",
        "State / minefield",
        "Wrong value",
        "Pass",
    ]
    data = table("PTC-BASELINE", ["Attempts", "N", *labels])
    colors = ["#CFDBE6", "#536F86", "#EDB854", "#A2462C", "#D6C7DD", TEAL]
    totals = data["All"]
    rows = [data[f"K{k} · {shot}-shot"] for shot in (0, 1) for k in (2, 4)]
    for field in ["N", *labels]:
        if sum(int(row[field]) for row in rows) != int(totals[field]):
            raise ValueError("Unexpected PTC counts")
    n = int(rows[0]["N"])
    c = Figure("failures", 2.40, "Primary outcomes by example count and loop budget")
    left, right = 89, WIDTH - 11
    unit = (right - left) / n
    c.label(2, 164, "Attempts", 9, align="left")
    for count in (0, 40, 80, 120, 160, n):
        x = left + unit * count
        c.rule(x, 50, x, 155)
        c.label(x, 164, count, 8, MUTED)
    for k, y in enumerate((141, 118, 86, 63)):
        if k % 2 == 0:
            c.label(2, y - 11.5, f"{k // 2}-shot", 8.7, align="left", bold=True)
        c.label(52, y, f"K = {2 if k % 2 == 0 else 4}", 8.5, MUTED)
        counts = [int(rows[k][field]) for field in labels]
        if sum(counts) != n or int(rows[k]["N"]) != n:
            raise ValueError("Expected equal denominators")
        x = left
        for j, (count, color) in enumerate(zip(counts, colors, strict=True)):
            if not count:
                continue
            w = count * unit
            c.box(x, y - 8.8, w, 17.6, color)
            if w < 10:
                c.rule(x - 8, y, x + w / 2, y, MUTED, 0.6)
                c.label(x - 13, y, count, 8.2, INK, bold=True)
            else:
                c.label(
                    x + w / 2, y, count, 8.2, "#FFFFFF" if j % 2 else INK, bold=True
                )
            x += w
    c.rule(2, 43, WIDTH - 3, 43)
    for i, (label, color) in enumerate(zip(labels, colors, strict=True)):
        x = (3, 148, 301)[i % 3]
        y = 29 - 19 * (i // 3)
        c.box(x, y - 4.2, 11, 8.4, color)
        c.label(x + 17, y, label, 8.7, align="left")
    c.save()


def logic():
    base = table(
        "LOGIC-PTC",
        [
            "Hops",
            "Reach",
            "Join",
            "Both tasks",
            "W/L",
            "Valid start evidence",
            "Owner rule on join",
        ],
    )
    audit = table(
        "LOGIC-INVARIANT",
        [
            "Dependency hops",
            "Joins",
            "Original",
            "Reversed",
            "Both",
            "Lost",
            "Gained",
            "Neither",
            "Both + valid root",
        ],
    )

    def counts(key):
        direct, original, n = map(
            int, re.fullmatch(r"(\d+) → (\d+) / (\d+)", base[key]["Join"]).groups()
        )
        if n != int(audit[key]["Joins"]) or original != int(audit[key]["Original"]):
            raise ValueError("Inconsistent join counts")
        return direct, original, int(audit[key]["Both + valid root"])

    hops = ["3", "4", "5", "6"]
    values = [counts(key) for key in hops]
    n = int(audit[hops[0]]["Joins"])
    if tuple(map(sum, zip(*values, strict=True))) != counts("All") or any(
        int(audit[h]["Joins"]) != n for h in hops
    ):
        raise ValueError("Unexpected depth totals")
    c = Figure("logic", 2.28, "K4 join outcomes before and after the order audit")
    c.label(2, 155, f"Joins passed (out of {n})", 9, align="left")
    series = [
        (128, "Direct K4", "#718497"),
        (204, "Logic K4", TEAL),
        (275, "Logic K4, both orders + valid root", ORANGE),
    ]
    for x, label, color in series:
        c.box(x, 151, 10, 8, color)
        c.label(x + 15, 155, label, 8.6, align="left")
    y = c.scale(25, 23, 136, n, int)
    for i, (hop, row) in enumerate(zip(hops, values, strict=True)):
        center = 80 + 108 * i
        c.label(center, 9, f"{hop} hops", 9, MUTED)
        for j, (count, (_, _, color)) in enumerate(zip(row, series, strict=True)):
            x = center + 24 * (j - 1)
            c.box(x - 10, y(0), 20, y(count) - y(0), color)
            c.label(x, y(count) + 6.4, count, 8.5, INK, bold=True)
    c.save()


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    for font in ("Vera", "VeraBd"):
        path = Path(reportlab.__file__).parent / "fonts" / (font + ".ttf")
        pdfmetrics.registerFont(TTFont(font, str(path)))
    decay()
    failures()
    logic()
