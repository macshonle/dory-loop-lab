# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab==4.4.10"]
# ///
"""Plot the pinned Markdown tables with uv run --python 3.11 papers/paper-a/generate_figures.py."""

import math
import subprocess
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
REV = "9b09ec1d26d7fba23d45faa8a3d8d3ecfc1dd952"
SOURCE = f"{REV}:reports/LIFTED-CAPS-V1.md"
WIDTH = 6.45 * inch
INK, MUTED, GRID = "#182F43", "#465D71", "#CCD9E2"
BLUE, ORANGE, TEAL = "#125F8D", "#AD4614", "#006B63"


def table(lines, header, *keys):
    """Index the first matching table by one or more column names."""
    start = lines.index(header)
    fields = [field.strip() for field in header.strip("|").split("|")]
    rows = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        row = dict(zip(fields, cells, strict=True))
        key = tuple(row[k] for k in keys)
        if key in rows:
            raise ValueError(f"Duplicate {key} in {header}")
        rows[key] = row
    return rows


def count(cell, n):
    """Read the numerator of a 'correct/total (percentage)' cell."""
    value, total = map(int, cell.split()[0].split("/"))
    if total != n or not 0 <= value <= n:
        raise ValueError(f"Unexpected count {cell}, expected denominator {n}")
    return value


class Figure(Canvas):
    def __init__(self, name, height, title):
        super().__init__(
            str(ROOT / "figures" / f"{name}.pdf"),
            pagesize=(WIDTH, height),
            initialFontName="Vera",
            invariant=1,
            pageCompression=1,
        )
        self.setTitle(title)
        self.setAuthor("")
        self.setCreator("papers/paper-a/generate_figures.py")
        self.setSubject(SOURCE)

    def label(self, x, y, text, size=8.5, color=INK, align="center", bold=False):
        self.setFillColor(HexColor(color))
        self.setFont("VeraBd" if bold else "Vera", size)
        draw = {
            "left": self.drawString,
            "right": self.drawRightString,
            "center": self.drawCentredString,
        }
        draw[align](x, y - size * 0.35, str(text))

    def number(self, x, y, value, color, shaded=False):
        # Knock out the grid behind point labels.
        w = pdfmetrics.stringWidth(str(value), "VeraBd", 8.5) + 2
        self.setFillColor(HexColor("#EDF3F6" if shaded else "#FFFFFF"))
        self.rect(x - w / 2, y - 4, w, 8, stroke=0, fill=1)
        self.label(x, y, value, 8.5, color, bold=True)

    def rule(self, x1, y1, x2, y2, color=GRID, width=0.5, dash=()):
        self.setStrokeColor(HexColor(color))
        self.setLineWidth(width)
        self.setDash(dash)
        self.line(x1, y1, x2, y2)

    def shade(self, x, y, w, h):
        self.setFillColor(HexColor("#EDF3F6"))
        self.rect(x, y, w, h, stroke=0, fill=1)

    def marker(self, x, y, color):
        self.setFillColor(HexColor(color))
        if color == BLUE:
            self.circle(x, y, 3.1, stroke=0, fill=1)
        elif color == ORANGE:
            self.rect(x - 2.8, y - 2.8, 5.6, 5.6, stroke=0, fill=1)
        else:
            self.saveState()
            self.translate(x, y)
            self.rotate(45)
            self.rect(-2.6, -2.6, 5.2, 5.2, stroke=0, fill=1)
            self.restoreState()

    def series(self, xs, ys, color):
        dash = {BLUE: (), ORANGE: (4, 2), TEAL: (2, 2)}[color]
        for i in range(1, len(xs)):
            self.rule(xs[i - 1], ys[i - 1], xs[i], ys[i], color, 1.5, dash)
        for x, y in zip(xs, ys, strict=True):
            self.marker(x, y, color)

    def axis(self, left, right, base, top, maximum, step):
        def y(value):
            return base + (top - base) * value / maximum

        for tick in range(0, maximum + 1, step):
            self.rule(left, y(tick), right, y(tick), GRID if tick else MUTED)
            self.label(left - 6, y(tick), tick, 8, MUTED, "right")
        return y


def depth(lines):
    scores = table(
        lines,
        "| Verified successes | K1 | K2 | K3 | K4 | K4@2 | K2-as-K4-tail | Qwen |",
        "Verified successes",
    )
    schedules = ("K1", "K2", "K3", "K4", "K4@2", "K2-as-K4-tail")
    panels = [
        ("One-shot including store /172", "A1   One-shot programs (of 172)", 40, 10),
        ("Program in both orders /80", "A2   Graph programs (of 80)", 60, 15),
    ]
    c = Figure("depth", 166, "Verified successes by Dory schedule")
    for left, (key, title, maximum, step) in zip((0, 239), panels, strict=True):
        values = [int(scores[key,][s]) for s in schedules]
        xs = [left + x for x in (33, 64, 95, 126, 166, 205)]
        c.label(left + 2, 157, title, 9.6, align="left", bold=True)
        c.shade(left + 144, 1, 80, 144)
        y = c.axis(left + 20, left + 223, 36, 132, maximum, step)
        c.series(xs[:4], [y(n) for n in values[:4]], BLUE)
        for x, s, n in zip(xs, schedules, values, strict=True):
            color = BLUE if s in schedules[:4] else ORANGE
            if color == ORANGE:
                c.marker(x, y(n), color)
            c.number(
                x - (3 if s in ("K2", "K3") else 0),
                y(n) + 10,
                n,
                color,
                shaded=color == ORANGE,
            )
            c.label(x, 23, "Tail" if s == schedules[-1] else s)
        c.label(left + 79.5, 8, "Native cycles", 8, MUTED)
        c.label(left + 184, 8, "Two-cycle exits", 8, MUTED)
    c.save()


def budgets(lines):
    graphs = table(
        lines,
        "| Model | Arm | Budget | Pass /80 | Capped /80 | Join pass /40 | Join capped /40 |",
        "Model",
        "Arm",
        "Budget",
    )
    thinking = table(
        lines,
        "| Model | Budget | Pass /40 | Capped /40 | Closed /40 |",
        "Model",
        "Budget",
    )
    c = Figure("budgets", 202, "Successes and truncations at virtual token budgets")
    panels = [
        ("Qwen", "A2   Qwen (of 80)", (192, 512, 1024)),
        ("K4", "A2   Dory K4 (of 80)", (192, 512, 1024)),
        (None, "A4   Thinking (of 40)", (2048, 4096, 8192)),
    ]
    for i, (model, title, limits) in enumerate(panels):
        left = 157 * i
        xs = [left + x for x in (57, 94, 131)]
        c.label(left + 2, 194, title, 9.5, align="left", bold=True)
        n, maximum = (80, 80) if model else (40, 16)
        y = c.axis(left + 19, left + 147, 78, 174, maximum, maximum // 4)
        c.label(left + 1, 64, "Tokens", 8, MUTED, "left")
        for x, limit in zip(xs, limits, strict=True):
            c.label(x, 64, f"{limit:,}", 8.5)
        c.rule(left + 1, 54, left + 148, 54)
        c.label(left + 1, 45, "Capped responses", 8.2, MUTED, "left", bold=True)

        if model:
            series = [("Written", "Reasoning", BLUE), ("Program", "Program", ORANGE)]
        else:
            series = [("K4", "K4", BLUE), ("K2", "K2", TEAL), ("Qwen", "Qwen", ORANGE)]
        for j, (label, key, color) in enumerate(series):
            if model:
                data = [graphs[model, key, str(b)] for b in limits]
            else:
                data = [thinking[key, str(b)] for b in limits]
            scores = [count(row[f"Pass /{n}"], n) for row in data]
            capped = [count(row[f"Capped /{n}"], n) for row in data]
            c.series(xs, [y(score) for score in scores], color)
            row_y = 32 - 13 * j
            c.marker(left + 4, row_y, color)
            c.label(left + 11, row_y, label, 8, color, "left")
            for x, cap in zip(xs, capped, strict=True):
                c.label(x, row_y, cap, 8.5)
            for k, (x, score) in enumerate(zip(xs, scores, strict=True)):
                # K2 and Qwen coincide at zero for the first thinking cutoff.
                if not model and key == "K2" and scores[0] == 0 and k == 0:
                    continue
                offset = 9
                if model == "Qwen" and k == 0 and key == "Reasoning":
                    offset = -9
                if model and key == "Program" and (model == "K4" or k > 0):
                    offset = -9
                c.number(x, y(score) + offset, score, color)
    c.save()


def compute(lines):
    costs = table(
        lines,
        "| Stratum | Model | Policy | Correct | Caps | Closed | Input | Output | Total tokens | Wall s |",
        "Stratum",
        "Model",
        "Policy",
    )
    c = Figure("compute", 174, "Dory decoding policies on the same 40 tasks")
    c.label(1, 165, "A4   Correct (of 40)", 9.6, align="left", bold=True)
    for x, label, color in (
        (209, "Single response", BLUE),
        (310, "Oracle with verifier", ORANGE),
    ):
        c.marker(x, 165, color)
        c.label(x + 8, 165, label, 8.5, color, "left")

    def x(seconds):
        return 22 + (WIDTH - 28) * math.log(seconds / 110) / math.log(4000 / 110)

    # Highlight the observed near-match in wall time, with fixed graphical padding.
    paired = [
        x(float(costs["All", model, policy]["Wall s"]))
        for model, policy in (("K4", "greedy"), ("K2", "pass@2"))
    ]
    c.shade(min(paired) - 5.5, 34, max(paired) - min(paired) + 11, 115)
    y = c.axis(22, WIDTH - 6, 34, 149, 20, 5)
    for tick in (125, 200, 300, 450, 600, 900, 1200, 1800, 2400, 3600):
        c.rule(x(tick), 34, x(tick), 30, MUTED)
        c.label(x(tick), 22, f"{tick:,}", 8, MUTED)
    c.label(WIDTH / 2, 6.5, "Batch wall time in seconds (log scale)", 8.5, MUTED)
    for model in ("K2", "K4"):
        for policy in ("greedy", "thinking", "pass@1", "pass@2", "pass@4"):
            row = costs["All", model, policy]
            sx = x(float(row["Wall s"]))
            score = count(row["Correct"], 40)
            sy = y(score)
            color = ORANGE if policy in ("pass@2", "pass@4") else BLUE
            c.marker(sx, sy, color)
            right = policy in ("thinking", "pass@1") or (
                model == "K2" and policy == "pass@4"
            )
            dx = -7 if right else 7
            c.label(
                sx + dx,
                sy + (6 if not score else 0),
                f"{model} {policy}  ·  {score}",
                8.5,
                color,
                "right" if right else "left",
            )
    c.save()


if __name__ == "__main__":
    lines = subprocess.check_output(
        ["git", "show", SOURCE], cwd=ROOT, encoding="utf-8"
    ).splitlines()
    (ROOT / "figures").mkdir(exist_ok=True)
    for font in ("Vera", "VeraBd"):
        path = Path(reportlab.__file__).parent / "fonts" / (font + ".ttf")
        pdfmetrics.registerFont(TTFont(font, str(path)))
    depth(lines)
    budgets(lines)
    compute(lines)
