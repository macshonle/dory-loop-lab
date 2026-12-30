# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab==4.4.10"]
# ///
"""Plot the pinned Markdown tables with uv run --python 3.11 papers/paper-a/generate_figures.py."""

import subprocess
from hashlib import sha256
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
THINKING = "81ca9688477a7fbab97fb66e8355d6c5729e1401:reports/QWEN-THINKING-A4.md"
AUDIT = "ccfd0e03648803cbd543ceec582a6d0a3037e54b:reports/AIM1-AUDIT-01.md"
AUDIT_SHA = "66f06e84126ecf09454ff3cc657fa41d4208c9b52fbe2af016c2c15ae6ef82a0"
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

    def series(self, xs, ys, color, dash=()):
        for i in range(1, len(xs)):
            self.rule(xs[i - 1], ys[i - 1], xs[i], ys[i], color, 1.5, dash)
        for x, y in zip(xs, ys, strict=True):
            self.marker(x, y, color)

    def axis(self, left, right, base, top, maximum, step, labels=True):
        def y(value):
            return base + (top - base) * value / maximum

        for tick in range(0, maximum + 1, step):
            self.rule(left, y(tick), right, y(tick), GRID if tick else MUTED)
            if labels:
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
        ("Program in both orders /80", "A2   Graphs (of 80)", 80, 20),
    ]
    c = Figure("depth", 166, "Dory program and written successes by schedule")
    for left, (key, title, maximum, step) in zip((0, 239), panels, strict=True):
        values = [int(scores[key,][s]) for s in schedules]
        xs = [left + x for x in (33, 64, 95, 126, 166, 205)]
        c.label(left + 2, 157, title, 9.6, align="left", bold=True)
        c.shade(left + 144, 1, 80, 144)
        y = c.axis(left + 20, left + 223, 36, 132, maximum, step)
        # Dodge markers by series so the close K1 values remain legible.
        offset = 4 if key == "Program in both orders /80" else 0
        px = [x + offset for x in xs[:4]]
        c.series(px, [y(n) for n in values[:4]], BLUE)
        if offset:
            wx = [x - offset for x in xs[:4]]
            written = [int(scores["Written reasoning /80",][s]) for s in schedules[:4]]
            c.series(wx, [y(n) for n in written], TEAL, (4, 2))
            for x, s, n in zip(wx, schedules[:4], written, strict=True):
                c.number(x, y(n) + (-10 if s == "K1" else 10), n, TEAL)
            for x, label, color in (
                (left + 119, "Program", BLUE),
                (left + 178, "Written", TEAL),
            ):
                c.rule(
                    x - 8, 157, x + 8, 157, color, 1.5, (4, 2) if color == TEAL else ()
                )
                c.marker(x, 157, color)
                c.label(x + 11, 157, label, 8, color, "left")
        for x, s, n in zip(px, schedules[:4], values[:4], strict=True):
            if offset and s == "K1":
                c.number(x + 11, y(n) + 8, n, BLUE)
            else:
                c.number(x, y(n) + 10, n, BLUE)
        for x, n in zip(xs[4:], values[4:], strict=True):
            c.marker(x, y(n), ORANGE)
            c.number(x, y(n) + 10, n, ORANGE, shaded=True)
        for x, s in zip(xs, schedules, strict=True):
            c.label(x, 23, "Tail" if s == schedules[-1] else s)
        c.label(left + 79.5, 8, "Native cycles", 8, MUTED)
        c.label(left + 184, 8, "Two-cycle exits", 8, MUTED)
    c.save()


def joins(audit):
    """Plot first attempts in each fact order. Both result orders must pass."""
    c = Figure("joins", 188, "Dory owner calls and strict join passes by fact order")
    c.setSubject(AUDIT)
    c.label(2, 179, "A2   Joins (of 40)", 9.6, align="left", bold=True)
    call_color = "#A3C9DA"

    def bar(x, y, width, color, height):
        c.setFillColor(HexColor(color))
        c.rect(x, y - height / 2, width, height, stroke=0, fill=1)

    for x, title, color, height in (
        (229, "Valid root owner call", call_color, 9),
        (371, "Strict pass", BLUE, 5),
    ):
        bar(x, 179, 18, color, height)
        c.label(x + 24, 179, title, align="left")
    arms = (
        ("Original", "Base"),
        ("Doc", "Doc only"),
        ("Example", "Example only"),
        ("Doc + example", "Both"),
    )
    for i, (_, label) in enumerate(arms):
        y = 120 - 32 * i
        c.label(2, y, label, align="left")
        c.rule(1, y + 16, WIDTH - 1, y + 16)
        c.label(80, y + 7, "K2", bold=True)
        c.label(80, y - 7, "K4", bold=True)
    for left, order in ((97, "Original"), (287, "Flipped")):
        section = audit.index(f"### {order} presentation")
        rows = table(
            audit[section:],
            "| Visits | Prompt | Retry used | Owner | Array | Flip | Cap | Original grade | Strict | Strict vs original W/L, p | By depth |",
            "Visits",
            "Prompt",
        )
        c.label(left + 82, 161, f"{order} fact order", 9.3, bold=True)
        c.label(left + 131, 145, "Calls", 8, MUTED, bold=True)
        c.label(left + 162, 145, "Pass", 8, BLUE, bold=True)
        scale = 108 / 40
        for tick in range(0, 41, 10):
            x = left + scale * tick
            c.label(x, 145, tick, 8, MUTED)
            c.rule(x, 8, x, 136, GRID if tick else MUTED)
        for i, (arm, _) in enumerate(arms):
            for model, offset in (("K2", 7), ("K4", -7)):
                row = rows[model, arm]
                calls, passes = int(row["Owner"]), int(row["Strict"])
                if row["Retry used"] != "0" or not 0 <= passes <= calls <= 40:
                    raise ValueError(f"Invalid first attempt for {order} {model} {arm}")
                y = 120 - 32 * i + offset
                bar(left, y, calls * scale, call_color, 9)
                bar(left, y, passes * scale, BLUE, 5)
                c.label(left + 131, y, calls, 8.5, MUTED)
                c.label(left + 162, y, passes, 8.5, BLUE, bold=True)
    c.save()


def thinking_counts(lines, limits):
    """Read real cutoff cells only. Check the Mac columns against the original runs."""
    original = table(
        lines,
        "| Model | Budget | Pass /40 | Capped /40 | Closed /40 |",
        "Model",
        "Budget",
    )
    new_lines = subprocess.check_output(
        ["git", "show", THINKING], cwd=ROOT, encoding="utf-8"
    ).splitlines()
    budgets = table(
        new_lines,
        "| New tokens | Qwen general | Qwen precise coding | Sprint 07 Qwen greedy thinking | Sprint 07 Dory K4 thinking |",
        "New tokens",
    )
    policies = {
        "K4": "Sprint 07 Dory K4 thinking",
        "Qwen": "Sprint 07 Qwen greedy thinking",
        "General": "Qwen general",
        "Coding": "Qwen precise coding",
    }
    results = {}
    for policy, heading in policies.items():
        rows = []
        for tokens in limits:
            cell = budgets[f"{tokens:,}",][heading].strip("*")
            if policy in ("K4", "Qwen") and tokens > 8192:
                if cell != "—":
                    raise ValueError(f"Unexpected Mac data for {heading} at {tokens}")
                continue
            passed, capped, closed = map(int, cell.split(" / "))
            if not (0 <= passed <= closed <= 40 and 0 <= capped <= 40 - passed):
                raise ValueError(f"Invalid counts for {heading} at {tokens}")
            if policy in ("K4", "Qwen"):
                mac = original[policy, str(tokens)]
                if (passed, capped, closed) != tuple(
                    count(mac[key], 40)
                    for key in ("Pass /40", "Capped /40", "Closed /40")
                ):
                    raise ValueError(
                        f"Disagreement between reports for {heading} at {tokens}"
                    )
            rows.append((passed, capped))
        results[policy] = rows
    return results


def budgets(lines, audit):
    graphs = table(
        lines,
        "| Model | Arm | Budget | Pass /80 | Capped /80 | Join pass /40 | Join capped /40 |",
        "Model",
        "Arm",
        "Budget",
    )
    a2_limits = (192, 512, 1024)
    a4_limits = (2048, 4096, 8192, 16384, 32768)
    thinking = thinking_counts(lines, a4_limits)
    sampled = table(
        audit,
        "| Stratum | Sampled K4 | Greedy-thinking K4 | K4 pass@4 | Greedy-thinking Qwen | Sampled caps | Closed | Input | Emitted | Wall s | Peak GiB |",
        "Stratum",
    )["All",]
    if count(sampled["Greedy-thinking K4"], 40) != thinking["K4"][-1][0]:
        raise ValueError("Inconsistent K4 thinking baseline")
    # The new single-draw arm was measured at the full 8,192 tokens only.
    sample_index = a4_limits.index(8192)
    sample_pass = count(sampled["Sampled K4"], 40)
    sample_cap = count(sampled["Sampled caps"], 40)
    c = Figure("budgets", 228, "Successes and truncations at virtual token budgets")
    c.setSubject(f"{SOURCE} | {THINKING} | {AUDIT}")
    c.label(1, 220, "A2   Graph passes (of 80)", 9.5, align="left", bold=True)
    c.label(194, 220, "A4   Thinking passes (of 40)", 9.5, align="left", bold=True)
    c.rule(187, 1, 187, 226)

    def cap_header(left, right, xs, limits):
        c.rule(left, 77, right, 77)
        c.label(left, 67, "Capped at token", 8.3, MUTED, "left", bold=True)
        for x, limit in zip(xs, limits, strict=True):
            c.label(x, 67, f"{limit:,}", 8.3, MUTED, bold=True)

    def cap_row(left, xs, index, name, color, values):
        cy = 54 - 11.5 * index
        c.marker(left + 4, cy, color)
        c.label(left + 11, cy, name, 8.2, color, "left")
        for j, x in enumerate(xs):
            c.label(x, cy, values[j] if j < len(values) else "—", 8.5)

    graph_cols = (101, 137, 170)
    thinking_cols = (296, 334, 372, 410, 448)
    cap_header(1, 180, graph_cols, a2_limits)
    cap_header(194, 463, thinking_cols, a4_limits)
    cap_row(
        194,
        thinking_cols,
        2,
        "Mac K4 sampled",
        TEAL,
        ["—"] * sample_index + [sample_cap],
    )
    panels = (
        ("Qwen", (28, 54, 80), 17, 94, ("Reasoning", "Program")),
        ("Dory K4", (114, 140, 166), 102, 180, ("Reasoning", "Program")),
        ("Mac · MLX", (224, 253, 282), 211, 296, ("K4", "Qwen")),
        (
            "CUDA · sampled Qwen",
            (315, 348, 381, 414, 447),
            302,
            463,
            ("General", "Coding"),
        ),
    )
    for i, (title, xs, left, right, keys) in enumerate(panels):
        c.label((left + right) / 2, 201, title, 8.8, bold=True)
        graph = i < 2
        maximum = 80 if graph else 16
        y = c.axis(left, right, 101, 183, maximum, maximum // 4, labels=i % 2 == 0)
        limits = a2_limits if graph else a4_limits[: len(xs)]
        for x, limit in zip(xs, limits, strict=True):
            c.label(x, 87, f"{limit:,}", 8, MUTED)

        for j, key in enumerate(keys):
            color = BLUE if not j else ORANGE
            if graph:
                model = ("Qwen", "K4")[i]
                arm = ("written", "program")[j]
                data = [graphs[model, key, str(b)] for b in limits]
                scores = [count(row["Pass /80"], 80) for row in data]
                caps = [count(row["Capped /80"], 80) for row in data]
                cap_row(1, graph_cols, 2 * i + j, f"{model} {arm}", color, caps)
            else:
                scores, caps = zip(*thinking[key], strict=True)
                label = {
                    "K4": "Mac K4 greedy",
                    "Qwen": "Mac Qwen greedy",
                    "General": "General",
                    "Coding": "Precise coding",
                }[key]
                cap_row(194, thinking_cols, 3 * (i - 2) + j, label, color, caps)

            # The two CUDA curves start together at zero. Separate the markers
            # horizontally at those cutoffs while preserving the measured height.
            px = list(xs)
            if key in ("General", "Coding"):
                for k, x in enumerate(xs):
                    if thinking["General"][k][0] == thinking["Coding"][k][0]:
                        px[k] += 5 if j else -5
            c.series(px, [y(n) for n in scores], color, (4, 2) if j else ())
            for k, (x, n) in enumerate(zip(px, scores, strict=True)):
                below = key in ("Program", "Coding") or (
                    key == "K4" and k == sample_index
                )
                if i == 0 and k == 0:  # At 192 tokens, Qwen's program line is higher.
                    below = not below
                offset = 12 if x != xs[k] else -8 if below and n else 8
                c.number(x, y(n) + offset, n, color)
        if i == 2:
            # Dodge the greedy endpoint horizontally, keeping the exact height.
            x = xs[sample_index] + 6
            c.marker(x, y(sample_pass), TEAL)
            c.number(x, y(sample_pass) + 8, sample_pass, TEAL)
    c.save()


def compute(lines):
    costs = table(
        lines,
        "| Stratum | Model | Policy | Correct | Caps | Closed | Input | Output | Total tokens | Wall s |",
        "Stratum",
        "Model",
        "Policy",
    )
    c = Figure("compute", 174, "Dory sampling at equal nominal recurrent visits")
    c.label(2, 165, "A4   Sampled programs", 9.6, align="left", bold=True)
    for x, label, color in (
        (209, "First sample", BLUE),
        (310, "Oracle with verifier", ORANGE),
    ):
        c.marker(x, 165, color)
        c.label(x + 8, 165, label, 8.5, color, "left")
    c.label(2, 141, "Nominal visits", 8.5, MUTED, "left", bold=True)
    c.label(87, 141, "Policy", 8.5, MUTED, "left", bold=True)
    c.label(158, 141, "Correct (of 40)", 8.5, MUTED, "left", bold=True)
    c.label(317, 141, "Batch wall time (s)", 8.5, MUTED, "left", bold=True)
    for y in (131, 77, 23):
        c.rule(1, y, WIDTH - 1, y)
    scales = ((158, 120, 15, 5), (317, 112, 1000, 250))
    for left, length, maximum, step in scales:
        for tick in range(0, maximum + 1, step):
            x = left + tick * length / maximum
            c.rule(x, 23, x, 131, GRID if tick else MUTED)
            c.label(x, 11, f"{tick:,}", 8, MUTED)
    for i, visits in enumerate((4, 8)):
        center = 104 - 54 * i
        c.label(36, center, visits, 11, bold=True)
        for depth, offset in ((4, 12), (2, -12)):
            model = f"K{depth}"
            draws = visits // depth
            policy = f"pass@{draws}"
            row = costs["All", model, policy]
            y = center + offset
            color = BLUE if draws == 1 else ORANGE
            c.marker(78, y, color)
            c.label(87, y, f"{model} {policy}", 8.5, INK, "left")
            labels = (str(count(row["Correct"], 40)), row["Wall s"])
            for label, (x, width, maximum, _) in zip(labels, scales, strict=True):
                length = width * float(label) / maximum
                c.setFillColor(HexColor(color))
                c.rect(x, y - 4.5, length, 9, stroke=0, fill=1)
                half_width = pdfmetrics.stringWidth(label, "VeraBd", 8.5) / 2
                c.number(x + length + 5 + half_width, y, label, INK)
    c.save()


if __name__ == "__main__":
    lines = subprocess.check_output(
        ["git", "show", SOURCE], cwd=ROOT, encoding="utf-8"
    ).splitlines()
    source = subprocess.check_output(["git", "show", AUDIT], cwd=ROOT)
    if sha256(source).hexdigest() != AUDIT_SHA:
        raise ValueError("Unrecognized Aim 1 audit")
    audit = source.decode("utf-8").splitlines()
    (ROOT / "figures").mkdir(exist_ok=True)
    for font in ("Vera", "VeraBd"):
        path = Path(reportlab.__file__).parent / "fonts" / (font + ".ttf")
        pdfmetrics.registerFont(TTFont(font, str(path)))
    depth(lines)
    joins(audit)
    budgets(lines, audit)
    compute(lines)
