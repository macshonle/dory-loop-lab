# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab==4.4.10"]
# ///
"""Plot only the Git-pinned report tables. Run with uv run --python 3.11."""

import argparse
import re
import subprocess
from functools import cache
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
DORY = "c29c46317d596816557f8a3175d34817e06d81cd"
QWEN = "f014fe58941e91ed9a9f40983e79ec1e04def452"
WIDTH = 468
INK, MUTED, GRID = "#182F43", "#465D71", "#CCD9E2"
BLUE, ORANGE, TEAL = "#125F8D", "#AD4614", "#006B63"
WHITE, TINT = "#FFFFFF", "#EDF3F6"


def source(name):
    rev = DORY if name in ("04", "05") else QWEN
    return f"{rev}:reports/RAZER-UPDATE-{name}.md"


@cache
def report(name):
    return subprocess.check_output(
        ["git", "show", source(name)], cwd=ROOT, encoding="utf-8"
    ).splitlines()


def table(name, header, keys=1):
    """Require an unambiguous table, indexed by the leading column(s)."""
    lines = report(name)
    (start,) = (
        i for i, line in enumerate(lines) if line.startswith("| " + header + " |")
    )

    def cells(line):
        return [field.strip().replace("**", "") for field in line.strip("|").split("|")]

    columns = cells(lines[start])
    result = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        values = cells(line)
        key = values[0] if keys == 1 else tuple(values[:keys])
        if key in result:
            raise ValueError(f"Duplicate row {key} in {name} {header}")
        result[key] = dict(zip(columns, values, strict=True))
    return result


class Figure(Canvas):
    def __init__(self, output, name, height, title, *reports):
        super().__init__(
            str(output / f"{name}.pdf"),
            pagesize=(WIDTH, height),
            initialFontName="Vera",
            invariant=1,
            pageCompression=1,
        )
        self.setTitle(title)
        self.setAuthor("")
        self.setCreator("papers/paper-b/generate_figures.py")
        self.setSubject("; ".join(map(source, reports)))

    def label(
        self, x, y, text, size=8.5, color=INK, align="center", bold=False, bg=None
    ):
        text = str(text)
        font = "VeraBd" if bold else "Vera"
        w = pdfmetrics.stringWidth(text, font, size)
        left = x - {"left": 0, "right": w, "center": w / 2}[align]
        if left < 0 or left + w > WIDTH or y - size / 2 < 0:
            raise ValueError(f"Off-page label {text}")
        if bg:
            self.box(left - 1.2, y - size / 2, w + 2.4, size, bg)
        self.setFillColor(HexColor(color))
        self.setFont(font, size)
        self.drawString(left, y - size * 0.35, text)

    def title(self, x, y, text):
        self.label(x, y, text, 9.5, INK, "left", bold=True)

    def rule(self, x1, y1, x2, y2, color=GRID, width=0.5, dash=()):
        self.setStrokeColor(HexColor(color))
        self.setLineWidth(width)
        self.setDash(dash)
        self.line(x1, y1, x2, y2)

    def box(self, x, y, w, h, color):
        self.setFillColor(HexColor(color))
        self.rect(x, y, w, h, stroke=0, fill=1)

    def marker(self, x, y, color, hollow=False):
        self.saveState()
        self.setDash()
        self.setFillColor(HexColor(WHITE if hollow else color))
        self.setStrokeColor(HexColor(color))
        self.setLineWidth(1.3)
        if color in (TEAL, ORANGE):
            self.translate(x, y)
            radius = 2.7
            if color == TEAL:
                self.rotate(45)
                radius = 2.5
            self.rect(
                -radius, -radius, 2 * radius, 2 * radius, stroke=int(hollow), fill=1
            )
        else:
            self.circle(x, y, 3.1, stroke=int(hollow), fill=1)
        self.restoreState()

    def xgrid(self, x, ticks, base, top, label_y):
        for tick in ticks:
            self.rule(x(tick), base, x(tick), top)
            self.label(x(tick), label_y, tick, 8, MUTED)


def prefill(output):
    rows = table("05", "Model | Params | 1–4 | 5–64")
    (ratio,) = re.findall(
        r"([\d.]+×) the uncached S0 prefill time", "\n".join(report("05"))
    )
    c = Figure(
        output, "prefill", 178, "Dory K4 starting-state controls by cost and loss", "05"
    )
    c.title(2, 169, "Dory K4   Starting-state controls")
    c.label(
        466,
        169,
        f"Soft prompt costs {ratio} the S0 prefill time",
        8.8,
        TEAL,
        "right",
        True,
    )
    c.box(1, 94, 466, 40, TINT)
    c.label(2, 145, "Adaptation", 8.5, MUTED, "left", True)
    c.label(110, 145, "Median prefill (ms)", 8.5, MUTED, "left", True)
    c.label(296, 145, "NLL at positions 5–64", 8.5, MUTED, "left", True)

    def ms(value):
        return 110 + value * 0.32

    def nll(value):
        return 296 + (value - 2.95) * 5000

    c.xgrid(ms, (0, 100, 200, 300, 400), 34, 134, 23)
    c.xgrid(nll, (2.95, 2.96, 2.97, 2.98), 34, 134, 23)
    for y in (134, 34):
        c.rule(1, y, 467, y)
    for i, (model, label, color) in enumerate(
        [
            ("S0", "Shared S0", TEAL),
            ("Soft", "Soft (704 tokens)", ORANGE),
            ("Per-visit", "Per-visit S0", MUTED),
            ("D", "D", MUTED),
            ("Joint", "Joint", BLUE),
        ]
    ):
        y = 124 - 20 * i
        timing, loss = float(rows[model]["Prefill ms"]), rows[model]["5–64"]
        c.label(4, y, label, 8.5, color, "left", True)
        c.box(ms(0), y - 3.8, ms(timing) - ms(0), 7.6, color)
        c.label(ms(timing) + 5, y, round(timing), 8.5, color, "left", True)
        x = nll(float(loss))
        c.marker(x, y, color)
        c.label(x + 7, y, loss, 8.5, color, "left", True, TINT if i < 2 else WHITE)
    for x, model, label in [(2, "frozen", "Frozen"), (248, "BOS", "BOS only")]:
        cost = rows[model]["Prefill ms"]
        loss = rows[model]["5–64"]
        c.label(
            x,
            7,
            f"{label}    {cost} ms   /   {loss} nats per token",
            8.3,
            MUTED,
            "left",
        )
    c.save()


def context(output):
    bands = ("5–64", "65–128", "129–256", "257–512")
    c = Figure(
        output,
        "context",
        202,
        "Long training at 512 tokens, by target position",
        "05",
        "06",
    )
    c.title(2, 193, "NLL relative to D (millinats per token)")
    for x, model, color in ((294, "S0", TEAL), (345, "Joint", BLUE), (405, "D", MUTED)):
        c.rule(x - 8, 193, x + 8, 193, color, 1.3, () if color == BLUE else (3, 2))
        if model != "D":
            c.marker(x, 193, color)
        c.label(x + 11, 193, model, 8.5, color, "left", True)
    for left, name, title in [
        (0, "05", "Dory K4   ·   Native BOS, common rate"),
        (239, "06", "Qwen   ·   Deprecated EOT, common rate"),
    ]:
        rows = table(
            name, ("Model" if name == "05" else "Endpoint") + " | " + " | ".join(bands)
        )
        contrasts = table(
            name,
            "Contrast | 5–64 | 257–512"
            if name == "05"
            else "Contrast | 5–64 [95%] | 257–512 [95%]",
        )
        c.title(left + 2, 174, title)
        xs = [left + x for x in (51, 101, 151, 201)]

        def y(millinats):
            return 124 + 0.91 * millinats

        for tick in (40, 20, 0, -20, -40, -60):
            c.rule(
                left + 22,
                y(tick),
                left + 224,
                y(tick),
                MUTED if not tick else GRID,
                0.8 if not tick else 0.5,
                () if tick else (3, 2),
            )
            c.label(left + 18, y(tick), str(tick).replace("-", "−"), 8, MUTED, "right")
        for x, band in zip(xs, bands, strict=True):
            c.label(x, 53, band, 8.3, MUTED, bold=True)
        c.label(left + 2, 53, "Nats", 8.3, MUTED, "left", True)
        c.rule(left + 2, 45, left + 224, 45)
        for j, (model, color) in enumerate(
            (("S0", TEAL), ("D", MUTED), ("Joint", BLUE))
        ):
            values = rows[f"long-{model}"]
            c.label(left + 2, 35 - 14 * j, model, 8.2, color, "left", True)
            points = []
            for x, band in zip(xs, bands, strict=True):
                c.label(
                    x, 35 - 14 * j, values[band], 8.25, color, bold=(model == "Joint")
                )
                if model == "D":
                    continue
                # Use the paired estimate before rounding for each end band.
                # The reports supply only the individual means for the middle.
                if band in (bands[0], bands[-1]):
                    key = (
                        ("long-" if name == "05" else "long ")
                        + model
                        + " − "
                        + ("long-D" if name == "05" else "D")
                    )
                    field = band if name == "05" else band + " [95%]"
                    delta = float(contrasts[key][field].split()[0])
                else:
                    delta = float(values[band]) - float(rows["long-D"][band])
                # Slight horizontal separation keeps near-ties visible.
                points.append((x + (-3 if model == "S0" else 3), y(delta * 1000)))
            for a, b in pairwise(points):
                c.rule(*a, *b, color, 1.35, (3, 2) if model == "S0" else ())
            for x, ordinate in points:
                c.marker(x, ordinate, color)
    c.save()


def rates(output):
    text = table("07", "Model | B5.1 | B5.4a")
    ptc = table("07", "Endpoint | PTC /172 | Graphs /80")
    initial_grid = table("06", "Arm | 3e−5 | 1e−4")
    peaks = table("07", "Step | S0 LR | D LR")["1"]
    old_rate = initial_grid["Joint"]["Choice"].replace("-", "−")
    new_s, new_d = (peaks[key].replace("-", "−") for key in ("S0 LR", "D LR"))
    c = Figure(
        output,
        "rates",
        186,
        "Qwen rate changes and retention, scored without EOT",
        "06",
        "07",
    )
    c.title(2, 177, "Qwen   Evaluation without EOT")
    for x, color, label in [(269, ORANGE, "B5.1 / B5.3"), (366, BLUE, "B5.4a / B5.4b")]:
        c.marker(x, 177, color, color == ORANGE)
        c.label(x + 8, 177, label, 8.3, color, "left", True)
    c.rule(1, 164, 467, 164)
    c.rule(201, 2, 201, 164)
    c.title(2, 150, "Text    NLL at positions 5–64")
    c.title(212, 150, "PTC    Retention after program training")
    c.label(213, 132, "Fit", 8, MUTED, "left", True)
    c.label(314, 132, "A1 of 84", 8, MUTED, bold=True)
    c.label(413, 132, "NLL drift, 1–512", 8, MUTED, bold=True)

    def x_nll(loss):
        return 44 + (loss - 2.91) * 2250

    c.xgrid(x_nll, (2.91, 2.93, 2.95, 2.97), 41, 132, 31)
    for i, model in enumerate(("S0", "D", "Joint")):
        y = 116 - i * 34
        c.label(2, y, model, 8.5, INK, "left", True)
        old, new = [text[model][k] for k in ("B5.1", "B5.4a")]
        a, b = x_nll(float(old)), x_nll(float(new))
        c.rule(a, y, b, y, MUTED, 1.1)
        for x, value, color in [(a, old, ORANGE), (b, new, BLUE)]:
            c.marker(x, y, color, color == ORANGE)
            c.label(x, y + 9, value, 8.1, color, bold=True, bg=WHITE)
    c.label(2, 16, "Joint, state / weight rates", 8.2, MUTED, "left")
    c.label(2, 6, f"{old_rate} / {old_rate}", 8.2, ORANGE, "left", True)
    c.label(84, 6, f"{new_s} / {new_d}", 8.2, BLUE, "left", True)
    for i, (key, label) in enumerate(
        [
            ("S0-421-1e-5", "S0    1e−5"),
            ("S0-421-3e-6", "S0    3e−6"),
            ("Joint-421-3e-6", "Joint 421"),
            ("Joint-422-3e-6", "Joint 422"),
        ]
    ):
        y = 111 - 24 * i
        c.label(213, y, label, 8.2, INK, "left", True)
        for field, center in [("A1 programs /84", 314), ("Δ no EOT", 413)]:
            old, new = ptc[key][field].split(" → ")
            c.label(center - 7, y, old, 8.3, ORANGE, "right")
            c.rule(center - 4, y, center + 3.6, y, MUTED, 0.7)
            for direction in (-1, 1):
                c.rule(center + 1, y + 2.2 * direction, center + 3.8, y, MUTED, 0.7)
            c.label(center + 7, y, new, 8.3, BLUE, "left", True)
        c.rule(212, y - 12, 467, y - 12)
    c.label(
        213, 16, "Earlier state rate 1e−4. Both new Joint seeds use", 8.2, MUTED, "left"
    )
    c.label(213, 6, "3e−6 for state and keep 1e−4 for weights.", 8.2, MUTED, "left")
    c.save()


def transfer(output):
    dory_ptc = table("04", "Model | Zero K2 | Zero K4")
    dory_graph = table("05", "K4 | 8 | CoT | Normal | Reverse | Both /80")
    common_ptc = table("06", "Model | Masked NLL | Knowledge /56")
    common_graph = table("06", "Model | Normal | Reversed | Both /80")
    qwen_ptc = table("07", "Endpoint | Masked NLL")
    qwen_graph = table("07", "Endpoint | Reach /40")
    for key in ("Frozen", "D-421"):
        if (
            common_ptc[key]["All /172"] != qwen_ptc[key]["All /172"]
            or common_graph[key]["Both /80"] != qwen_graph[key]["Both /80"]
        ):
            raise ValueError(f"Inconsistent shared Qwen control {key}")
    targeted = table("07-SPACING", "Measure | Joint 421 official")
    uniform = table("07-SPACING-UNIFORM", "Series | Arm | Seed", keys=3)
    raw, fixed = uniform["B5.4", "Joint 3e-6", "421"]["Total /172"].split(" → ")
    replay = targeted["Zero-shot PTC /172"]
    if not (
        raw == replay["Joint 421 official"] == qwen_ptc["Joint-421-3e-6"]["All /172"]
        and fixed == replay["Joint 421 diagnostic"]
    ):
        raise ValueError("Spacing replays disagree")
    c = Figure(
        output,
        "transfer",
        228,
        "PTC and strict graph scores with common and decoupled learning rates",
        "04",
        "05",
        "06",
        "07",
        "07-SPACING",
        "07-SPACING-UNIFORM",
    )
    c.title(2, 219, "Verified programs")
    c.box(157, 216, 12, 6, BLUE)
    c.label(175, 219, "Original", 8.3, BLUE, "left", True)
    c.rule(256, 219, 274, 219, ORANGE, 1, (2, 2))
    c.marker(274, 219, ORANGE, True)
    c.label(283, 219, "One-space diagnostic", 8.3, ORANGE, "left", True)
    c.label(2, 202, "Model", 8.5, MUTED, "left", True)
    c.label(69, 202, "Fit", 8.5, MUTED, "left", True)
    c.label(134, 202, "Zero-shot PTC of 172", 8.5, MUTED, "left", True)
    c.label(316, 202, "LOGIC-V2 of 80", 8.5, MUTED, "left", True)

    def ptc(value):
        return 134 + 0.92 * value

    def graph(value):
        return 316 + 1.64 * value

    c.xgrid(ptc, (0, 43, 86, 129, 172), 18, 193, 7)
    c.xgrid(graph, (0, 20, 40, 60, 80), 18, 193, 7)
    for y in (18, 68, 131, 193):
        c.rule(1, y, 467, y)
    # Frozen and D are the same controls in both Qwen series.
    common = [
        ("Frozen", "Frozen", "Frozen"),
        ("S0", "S0 64k", "S0-421"),
        ("D", "D 64k", "D-421"),
        ("Joint 421", "Joint 64k", "Joint-421"),
        ("Joint 422", "Joint 64k/422", "Joint-422"),
    ]
    groups = [
        (
            186,
            "Dory K4",
            "Common LR",
            [
                (label, dory_ptc[pkey]["Zero K4"], dory_graph[key]["Both /80"])
                for label, pkey, key in common
            ],
        ),
        (
            123.5,
            "Qwen",
            "Common LR",
            [
                (label, common_ptc[key]["All /172"], common_graph[key]["Both /80"])
                for label, _, key in common
            ],
        ),
        (
            61,
            "Qwen",
            "Decoupled",
            [
                (label, qwen_ptc[key]["All /172"], qwen_graph[key]["Both /80"])
                for label, key in [
                    ("S0   1e−5", "S0-421-1e-5"),
                    ("S0   3e−6", "S0-421-3e-6"),
                    ("Joint 421", "Joint-421-3e-6"),
                    ("Joint 422", "Joint-422-3e-6"),
                ]
            ],
        ),
    ]
    for start, model, recipe, rows in groups:
        c.label(2, start, model, 8.5, INK, "left", True)
        c.label(2, start - 12, recipe, 8.2, MUTED, "left")
        for j, (label, p, g) in enumerate(rows):
            y = start - j * 12
            c.label(69, y, label, 8.3, INK, "left")
            for score, axis in [(p, ptc), (g, graph)]:
                end = axis(int(score))
                c.box(axis(0), y - 3, end - axis(0), 6, BLUE)
                c.label(end + 4, y, score, 8.2, BLUE, "left", True, WHITE)
            if recipe == "Decoupled" and label == "Joint 421":
                end = ptc(int(fixed))
                c.rule(ptc(int(raw)) + 18, y, end, y, ORANGE, 1.1, (2, 2))
                c.marker(end, y, ORANGE, True)
                c.label(end + 6, y, fixed, 8.2, ORANGE, "left", True, WHITE)
    c.save()


def generate(output):
    for font in ("Vera", "VeraBd"):
        path = Path(reportlab.__file__).parent / "fonts" / (font + ".ttf")
        pdfmetrics.registerFont(TTFont(font, str(path)))
    prefill(output)
    context(output)
    rates(output)
    transfer(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare regenerated figures without overwriting them",
    )
    figures = ROOT / "figures"
    if parser.parse_args().check:
        with TemporaryDirectory(dir=ROOT) as temp:
            output = Path(temp)
            generate(output)
            expected = {p.name: p.read_bytes() for p in figures.glob("*.pdf")}
            generated = {p.name: p.read_bytes() for p in output.glob("*.pdf")}
            if generated != expected:
                raise ValueError("Regenerated figure files differ from figures/")
            print(f"Reproduced {len(generated)} byte-identical figures")
    else:
        figures.mkdir(exist_ok=True)
        generate(figures)
