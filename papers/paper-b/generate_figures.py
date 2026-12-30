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
REVIEW = "172c06826ee7c41f6e608ba8d1e2dfd44bf80ee3"
WIDTH = 468
INK, MUTED, GRID = "#182F43", "#465D71", "#CCD9E2"
BLUE, ORANGE, TEAL = "#125F8D", "#AD4614", "#006B63"
WHITE, TINT = "#FFFFFF", "#EDF3F6"


def source(name):
    rev = DORY if name in ("04", "05") else QWEN
    if name == "08":
        rev = REVIEW
    return f"{rev}:reports/RAZER-UPDATE-{name}.md"


@cache
def report(name):
    return subprocess.check_output(
        ["git", "show", source(name)], cwd=ROOT, encoding="utf-8"
    ).splitlines()


def table(name, header, keys=1, *, section=None):
    """Require an unambiguous table, indexed by the leading column(s)."""
    lines = report(name)
    if section:
        (heading,) = (i for i, line in enumerate(lines) if line.startswith(section))
        lines = lines[heading + 1 :]
        if not lines[0]:
            lines = lines[1:]
        lines = lines[: lines.index("")]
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
        glyphs = pdfmetrics.getFont(font).face.charToGlyph
        if any(not glyphs.get(ord(letter)) for letter in text):
            raise ValueError(f"Missing glyph in {text}")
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
    columns = " | ".join(bands)
    dory = table("05", "Model | " + columns)
    paired = table("05", "Contrast | 5–64 | 257–512")
    qwen = table("08", "Training | " + columns)
    qwen_pairs = {
        mode: table(
            "08",
            "Contrast | " + columns,
            section=f"**{heading}, left minus right.**",
        )
        for mode, heading in (("long", "Contiguous"), ("reset", "Reset"))
    }

    def delta(rows, mode, arm, band, is_dory):
        # R05 omits paired estimates for its two middle bands only.
        rounded = float(rows[arm][band]) - float(rows["D"][band])
        if is_dory:
            if band in bands[1:3]:
                return rounded
            cell = paired[f"{mode}-{arm} − {mode}-D"][band]
        else:
            cell = qwen_pairs[mode][f"{arm} − D"][band]
        estimate = float(cell.split()[0])
        if abs(estimate - rounded) > 0.000011:
            raise ValueError(f"Check contrast {mode} {arm} {band}")
        return estimate

    c = Figure(
        output,
        "context",
        226,
        "Contiguous and matched-reset training by target position",
        "05",
        "08",
    )
    c.title(2, 217, "NLL minus D (millinats)")
    for x, label, color in [(143, "S0", TEAL), (184, "Joint", BLUE)]:
        c.marker(x, 217, color)
        c.label(x + 8, 217, label, 8.5, color, "left", True)
    for x, label, reset in [(253, "Contiguous", False), (363, "Matched reset", True)]:
        c.rule(x - 11, 217, x + 11, 217, MUTED, 1.25, (3, 2) if reset else ())
        c.marker(x, 217, MUTED, reset)
        c.label(x + 16, 217, label, 8.5, MUTED, "left", True)

    c.rule(234, 1, 234, 205)
    for left, data, sep, title, scale in [
        (0, dory, "-", "Dory K4   ·   BOS, common rate", 1),
        (240, qwen, " ", "Qwen   ·   Bare, separate rates", 10),
    ]:
        c.title(left + 2, 198, title)
        if scale == 10:
            c.label(left + 225, 198, "10× scale", 8.3, MUTED, "right", True)
        xs = [left + x for x in (76, 119, 162, 205)]

        def y(millinats, scale=scale):
            return 153 + millinats * scale * 0.83

        for raw in (40, 20, 0, -20, -40, -60):
            tick = raw // scale
            c.rule(
                left + 24,
                y(tick),
                left + 225,
                y(tick),
                MUTED if not tick else GRID,
                0.8 if not tick else 0.5,
            )
            c.label(left + 19, y(tick), str(tick).replace("-", "−"), 8, MUTED, "right")
        c.label(left + 2, 90, "Nats", 8.3, MUTED, "left", True)
        for x, band in zip(xs, bands, strict=True):
            c.label(x, 90, band, 8.3, MUTED, bold=True)
        c.rule(left + 2, 82, left + 225, 82)
        c.rule(left + 2, 41, left + 225, 41)
        curves = []
        for mode, prefix, top in (("long", "Long", 74), ("reset", "Reset", 33)):
            rows = {arm: data[mode + sep + arm] for arm in ("S0", "D", "Joint")}
            reset = mode == "reset"
            for j, (arm, color) in enumerate(
                (("S0", TEAL), ("D", MUTED), ("Joint", BLUE))
            ):
                level = top - 13 * j
                c.label(left + 2, level, f"{prefix} {arm}", 8.2, color, "left", True)
                points = []
                for x, band in zip(xs, bands, strict=True):
                    c.label(x, level, rows[arm][band], 8.25, color, bold=arm == "Joint")
                    if arm != "D":
                        # Dodge near-ties while keeping condition order fixed.
                        offset = (-6.7 if arm == "S0" else 6.7) + (
                            3.5 if reset else -3.5
                        )
                        points.append(
                            (
                                x + offset,
                                y(1000 * delta(rows, mode, arm, band, data is dory)),
                            )
                        )
                if points:
                    curves.append((points, color, reset))
        for points, color, reset in curves:
            for a, b in pairwise(points):
                c.rule(*a, *b, color, 1.15, (3, 2) if reset else ())
        for points, color, reset in curves:
            for x, ordinate in points:
                c.marker(x, ordinate, color, reset)
    c.save()


def rates(output):
    text = table("07", "Model | B5.1 | B5.4a")
    ptc = table("07", "Endpoint | PTC /172 | Graphs /80")
    scores = table("08", "Qwen | Masked NLL | PTC /172")
    loss = table("08", "Arm | Bare NLL")
    initial_grid = table("06", "Arm | 3e−5 | 1e−4")
    peaks = table("07", "Step | S0 LR | D LR")["1"]
    old_rate = initial_grid["Joint"]["Choice"].replace("-", "−")
    new_s, new_d = (peaks[key].replace("-", "−") for key in ("S0 LR", "D LR"))
    c = Figure(
        output,
        "rates",
        194,
        "Qwen text loss and retention after program training",
        "06",
        "07",
        "08",
    )
    c.rule(201, 1, 201, 193)
    c.title(2, 185, "Qwen   ·   Bare NLL at 5–64")
    c.title(211, 185, "Qwen   ·   Retention after program training")
    for x, color, label in [
        (6, ORANGE, "EOT fits (B5.1)"),
        (107, BLUE, "Bare fits (B5.4a)"),
    ]:
        c.marker(x, 164, color, color == ORANGE)
        c.label(x + 7, 164, label, 8.0, color, "left", True)
    c.label(211, 164, "Fit", 8, MUTED, "left", True)
    for x, title in [
        (280, "S0 rate"),
        (326, "A1 /84"),
        (380, "Bare drift"),
        (439, "EOT drift"),
    ]:
        c.label(x, 164, title, 8, MUTED, bold=True)

    def x_nll(loss):
        return 44 + (loss - 2.91) * 2250

    c.xgrid(x_nll, (2.91, 2.93, 2.95, 2.97), 41, 146, 31)
    for i, model in enumerate(("S0", "D", "Joint")):
        y = 131 - i * 39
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
    for i, (label, prior, low, higher) in enumerate(
        [
            ("S0 421", "S0-421-3e-6", "S0L", "S0"),
            ("Joint 421", "Joint-421-3e-6", "L421", "J421"),
            ("Joint 422", "Joint-422-3e-6", "L422", "J422"),
        ]
    ):
        old = [
            ptc[prior][col].split(" → ")[0]
            for col in ("A1 programs /84", "Δ no EOT", "Δ EOT")
        ]
        c.rule(211, 155 - 45 * i, 467, 155 - 45 * i)
        c.label(211, 146 - 45 * i, label, 8.2, INK, "left", True)
        for j, (rate, arm) in enumerate(
            [("1e−4", None), ("3e−6", low), ("1e−5", higher)]
        ):
            y = 146 - 45 * i - 14 * j
            if arm:
                a1 = scores[arm]["A1 /84"]
                bare, eot = [
                    loss[arm][col].split()[0] for col in ("Δ bare [95%]", "Δ EOT [95%]")
                ]
            else:
                a1, bare, eot = old
            passed = int(a1) >= 75 and max(float(bare), float(eot)) <= 0.05
            if passed:
                c.box(258, y - 6.5, 209, 13, TINT)
            values = (rate, a1, f"{float(bare):+.5f}", f"{float(eot):+.5f}")
            for x, val in zip((280, 326, 380, 439), values, strict=True):
                c.label(
                    x,
                    y,
                    val.replace("-", "−"),
                    8.15,
                    TEAL if passed else INK,
                    bold=passed,
                )
    c.rule(211, 20, 467, 20)
    c.label(211, 8, "D rate in Joint   1e−4", 8.2, MUTED, "left")
    c.label(466, 8, "Shaded fits pass the gate", 8.2, TEAL, "right", True)
    c.save()


def transfer(output):
    dory_ptc = table("04", "Model | Zero K2 | Zero K4")
    dory_graph = table("05", "K4 | 8 | CoT | Normal | Reverse | Both /80")
    common_ptc = table("06", "Model | Masked NLL | Knowledge /56")
    common_graph = table("06", "Model | Normal | Reversed | Both /80")
    qwen_ptc = table("07", "Endpoint | Masked NLL")
    qwen_graph = table("07", "Endpoint | Reach /40")
    qwen_review = table("08", "Qwen | Masked NLL | PTC /172")
    dory_review = table("08", "Dory | Logic /80")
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
    spacing = table("08", "Arm | Official | Scripts")
    for arm, results in qwen_review.items():
        trial = spacing[arm]
        if trial["Official"] != results["PTC /172"] or (
            arm != "L421" and trial["Scripts"] != "0"
        ):
            raise ValueError(f"Check spacing diagnostic for {arm}")
    if not (
        raw == replay["Joint 421 official"] == qwen_ptc["Joint-421-3e-6"]["All /172"]
        and fixed == replay["Joint 421 diagnostic"] == spacing["L421"]["Diagnostic"]
    ):
        raise ValueError("Spacing replays disagree")
    c = Figure(
        output,
        "transfer",
        266,
        "PTC and strict graph scores by state learning rate",
        "04",
        "05",
        "06",
        "07",
        "07-SPACING",
        "07-SPACING-UNIFORM",
        "08",
    )
    c.title(2, 257, "Verified programs")
    c.box(157, 254, 12, 6, BLUE)
    c.label(175, 257, "Official", 8.3, BLUE, "left", True)
    c.rule(256, 257, 274, 257, ORANGE, 1, (2, 2))
    c.marker(274, 257, ORANGE, True)
    c.label(283, 257, "One-space diagnostic", 8.3, ORANGE, "left", True)
    c.label(2, 240, "Model, S0 LR", 8.5, MUTED, "left", True)
    c.label(77, 240, "Fit", 8.5, MUTED, "left", True)
    c.label(134, 240, "Zero-shot PTC of 172", 8.5, MUTED, "left", True)
    c.label(316, 240, "LOGIC-V2 of 80", 8.5, MUTED, "left", True)

    def ptc(value):
        return 134 + 0.92 * value

    def graph(value):
        return 316 + 1.64 * value

    c.xgrid(ptc, (0, 43, 86, 129, 172), 17, 231, 7)
    c.xgrid(graph, (0, 20, 40, 60, 80), 17, 231, 7)
    for y in (17, 55, 93, 156, 231):
        c.rule(1, y, 467, y)
    # The frozen and weight-only controls do not depend on the S0 rate.
    common = [
        ("Frozen", "Frozen", "Frozen"),
        ("S0", "S0 64k", "S0-421"),
        ("D 421", "D 64k", "D-421"),
        ("Joint 421", "Joint 64k", "Joint-421"),
        ("Joint 422", "Joint 64k/422", "Joint-422"),
    ]
    dory = [
        (label, dory_ptc[pkey]["Zero K4"], dory_graph[key]["Both /80"])
        for label, pkey, key in common
    ]
    dory.insert(
        3, ("D 422", dory_review["D422"]["PTC /172"], dory_review["D422"]["Logic /80"])
    )
    groups = [
        (223, "Dory K4", "1e−4", dory),
        (
            149,
            "Qwen",
            "1e−4",
            [
                (label, common_ptc[key]["All /172"], common_graph[key]["Both /80"])
                for label, _, key in common
            ],
        ),
        (
            86,
            "Qwen",
            "3e−6",
            [
                (label, qwen_ptc[key]["All /172"], qwen_graph[key]["Both /80"])
                for label, key in [
                    ("S0", "S0-421-3e-6"),
                    ("Joint 421", "Joint-421-3e-6"),
                    ("Joint 422", "Joint-422-3e-6"),
                ]
            ],
        ),
        (
            48,
            "Qwen",
            "1e−5",
            [
                (label, qwen_review[key]["PTC /172"], qwen_review[key]["Logic /80"])
                for label, key in [
                    ("S0", "S0"),
                    ("Joint 421", "J421"),
                    ("Joint 422", "J422"),
                ]
            ],
        ),
    ]
    for start, model, rate, rows in groups:
        c.label(2, start, model, 8.5, INK, "left", True)
        c.label(2, start - 12, rate, 8.2, MUTED, "left")
        for j, (label, p, g) in enumerate(rows):
            y = start - j * 12
            c.label(77, y, label, 8.3, INK, "left")
            for score, axis in [(p, ptc), (g, graph)]:
                end = axis(int(score))
                c.box(axis(0), y - 3, end - axis(0), 6, BLUE)
                c.label(end + 4, y, score, 8.2, BLUE, "left", True, WHITE)
            if rate == "3e−6" and label == "Joint 421":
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
