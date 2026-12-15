"""Vector figures for print and matching raster copies for the standalone web edition."""

from analysis import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pypdfium2 as pdfium

import os

fontpath = Path(os.environ.get("PLEX_DIR", "/usr/share/fonts/truetype/ibm-plex"))


def setup_fonts():
    for n, w in [("Plex", "Regular"), ("PlexB", "SemiBold")]:
        pdfmetrics.registerFont(
            TTFont(n, str(fontpath / ("IBMPlexSans-" + w + ".ttf")))
        )


setup_fonts()
ink = "#192D37"
teal = "#00695F"
brick = "#B34524"
muted = "#49606B"
grid = "#D2DEDF"


def new(name, h):
    global c, H, stem
    stem = ROOT / "figures" / name
    stem.parent.mkdir(exist_ok=True)
    H = h
    c = Canvas(str(stem) + ".pdf", pagesize=(480, h), invariant=1)
    c.setTitle(name)
    c.setFillColorRGB(1, 1, 1)
    c.rect(0, 0, 480, H, fill=1, stroke=0)


def end():
    c.showPage()
    c.save()
    doc = pdfium.PdfDocument(str(stem) + ".pdf")
    doc[0].render(scale=3.7).to_pil().save(str(stem) + ".png")
    doc.close()


def txt(x, y, s, size=10, col=ink, b=False, align="l"):
    c.setFont("PlexB" if b else "Plex", size)
    c.setFillColor(HexColor(col))
    {"c": c.drawCentredString, "r": c.drawRightString, "l": c.drawString}[align](
        x, H - y, str(s)
    )


def line(x, y, X, Y, col=grid, w=0.6):
    c.setLineWidth(w)
    c.setStrokeColor(HexColor(col))
    c.line(x, H - y, X, H - Y)


def dot(x, y, color, r=2):
    c.setFillColor(HexColor(color))
    c.circle(x, H - y, r, fill=1, stroke=0)


def heat():
    new("limits", 202)
    aa = ["base", "sft"] + arms
    cat = [
        "Facts",
        "Reasoning",
        "Social",
        "Instructions",
        "Internet",
        "Fiction",
        "Exposition",
        "Formats",
    ]
    for j, s in enumerate(["Chat questions", "Literal continuations"]):
        x = 93 + j * 172
        txt(x + 84, 11, s, 10.5, teal, True, "c")
        line(x, 17, x + 168, 17, teal, 0.8)
    for j, n in enumerate(cat):
        txt(113 + 43 * j, 29, n, 8.15, muted, True, "c")
    txt(477, 29, "Total", 9.4, ink, True, "r")
    for i, k in enumerate(aa):
        y = 35 + i * 23 + (3 if i >= 2 else 0) + (3 if i >= 4 else 0)
        txt(1, y + 13.6, (["Inkling Base", "Supervised"] + names)[i], 10.4, ink, True)
        d = out["panel"][k]
        for j, v in enumerate(d["counts"]):
            x = 93 + 43 * j
            fg = "#FFFFFF" if v > 9 else ink
            dark = np.array([159, 59, 25])
            start = np.array([243, 246, 245])
            ratio = (v / 16) ** 1.2
            rgb = (start * (1 - ratio) + dark * ratio) / 255
            c.setFillColorRGB(*rgb)
            c.rect(x, H - y - 20, 40, 20, fill=1, stroke=0)
            txt(x + 20, y + 13.6, v, 10.5, fg, v > 9, "c")
        txt(477, y + 13.6, d["cap"], 11, ink, True, "r")
    end()


def scatter():
    new("displacement", 239)
    w, l = delta["human"]
    # Identical scales on both axes. Labels occupy the unused corner below the diagonal.
    x = lambda a: 30 + (a + 315) * 0.588
    y = lambda a: 19 + (10 - a) * 0.588
    txt(2, 10, "Change in log probability of preferred reply", 10.2, ink, True)
    for t in [-300, -200, -100, 0]:
        line(x(-315), y(t), x(10), y(t), grid if t else muted, 0.7)
        line(x(t), y(10), x(t), y(-315), grid if t else muted, 0.7)
        txt(x(t), 222, f"{t}", 9, muted, False, "c")
        txt(26, y(t) + 3, f"{t}", 9, muted, False, "r")
    line(x(-300), y(-300), x(0), y(0), muted, 0.9)
    c.saveState()
    c.setFillAlpha(0.68)
    for u, v in zip(l, w):
        dot(x(u), y(v), teal if v > u else brick, 1.72)
    c.restoreState()
    txt(127, 235, "Change in log probability of rejected reply", 10.1, ink, True, "c")
    txt(264, 20, "Odds of the preferred reply", 10.6, ink, True)
    for j, (label, n, color) in enumerate(
        [("Increased", int(sum(w > l)), teal), ("Decreased", int(sum(w < l)), brick)]
    ):
        yy = 40 + j * 17
        dot(268, yy - 3.5, color, 3.2)
        txt(278, yy, label, 10.5, color, True)
        txt(470, yy, f"{n} pairs", 10.5, color, True, "r")
    line(264, 70, 470, 70)
    txt(264, 90, "Mean change in log probability (nats)", 10.6, ink, True)
    for j, v in enumerate(["Text", "Stop", "Total"]):
        txt([360, 413, 470][j], 110, v, 9.4, muted, True, "r")
    u = out["pressure"]["human"]
    for i, t in enumerate(["Preferred", "Rejected", "Difference"]):
        yy = 130 + 22 * i
        if i == 2:
            line(264, 160, 470, 160)
        txt(264, yy, t, 10, teal if i == 2 else ink, i == 2)
        for j, m in enumerate(["text_change", "stop_change", "changes"]):
            dat = u[m]
            num = dat[i] if i < 2 else dat[0] - dat[1]
            txt(
                [360, 413, 470][j],
                yy,
                f"{num:+.2f}".replace("-", "−"),
                10.1,
                teal if i == 2 else ink,
                i == 2,
                "r",
            )
    txt(264, 202, "Both probabilities fell in 436 of 438 pairs.", 10.1, ink, True)
    txt(264, 218, "This includes 275 of the 276 pairs with an", 10, muted)
    txt(264, 231, "increase in the odds of the preferred reply.", 10, muted)
    end()


def paths():
    new("path", 166)
    a = out["epochs"]["human"]
    for i, (cap, values, lo, hi, ticks, fmt) in enumerate(
        [
            (
                "A   Held-out preference loss",
                [np.log(2)] + [r["hh_loss"] for r in a],
                0.63,
                0.70,
                [0.64, 0.66, 0.68, 0.70],
                lambda n: f"{n:.2f}",
            ),
            (
                "B   Mean probability of stopping",
                [out["pressure"]["sft"]["stop"]] + [r["stop"] for r in a],
                0,
                0.7,
                [0, 0.2, 0.4, 0.6],
                lambda n: f"{n:.0%}",
            ),
        ]
    ):
        left = 31 + i * 245
        x = lambda j: left + j * 46
        y = lambda t: 130 - 99 * (t - lo) / (hi - lo)
        txt(left - 28, 12, cap, 11, ink, True)
        for n in ticks:
            line(left, y(n), x(4) + 6, y(n))
            txt(left - 6, y(n) + 3.5, fmt(n), 9.6, muted, False, "r")
        color = teal if i == 0 else brick
        for j, v in enumerate(values):
            if j:
                line(x(j - 1), y(values[j - 1]), x(j), y(v), color, 1.7)
            dot(x(j), y(v), color, 3)
            txt(x(j), 147, "SFT" if not j else str(j), 9.3, muted, False, "c")
        txt(x(2), 163, "Training epoch", 9.6, muted, False, "c")
        txt(
            x(4),
            y(values[4]) - 10,
            f"{values[4]:.4f}" if i == 0 else f"{values[4]:.2%}",
            10.4,
            color,
            True,
            "c",
        )
    end()


if __name__ == "__main__":
    heat()
    scatter()
    paths()
