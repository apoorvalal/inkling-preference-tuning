"""Static figures and a fully offline prefix explorer."""

import csv
import io
import json
import math

import matplotlib as mpl

from followups import downstream

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from analyze import LABELS, NAMES, RMS, ROOT, calc, load, name

mpl.rcParams.update(
    {
        "font.family": "IBM Plex Sans",
        "font.size": 10,
        "text.color": "#14293f",
        "axes.labelcolor": "#263e51",
        "xtick.color": "#415364",
        "ytick.color": "#415364",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
    }
)
COLORS = {"interior": "#4786bd", "eos": "#c05120", "limit": "#048376"}
ORDER = list(NAMES)
MATCHED = [k + "-equal" for k in ORDER[2:]]
INK = "#132a3f"


def xscale(p):
    # Log probability. Each plot spans its own range of orders of magnitude.
    span = max(4, math.ceil(-np.log10(max(min(p), 1e-40)) / 4) * 4)
    ticks = np.linspace(-span, 0, 5)
    return (
        span,
        ticks,
        [
            r"$10^{" + str(int(t)) + "}$"
            if t <= -3
            else ("1" if t == 0 else f"{10**t:g}")
            for t in ticks
        ],
    )


def half(y):
    z = np.max(np.abs(y))
    return max(1, math.ceil(z * 2) / 2) if z < 3 else math.ceil(z)


def clusters(y, q):
    n = len(y)
    _, code = np.unique(q, return_inverse=True)
    g = code.max() + 1
    v = np.bincount(code, weights=y - y.mean())
    return 1.96 * np.sqrt((v @ v) * g / max(1, g - 1)) / n


def fig(p, panels, arms, scales, linear=False, later=False):
    states = p["states"]

    n = len(arms)
    height = 2.64 + 1.97 * n
    f = plt.figure(figsize=(11.2, height), facecolor="white")

    def label(x, down, words, sz=10, **kw):
        f.text(x, 1 - down / height, words, fontsize=sz, va="center", **kw)

    matched = arms == MATCHED
    label(
        0.037,
        0.36,
        "Stopping after eight additional tokens"
        if later
        else "The estimated reward effect of stopping",
        21,
        fontweight="bold",
    )
    note = (
        "Matched KL of 0.25 nats per token on calibration histories"
        if matched
        else "Base, supervised and preference-tuned checkpoints"
    )
    label(
        0.037,
        0.74,
        note
        + (
            "   ·   Only paths that continued at token nine"
            if later
            else "   ·   90 held-out HH questions   ·   180 common prefixes"
        ),
        10.5,
    )
    label(
        0.037,
        1.02,
        "Each policy generated its own prefixes. Color indicates the starting point in the original supervised reply."
        if later
        else "Positive values favor stopping. Negative values favor generating at least one more token.",
        11,
    )
    handles = [
        Line2D([], [], marker="o", markersize=6, ls="", color=c, label=LABELS[o])
        for o, c in COLORS.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="D",
            markersize=5,
            ls="",
            color=INK,
            label="Mean by EOS probability bin with 95% interval",
        )
    )
    f.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.034, 1 - 1.34 / height),
        borderaxespad=0,
        frameon=False,
        ncol=4,
        handlelength=1.1,
        columnspacing=1.5,
        handletextpad=0.34,
        fontsize=10,
    )
    left = [0.195, 0.628]
    width = 0.333
    for j, rm in enumerate(RMS):
        label(
            left[j] + width / 2,
            1.73,
            "ModernBERT Large  ·  " + rm,
            13,
            fontweight="bold",
            ha="center",
        )
    for i, k in enumerate(arms):
        top = 1.96 + 1.97 * i
        obs = panels[k]
        q = np.array([states[r["state"]]["id"] for r in obs])
        groups = np.array([states[r["state"]]["origin"] for r in obs])
        if later:
            label(0.038, top + 1.04, f"{len(obs)} prefixes", 9, color="#526377")
        prob = np.array([r["p"] for r in obs])
        label(0.038, top + 0.56, name(k), 12, fontweight="bold")
        label(
            0.038,
            top + 0.82,
            f"Mean EOS  {100 * np.mean(prob):.2f}%"
            if np.mean(prob) > 0.0001
            else f"Mean EOS  {np.mean(prob):.1e}",
            9.4,
            color="#526377",
        )
        span, ticks, labs = xscale(prob)
        for j, rm in enumerate(RMS):
            ax = f.add_axes([left[j], 1 - (top + 1.47) / height, width, 1.47 / height])
            y = np.array([r["tau"]["8" if later else "16"][rm] for r in obs])
            yy = scales[j]
            xx = prob if linear else np.log10(np.maximum(prob, 1e-40))
            ax.set_ylim(-yy * 1.05, yy * 1.05)
            rho = spearmanr(prob, y).statistic
            ax.text(
                0.017,
                0.966,
                f"ρ = {rho:+.2f}".replace("-", "−"),
                transform=ax.transAxes,
                ha="left",
                va="top",
                color="#3a5267",
                fontsize=9,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.87,
                    "pad": 0.65,
                },
            )
            ax.set_yticks(
                [-yy, -yy / 2, 0, yy / 2, yy],
                ["−" + f"{yy:g}", "", "0", "", "+" + f"{yy:g}"],
            )
            if linear:
                ax.set_xticks(np.linspace(0, 1, 5), ["0", "0.25", "0.5", "0.75", "1"])
                ax.set_xlim(-0.02, 1.02)
            else:
                ax.set_xticks(ticks, labs)
                ax.set_xlim(-span * 1.014, span * 0.015)
            ax.tick_params(length=0, pad=3.7, labelsize=9)
            ax.set_axisbelow(True)
            ax.grid(axis="both", color="#dde4e9", lw=0.55)
            ax.axhline(0, color="#455762", lw=0.85, zorder=1.3)
            for origin, color in COLORS.items():
                ok = groups == origin
                ax.scatter(
                    xx[ok],
                    y[ok],
                    s=10 if later else 13,
                    alpha=0.46 if later else 0.64,
                    lw=0.23,
                    edgecolors="white",
                    color=color,
                    clip_on=True,
                )
            for ix in np.array_split(np.argsort(prob, kind="stable"), 6):
                ax.errorbar(
                    np.median(xx[ix]),
                    np.mean(y[ix]),
                    yerr=clusters(y[ix], q[ix]),
                    fmt="D",
                    markersize=4.7,
                    mec="white",
                    mew=0.72,
                    color=INK,
                    zorder=4,
                    elinewidth=1.2,
                    capsize=2.25,
                )
            for s in ax.spines.values():
                s.set_visible(False)
    bottom = height - 0.66
    label(0.037, bottom, "Horizontal axis", 9.5, fontweight="bold")
    label(
        0.173,
        bottom,
        "Probability of EOS at the prefix"
        + (
            " on a common linear scale."
            if linear
            else " on a log scale. The range varies by policy."
        )
        + "   ρ denotes Spearman’s rank correlation.",
        9.5,
    )
    label(0.037, bottom + 0.25, "Vertical axis", 9.5, fontweight="bold")
    label(
        0.173,
        bottom + 0.25,
        "Stop score minus mean observed continuation score over up to eight more tokens. Intervals cluster by question."
        if later
        else "Stop score minus mean continuation score in logit units. Three draws, up to 16 more tokens. Intervals cluster by question.",
        9.25,
    )
    return f


def compact(p, panels, tab, scales):
    # Keep generated text as data. No external scripts, fonts or network calls.
    scores = {rm: json.loads((ROOT / f"scores-{rm}.json").read_text()) for rm in RMS}
    assert scores["4k"]["texts"] == scores["104k"]["texts"]
    show = [r["group"].startswith("helpful") for r in p["states"]]
    texts = [None] * len(scores["4k"]["texts"])
    for obs in panels.values():
        for x in obs:
            if show[x["state"]]:
                for path in x["paths"]:
                    for d in path["scores"].values():
                        idx = d["idx"]
                        texts[idx] = scores["4k"]["texts"][idx]
    states = [
        {
            "prompt": z["prompt"] if show[z["state"]] else None,
            "prefix": z["prefix"] if show[z["state"]] else None,
            "id": z["id"],
            "origin": z["origin"],
            "n": len(z["tokens"]),
            "now": z["now"],
        }
        for z in p["states"]
    ]
    data = {
        "arms": ORDER,
        "matched": MATCHED,
        "names": NAMES,
        "colors": COLORS,
        "labels": LABELS,
        "scales": scales,
        "states": states,
        "texts": texts,
        "rewards": [[round(x, 7) for x in scores[rm]["scores"]] for rm in RMS],
        "obs": {},
        "summary": tab,
    }
    for k, obs in panels.items():
        data["obs"][k] = [
            {
                "p": x["p"],
                "paths": [
                    {h: [d["idx"], d["end"], d["n"]] for h, d in a["scores"].items()}
                    for a in x["paths"]
                ],
            }
            for x in obs
        ]
    with io.StringIO() as f:
        ww = csv.DictWriter(f, fieldnames=list(tab[0]))
        ww.writeheader()
        ww.writerows(tab)
        data["table"] = f.getvalue()
    data["effects"] = (ROOT / "effects.csv").read_text()
    blob = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    (ROOT / "index.html").write_text(
        (ROOT / "explorer.html.in").read_text().replace("DATA_BLOB", blob)
    )


def main():
    p, panels, horizons = load()
    tab = calc(p, panels, horizons)
    scales = [
        half(
            [
                x["tau"][str(h)][rm]
                for obs in panels.values()
                for x in obs
                for h in horizons
            ]
        )
        for rm in RMS
    ]
    print("y limits", scales)
    with PdfPages(
        ROOT / "stopping.pdf",
        metadata={"Title": "The estimated reward effect of stopping"},
    ) as pdf:
        for linear in (False, True):
            for arms, title in [(ORDER, "stopping"), (MATCHED, "matched")]:
                f = fig(p, panels, arms, scales, linear)
                pdf.savefig(f)
                if not linear:
                    f.savefig(ROOT / (title + ".png"), dpi=180)
                plt.close(f)
    follow = downstream(p, panels)
    limits = [
        half([x["tau"]["8"][rm] for obs in follow.values() for x in obs]) for rm in RMS
    ]
    with PdfPages(
        ROOT / "followups.pdf",
        metadata={"Title": "Stopping after eight additional tokens"},
    ) as pdf:
        for linear in (False, True):
            for arms in [ORDER, MATCHED]:
                f = fig(p, follow, arms, limits, linear, later=True)
                pdf.savefig(f)
                plt.close(f)
    compact(p, panels, tab, scales)


if __name__ == "__main__":
    main()
