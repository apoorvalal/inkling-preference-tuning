"""Draw all panels from the per-checkpoint statistics. No curve fitting."""

import csv
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE
INK = "#14293f"
SUB = "#4c6373"
PALE = "#e0e7e9"
TEAL = "#006f68"
RMS = ["4k", "104k"]
ARM = {
    "human": ("Human DPO", "#8251a3", "D"),
    "dpo4k": ("DPO 4k", "#bc451b", "o"),
    "ppo4k": ("PPO 4k", "#006aaa", "s"),
    "dpo104k": ("DPO 104k", "#b37705", "o"),
    "ppo104k": ("PPO 104k", "#008171", "s"),
    "sft": ("Dolly SFT", INK, "o"),
    "base": ("Base", "#586771", "X"),
}
FAMILIES = list(ARM)[:5]
mpl.rcParams.update(
    {
        "font.family": "IBM Plex Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
)


def rows(fn):
    with (ROOT / fn).open() as f:
        return [
            {
                k: float(v)
                if k.startswith(
                    ("rho", "lo", "hi", "kl", "mean", "median", "difference")
                )
                else int(v)
                if k in ("step", "horizon", "prefixes", "questions")
                else v
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
            if r.get("source") != "repeat"
        ]


def page(num, title, description):
    fig = plt.figure(figsize=(12, 9.1))
    line = Line2D(
        [0.067, 0.957], [0.967, 0.967], transform=fig.transFigure, lw=2.2, c=TEAL
    )
    fig.add_artist(line)
    fig.text(
        0.065,
        0.937,
        "INKLING 2 MINI     /     STOPPING DECISIONS",
        fontsize=10,
        color=TEAL,
        weight="bold",
    )
    fig.text(0.957, 0.937, f"{num}   /   3", ha="right", color=SUB)
    fig.text(0.064, 0.89, title, fontsize=21, family="DejaVu Serif")
    fig.text(0.066, 0.855, description, color=SUB, fontsize=11.4)
    return fig


def foot(fig, t1, t2):
    fig.add_artist(
        Line2D(
            [0.065, 0.957],
            [0.095, 0.095],
            transform=fig.transFigure,
            lw=0.8,
            c="#bfced3",
        )
    )
    fig.text(0.066, 0.065, t1, fontsize=10.1, color=SUB)
    fig.text(0.066, 0.037, t2, fontsize=10.1, color=SUB)


def style(a):
    name, c, m = ARM[a]
    return {
        "color": c,
        "marker": m,
        "ms": 6.7 if a in ("base", "sft") else 5.6 if a != "human" else 5.4,
        "lw": 1.8 if a in FAMILIES else 0,
        "ls": (0, (4, 2.2)) if a.startswith("ppo") else "-",
        "markeredgewidth": 0.8,
        "markeredgecolor": "white",
        "label": name,
    }


def paths(data):
    fig = page(
        1,
        "Stopping decisions and divergence from SFT",
        "Spearman correlation between EOS probability and the estimated reward gain from stopping at the same prefix.",
    )
    fig.legend(
        handles=[Line2D([0], [0], **style(a)) for a in ARM],
        ncol=7,
        loc="upper center",
        bbox_to_anchor=(0.511, 0.838),
        handlelength=2.2,
        columnspacing=1.8,
        handletextpad=0.45,
        borderpad=0,
        frameon=False,
        fontsize=10.7,
    )
    ceiling = max(r["kl"] for r in data if r["policy"].startswith("ppo"))
    for j, rm in enumerate(RMS):
        d = [r for r in data if r["rm"] == rm and r["source"] != "interpolation"]
        ref = next(r for r in d if r["policy"] == "sft")
        x0 = 0.109 + 0.461 * j
        fig.text(
            x0 + 0.188,
            0.755,
            f"Reward model trained on {rm} pairs",
            ha="center",
            size=13.3,
            weight="bold",
        )
        for zoom in [True, False]:
            y0 = 0.491 if zoom else 0.181
            ax = fig.add_axes([x0, y0, 0.385, 0.233])
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5)
            if zoom:
                ax.set_xticks(np.arange(0, 0.601, 0.1))
                ax.set_xlim(-0.012, 0.603)
                ax.set_yticks(np.arange(-0.4, 0.61, 0.1))
                ax.set_ylim(0.16, 0.62)
            else:
                ax.set_xticks([0, 1, 2, 3, 4, 5])
                ax.set_xlim(-0.095, 5.04)
                ax.set_yticks(np.arange(-0.4, 0.61, 0.2))
                ax.set_ylim(-0.36, 0.66)
                ax.axvspan(0, ceiling, color="#eef4f5", zorder=-2)
                ax.axvline(ceiling, color="#96afb8", ls=":", lw=1)
                ax.text(
                    ceiling + 0.1,
                    -0.305,
                    "PPO limit",
                    ha="left",
                    va="top",
                    color=SUB,
                    fontsize=9.3,
                )
            ax.grid(axis="y", color=PALE, lw=0.82)
            ax.axhline(0, color="#92a5b2", lw=1)
            if j == 0:
                ax.set_ylabel("Spearman ρ", fontsize=11, labelpad=8)
            for i, a in enumerate(FAMILIES):
                traj = sorted(
                    [
                        r
                        for r in d
                        if r["policy"] == a and (not zoom or r["kl"] <= ceiling)
                    ],
                    key=lambda z: z["step"],
                )
                trace = [ref] + traj
                ax.plot(
                    [r["kl"] for r in trace],
                    [r["rho"] for r in trace],
                    **style(a),
                    zorder=2 + 0.1 * i,
                )
            for r in d:
                if r["policy"] in ("sft", "base"):
                    ax.plot(r["kl"], r["rho"], **style(r["policy"]), zorder=5)
    fig.text(
        0.535,
        0.118,
        "KL from SFT  ·  nats per token",
        ha="center",
        fontsize=11.4,
        weight="bold",
    )
    foot(
        fig,
        "Top panels enlarge the PPO range shaded below. Lines connect checkpoints in training order. The base model is a separate reference.",
        "Each estimate uses 180 fixed prefixes from 90 questions and three continuations per prefix, with up to 16 additional tokens per continuation.",
    )
    return fig


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def contrast(data, pairs):
    by = {r["tag"]: r for r in data}
    fig = page(
        2,
        "DPO and PPO at similar distances from SFT",
        "Difference in Spearman correlations (DPO minus PPO). Negative values favor PPO. Bars give paired 95% intervals.",
    )
    tab = [
        r
        for r in pairs
        if r["comparison"] == "nearest"
        and r["left"].startswith("dpo")
        and r["left"][3:].split("-")[0] == r["right"][3:].split("-")[0]
    ]
    lim = math.ceil(10 * max(abs(r[k]) for r in tab for k in ("lo", "hi"))) / 10
    lim = max(0.4, lim)
    for i, f in enumerate(["4k", "104k"]):
        start = 0.505 - i * 0.36
        ys = [start + 0.237 - k * 0.032 for k in range(7)]
        fig.text(
            0.066,
            start + 0.293,
            f"Training reward model    /    {f} pairs",
            fontsize=12.6,
            weight="bold",
            color=TEAL,
        )
        keys = sorted(
            {r["right"] for r in tab if r["right"].startswith("ppo" + f)},
            key=lambda k: by[k]["step"],
        )
        assert len(keys) == 7
        pp = [next(r for r in tab if r["right"] == k) for k in keys]
        for x, label, vals in zip(
            [0.105, 0.18, 0.254, 0.322],
            ["PPO round", "DPO step", "PPO KL", "DPO KL"],
            [[str(by[r[k]]["step"]) for r in pp] for k in ["right", "left"]]
            + [[f"{r[k]:.3f}" for r in pp] for k in ["kl_right", "kl_left"]],
        ):
            fig.text(
                x,
                start + 0.266,
                label,
                color=SUB,
                ha="center",
                weight="bold",
                fontsize=10,
            )
            for y, val in zip(ys, vals):
                fig.text(x, y, val, ha="center", va="center", fontsize=10.8)
        for j, rm in enumerate(RMS):
            left = 0.38 + j * 0.302
            ax = fig.add_axes([left, start + 0.045 - 0.016, 0.213, 0.224])
            ax.set_xlim(-lim, lim)
            ax.set_xticks(np.arange(-0.4, 0.401, 0.2))
            ax.set_ylim(6.5, -0.5)
            ax.set_yticks([])
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", color=PALE, lw=0.7)
            ax.axvline(0, color="#8399a4", lw=1.15)
            fig.text(
                left + 0.125,
                start + 0.266,
                f"Evaluated by RM {rm}",
                color=SUB,
                ha="center",
                weight="bold",
                size=10.5,
            )
            for k, key in enumerate(keys):
                r = next(r for r in tab if r["right"] == key and r["rm"] == rm)
                c = ARM["dpo" + f][1] if r["difference"] > 0 else ARM["ppo" + f][1]
                ax.plot(
                    [r["lo"], r["hi"]], [k, k], color=c, lw=1.9, solid_capstyle="round"
                )
                ax.plot(r["difference"], k, color=c, marker="o", ms=7, mec="white")
                fig.text(
                    left + 0.264,
                    ys[k],
                    signed(r["difference"]),
                    ha="right",
                    va="center",
                    fontsize=10.7,
                    color=c,
                    weight="bold",
                )
    foot(
        fig,
        "Each PPO round is paired with the nearest sampled DPO checkpoint by KL within the same training reward model. The two KL values can differ.",
        "Pointwise percentile intervals resample the same 90 questions for both policies 4,000 times. The 16-token horizon and fitted policies are fixed.",
    )
    return fig


def chronological(data):
    fig = page(
        3,
        "DPO checkpoints in training order",
        "Mean EOS probability measures the level of stopping. The rank correlations describe which prefixes the policy favors for stopping.",
    )
    colors = ["#006aaa", "#bb451f"]
    handles = [
        Line2D(
            [0], [0], color=c, label="Evaluated by RM " + m, lw=2, marker=marker, ms=5
        )
        for c, m, marker in zip(colors, RMS, ["o", "s"])
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.84),
        ncol=2,
        frameon=False,
    )
    ceiling = max(r["kl"] for r in data if r["policy"].startswith("ppo"))
    for col, fam in enumerate(["human", "dpo4k", "dpo104k"]):
        series = {
            rm: sorted(
                [
                    r
                    for r in data
                    if r["rm"] == rm
                    and r["source"] != "interpolation"
                    and r["policy"] in ("sft", fam)
                ],
                key=lambda r: r["step"],
            )
            for rm in RMS
        }
        rows = series["4k"]
        n = len(rows)
        e1 = next(i for i, r in enumerate(rows) if r["step"] == 128)
        x0 = 0.106 + 0.294 * col
        fig.text(
            x0 + 0.129,
            0.758,
            ARM[fam][0],
            color=INK,
            weight="bold",
            size=13,
            ha="center",
        )
        for j, y in enumerate([0.581, 0.38, 0.18]):
            ax = fig.add_axes([x0, y, 0.261, 0.148])
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, labelsize=9.5)
            ax.set_xlim(-0.3, n - 0.7)
            ax.set_xticks([])
            ax.grid(axis="y", lw=0.8, c=PALE)
            ax.axvline(e1, c="#879aa5", ls=":", lw=1.2)
            if j == 0:
                ax.set_ylim(-0.17, 5.18)
                ax.set_yticks([0, 1, 2, 3, 4, 5])
                ax.axhspan(0, ceiling, color="#e1eeee", zorder=-1)
                ax.plot(
                    range(n),
                    [r["kl"] for r in rows],
                    color=INK,
                    marker="o",
                    ms=5.3,
                    mec="white",
                    mew=0.65,
                    lw=1.8,
                )
            elif j == 1:
                ax.set_ylim(-1, 32)
                ax.set_yticks([0, 10, 20, 30], ["0%", "10%", "20%", "30%"])
                ax.plot(
                    range(n),
                    [100 * r["mean_eos"] for r in rows],
                    color=TEAL,
                    marker="o",
                    ms=5.3,
                    mec="white",
                    mew=0.65,
                    lw=1.8,
                )
            else:
                ax.set_ylim(-0.36, 0.65)
                ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])
                ax.axhline(0, c="#92a5b2", lw=1)
                for k, rm in enumerate(RMS):
                    ax.plot(
                        range(n),
                        [r["rho"] for r in series[rm]],
                        color=colors[k],
                        marker=["o", "s"][k],
                        ms=5.1,
                        mec="white",
                        mew=0.65,
                        lw=1.6,
                    )
                ax.set_xticks(
                    range(n), [str(r["step"]) for r in rows], rotation=90, fontsize=8.8
                )
            if not col:
                ax.set_ylabel(
                    ["KL from SFT", "Mean EOS", "Spearman ρ"][j],
                    labelpad=9,
                    weight="bold",
                )
            else:
                ax.tick_params(labelleft=False)
    fig.text(
        0.531, 0.113, "DPO update number", ha="center", fontsize=11.4, weight="bold"
    )
    foot(
        fig,
        "Step 0 is Dolly SFT. Checkpoints are equally spaced here. The dotted line marks the end of epoch one. Shading shows the observed PPO range of KL.",
        "The mean probability of EOS and both rank correlations use the same 180 prefixes. Stopping gains use up to 16 additional tokens.",
    )
    return fig


def main():
    corr = rows("correlations.csv")
    paired = rows("paired.csv")
    primary = lambda r: r["origin"] == "all" and r["horizon"] == 16
    d = [r for r in corr if primary(r)]
    pp = [r for r in paired if primary(r)]
    assert len(d) == 120 and len({r["tag"] for r in d}) == 60
    with PdfPages(
        ROOT / "kl-path.pdf",
        metadata={"Title": "Stopping decisions and divergence from SFT"},
    ) as doc:
        for pagefn, args, out in [
            (paths, [d], "kl-path"),
            (contrast, [d, pp], "paired"),
            (chronological, [d], "updates"),
        ]:
            fig = pagefn(*args)
            fig.savefig(ROOT / (out + ".png"), dpi=180)
            doc.savefig(fig)
            plt.close(fig)
    tpl = (HERE / "explorer.in").read_text()
    if ROOT != HERE:
        tpl = tpl.replace(
            '<a href="../index.html">Original stopping experiment</a>', ""
        )
    payload = {
        "arms": ARM,
        "estimates": corr,
        "pairs": [r for r in paired if r["comparison"] == "nearest"],
    }
    (ROOT / "index.html").write_text(
        tpl.replace("/*PANEL*/", json.dumps(payload, separators=(",", ":")))
    )


if __name__ == "__main__":
    main()
