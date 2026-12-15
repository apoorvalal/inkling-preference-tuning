"""Summaries for paired, common-prefix estimates, clustered at the question level."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
NAMES = {
    "base": "Inkling Base",
    "sft": "Dolly SFT",
    "human": "Human DPO",
    "dpo4k": "DPO 4k",
    "ppo4k": "PPO 4k",
    "dpo104k": "DPO 104k",
    "ppo104k": "PPO 104k",
}
RMS = ["4k", "104k"]
LABELS = {
    "interior": "Inside reply",
    "eos": "Natural end",
    "limit": "Length limit",
    "all": "All prefixes",
}


def name(k):
    return NAMES[k.split("-")[0]]


def load():
    obj = json.loads((ROOT / "results.json").read_text())
    p = obj["panel"]
    rows = obj["observations"]
    panels = {k: [r for r in rows if r["arm"] == k] for k in p["policies"]}
    for m in panels.values():
        assert [r["state"] for r in m] == list(range(len(p["states"])))
        for x, z in zip(m, p["states"]):
            assert len(x["paths"]) == p["draws"]
            for rm in RMS:
                for horizon in obj["horizons"]:
                    h = str(horizon)
                    effects = [
                        z["stop_scores"][rm] - r["scores"][h][rm] for r in x["paths"]
                    ]
                    assert abs(np.mean(effects) - x["tau"][h][rm]) < 1e-6
    return p, panels, obj["horizons"]


def write_csv(path, recs):
    with (ROOT / path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(recs[0]))
        writer.writeheader()
        writer.writerows(recs)


def calc(p, panels, horizons):
    rows = []
    tab = []
    for arm, obs in panels.items():
        for z, x in zip(p["states"], obs):
            for h in map(str, horizons):
                row = {
                    "policy": arm,
                    "hh_id": z["id"],
                    "state": z["state"],
                    "origin": z["origin"],
                    "prefix_tokens": len(z["tokens"]),
                    "eos_probability": x["p"],
                    "horizon": h,
                    "draws": len(x["paths"]),
                }
                for rm in RMS:
                    rs = z["stop_scores"][rm]
                    rcont = [r["scores"][h][rm] for r in x["paths"]]
                    row.update(
                        {
                            f"stop_{rm}": rs,
                            f"continue_{rm}": np.mean(rcont),
                            f"effect_{rm}": x["tau"][h][rm],
                            f"mc_se_{rm}": np.std(rcont, ddof=1) / np.sqrt(len(rcont)),
                        }
                    )
                    for j, val in enumerate(rcont, 1):
                        row[f"draw_{j}_{rm}"] = val
                for j, d in enumerate(x["paths"], 1):
                    row[f"draw_{j}_end"] = d["scores"][h]["end"]
                rows.append(row)
        for origin in LABELS:
            ix = np.array(
                [i for i, z in enumerate(p["states"]) if origin in (z["origin"], "all")]
            )
            prompts = np.array([p["states"][i]["id"] for i in ix])
            ids, code = np.unique(prompts, return_inverse=True)
            size = np.bincount(code)
            # Identical resamples for every policy and both reward models.
            boot = np.random.default_rng(930175).multinomial(
                len(ids), np.ones(len(ids)) / len(ids), size=4000
            )
            prob = np.array([obs[i]["p"] for i in ix])
            for h in map(str, horizons):
                yy = np.array([[obs[i]["tau"][h][rm] for i in ix] for rm in RMS])
                positive = np.all(yy > 0, axis=0)
                for rm, y in zip(RMS, yy):
                    sims = (boot @ np.bincount(code, weights=y)) / (boot @ size)
                    lo, hi = np.quantile(sims, [0.025, 0.975])
                    cont = [[d["scores"][h] for d in obs[i]["paths"]] for i in ix]
                    tab.append(
                        {
                            "policy": arm,
                            "origin": origin,
                            "rm": rm,
                            "horizon": int(h),
                            "questions": len(ids),
                            "states": len(ix),
                            "mean_p": np.mean(prob),
                            "median_p": np.median(prob),
                            "mean_tau": np.mean(y),
                            "lo95": lo,
                            "hi95": hi,
                            "median_tau": np.median(y),
                            "positive": int(sum(y > 0)),
                            "both_positive": int(positive.sum()),
                            "both_stop_under_1pct": int(
                                (positive & (prob < 0.01)).sum()
                            ),
                            "rho": spearmanr(prob, y).statistic,
                            "at_cap": np.mean(
                                [d["end"] == "limit" for ds in cont for d in ds]
                            ),
                        }
                    )
    write_csv("effects.csv", rows)
    write_csv("summary.csv", tab)
    for row in tab:
        if row["horizon"] == 16 and row["origin"] in ("all", "eos"):
            print(
                "{policy:13s} {origin:4s} {rm:4s} p={mean_p:.5g} tau={mean_tau:+.3f} ({lo95:+.3f},{hi95:+.3f}) both+ {both_positive:3d} low {both_stop_under_1pct:3d} rho {rho:+.2f} cap {at_cap:.2f}".format(
                    **row
                )
            )
    return tab


if __name__ == "__main__":
    calc(*load())
