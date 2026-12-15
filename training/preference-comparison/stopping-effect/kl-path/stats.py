"""Spearman correlations, paired by question over all policies and both evaluators."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
PPO = ["ppo4k", "ppo104k"]
DPO = ["human", "dpo4k", "dpo104k"]
ARMS = DPO + PPO
RMS = ["4k", "104k"]
SEED = 930175
REPS = 4000


def read(name):
    return json.loads((ROOT / name).read_text())


def save(name, rows, dest=ROOT):
    with (dest / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bootrank(x, index):
    # Rerank inside each resample including ties induced by picking a question twice.
    a = rankdata(x[index], axis=1, method="average")
    a -= a.mean(1, keepdims=True)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def interval(b):
    l, u = np.quantile(b, [0.025, 0.975])
    return {"lo": l, "hi": u}


def main():
    panel = read("panel.json")
    items = read("measurements.json")
    prev = {
        (r["policy"], r["rm"], int(r["horizon"]), r["origin"]): float(r["rho"])
        for r in csv.DictReader((ROOT.parent / "summary.csv").read_text().splitlines())
    }
    table, contrasts = compute(panel, items, prev)
    save("correlations.csv", [r for r in table if r["source"] != "repeat"])
    save("repeat.csv", [r for r in table if r["tag"] in ("sft", "check")])
    save("paired.csv", contrasts)


def compute(panel, items, prev, export_prefixes=True):
    metrics = panel["points"]
    states = panel["states"]
    assert len(states) == 180
    obs = {k: [r for r in items["rows"] if r["policy"] == k] for k in metrics}
    assert all([r["state"] for r in data] == list(range(180)) for data in obs.values())
    table = []
    contrasts = []
    for origin in ["all", "eos", "interior", "limit"]:
        ids = np.array(
            [i for i, z in enumerate(states) if origin in ("all", z["origin"])]
        )
        qid = np.array([states[i]["id"] for i in ids])
        uq = np.unique(qid)
        lookup = np.array([np.where(qid == s)[0] for s in uq])
        n = len(uq)
        index = lookup[np.random.default_rng(SEED).integers(n, size=(REPS, n))].reshape(
            REPS, len(ids)
        )
        sims = {}
        corr = {}
        sft_p = np.array([obs["sft"][i]["p"] for i in ids])
        sft_tau = {
            (h, m): np.array([obs["sft"][i]["tau"][str(h)][m] for i in ids])
            for h in items["horizons"]
            for m in RMS
        }
        bsp = bootrank(sft_p, index)
        bst = {k: bootrank(v, index) for k, v in sft_tau.items()}
        for k, values in obs.items():
            m = metrics[k]
            selected = [values[i] for i in ids]
            p = np.array([r["p"] for r in selected])
            assert np.isfinite(p).all() and min(p) > 0
            bp = bootrank(p, index)
            for h in items["horizons"]:
                for rm in RMS:
                    y = np.array([v["tau"][str(h)][rm] for v in selected])
                    rho = spearmanr(p, y).statistic
                    if (k, rm, h, origin) in prev:
                        assert abs(rho - prev[k, rm, h, origin]) < 1e-9
                    by = bootrank(y, index)
                    draws = np.einsum("ij,ij->i", bp, by)
                    assert (
                        abs(draws[0] - spearmanr(p[index[0]], y[index[0]]).statistic)
                        < 1e-12
                    )
                    sims[k, h, rm] = draws
                    corr[k, h, rm] = rho
                    diagnostics = {}
                    for label, xx, yy, bx, byy in [
                        ("sft_tau", p, sft_tau[h, rm], bp, bst[h, rm]),
                        ("sft_p", sft_p, y, bsp, by),
                    ]:
                        diagnostics["rho_" + label] = spearmanr(xx, yy).statistic
                        for key, v in interval(np.einsum("ij,ij->i", bx, byy)).items():
                            diagnostics[key + "_" + label] = v
                    table.append(
                        dict(
                            tag=k,
                            policy=m["family"],
                            source=m["stage"],
                            step=m["step"],
                            kl=m["kl"],
                            rm=rm,
                            horizon=h,
                            origin=origin,
                            questions=n,
                            prefixes=len(p),
                            rho=rho,
                            **interval(draws),
                            mean_eos=float(p.mean()),
                            median_eos=float(np.median(p)),
                            mean_tau=float(y.mean()),
                            **diagnostics,
                        )
                    )

        def trajectory(f):
            return [
                k
                for k, v in metrics.items()
                if v["family"] == f and v["stage"] in ("endpoint", "saved", "replayed")
            ]

        def compare(d, p, comparison, origin=origin, corr=corr, sims=sims):
            for h in items["horizons"]:
                for rm in RMS:
                    contrasts.append(
                        dict(
                            comparison=comparison,
                            origin=origin,
                            horizon=h,
                            rm=rm,
                            left=d,
                            right=p,
                            kl_left=metrics[d]["kl"],
                            kl_right=metrics[p]["kl"],
                            rho_left=corr[d, h, rm],
                            rho_right=corr[p, h, rm],
                            difference=corr[d, h, rm] - corr[p, h, rm],
                            **interval(sims[d, h, rm] - sims[p, h, rm]),
                        )
                    )

        for a in DPO:
            for b in PPO:
                for pk in trajectory(b):
                    dk = min(
                        trajectory(a),
                        key=lambda k: abs(metrics[pk]["kl"] - metrics[k]["kl"]),
                    )
                    if abs(metrics[pk]["kl"] - metrics[dk]["kl"]) <= 0.075:
                        compare(dk, pk, "nearest")
                compare(a + "-equal", b + "-equal", "interpolated")
        for a in ARMS:
            for k in trajectory(a):
                compare(k, "sft", "reference")
        print("analyzed", origin, n, len(table), flush=True)
    if not export_prefixes:
        return table, contrasts
    save(
        "prefix-effects.csv",
        [
            dict(
                tag=k,
                prefix=i,
                question=states[i]["id"],
                origin=states[i]["origin"],
                p=r["p"],
                **{
                    f"tau_{h}_{rm}": r["tau"][str(h)][rm]
                    for h in items["horizons"]
                    for rm in RMS
                },
            )
            for k, items0 in obs.items()
            if k != "check"
            for i, r in enumerate(items0)
        ],
    )
    return table, contrasts


if __name__ == "__main__":
    main()
