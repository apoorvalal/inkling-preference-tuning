"""Paired estimates over test prompts, conditional on each fitted policy."""

import csv
import json
import random

import numpy as np

from design import ARMS, BETA, OUT, SEED, dump, read, rows


def half(d):
    return (np.sign(d) + 1) / 2


def estimate(x):
    # Each HH pair belongs to one prompt. Bootstrap the same prompt for both arms.
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 1 and np.isfinite(x).all()
    idx = np.random.default_rng(SEED).integers(
        len(x), size=(10000, len(x)), dtype=np.int32
    )
    replicates = x[idx].mean(axis=1)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "ci": np.quantile(replicates, [0.025, 0.975]).tolist(),
    }


def margins(a):
    return a[:, 0] - a[:, 1]


def votes(d):
    return {
        "wins": int(sum(d > 0)),
        "losses": int(sum(d < 0)),
        "ties": int(sum(d == 0)),
        "credit": estimate(half(d)),
        "score_gap": estimate(d),
    }


def accuracy(d):
    return float(half(d).mean())


def stage_comparison(data, scores):
    """Two separate predictions on each HH pair. Keep all four outcomes paired."""
    base = np.array([r["sft"] for r in data])

    def change(k):
        return margins(np.array([r[k] for r in data]) - base)

    def logloss(z):
        return np.logaddexp(0, -z)

    metrics = {}
    for k in ("ppo", "ppo_full"):
        rm = np.array(scores[k]["human_margins"])
        d = change(k)
        metrics[k] = {
            "reward_correct": half(rm),
            "policy_correct": half(d),
            "policy_follows_reward": half(d * rm),
            "unscaled_follows_reward": half(change(k + "_raw") * rm),
            "reward_logloss": logloss(rm),
            "implicit_logloss": logloss(BETA * d),
            "policy_minus_reward": half(d) - half(rm),
        }
    comparisons = {
        name: {
            "ppo": estimate(a),
            "ppo_full": estimate(metrics["ppo_full"][name]),
            "full_minus_matched": estimate(metrics["ppo_full"][name] - a),
        }
        for name, a in metrics["ppo"].items()
    }
    comparisons["dpo_minus_matched_implicit_logloss"] = estimate(
        logloss(BETA * change("dpo")) - metrics["ppo"]["implicit_logloss"]
    )
    return comparisons


def preference_stats(data):
    base = np.array([r["sft"] for r in data])
    length = np.array([r["nw"] - r["nl"] for r in data])
    group = np.array([r["group"] for r in data])
    runs = {}
    shifts = {}
    for arm in ARMS:
        for method in [arm] if arm == "sft" else [arm, arm + "_raw"]:
            lp = np.array([r[method] for r in data])
            d = margins(lp - base)
            shifts[method] = d
            k = half(d)
            # Linear projection in a paired sample. The intercept is the estimated
            # average log-odds change at zero token-count difference.
            X = np.column_stack([np.ones(len(d)), length])
            b = np.linalg.lstsq(X, d, rcond=None)[0]
            resid = d - X @ b
            bread = np.linalg.inv(X.T @ X)
            cov = (
                bread
                @ (X.T @ (X * (resid**2)[:, None]))
                @ bread
                * len(d)
                / (len(d) - 2)
            )
            bins = {
                "shorter": length < 0,
                "same": length == 0,
                "longer": length > 0,
                "within_two": abs(length) <= 2,
                "helpful": group != "harmless-base",
                "harmless": group == "harmless-base",
            }
            runs[method] = {
                "accuracy": float(k.mean()),
                "positives": int(sum(d > 0)),
                "ties": int(sum(d == 0)),
                "negative": int(sum(d < 0)),
                "tilt": estimate(d),
                "raw_accuracy": accuracy(margins(lp)),
                "pair_logloss": float(np.logaddexp(0, -BETA * d).mean()),
                "win_logp_change": float((lp - base)[:, 0].mean()),
                "lose_logp_change": float((lp - base)[:, 1].mean()),
                "length_projection": {
                    "intercept": float(b[0]),
                    "slope": float(b[1]),
                    "hc1_se": np.sqrt(np.diag(cov)).tolist(),
                },
                "groups": {
                    g: {
                        "n": int(m.sum()),
                        "accuracy": float(k[m].mean()),
                        "tilt": float(d[m].mean()),
                    }
                    for g, m in bins.items()
                },
            }
    contrasts = {}
    for a, b in (
        ("dpo", "ppo"),
        ("dpo", "ppo_full"),
        ("ppo_full", "ppo"),
        ("dpo_raw", "ppo_raw"),
    ):
        shift = shifts[a] - shifts[b]
        d = half(shifts[a]) - half(shifts[b])
        contrasts[a + "_vs_" + b] = {
            "accuracy_diff": estimate(d),
            "tilt_diff": estimate(shift),
            "left_only": int(sum(d > 0)),
            "right_only": int(sum(d < 0)),
            "tied": int(sum(d == 0)),
            "larger_tilt": estimate(half(shift)),
            "near_equal": estimate(d[np.abs(length) <= 2]),
        }
    return runs, contrasts


def blinded_sheet(draws):
    rng = random.Random(SEED + 808)
    ballot = []
    order = []
    for i, r in enumerate(draws["dpo"]):
        a, b = r["reply"], draws["ppo"][i]["reply"]
        if a == b:
            continue
        flip = rng.randrange(2)
        question = (
            r["prompt"].removeprefix("\n\nHuman: ").removesuffix("\n\nAssistant:")
        )
        ballot.append(
            (
                r["id"],
                question,
                b if flip else a,
                a if flip else b,
                "B" if flip else "A",
            )
        )
    rng.shuffle(ballot)
    # JSON preserves multiline text without treating a reply as a spreadsheet formula.
    for j, (row, q, a, b, side) in enumerate(ballot, 1):
        order.append({"number": j, "id": row, "dpo": side})
    dump(OUT / "blind-key.json", order)
    dump(
        OUT / "blind.json",
        [
            {"number": j, "question": q, "A": a, "B": b, "vote": ""}
            for j, (_, q, a, b, _) in enumerate(ballot, 1)
        ],
    )


def generated(draws, scores):
    stats = {}
    for k, samples in draws.items():
        stats[k] = {
            "n": len(samples),
            "mean_actions": float(np.mean([len(r["actions"]) for r in samples])),
            "mean_words": float(np.mean([len(r["reply"].split()) for r in samples])),
            "empty": sum(not r["reply"].strip() for r in samples),
            **{
                s: sum(r["stop"] == s for r in samples)
                for s in ("limit", "turn", "eos")
            },
        }
    models = {}
    for judge, v in scores.items():
        z = {k: np.array(v["draws"][k]) for k in ARMS}
        pairs = {}
        for a, b in (
            ("dpo", "ppo"),
            ("dpo", "ppo_full"),
            ("ppo_full", "ppo"),
            ("dpo", "sft"),
            ("ppo", "sft"),
            ("ppo_full", "sft"),
        ):
            pairs[a + "_vs_" + b] = votes(z[a] - z[b])
        m = np.array(v["human_margins"])
        models[judge] = {
            "test_accuracy": accuracy(m),
            "test_logloss": float(np.logaddexp(0, -m).mean()),
            "comparisons": pairs,
        }
    return stats, models


def main():
    table = read(OUT / "test.json")
    arms, compare = preference_stats(table["rows"])
    d = read(OUT / "draws.json")["policies"]
    scores = read(OUT / "scores.json")
    samples, judges = generated(d, scores)
    blinded_sheet(d)
    all_rows = rows()
    fit = read(OUT / "distances.json")
    raw = table["metrics"]
    report = {
        "n": len(table["rows"]),
        "arms": arms,
        "paired": compare,
        "stages": stage_comparison(table["rows"], scores),
        "generation": samples,
        "judges": judges,
        "calibration": fit,
        "kl_test": {k: r["kl"] for k, r in raw.items()},
        "precision_check": table["crosscheck"],
    }
    p = OUT / "pairs.csv"
    with p.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "prompt_sha256",
                "source",
                "row",
                "chosen_tokens",
                "rejected_tokens",
                *[k + "_" + v for k in ARMS for v in ("chosen", "rejected", "tilt")],
                *[k + "_reward_margin" for k in scores],
            ]
        )
        for i, r in enumerate(table["rows"]):
            values = []
            for k in ARMS:
                delta = np.subtract(r[k], r["sft"])
                values.extend([*r[k], delta[0] - delta[1]])
            writer.writerow(
                [
                    all_rows[r["id"]]["key"],
                    r["group"],
                    r["row"],
                    r["nw"],
                    r["nl"],
                    *values,
                    *[v["human_margins"][i] for v in scores.values()],
                ]
            )
    dump(OUT / "summary.json", report)
    print(json.dumps({k: v["accuracy"] for k, v in arms.items()}, indent=2))
    print(compare["dpo_vs_ppo"])
    print("Withheld Base", judges["base"]["comparisons"]["dpo_vs_ppo"])


if __name__ == "__main__":
    main()
