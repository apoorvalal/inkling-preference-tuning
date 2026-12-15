"""Score the original HH test sample, remaining eligible prompts, and saved Inkling draws."""

import json
from collections import Counter

import numpy as np
import torch
from safetensors.torch import load_model

import reward as rm
from modern_data import OUT, SPLIT, manifest, sha, texts
from modern_score import score

NAMES = ("distilbert", "base", "large", "mean")


def comparisons(tok):
    """One pair per unseen prompt, keeping the original DistilBERT eligibility rule."""
    primary = manifest("test")
    used = {r["prompt_sha256"] for r in manifest("train") + primary}
    assert len(used) == 104551 + 1886
    extra, replies = [], []
    for group in rm.GROUPS:
        pairs = list(rm.pairs(rm.DATA / group / "test.jsonl.gz"))
        ids = tok(
            [s for _, _, a, b in pairs for s in (a, b)],
            padding=False,
            truncation=False,
            verbose=False,
        )["input_ids"]
        for (row, key, chosen, rejected), a, b in zip(pairs, ids[::2], ids[1::2]):
            if key in used or a == b or max(len(a), len(b)) > rm.MAXLEN:
                continue
            used.add(key)
            extra.append(
                {"split": "extra", "group": group, "row": row, "prompt_sha256": key}
            )
            replies.append((chosen, rejected))
    print("extra pairs", Counter(row["group"] for row in extra))
    return primary + extra, texts("test") + replies


@torch.inference_mode()
def distilbert(tok, pairs):
    model = rm.Reward().cuda().eval()
    load_model(model, str(rm.OUT / "reward.safetensors"), strict=True)
    ids = tok(
        [s for p in pairs for s in p], padding=False, truncation=False, verbose=False
    )["input_ids"]
    rows = list(zip(range(len(pairs)), ids[::2], ids[1::2]))
    out = np.zeros(len(rows))
    for batch in rm.batches(rows):
        z = rm.pair_scores(model, batch)
        out[[r[0] for r in batch]] = (z[:, 0] - z[:, 1]).cpu().numpy()
    return out


def stats(margin):
    assert np.isfinite(margin).all()
    return {
        "pairs": len(margin),
        "correct": int((margin > 0).sum()),
        "ties": int((margin == 0).sum()),
        "accuracy": float((1 + np.sign(margin).mean()) / 2),
        "logloss": float(np.logaddexp(0, -margin).mean()),
    }


def paired(a, b):
    """Percentile bootstrap over distinct prompts. Both models see the same resampled indices."""
    wins = (np.sign(a) - np.sign(b)) / 2
    loss = np.logaddexp(0, -a) - np.logaddexp(0, -b)
    rng = np.random.default_rng(rm.SEED)
    samples = np.empty((10000, 2))
    for block in np.split(samples, 100):
        idx = rng.integers(len(a), size=(len(block), len(a)))
        block[:, 0] = wins[idx].mean(axis=1)
        block[:, 1] = loss[idx].mean(axis=1)
    q = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        "accuracy_gain": float(wins.mean()),
        "accuracy_ci95": q[:, 0].tolist(),
        "loss_difference": float(loss.mean()),
        "loss_ci95": q[:, 1].tolist(),
        "improved": int(sum(wins > 0)),
        "worsened": int(sum(wins < 0)),
    }


def summary(rows, margins):
    cohorts = np.array([r["split"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    result = {}
    for sample in ("test", "extra", "all"):
        mask = (cohorts == sample) if sample != "all" else np.ones(len(rows), bool)
        z = {k: v[mask] for k, v in margins.items()}
        group_scores = {
            g: {k: stats(v[mask & (groups == g)]) for k, v in margins.items()}
            for g in rm.GROUPS
            if (mask & (groups == g)).any()
        }
        model_scores = {k: stats(v) for k, v in z.items()}
        result[sample] = {
            "models": model_scores,
            "groups": group_scores,
            "vs_distilbert": {k: paired(z[k], z["distilbert"]) for k in NAMES[1:]},
            "large_vs_base": paired(z["large"], z["base"]),
        }
        print(sample, model_scores)
    return result


def inkling(samples, raw):
    # PPO was trained with DistilBERT. These are scores of the same saved responses.
    matched = {}
    for i, row in enumerate(samples):
        key = (row["prompt"], row["draw"])
        matched.setdefault(key, {})[row["policy"]] = i
    assert len(matched) == 40 and all(
        set(x) == {"sft", "ppo", "base"} for x in matched.values()
    )
    results = {}
    for name, scores in raw.items():
        d = np.array([scores[r["ppo"]] - scores[r["sft"]] for r in matched.values()])
        results[name] = {
            "ppo": int(sum(d > 0)),
            "sft": int(sum(d < 0)),
            "tie": int(sum(d == 0)),
        }
    return results


def run():
    torch.set_num_threads(3)
    for size in NAMES[1:3]:
        meta = json.loads((OUT / f"{size}-train.json").read_text())
        assert meta["manifest_sha256"] == sha(SPLIT)
        assert meta["checkpoint_sha256"] == sha(OUT / f"{size}.safetensors")
    tok = rm.AutoTokenizer.from_pretrained(rm.BASE, local_files_only=True)
    rows, pairs = comparisons(tok)
    n = len(manifest("test"))
    assert n == 1886 and len(rows) == len(pairs) == 5564
    d = np.concatenate([distilbert(tok, part) for part in (pairs[:n], pairs[n:])])
    reference = json.loads((rm.OUT / "reward.json").read_text())["test"]["all"]
    check = stats(d[:n])
    assert check["correct"] == reference["correct"]
    assert abs(check["logloss"] - reference["logloss"]) < 1e-6
    margins = {"distilbert": d}
    inputs = [s for p in pairs for s in p]
    draws = json.loads((rm.OUT / "evaluation-5.json").read_text())["samples"]
    rollouts = [r["prompt"] + r["reply"] for r in draws]
    raw = {"distilbert": np.array([r["reward"] for r in draws])}
    for size in ("base", "large"):
        print("scoring", size)
        z = score(size, inputs + rollouts)
        hh = np.array(z[: len(inputs)]).reshape(-1, 2)
        margins[size] = hh[:, 0] - hh[:, 1]
        raw[size] = np.array(z[len(inputs) :])
    for table in (margins, raw):
        table["mean"] = (table["base"] + table["large"]) / 2
    report = summary(rows, margins)
    report["inkling"] = inkling(draws, raw)
    print("original Inkling draws", report["inkling"])
    with (OUT / "margins.jsonl").open("w") as file:
        for i, row in enumerate(rows):
            values = {k: float(v[i]) for k, v in margins.items()}
            file.write(json.dumps({**row, **values}, allow_nan=False) + "\n")
    (OUT / "inkling-scores.json").write_text(
        json.dumps({k: v.tolist() for k, v in raw.items()}, indent=2, allow_nan=False)
        + "\n"
    )
    (OUT / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
