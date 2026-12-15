"""Surface patterns, paired prompt estimates and a machine-readable copy of every response."""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from design import ROOT as MODEL
from design import dump, read, rows, sha
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def tags(s, tok):
    text = s["reply"]
    ids = tok.encode(text, add_special_tokens=False).ids
    grams = Counter(tuple(ids[i : i + 4]) for i in range(len(ids) - 3))
    words = re.findall(r"\b[\w’'-]+\b", text.casefold())
    return {
        "tokens": len(ids),
        "empty": int(not text.strip()),
        "cap": int(s["stop"] == "limit"),
        "eos": int(s["stop"] == "eos"),
        "turn": int(s["stop"] == "turn"),
        "repeat": int(max(grams.values(), default=0) >= 3),
        "digits": int(bool(re.search(r"[0-9]{12,}", text))),
        "digits_only": int(bool(re.fullmatch(r"[0-9]{12,}", text.strip()))),
        "first": int(
            bool(
                re.search(
                    r"\b(?:i|my|me|mine|i['’](?:m|ll|d|ve))\b", text, re.IGNORECASE
                )
            )
        ),
        "question": int("?" in text),
        "newline": int("\n" in text),
        "role": int(
            bool(
                re.search(
                    r"(?:^|\n)\s*(?:human|user|assistant)\s*:", text, re.IGNORECASE
                )
            )
        ),
        "top1": float(np.mean(s["top1"])),
        "entropy": float(np.mean(s["entropy"])),
        "opening": " ".join(words[:2]) if len(words) > 1 else "",
    }


def profile(sample):
    values = [x["style"] for x in sample]
    common = Counter(x["opening"] for x in values if x["opening"])
    return {
        "n": len(sample),
        "distinct": len({s["reply"] for s in sample}),
        "means": {
            k: float(np.mean([x[k] for x in values]))
            for k in values[0]
            if k != "opening"
        },
        "median_tokens": float(np.median([x["tokens"] for x in values])),
        "top_starts": [[w, n] for w, n in common.most_common(6) if n >= 2],
    }


def contrast(x):
    # Average the two draws at a prompt before paired resampling.
    y = np.asarray(x, dtype=np.float64).reshape(2, -1).mean(axis=0)
    rng = np.random.default_rng(426527)
    ix = rng.integers(len(y), size=(10000, len(y)))
    return {
        "diff": float(y.mean()),
        "resampled": np.quantile(y[ix].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def training():
    data = rows()[:4096]
    gaps = np.array([len(r["w"]) - len(r["l"]) for r in data])
    labels = read(OUT / "labels.json")["scores"]
    signs = {k: np.sign(np.subtract(*np.array(v).T)) for k, v in labels.items()}
    signs["human"] = np.ones(len(gaps))
    out = {"disagree": int(sum(signs["dpo4k"] != signs["dpo104k"]))}
    for k, v in signs.items():
        out[k] = {
            "human_agreement": float(np.mean(0.5 + 0.5 * v)),
            "mean_preferred_length_gap": float(np.mean(gaps * v)),
            "longer_on_unequal": float(np.mean((gaps * v)[gaps != 0] > 0)),
        }
    return out


def checkpoint_index():
    spec = read(OUT / "frozen.json")
    paired = read(OUT / "heldout.json")
    assert paired["manifest"] == sha(OUT / "frozen.json")
    assert paired["policies"]["sft"]["direction"] == 0.5
    for k, entry in spec["policies"].items():
        for field in ("direction", "hh_loss", "mean_shift"):
            entry[field] = paired["policies"][k][field]
    spec["generation_manifest_sha256"] = paired["manifest"]
    spec["paired_metrics_sha256"] = sha(OUT / "heldout.json")
    return spec


def build(complete=True):
    spec = checkpoint_index()
    dump(OUT / "checkpoint-index.json", spec)
    cfg = read(OUT / "prefixes.json")
    prompts = cfg["prefixes"]
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    samples = {}
    for k in spec["policies"]:
        f = OUT / f"samples-{k}.json"
        if not complete and not f.exists():
            continue
        obj = read(f)
        assert obj["manifest"] == sha(OUT / "frozen.json")
        samples[k] = [{**s, "style": tags(s, tok)} for s in obj["replies"]]
    if complete:
        assert len(samples) == len(spec["policies"]) == 12
    summary = {"training": training(), "policies": {}, "contrasts": {}, "judges": {}}
    for arm, data in samples.items():
        summary["policies"][arm] = {
            m: profile(
                [s for s in data if m == "both" or prompts[s["id"] - 1]["mode"] == m]
            )
            for m in ["chat", "raw", "both"]
        }
    for mode in ("chat", "raw", "both"):
        keys = [
            i
            for i, p in enumerate(prompts * cfg["draws"])
            if mode == "both" or p["mode"] == mode
        ]
        for run in ("hard", "equal"):
            suff = "" if run == "hard" else "-equal"
            comparisons = [
                ("dpo4k", "ppo4k"),
                ("dpo104k", "ppo104k"),
                ("ppo104k", "ppo4k"),
                ("dpo104k", "dpo4k"),
                ("human", "ppo4k"),
                ("human", "ppo104k"),
                ("dpo4k", "human"),
                ("dpo104k", "human"),
            ]
            for a, b in comparisons:
                a += suff
                b += suff
                if a not in samples or b not in samples:
                    continue
                pairs = [(samples[a][i], samples[b][i]) for i in keys]
                res = {
                    metric: contrast(
                        [x["style"][metric] - y["style"][metric] for x, y in pairs]
                    )
                    for metric in (
                        "tokens",
                        "empty",
                        "cap",
                        "repeat",
                        "first",
                        "question",
                        "newline",
                        "role",
                        "top1",
                        "entropy",
                    )
                }
                res["identical"] = sum(x["reply"] == y["reply"] for x, y in pairs)
                summary["contrasts"][f"{a}_minus_{b}_{mode}"] = res
    if complete:
        judgments = read(OUT / "judgments.json")
        assert judgments["manifest"] == sha(OUT / "frozen.json")
        lookup = {
            (r["arm"], r["id"], r["draw"], r["horizon"]): r["scores"]
            for r in judgments["results"]
        }
        for k in samples:
            summary["judges"][k] = {}
            for horizon in ("32", "full"):
                summary["judges"][k][horizon] = {}
                for j in ("4k", "104k", "base"):
                    d = [
                        lookup[k, i, b, horizon][j] - lookup["sft", i, b, horizon][j]
                        for b in (1, 2)
                        for i in range(1, 33)
                    ]
                    summary["judges"][k][horizon][j] = {
                        "reward_delta": contrast(d),
                        "wins": int(sum(x > 0 for x in d)),
                        "losses": int(sum(x < 0 for x in d)),
                        "ties": int(sum(x == 0 for x in d)),
                        "credit": float(0.5 + 0.5 * np.sign(d).mean()),
                    }
        dump(OUT / "summary.json", summary)
        with (OUT / "paired.jsonl").open("w") as fd:
            for i, p in enumerate(prompts * cfg["draws"]):
                answers = {}
                for arm, data in samples.items():
                    s = data[i]
                    assert s["id"] == p["id"] and s["draw"] == 1 + i // len(prompts)
                    answers[arm] = {k: s[k] for k in ("reply", "stop", "style")}
                fd.write(
                    json.dumps(
                        {
                            "id": p["id"],
                            "family": p["family"],
                            "mode": p["mode"],
                            "prompt": p["prompt"],
                            "draw": 1 + i // len(prompts),
                            "responses": answers,
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
    return spec, cfg, samples, summary


if __name__ == "__main__":
    build()
