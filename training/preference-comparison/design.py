"""Freeze sample IDs and endpoints before fitting Inkling policies. Run with either Python."""

import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
from locations import INKLING as ROOT, HH, DOLLY

OUT = HERE / "results"
CACHE = HERE / "cache"
ORIG = PILOT / "results"
NTRAIN, NCAL, SEED, LIMIT = 4096, 256, 27183, 32
# One shared coefficient in raw Bradley-Terry logit units.
BETA = 0.1
KL_TARGET = 0.03
GROUPS = (
    "helpful-base",
    "helpful-rejection-sampled",
    "helpful-online",
    "harmless-base",
)
ARMS = ("sft", "dpo", "ppo", "ppo_full")
ROUNDS = 8
NGEN = 128


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def rows():
    return list(map(json.loads, (OUT / "sample.jsonl").read_text().splitlines()))


def key(s):
    return hashlib.sha256(" ".join(s.lower().split()).encode()).hexdigest()


def raw(name):
    path = ORIG / (
        "reward-split.jsonl" if name == "train" else "modernbert/margins.jsonl"
    )
    selected = {
        (r["group"], r["row"]): r["prompt_sha256"]
        for r in map(json.loads, path.read_text().splitlines())
        if (r["split"] == "train") == (name == "train")
    }
    for g in GROUPS:
        with gzip.open(HH / g / f"{name}.jsonl.gz", "rb") as f:
            for i, line in enumerate(f):
                if (g, i) in selected:
                    a = json.loads(line)
                    prefix, sep, y = a["chosen"].rpartition("\n\nAssistant:")
                    q, _, z = a["rejected"].rpartition(sep)
                    h = selected.pop((g, i))
                    assert key(prefix) == h and prefix == q
                    yield g, i, h, prefix + sep, y, z
    assert not selected


def prepare():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    eos = read(ROOT / "generation_config.json")["eos_token_id"]

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    dolly = read(ORIG / "dolly.json")
    dolly_idx = {r["source_row"] for r in dolly["rows"]}
    excluded = {
        key("\n\nHuman: " + json.loads(l)["instruction"].strip())
        for i, l in enumerate(DOLLY.read_text().splitlines())
        if i in dolly_idx
    }
    old = read(ORIG / "ppo.json")
    excluded.update(
        key(r["prompt"].removesuffix("\n\nAssistant:"))
        for r in old["heldout"] + old["rounds"][0]["samples"]
    )
    rng = random.Random(SEED)
    selected = []
    sizes = {}
    for split in ("train", "test"):
        pool = []
        for g, i, h, p, a, b in raw(split):
            if h in excluded or p.count("Human:") != 1 or p.count("Assistant:") != 1:
                continue
            # Row 542 was used to illustrate odds in the earlier walkthrough.
            if (split, g, i) == ("test", "helpful-base", 542):
                continue
            x = encode(p)
            if len(x) > 32:
                continue
            y, z = encode(a), encode(b)
            if max(len(y), len(z)) >= LIMIT or y == z or not y or not z:
                continue
            if x + y != encode(p + a) or x + z != encode(p + b) or eos in (x + y + z):
                continue
            pool.append(
                {
                    "group": g,
                    "row": i,
                    "key": h,
                    "prompt": p,
                    "win": a,
                    "lose": b,
                    "x": x,
                    "w": y + [eos],
                    "l": z + [eos],
                }
            )
        rng.shuffle(pool)
        sizes[split] = len(pool)
        if split == "train":
            assert len(pool) >= NTRAIN + NCAL
            for j, r in enumerate(pool[: NTRAIN + NCAL]):
                r["part"] = "fit" if j < NTRAIN else "cal"
                selected.append(r)
        else:
            for r in pool:
                r["part"] = "test"
                selected.append(r)
    assert len({r["key"] for r in selected}) == len(selected)
    for i, r in enumerate(selected):
        r["id"] = i
    # Length strata let us batch similar prompts without padding the left edge.
    # The very same prompts and random numbers are used in both PPO branches.
    idx = rng.sample(range(NTRAIN), ROUNDS * 128)
    idx.sort(key=lambda i: len(selected[i]["x"]))
    blocks = [idx[j : j + 128] for j in range(0, len(idx), 128)]
    rng.shuffle(blocks)
    # Generate on the two helpful corpora with enough short questions.
    candidates = [
        r["id"]
        for r in selected
        if r["part"] == "test" and r["group"].startswith("helpful-")
    ]
    draw = rng.sample(candidates, NGEN)
    draw.sort(key=lambda i: len(selected[i]["x"]))
    sample = OUT / "sample.jsonl"
    sample.write_text("".join(json.dumps(r) + "\n" for r in selected))
    meta = {
        "seed": SEED,
        "eligible": sizes,
        "beta": BETA,
        "kl_cap": KL_TARGET,
        "max_actions": LIMIT,
        "counts": {
            s: dict(Counter(r["group"] for r in selected if r["part"] == s))
            for s in ("fit", "cal", "test")
        },
        "anchors": "Mean KL(policy || SFT) per token on both human answers, calibration prompts only",
        "primary": "Relative log odds of chosen over rejected vs SFT. Share positive, half credit for ties.",
        "secondary": "Mean log-odds shift, raw ranking, matched draws scored by withheld ModernBERT Base",
        "ppo_blocks": blocks,
        "draw_ids": draw,
        "sample_sha256": sha(sample),
        "sft_sha256": sha(ORIG / "sft.safetensors"),
        "source_split": sha(ORIG / "reward-split.jsonl"),
    }
    dump(OUT / "design.json", meta)
    print(meta["counts"], sizes)
    print(
        "tokens incl prompts",
        sum(2 * len(r["x"]) + len(r["w"]) + len(r["l"]) - 2 for r in selected),
    )
    print("generation", Counter(len(selected[j]["x"]) for j in draw))


if __name__ == "__main__":
    prepare()
