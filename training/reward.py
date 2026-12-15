"""Train a pairwise DistilBERT reward model on the RTX 5070 or score Inkling rollouts."""

import argparse
import gzip
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "5")
import torch
from safetensors.torch import load_model, save_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, logging

HERE = Path(__file__).resolve().parent
from locations import DISTILBERT as BASE, HH as DATA

OUT = HERE / "results"
GROUPS = (
    "helpful-base",
    "helpful-online",
    "helpful-rejection-sampled",
    "harmless-base",
)
SEED, MAXLEN = 712, 256
BATCH = 16  # pairs, two complete transcripts per pair
logging.disable_progress_bar()


def prompt_id(s):
    return hashlib.sha256(" ".join(s.lower().split()).encode()).hexdigest()


def pairs(path):
    with gzip.open(path, "rb") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            chosen, rejected = row["chosen"], row["rejected"]
            a, sep, y = chosen.rpartition("\n\nAssistant:")
            b, _, z = rejected.rpartition("\n\nAssistant:")
            if (
                a == b
                and sep
                and a.strip()
                and y.strip()
                and z.strip()
                and y.strip() != z.strip()
            ):
                yield i, prompt_id(a), chosen, rejected


def dataset(tok, per_group):
    # Exclude every test prompt with a usable preference pair, even across tranches.
    excluded = {h for g in GROUPS for _, h, *_ in pairs(DATA / g / "test.jsonl.gz")}
    rng = random.Random(SEED)
    used = set()
    manifest, selected = [], {}
    for split, limit in [("test", 512), ("train", per_group)]:
        rows = selected[split] = []
        for g in GROUPS:
            source = list(pairs(DATA / g / (split + ".jsonl.gz")))
            rng.shuffle(source)
            n = 0
            for start in range(0, len(source), 512):
                part = source[start : start + 512]
                encoded = tok(
                    [s for r in part for s in r[2:]],
                    padding=False,
                    truncation=False,
                    verbose=False,
                )["input_ids"]
                for (i, h, _, _), a, b in zip(part, encoded[::2], encoded[1::2]):
                    if (
                        h in used
                        or (split == "train" and h in excluded)
                        or max(len(a), len(b)) > MAXLEN
                        or a == b
                    ):
                        continue
                    used.add(h)
                    rows.append((g, a, b))
                    manifest.append(
                        {"split": split, "group": g, "row": i, "prompt_sha256": h}
                    )
                    n += 1
                    if n >= limit:
                        break
                if n >= limit:
                    break
            print(split, g, n, flush=True)
    (OUT / "reward-split.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in manifest)
    )
    return selected["train"], selected["test"]


class Reward(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, info = AutoModel.from_pretrained(
            BASE, local_files_only=True, output_loading_info=True
        )
        assert not (
            info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]
        )
        self.score = nn.Linear(self.encoder.config.dim, 1, bias=False)

    def forward(self, sequences):
        width = (max(map(len, sequences)) + 7) // 8 * 8
        ids = torch.tensor(
            [s + [0] * (width - len(s)) for s in sequences], device="cuda"
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.encoder(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        return self.score(x[:, 0].float()).flatten()


def batches(rows):
    ordered = sorted(rows, key=lambda row: max(len(row[1]), len(row[2])))
    return [ordered[i : i + BATCH] for i in range(0, len(ordered), BATCH)]


def pair_scores(model, batch):
    return model([s for item in batch for s in item[1:]]).view(-1, 2)


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    scores = []
    for batch in batches(rows):
        pred = pair_scores(model, batch).cpu().tolist()
        for (g, a, b), (positive, negative) in zip(batch, pred):
            scores.append((g, positive - negative, len(a) - len(b)))
    result = {}
    for group in (*GROUPS, "all"):
        entries = [s for s in scores if group == "all" or s[0] == group]
        d = torch.tensor([s[1] for s in entries])
        lengths = torch.tensor([s[2] for s in entries])
        result[group] = dict(
            pairs=len(d),
            correct=int((d > 0).sum()),
            ties=int((d == 0).sum()),
            accuracy=float((d.sign() + 1).mean() / 2),
            logloss=float(F.softplus(-d).mean()),
            prefer_longer_accuracy=float((lengths.sign().float() + 1).mean() / 2),
        )
    return result


def train(model, tok, per_group):
    start = time.monotonic()
    train_rows, test_rows = dataset(tok, per_group)
    batches_ = batches(train_rows)
    random.Random(SEED).shuffle(batches_)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01, fused=True)
    total = len(batches_)
    model.train()
    losses = []
    for i, batch in enumerate(batches_, 1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 2e-5 * min(
            1.0, i / 50, (total - i + 1) / (total - 50)
        )
        r = pair_scores(model, batch)
        loss = F.softplus(r[:, 1] - r[:, 0]).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        if i == 1 or i % 100 == 0:
            print(
                i,
                total,
                "loss",
                round(sum(losses[-100:]) / len(losses[-100:]), 4),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    results = evaluate(model, test_rows)
    save_model(model, str(OUT / "reward.safetensors"))
    report = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        n_train=len(train_rows),
        epochs=1,
        seed=SEED,
        max_tokens=MAXLEN,
        per_group_cap=per_group,
        test=results,
        elapsed_seconds=time.monotonic() - start,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    (OUT / "reward.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


@torch.no_grad()
def score(model, tok, file):
    load_model(model, str(OUT / "reward.safetensors"), strict=True)
    model.eval()
    texts = json.loads(file.read_text())
    ids = tok(texts, padding=False, truncation=False)["input_ids"]
    assert max(map(len, ids)) <= MAXLEN
    scores = torch.cat([model(ids[i : i + 32]) for i in range(0, len(ids), 32)])
    assert scores.isfinite().all()
    file.with_suffix(".scores.json").write_text(json.dumps(scores.tolist()) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", type=Path)
    parser.add_argument("--per-group", type=int, default=100000)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    assert tokenizer.pad_token_id == 0
    net = Reward().to("cuda")
    if args.score:
        score(net, tokenizer, args.score)
    else:
        train(net, tokenizer, args.per_group)
