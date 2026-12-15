"""Compare full HH fine-tuning against a regularized pairwise logit on frozen CLS states."""

import json
import time
from collections import defaultdict

import numpy as np
import torch
from safetensors.torch import load_model
from torch import nn
from torch.nn import functional as F

import reward as rm


def read_rows(tok):
    select = defaultdict(dict)
    for line in (rm.OUT / "reward-split.jsonl").read_text().splitlines():
        r = json.loads(line)
        select[r["split"], r["group"]][r["row"]] = r["prompt_sha256"]
    rows = defaultdict(list)

    def flush(part, group, block):
        enc = tok(
            [s for pair in block for s in pair],
            padding=False,
            truncation=False,
            verbose=False,
        )["input_ids"]
        assert all(len(x) <= rm.MAXLEN for x in enc)
        rows[part].extend((group, a, b) for a, b in zip(enc[::2], enc[1::2]))
        block.clear()

    for (part, group), lines in select.items():
        block = []
        for i, h, a, b in rm.pairs(rm.DATA / group / (part + ".jsonl.gz")):
            if i in lines:
                expected = lines.pop(i)
                assert h == expected
                block.append((a, b))
                if len(block) == 1024:
                    flush(part, group, block)
        if block:
            flush(part, group, block)
        assert not lines
    recorded = json.loads((rm.OUT / "reward.json").read_text())
    assert len(rows["train"]) == recorded["n_train"]
    assert len(rows["test"]) == recorded["test"]["all"]["pairs"]
    return rows


@torch.inference_mode()
def features():
    start = time.monotonic()
    tok = rm.AutoTokenizer.from_pretrained(rm.BASE, local_files_only=True)
    model = rm.Reward().cuda().eval().requires_grad_(False)
    data = read_rows(tok)
    print("Read original examples", round(time.monotonic() - start, 1), flush=True)
    # Keep the original padding and precision, taking the 768 CLS coordinates before the head.
    model.score = nn.Identity()
    out = {}
    for part in ["train", "test"]:
        rows = sorted(data[part], key=lambda r: max(len(r[1]), len(r[2])))
        diff = []
        labels = []
        for j in range(0, len(rows), 64):
            batch = rows[j : j + 64]
            z = model([s for r in batch for s in r[1:]]).reshape(len(batch), 2, 768)
            diff.append((z[:, 0] - z[:, 1]).cpu())
            labels.extend(r[0] for r in batch)
            if j % 16384 == 0:
                print(part, j, round(time.monotonic() - start, 1), flush=True)
        out[part] = torch.cat(diff)
        if part == "test":
            out["groups"] = labels
    model.score = nn.Linear(768, 1, bias=False).cuda()
    load_model(model, str(rm.OUT / "reward.safetensors"), strict=True)
    model.eval()
    pred = [
        rm.pair_scores(model, rows[i : i + rm.BATCH]).cpu()
        for i in range(0, len(rows), rm.BATCH)
    ]
    pred = torch.cat(pred)
    out["tuned"] = pred[:, 0] - pred[:, 1]
    recorded = json.loads((rm.OUT / "reward.json").read_text())
    assert int((out["tuned"] > 0).sum()) == recorded["test"]["all"]["correct"]
    return out


def solve(x, lambdas):
    """Conditional logit with no intercept, eta = (CLS_chosen - CLS_rejected) @ w.
    Full-batch preconditioned gradient steps, using the logistic Hessian bound X'X/(4n)+lambda*I.
    Each column uses a different lambda. The penalty is lambda/2 times squared L2 norm.
    """
    d = x.shape[1]
    gram = (x.T @ x) / (4 * len(x))
    eig, vec = torch.linalg.eigh(gram.double().cpu())
    eig, vec = eig.clamp_min(0).cuda().float(), vec.cuda().float()
    w = x.new_zeros(d, len(lambdas))
    for i in range(100):
        gradient = x.T @ ((x @ w).sigmoid() - 1) / len(x) + w * lambdas
        delta = vec @ ((vec.T @ gradient) / (eig[:, None] + lambdas))
        w -= delta
        if i % 5 == 0 and (delta * gradient).sum(0).max().item() < 1e-10:
            break
    print("iterations", i + 1, "residuals", (delta * gradient).sum(0).tolist())
    assert torch.isfinite(w).all() and (delta * gradient).sum(0).max().item() < 1e-7
    return w


def stats(z):
    return {
        "n": len(z),
        "correct": int((z > 0).sum()),
        "ties": int((z == 0).sum()),
        "accuracy": float((0.5 + 0.5 * z.sign()).mean()),
        "loss": float(F.softplus(-z).mean()),
    }


def compare(data):
    train = data["train"].cuda()
    generator = torch.Generator().manual_seed(712)
    order = torch.randperm(len(train), generator=generator).cuda()
    grid = torch.logspace(-1, -8, 8, device="cuda")
    w = solve(train[order[10000:]], grid)
    validation = F.softplus(-(train[order[:10000]] @ w)).mean(0)
    best = validation.argmin().item()
    print("Validation", validation.tolist(), best)
    coef = solve(train, grid[best : best + 1])[:, 0].cpu()
    frozen = data["test"] @ coef
    tuned = data["tuned"]
    print("Overall", stats(frozen), stats(tuned))
    by_group = {}
    for g in rm.GROUPS:
        mask = torch.tensor([k == g for k in data["groups"]])
        by_group[g] = {"frozen": stats(frozen[mask]), "tuned": stats(tuned[mask])}
    # Resample test prompts, preserving both models’ predictions for each prompt.
    paired = 0.5 * (tuned.sign() - frozen.sign()).numpy()
    ci = (
        np.random.default_rng(712)
        .choice(paired, size=(10000, len(paired)))
        .mean(axis=1)
    )
    return {
        "train": len(train),
        "validation_within_train": 10000,
        "grid": grid.tolist(),
        "validation_losses": validation.tolist(),
        "l2": float(grid[best]),
        "frozen": stats(frozen),
        "tuned": stats(tuned),
        "tuned_only_right": int((paired > 0).sum()),
        "frozen_only_right": int((paired < 0).sum()),
        "accuracy_difference": float(paired.mean()),
        "paired_ci": np.percentile(ci, [2.5, 97.5]).tolist(),
        "by_group": by_group,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(rm.SEED)
    report = compare(features())
    (rm.OUT / "frozen-baseline.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
