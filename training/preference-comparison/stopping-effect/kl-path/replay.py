"""Reproduce the original DPO minibatch updates with activation checkpointing for a shared RTX."""

import os
import time
from pathlib import Path

import torch
from design import CACHE, NCAL, NTRAIN, OUT, dump, read, sha
from direct import margin
from packed import WEIGHTS
from safetensors import safe_open
from safetensors.torch import load_file, save_model
from settings import BETA, DPO_LR, SEED, load_policy, path
from settings import OUT as PREV
from supervised import CFG, logits
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent
WEI = ROOT / "steps"
ARMS = ["human", "dpo4k", "dpo104k"]
CHUNK = int(os.getenv("CHUNK", "192"))


def head():
    with safe_open(WEIGHTS, framework="pt") as f:
        w = f.get_tensor("model.llm.unembed.weight")[: CFG["unpadded_vocab_size"]]
        out = torch.empty_like(w, dtype=torch.float32, device="cuda")
        for src, dst in zip(w.split(2048), out.split(2048)):
            dst.copy_(src.cuda())
        return out


def states():
    s = load_file(str(CACHE / "features.safetensors"))
    assert s["ids"].tolist() == list(range(len(s["ids"])))
    ix = s["offsets"].tolist()
    h = s["h"][ix[2 * NTRAIN] : ix[2 * (NTRAIN + NCAL)]].cuda()
    assert len(h) == 8598
    return s, ix, h


def take(s, ix, b):
    lengths = [ix[j + 1] - ix[j] for i in b for j in (2 * i, 2 * i + 1)]
    idx = torch.tensor([k for i in b for k in range(ix[2 * i], ix[2 * i + 2])])
    return s["h"][idx].cuda(), s["y"][idx].cuda(), lengths


@torch.no_grad()
def distance(actor, ref, w, h):
    out = []
    for u in h.split(96):
        a = logits(actor, w, u).log_softmax(-1)
        b = logits(ref, w, u).log_softmax(-1)
        out.append((a.exp() * (a - b)).sum(-1))
        del a, b
    return torch.cat(out).mean().item()


def setup():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    print("free", torch.cuda.mem_get_info()[0] / 2**30, flush=True)
    data, ix, h = states()
    w = head()
    ref = load_policy("sft", 0, "cuda")
    assert (
        sha(path("sft", 0)) == read(PREV / "frozen.json")["policies"]["sft"]["sha256"]
    )
    return ref, w, h, data, ix


def main():
    WEI.mkdir(exist_ok=True)
    ref, w, h, data, ix = setup()
    labels = read(PREV / "labels.json")
    assert (
        labels["sample"]
        == sha(OUT / "sample.jsonl")
        == read(OUT / "features.json")["sample_sha256"]
    )
    order = torch.randperm(
        NTRAIN, generator=torch.Generator().manual_seed(SEED + 33)
    ).split(32)
    baseline = torch.load(
        CACHE / "reference.pt", map_location="cuda", weights_only=True
    )
    probe = h[
        torch.randperm(len(h), generator=torch.Generator().manual_seed(467))[:384]
    ]
    for a in ARMS:
        file = ROOT / (a + "-epoch.json")
        if file.is_file() and read(file)["identical"]:
            continue
        t = time.monotonic()
        last = read(PREV / f"{a}-1.json")
        assert last["sha256"] == sha(path(a, 1))
        assert last["lr"] == DPO_LR and last["beta"] == BETA
        label = (
            torch.ones(NTRAIN, device="cuda")
            if a == "human"
            else margin(torch.tensor(labels["scores"][a], device="cuda")).sign()
        )
        pi = load_policy("sft", 0, "cuda").train().requires_grad_(True)
        opt = torch.optim.AdamW(pi.parameters(), lr=DPO_LR, weight_decay=0)
        losses = []
        progress = []

        def lp(u, v, pi=pi):
            return -F.cross_entropy(logits(pi, w, u), v, reduction="none")

        for j, ids in enumerate(order, 1):
            b = ids.tolist()
            opt.zero_grad(set_to_none=True)
            u, v, lens = take(data, ix, b)
            parts = [
                checkpoint(lp, x, y, use_reentrant=False, preserve_rng_state=False)
                for x, y in zip(u.split(CHUNK), v.split(CHUNK))
            ]
            val = torch.cat(parts)
            pair = torch.stack([p.sum() for p in val.split(lens)]).reshape(-1, 2)
            delta = margin(pair - baseline[b])
            loss = F.binary_cross_entropy_with_logits(
                BETA * delta, 0.5 + 0.5 * label[b]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                pi.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.item())
            output = WEI / f"{a}-{j:03}.safetensors"
            save_model(pi, str(output))
            if j % 2 == 0 or j == 1:
                kl = distance(pi, ref, w, probe)
                progress.append([j, kl])
                dump(ROOT / (a + "-screen.json"), progress)
            err = max(abs(r - s) for r, s in zip(losses, last["losses"]))
            if j == 1 or j % 16 == 0:
                print(
                    a,
                    j,
                    "time %.2f" % (time.monotonic() - t),
                    f"KL subset {kl:.6g}",
                    "max loss gap",
                    err,
                    "peak",
                    torch.cuda.max_memory_allocated() / 2**30,
                )
        saved = load_policy(a, 1, "cuda")
        gap = max(
            (p - q).abs().max().item()
            for p, q in zip(saved.parameters(), pi.parameters())
        )
        run = {
            "identical": gap == 0,
            "max_abs_weight_error": gap,
            "loss_error": err,
            "sha256": sha(path(a, 1)),
            "replay_sha256": sha(output),
            "chunk": CHUNK,
            "calibration_kl": distance(pi, ref, w, h),
            "original_kl": last["calibration_kl"],
        }
        print(a, run)
        dump(file, run)


if __name__ == "__main__":
    main()
