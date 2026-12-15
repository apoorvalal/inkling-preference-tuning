"""Exact conditional likelihood for a rank-32 output adapter with a frozen backbone."""

import time

import torch
from packed import WEIGHTS
from safetensors import safe_open
from safetensors.torch import load_file, load_model, save_model
from supervised import CFG, Adapter, logits
from torch.nn import functional as F

from design import BETA, CACHE, NTRAIN, ORIG, OUT, SEED, dump, read, sha


def adapter(name="sft", device="cuda", trained=False):
    model = Adapter()
    if name == "sft":
        file = ORIG / "sft.safetensors"
        assert sha(file) == read(OUT / "design.json")["sft_sha256"]
    else:
        file = OUT / (name + ("-raw" if trained else "") + ".safetensors")
    load_model(model, str(file), strict=True)
    return model.to(device).eval().requires_grad_(False)


def get_head():
    with safe_open(WEIGHTS, framework="pt") as f:
        return (
            f.get_tensor("model.llm.unembed.weight")[: CFG["unpadded_vocab_size"]]
            .cuda()
            .float()
        )


class States:
    """Loss terms start at the first response token, including EOS, in winner/loser order."""

    def __init__(self, cache="features"):
        assert read(OUT / "features.json")["sample_sha256"] == sha(OUT / "sample.jsonl")
        state = load_file(str(CACHE / f"{cache}.safetensors"))
        self.ids = state["ids"].tolist()
        self.offsets = state["offsets"].tolist()
        self.h = state["h"].cuda()
        self.y = state["y"].cuda()
        self.n = len(self.ids)
        assert len(self.offsets) == 2 * self.n + 1 and self.offsets[-1] == len(
            self.y
        ) == len(self.h)
        if cache == "features":
            assert self.ids == list(range(self.n))

    def take(self, ids):
        lengths = [
            self.offsets[j + 1] - self.offsets[j]
            for i in ids
            for j in (2 * i, 2 * i + 1)
        ]
        index = torch.tensor(
            [
                k
                for i in ids
                for k in range(self.offsets[2 * i], self.offsets[2 * i + 2])
            ],
            device="cuda",
        )
        return self.h[index], self.y[index], lengths


def logprob(pi, head, h, y, lengths):
    # Sum log probabilities over each answer. No division by token count.
    values = torch.cat(
        [
            -F.cross_entropy(logits(pi, head, u), v, reduction="none")
            for u, v in zip(h.split(192), y.split(192))
        ]
    )
    return torch.stack([seq.sum() for seq in values.split(lengths)]).reshape(-1, 2)


@torch.no_grad()
def score_pairs(pi, head, data, indices):
    return torch.cat(
        [
            logprob(pi, head, *data.take(indices[start : start + 48])).cpu()
            for start in range(0, len(indices), 48)
        ]
    )


def margin(z):
    return z[:, 0] - z[:, 1]


def train():
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    head = get_head()
    data = States()
    init = adapter()
    pi = adapter().train().requires_grad_(True)
    assert not any(p.requires_grad for p in init.parameters())
    baseline = score_pairs(init, head, data, list(range(data.n)))
    assert torch.isfinite(baseline).all()
    torch.save(baseline, CACHE / "reference.pt")
    print("reference likelihoods", baseline.shape)
    ref = baseline.cuda()
    opt = torch.optim.AdamW(pi.parameters(), lr=1.5e-4, weight_decay=0.0)
    order = torch.randperm(NTRAIN, generator=torch.Generator().manual_seed(SEED))
    losses = []
    steps = NTRAIN // 32
    assert steps * 32 == NTRAIN
    for step, batch in enumerate(order.split(32), 1):
        ids = batch.tolist()
        opt.zero_grad(set_to_none=True)
        lp = logprob(pi, head, *data.take(ids))
        delta = margin(lp - ref[ids])
        if step == 1:
            assert delta.detach().abs().max() < 0.001, delta.detach()
        err = F.softplus(-BETA * delta).mean()
        err.backward()
        torch.nn.utils.clip_grad_norm_(pi.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(err.detach()))
        if step % 8 == 0 or step == 1:
            print(
                f"dpo {step}/{steps} elapsed={time.monotonic() - start:.1f}s loss={sum(losses[-8:]) / len(losses[-8:]):.5f}"
            )
    save_model(pi, str(OUT / "dpo-raw.safetensors"))
    after = score_pairs(pi, head, data, list(range(NTRAIN)))
    delta = margin(after - baseline[:NTRAIN])
    info = {
        "device": torch.cuda.get_device_name(),
        "n": NTRAIN,
        "beta": BETA,
        "loss": losses,
        "epochs": 1,
        "train_loss_after": F.softplus(-BETA * delta).mean().item(),
        "seconds": time.monotonic() - start,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    dump(OUT / "dpo-train.json", info)
    print("train loss after", info["train_loss_after"])


if __name__ == "__main__":
    train()
