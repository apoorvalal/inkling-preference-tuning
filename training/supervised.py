"""Train an output adapter. Frozen hidden states make the cached objective exact."""

import json
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_model
from torch import nn
from torch.nn import functional as F

from features import EOS, OUT
from packed import DEVICE, ROOT, WEIGHTS

CFG = json.loads((ROOT / "config.json").read_text())["text_config"]
D = CFG["hidden_size"]
RANK = 32
CAP = CFG["final_logit_softcapping"]
SEED = 27


class Adapter(nn.Module):
    """Low-rank residual before the frozen vocabulary projection, initialized to zero."""

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(D, RANK, bias=False)
        self.up = nn.Linear(RANK, D, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h):
        h = h.float()
        return h + self.up(self.down(h))


def head_weights():
    with safe_open(WEIGHTS, framework="pt") as f:
        w = f.get_tensor("model.llm.unembed.weight")[: CFG["unpadded_vocab_size"]]
        return w.to(DEVICE, dtype=torch.float32)


def logits(adapter, head, h):
    # Evaluate the same soft cap as the checkpoint, with FP32 output math.
    return CAP * torch.tanh(F.linear(adapter(h), head) / CAP)


def load_split():
    raw = load_file(str(OUT / "features.safetensors"), device="cpu")
    rows = json.loads((OUT / "dolly.json").read_text())["rows"]
    parts = {}
    for name in ("train", "test"):
        idx = [
            j
            for r in rows
            if r["split"] == name
            for j in range(r["offset"], r["offset"] + r["tokens"])
        ]
        parts[name] = (raw["hidden"][idx].to(DEVICE), raw["target"][idx].to(DEVICE))
    return parts


@torch.no_grad()
def metrics(policy, head, dataset):
    stats = {}
    for name, (h, y) in dataset.items():
        losses = torch.cat(
            [
                F.cross_entropy(logits(policy, head, x), t, reduction="none")
                for x, t in zip(h.split(64), y.split(64))
            ]
        )
        mask = y.ne(EOS)
        stats[name] = dict(
            n_tokens=len(y),
            n_examples=int((~mask).sum()),
            nll=float(losses.mean()),
            nll_text=float(losses[mask].mean()),
            nll_eos=float(losses[~mask].mean()),
        )
    return stats


def fit():
    start = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    dataset = load_split()
    head = head_weights()
    actor = Adapter().to(DEVICE)
    report = dict(
        rank=RANK,
        seed=SEED,
        trainable=sum(p.numel() for p in actor.parameters()),
        base=metrics(actor, head, dataset),
    )
    print(report, flush=True)
    opt = torch.optim.AdamW(
        actor.parameters(), lr=0.0005, weight_decay=0.01, foreach=False
    )
    h, y = dataset["train"]
    epochs = 2
    for epoch in range(epochs):
        order = torch.randperm(len(h)).to(DEVICE)
        for idx in order.split(64):
            obs = logits(actor, head, h[idx])
            loss = F.cross_entropy(obs, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    report.update(
        sft=metrics(actor, head, dataset),
        epochs=epochs,
        delta_norm=float(actor.up.weight.detach().norm()),
        elapsed_seconds=time.monotonic() - start,
        peak_gib=torch.xpu.max_memory_allocated() / 2**30,
    )
    assert report["delta_norm"] > 0
    save_model(actor, str(OUT / "sft.safetensors"))
    (OUT / "sft.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    fit()
