"""Fit the matched PPO reward encoder using precisely the 4,096 DPO preference labels."""

import random
import time

import torch
from modern_data import SOURCE, tokenizer
from modern_model import ModernReward
from modern_train import chunks
from safetensors.torch import save_model
from torch.nn import functional as F

from design import NTRAIN, OUT, SEED, dump, rows, sha


def main():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    fit = [r for r in rows() if r["part"] == "fit"]
    assert len(fit) == NTRAIN
    seq = [
        e.ids
        for e in tokenizer().encode_batch(
            [r["prompt"] + r[k] for r in fit for k in ("win", "lose")]
        )
    ]
    pairs = list(zip(seq[::2], seq[1::2]))
    assert all(a != b for a, b in pairs)
    pairs.sort(key=lambda p: max(map(len, p)))
    batches = [pairs[i : i + 16] for i in range(0, len(pairs), 16)]
    random.Random(SEED).shuffle(batches)
    m = ModernReward("large").cuda().train()
    m.check(seq[:6], True)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-5, weight_decay=0.01, fused=True)
    t0 = time.monotonic()
    losses = []
    for i, batch in enumerate(batches, 1):
        opt.param_groups[0]["lr"] = 1.5e-5 * min(
            i / 20, (len(batches) - i + 1) / (len(batches) - 20)
        )
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for part in chunks(batch, True, 2048):
            z = m([s for p in part for s in p], packed=True).reshape(-1, 2)
            err = F.softplus(z[:, 1] - z[:, 0]).sum() / len(batch)
            err.backward()
            loss += err.item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss)
        if i == 1 or i % 16 == 0:
            print(
                f"reward {i}/{len(batches)} elapsed={time.monotonic() - t0:.1f}s loss={sum(losses[-16:]) / len(losses[-16:]):.5f}"
            )
    f = OUT / "reward-matched.safetensors"
    save_model(m, str(f))
    dump(
        OUT / "reward-train.json",
        {
            "model_sha256": sha(f),
            "source_sha256": SOURCE["large"][1],
            "sample_sha256": sha(OUT / "sample.jsonl"),
            "pairs": NTRAIN,
            "epochs": 1,
            "device": torch.cuda.get_device_name(),
            "seconds": time.monotonic() - t0,
            "loss": losses,
        },
    )


if __name__ == "__main__":
    main()
