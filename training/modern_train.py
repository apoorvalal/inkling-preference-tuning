"""Full pairwise fine-tuning for one epoch on the original HH training rows."""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from safetensors.torch import save_model
from torch.nn import functional as F

from locations import INPUTS as ROOT
from modern_data import OUT, SOURCE, SPLIT, load, sha
from modern_model import ModernReward
from reward import SEED

BATCH = 32
LR = {"base": 2.5e-5, "large": 1.5e-5}


def chunks(batch, packed, cap):
    """Keep pairs intact. Limit tokens per backward pass without changing the effective batch."""
    buf = []
    total = 0
    width = 0
    for pair in batch:
        amount = sum(map(len, pair))
        w = (max(map(len, pair)) + 31) // 32 * 32
        if packed:
            full = total + amount > cap
        else:
            # Long sequences need extra room for the attention matrix.
            padded = max(w, width)
            limit = min(cap, 3604480 // padded)
            full = 2 * (len(buf) + 1) * padded > limit
        if buf and full:
            yield buf
            buf, total, width = [], 0, 0
        buf.append(pair)
        total += amount
        width = max(w, width)
    if buf:
        yield buf


def run(size, device):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    gpu = getattr(torch, device)
    packed = device == "cuda"
    print(size, gpu.get_device_name(), torch.__version__)
    model = ModernReward(size).to(device)
    train = load("train")
    model.check([pair[0] for pair in train[:5]], packed)
    train.sort(key=lambda pair: max(map(len, pair)))
    batches = [train[i : i + BATCH] for i in range(0, len(train), BATCH)]
    random.Random(SEED).shuffle(batches)
    total = len(batches)
    opt = torch.optim.AdamW(
        model.parameters(), lr=LR[size], weight_decay=0.01, fused=True
    )
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {
        "size": size,
        "source": str(SOURCE[size][0].relative_to(ROOT)),
        "source_sha256": SOURCE[size][1],
        "manifest_sha256": sha(SPLIT),
        "device": gpu.get_device_name(),
        "torch": str(torch.__version__),
        "trainable": params,
        "n_train": len(train),
        "seed": SEED,
        "epochs": 1,
        "batch": BATCH,
        "steps": total,
        "peak_lr": LR[size],
        "warmup": 125,
        "weight_decay": 0.01,
        "pool": "mean over all nonpadding tokens",
        "loss": "pairwise logistic",
    }
    print(info)
    checkpoint = OUT / f"{size}-resume.pt"
    done, elapsed, cap = 0, 0.0, 2048 if packed else 16384
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        assert state["info"] == info
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        done, elapsed, cap = state["step"], state["elapsed"], state["cap"]
        del state
        print("resumed", done)
    start = time.monotonic()
    losses = []
    for step, batch in enumerate(batches[done:], done + 1):
        rate = LR[size] * min(step / 125, (total - step + 1) / (total - 125))
        opt.param_groups[0]["lr"] = rate
        while True:
            opt.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            try:
                for part in chunks(batch, packed, cap):
                    z = model(
                        [s for pair in part for s in pair], packed=packed
                    ).reshape(-1, 2)
                    err = F.softplus(z[:, 1] - z[:, 0]).sum() / len(batch)
                    err.backward()
                    loss += err.detach()
                break
            except torch.OutOfMemoryError:
                if cap <= (1280 if packed else 2048):
                    raise
                cap = int(cap * 0.875)
                print("lowering microbatch token cap to", cap)
                opt.zero_grad(set_to_none=True)
                gpu.empty_cache()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True, foreach=packed
        )
        opt.step()
        if step == done + 1:
            assert all(
                p.grad is not None
                and p.grad.device.type == device
                and opt.state[p]["exp_avg"].device.type == device
                for p in model.parameters()
            )
            print("all encoder and reward head gradients and AdamW moments on", device)
        losses.append(loss.item())
        seconds = elapsed + time.monotonic() - start
        if step % 50 == 0 or step in (1, 2, 5, 10, 25, total) or step == done + 1:
            print(
                f"{step}/{total} loss={np.mean(losses):.5f} lr={rate:.3g} grad={float(grad):.3f} "
                f"elapsed={seconds:.1f}s peak={gpu.max_memory_allocated() / 2**30:.2f}GiB"
            )
            losses = []
        if step % 650 == 0 and total - step > 150:
            tmp = checkpoint.with_suffix(".part")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": step,
                    "elapsed": seconds,
                    "info": info,
                    "cap": cap,
                },
                tmp,
            )
            os.replace(tmp, checkpoint)
    target = OUT / f"{size}.safetensors"
    save_model(model, str(target.with_suffix(".tmp")))
    os.replace(target.with_suffix(".tmp"), target)
    info.update(
        seconds=seconds,
        peak_gib=gpu.max_memory_allocated() / 2**30,
        checkpoint_sha256=sha(target),
    )
    (OUT / f"{size}-train.json").write_text(json.dumps(info, indent=2) + "\n")
    checkpoint.unlink(missing_ok=True)
    print("saved", target, info["checkpoint_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=LR)
    parser.add_argument("device", choices=("cuda", "xpu"))
    args = parser.parse_args()
    run(args.size, args.device)
