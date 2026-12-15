"""Teacher-force the two complete answers on the frozen B60 model once."""

import random
import time

import torch
from features import EOS
from packed import DEVICE, load_base
from safetensors.torch import save_file

from design import CACHE, OUT, SEED, dump, read, rows, sha
from grouped import batch_experts


def save(path, h, y, offsets, ids):
    tmp = path.with_suffix(".part")
    save_file({"h": h, "y": y, "offsets": offsets, "ids": torch.tensor(ids)}, str(tmp))
    tmp.replace(path)


@torch.no_grad()
def collect(net, data, ids, name, cap):
    entries = [
        (r["x"] + r[k][:-1], r[k]) for i in ids for r in [data[i]] for k in ("w", "l")
    ]
    offsets = torch.tensor([0] + [len(y) for x, y in entries]).cumsum(0)
    y = torch.tensor([t for x, seq in entries for t in seq])
    assert (y == EOS).sum().item() == len(entries)
    idx = sorted(range(len(entries)), key=lambda i: len(entries[i][0]), reverse=True)
    done = 0
    h = None
    nreal = 0
    started = time.monotonic()
    while done < len(entries):
        w = len(entries[idx[done]][0])
        bucket = idx[done : done + min(96, cap // w)]
        x = torch.tensor(
            [entries[i][0] + [EOS] * (w - len(entries[i][0])) for i in bucket],
            device=DEVICE,
        )
        z = net.model(input_ids=x, use_cache=False).last_hidden_state.cpu()
        assert torch.isfinite(z).all()
        if h is None:
            h = torch.empty(len(y), z.shape[-1], dtype=z.dtype)
        for k, i in enumerate(bucket):
            seq, labels = entries[i]
            h[offsets[i] : offsets[i + 1]].copy_(
                z[k, len(seq) - len(labels) : len(seq)]
            )
            nreal += len(seq)
        done += len(bucket)
        dt = time.monotonic() - started
        print(
            f"{name} {done}/{len(entries)} elapsed={dt:.1f}s {nreal / dt:.0f} tokens/s peak={torch.xpu.max_memory_allocated() / 2**30:.2f} GiB"
        )
    save(CACHE / f"{name}.safetensors", h, y, offsets, ids)
    return {
        "rows": len(ids),
        "seconds": dt,
        "tokens": nreal,
        "scored_tokens": len(y),
        "width": h.shape[1],
    }


if __name__ == "__main__":
    torch.set_num_threads(3)
    data = rows()
    signature = sha(OUT / "sample.jsonl")
    assert signature == read(OUT / "design.json")["sample_sha256"]
    model = load_base()
    print("loaded", torch.xpu.get_device_name())
    test = [r["id"] for r in data if r["part"] == "test"]
    # A small random cross-check against the original arithmetic, never used for calibration.
    metadata = {"sample_sha256": signature}
    metadata["original"] = collect(
        model, data, sorted(random.Random(SEED + 1).sample(test, 24)), "original", 320
    )
    batch_experts(model)
    metadata["features"] = collect(
        model, data, list(range(len(data))), "features", 3328
    )
    dump(OUT / "features.json", metadata)
