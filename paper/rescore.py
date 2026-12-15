"""Optional CPU replay of individual answer and EOS probabilities in the original project."""

import csv, hashlib, json, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file

P = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(P.parent / "training"))
from locations import INKLING as MODEL

COMP = P.parent / "training" / "preference-comparison"
PRESS = COMP / "pressure"
read = lambda f: json.loads(f.read_text())
torch.set_num_threads(10)
torch.set_float32_matmul_precision("highest")
start = time.monotonic()
config = read(MODEL / "config.json")["text_config"]
eos = read(MODEL / "generation_config.json")["eos_token_id"]
rows = list(csv.DictReader((COMP / "results/pairs.csv").open()))
held = read(PRESS / "results/heldout.json")
index = read(PRESS / "results/checkpoint-index.json")["policies"]
with safe_open(COMP / "cache/features.safetensors", framework="pt") as f:
    ids = held["ids"]
    assert f.get_tensor("ids").tolist()[ids[0] :] == ids
    offsets = f.get_tensor("offsets")[2 * ids[0] :]
    h = f.get_tensor("h")[offsets[0] :].float()
    y = f.get_tensor("y")[offsets[0] :]
lengths = offsets.diff()
ends = lengths.cumsum(0) - 1
assert (y[ends] == eos).all() and len(rows) == len(ids) == 438
assert lengths.tolist() == [
    int(r[t + "_tokens"]) for r in rows for t in ["chosen", "rejected"]
]
with safe_open(MODEL / "model-00001-of-00001.safetensors", framework="pt") as f:
    W = f.get_slice("model.llm.unembed.weight")[: config["unpadded_vocab_size"]].float()
cap = config["final_logit_softcapping"]
# Epoch-by-epoch probability of ending each transcript at its observed boundary.
ending = []
for k in ["human", "dpo4k", "dpo104k"]:
    for i in range(1, 5):
        a = PRESS / "checkpoints" / f"{k}-{i:02d}.safetensors"
        assert (
            hashlib.sha256(a.read_bytes()).hexdigest()
            == read(PRESS / "results" / f"{k}-{i}.json")["sha256"]
        )
        w = load_file(a)
        states = h[ends]
        states = states + ((states @ w["down.weight"].T) @ w["up.weight"].T)
        vals = []
        for u in states.split(256):
            z = (u @ W.T).div_(cap).tanh_().mul_(cap)
            vals.append(z.log_softmax(-1)[:, eos].clone())
        vals = torch.cat(vals).reshape(-1, 2)
        print(k, i, vals.exp().mean().item(), flush=True)
        for r, pair in zip(rows, vals.tolist()):
            ending.append([r["prompt_sha256"], k, i, *pair])
with (PRESS / "results/endings.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["prompt_sha256", "arm", "epoch", "chosen_stop", "rejected_stop"])
    writer.writerows(ending)


if "--endings-only" in sys.argv:
    sys.exit(0)
# (h + h V' U') W' = h W' + (h V') (W U)'. Share the first product.
arms = ["sft", "human", "dpo4k", "dpo104k", "ppo4k", "ppo104k"] + [
    k for k in index if k.endswith("-equal")
]
weights = {}
for k in arms:
    a = PRESS / "checkpoints" / index[k]["file"]
    assert hashlib.sha256(a.read_bytes()).hexdigest() == index[k]["sha256"]
    w = load_file(a)
    weights[k] = (h @ w["down.weight"].T, W @ w["up.weight"])
result = {k: [] for k in arms}
for startrow in range(0, len(h), 384):
    sl = slice(startrow, startrow + 384)
    z = h[sl] @ W.T
    for k, (hv, wu) in weights.items():
        logits = torch.addmm(z, hv[sl], wu.T).div_(cap).tanh_().mul_(cap)
        result[k].append(
            -torch.nn.functional.cross_entropy(logits, y[sl], reduction="none")
        )
        del logits
    del z
    print(startrow, round(time.monotonic() - start, 1), flush=True)
tab = []
for k in arms:
    val = torch.cat(result[k])
    lp = torch.stack([x.sum() for x in val.split(lengths.tolist())]).reshape(-1, 2)
    last = val[ends].reshape(-1, 2)
    if k == "sft":
        ref = lp
    dw, dl = (lp - ref).T
    prev = torch.tensor(held["policies"][k]["shift"])
    err = (dw - dl - prev).abs().max().item()
    assert err < 0.001 and torch.equal((dw - dl).sign(), prev.sign()), (k, err)
    print(
        k,
        "max error",
        err,
        "both down",
        int(((dw < 0) & (dl < 0)).sum()),
        "both down among wins",
        int(((dw < 0) & (dw > dl)).sum()),
        "mean stop",
        last.exp().mean().item(),
    )
    for r, pair, stop in zip(rows, lp.tolist(), last.tolist()):
        tab.append([r["prompt_sha256"], k, *pair, *stop])
with (PRESS / "results/answers.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["prompt_sha256", "arm", "chosen", "rejected", "chosen_stop", "rejected_stop"]
    )
    writer.writerows(tab)
