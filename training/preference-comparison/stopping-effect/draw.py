"""Compare an immediate stop with an independent forced continuation at common states."""

import random
import time
from pathlib import Path

import torch
from design import CACHE, OUT, dump, read, rows, sha
from features import EOS, TOKENIZER
from safetensors import safe_open
from settings import OUT as frozen
from settings import load_policy, path
from supervised import CAP, CFG
from torch.nn import functional as F

from stream import fwd, load, mem

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "shift-check" / "sft.json"
ARMS = [
    "base",
    "sft",
    "human",
    "dpo4k",
    "ppo4k",
    "dpo104k",
    "ppo104k",
    "human-equal",
    "dpo4k-equal",
    "ppo4k-equal",
    "dpo104k-equal",
    "ppo104k-equal",
]
K = 3
T = 16
TEMP = 0.85
N = 90
B = 18
SEED = 930171


def decode(x):
    return TOKENIZER.decode(x, skip_special_tokens=False)


def panel():
    test = {r["id"]: r for r in rows() if r["part"] == "test"}
    assert (
        len(test) == 438
        and sha(OUT / "sample.jsonl") == read(OUT / "design.json")["sample_sha256"]
    )
    pool = []
    for s in read(SRC):
        assert s["prompt"] == test[s["id"]]["prompt"]
        a = s["actions"]
        if s["stop"] == "eos":
            assert a[-1] == EOS
            a = a[:-1]
        else:
            assert s["stop"] == "limit"
        assert decode(a) == s["reply"] and EOS not in a
        possible = [
            i
            for i in range(1, len(a))
            if "\ufffd" not in decode(a[:i]) and decode(a[:i]).strip()
        ]
        if possible and "\ufffd" not in decode(a):
            pool.append((s, a, possible))
    rng = random.Random(SEED)
    ans = []
    for s, a, possible in rng.sample(pool, N):
        r = test[s["id"]]
        for j, kind in [(rng.choice(possible), "interior"), (len(a), s["stop"])]:
            ans.append(
                {
                    "state": len(ans),
                    "id": s["id"],
                    "prompt": s["prompt"],
                    "group": r["group"],
                    "origin": kind,
                    "prefix": decode(a[:j]),
                    "tokens": a[:j],
                    "x": r["x"] + a[:j],
                }
            )
    assert len({tuple(z["x"]) for z in ans}) == 2 * N
    return {
        "seed": SEED,
        "temperature": TEMP,
        "horizon": T,
        "draws": K,
        "batch": B,
        "policies": ARMS,
        "source": sha(SRC),
        "manifest": sha(frozen / "frozen.json"),
        "eligible": len(pool),
        "states": ans,
    }


def project(w, actors, h, g, first):
    # Each (prefix, replicate, step) shares shocks across all policies. Never mask
    # EOS in the probability calculation. Mask only its *sample* at the fork.
    u = torch.cat(
        [actor(z) for actor, z in zip(actors, h.chunk(len(actors)), strict=True)]
    )
    n = len(u) // len(actors)
    best = den = tok = None
    for j, wj in enumerate(w[: CFG["unpadded_vocab_size"]].split(8192)):
        off = j * 8192
        logits = F.linear(u, wj.cuda().float()).div_(CAP).tanh_().mul_(CAP / TEMP)
        part = logits.logsumexp(-1)
        den = part if den is None else torch.logaddexp(den, part)
        if off <= EOS < off + len(wj):
            end = logits[:, EOS - off].clone()
            if first:
                logits[:, EOS - off] = -torch.inf
        noise = (
            torch.empty((n, len(wj)), device="cuda")
            .exponential_(generator=g)
            .clamp_min_(1.0e-35)
            .log_()
        )
        logits.view(len(actors), n, -1).sub_(noise)
        score, idx = logits.max(dim=-1)
        if best is None:
            best, tok = score, idx
        else:
            tok = torch.where(score > best, idx + off, tok)
            best = torch.maximum(best, score)
        del logits
    p = (end - den).exp()
    assert torch.isfinite(p).all() and torch.all((p >= 0) & (p <= 1.000001))
    if first:
        assert (tok != EOS).all()
    return tok, p


def split(a, b):
    # Same turn and EOS convention as the policy experiment. Retain the literal
    # token path as well as the text actually passed to the reward models.
    for t, item in enumerate(b):
        if item == EOS:
            return decode(a + b[:t]), "eos", t + 1
        text = decode(a + b[: t + 1])
        if "\n\nHuman:" in text or "\n\nAssistant:" in text:
            return text.split("\n\nHuman:")[0].split("\n\nAssistant:")[0], "turn", t + 1
    return decode(a + b), "limit", len(b)


def prefill(net, seqs):
    width = max(map(len, seqs))
    ids = torch.tensor([[EOS] * (width - len(s)) + s for s in seqs])
    mask = ids.ne(EOS).cuda()
    return fwd(net, ids, mask), mask


def verify(net):
    # Compare unmasked response-end states from the B60 cache to this backend.
    data = rows()
    with safe_open(CACHE / "features.safetensors", framework="pt") as f:
        offs = f.get_tensor("offsets")
        ids = list(range(len(data) - 12, len(data)))
        h = torch.stack(
            [f.get_tensor("h")[offs[i * 2 + 1] - 1].float().clone() for i in ids]
        )
    z, _ = prefill(net, [data[i]["x"] + data[i]["w"][:-1] for i in ids])
    cos = F.cosine_similarity(h, z.last_hidden_state[:, -1].cpu().float(), dim=1)
    print("B60/RTX cosine:", cos.tolist())
    assert cos.median() > 0.98 and cos.min() > 0.85
    dump(
        ROOT / "backend.json",
        {"ids": ids, "cosine": cos.tolist(), "device": torch.cuda.get_device_name()},
    )


def run(net, w, actors, items, b):
    g = torch.Generator(device="cuda").manual_seed(SEED + 1 + b)
    z, mask = prefill(net, [r["x"] for r in items])
    fan = torch.arange(len(items), device="cuda").repeat_interleave(K).repeat(len(ARMS))
    cache = z.cache
    h = z.last_hidden_state[:, -1].index_select(0, fan)
    del z
    mask = mask.index_select(0, fan)
    ids, probs = [], []
    for t in range(T):
        tick = time.monotonic()
        a, p = project(w, actors, h, g, t == 0)
        ids.append(a.cpu())
        probs.append(p.cpu())
        if t + 1 < T:
            mask = F.pad(mask, (0, 1), value=True)
            z = fwd(net, a[:, None], mask, cache, fan if t == 0 else None)
            h = z.last_hidden_state[:, -1]
        if t in (0, 1, 3, 7, 11, 15):
            print(
                f"block {b + 1} token {t + 1}/{T} step {time.monotonic() - tick:.2f}s GPU {mem()} host avail MB",
                int(
                    Path("/proc/meminfo")
                    .read_text()
                    .split("MemAvailable:")[1]
                    .split()[0]
                )
                // 1024,
            )
    ids = torch.stack(ids, 1).view(len(ARMS), len(items), K, T)
    probs = torch.stack(probs, 1).view_as(ids)
    assert (probs[:, :, :, 0].amax(2) - probs[:, :, :, 0].amin(2)).abs().max() < 0.0001
    result = []
    for j, arm in enumerate(ARMS):
        for i, r in enumerate(items):
            branches = []
            for k in range(K):
                a = ids[j, i, k].tolist()
                text, stop, n = split(r["tokens"], a)
                assert text.startswith(r["prefix"])
                branches.append(
                    {
                        "reply": text,
                        "stop": stop,
                        "actions": a[:n],
                        "p": probs[j, i, k, :n].tolist(),
                    }
                )
            result.append(
                {
                    "state": r["state"],
                    "arm": arm,
                    "p": float(probs[j, i, 0, 0]),
                    "paths": branches,
                }
            )
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    p = panel()
    plan = ROOT / "panel.json"
    if plan.exists():
        assert read(plan) == p
    else:
        dump(plan, p)
    dest = ROOT / "draws"
    dest.mkdir(exist_ok=True)
    meta = read(frozen / "frozen.json")["policies"]
    assert set(ARMS) == set(meta)
    actors = []
    for k in ARMS:
        m = meta[k]
        if k != "base":
            assert sha(path(k, m["step"])) == m["sha256"]
        actors.append(load_policy(k, m["step"], "cuda"))
    print(
        "states",
        len(p["states"]),
        "eligible",
        p["eligible"],
        "arms",
        len(actors),
        "GPU",
        mem(),
    )
    net, w = load()
    verify(net)
    order = sorted(p["states"], key=lambda r: len(r["x"]))
    # Mix lengths across blocks for intermediate estimates while avoiding excess padding.
    blocks = [order[i : i + B] for i in range(0, len(order), B)]
    inds = list(range(len(blocks)))
    random.Random(SEED).shuffle(inds)
    for i in inds:
        f = dest / f"{i:02d}.json"
        if f.exists():
            assert read(f)["plan"] == sha(plan)
            continue
        start = time.monotonic()
        output = run(net, w, actors, blocks[i], i)
        dump(f, {"plan": sha(plan), "observations": output})
        print(
            "saved",
            f.name,
            len(output),
            "states, elapsed",
            round(time.monotonic() - start, 1),
        )
    print("complete")


if __name__ == "__main__":
    main()
