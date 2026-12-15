"""Share the frozen transformer across identical token histories, preserving draw-level Gumbels."""

import gc
import random
import time
from pathlib import Path

import draw
import stream
import torch
from design import dump, read, sha
from draw import EOS, SEED, B, K, T, prefill, project, split
from safetensors.torch import load_model
from supervised import Adapter

HERE = Path(__file__).resolve().parent
DEST = HERE / "draws"
PANEL = HERE / "panel.json"


def pre(mod, args, kw):
    for param, src in mod.host:
        param.data = src.to("cuda", non_blocking=True)
    if kw.get("cache") is None:
        return
    layer = stream.cache_layer(mod, kw)
    if layer.keys is None:
        return
    # Each vector of parents selects the previous cache row for a live history.
    # Earlier keys can occur in many later continuations, with no need to keep
    # duplicate copies of the long shared prefix on the host.
    fan = layer.fan
    assert fan is not None
    layer.fan = None
    if not hasattr(layer, "ancestry"):
        layer.ancestry = []
    layer.ancestry = [ix.index_select(0, fan) for ix in layer.ancestry] + [fan]

    def expand(seq):
        assert len(seq) == len(layer.ancestry)
        return torch.cat(
            [
                src.to("cuda", non_blocking=True).index_select(0, ix)
                for src, ix in zip(seq, layer.ancestry, strict=True)
            ],
            dim=-2,
        )

    layer.keys, layer.values = map(expand, layer.seqs)
    for i, v in layer.conv_states.items():
        if v is not None:
            layer.conv_states[i] = v.to("cuda", non_blocking=True).index_select(0, fan)


def run(net, w, actors, items, block):
    n = len(items)
    g = torch.Generator(device="cuda").manual_seed(SEED + 1 + block)
    z, mask = prefill(net, [r["x"] for r in items])
    cache = z.cache
    programs = list(actors)
    slots = list(range(n * K)) * len(actors)
    roots = [slot // K for slot in slots]
    mapping = roots[:]
    h = z.last_hidden_state[:, -1].contiguous()
    seq = [[] for _ in slots]
    finished = [False] * len(slots)
    del z
    for t in range(T):
        start = time.monotonic()
        # Full arrays preserve the exact random-number indexing of the initial
        # 12-policy experiment. Inactive rows have no further outcomes.
        mapped = h.index_select(0, torch.tensor(mapping, device="cuda"))
        a, p = project(w, actors.values(), mapped, g, t == 0)
        if t == 0:
            prob = p.cpu().view(len(actors), n, K)
            assert (prob.max(-1).values - prob.min(-1).values).abs().max() < 1e-5
        live = {}
        new = [0] * len(mapping)
        for j, token in enumerate(a.tolist()):
            if finished[j]:
                continue
            seq[j].append(token)
            if token == EOS or split(items[roots[j]]["tokens"], seq[j])[1] == "turn":
                finished[j] = True
            elif t + 1 < T:
                key = (mapping[j], token)
                new[j] = live.setdefault(key, len(live))
        if not live:
            break
        parents, tokens = zip(*live)
        # Bound the working set on the shared 12 GiB RTX.
        if len(live) > 1360:
            raise MemoryError(f"Split {len(live)} histories")
        fan = torch.tensor(parents, device="cuda")
        mask = torch.nn.functional.pad(mask.index_select(0, fan), (0, 1), value=True)
        z = stream.fwd(net, torch.tensor(tokens)[:, None], mask, cache, fan)
        mapping = new
        h = z.last_hidden_state[:, -1].contiguous()
        del z
        if t in (0, 3, 7, 11, 14):
            print(
                "block",
                block,
                "step",
                t + 1,
                "unique",
                len(live),
                "time",
                round(time.monotonic() - start, 1),
                "GPU",
                stream.mem(),
                "host MiB",
                int(
                    Path("/proc/meminfo")
                    .read_text()
                    .split("MemAvailable:")[1]
                    .split()[0]
                )
                // 1024,
            )
    rows = []
    for m, tag in enumerate(programs):
        for i, r in enumerate(items):
            paths = []
            for j in range(K):
                a = seq[(m * n + i) * K + j]
                reply, stop, count = split(r["tokens"], a)
                assert count == len(a) and a[0] != EOS and reply.startswith(r["prefix"])
                paths.append({"reply": reply, "stop": stop, "actions": a})
            rows.append(
                {
                    "state": r["state"],
                    "arm": tag,
                    "p": float(prob[m, i, 0]),
                    "paths": paths,
                }
            )
    return rows


def split_run(net, w, actors, items, i):
    try:
        return run(net, w, actors, items, i)
    except (torch.cuda.OutOfMemoryError, MemoryError) as e:
        if len(actors) < 3:
            raise
        print("reducing batch", str(e)[:100])
    gc.collect()
    torch.cuda.empty_cache()
    split_at = len(actors) // 2
    a, b = list(actors.items())[:split_at], list(actors.items())[split_at:]
    return split_run(net, w, dict(a), items, i) + split_run(net, w, dict(b), items, i)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    p = read(PANEL)
    assert p["states"] == draw.panel()["states"]
    assert (p["temperature"], p["horizon"], p["draws"], p["seed"], p["batch"]) == (
        draw.TEMP,
        T,
        K,
        SEED,
        B,
    )
    actors = {}
    for k in p["policies"]:
        info = p["points"][k]
        weight = HERE / info["file"]
        assert sha(weight) == info["sha256"]
        m = Adapter()
        load_model(m, str(weight), strict=True)
        actors[k] = m.eval().requires_grad_(False).cuda()
    print("checkpoints", len(actors), "states", len(p["states"]), "GPU", stream.mem())
    stream.pre = pre
    net, w = stream.load()
    order = sorted(p["states"], key=lambda r: len(r["x"]))
    blocks = [order[j : j + B] for j in range(0, len(order), B)]
    inds = list(range(len(blocks)))
    random.Random(SEED).shuffle(inds)
    DEST.mkdir(exist_ok=True)
    for b in inds:
        f = DEST / f"{b:02}.json"
        if f.exists():
            assert read(f)["plan"] == sha(PANEL)
            continue
        t = time.monotonic()
        obs = split_run(net, w, actors, blocks[b], b)
        assert len(obs) == len(actors) * B
        # Repeat SFT across the entire path to check common states, paths and shocks.
        prev = read(HERE.parent / "draws" / f.name)["observations"]
        archive = {r["state"]: r for r in prev if r["arm"] == "sft"}
        check = [r for r in obs if r["arm"] == "check"]
        assert len(check) == B
        err = max(abs(r["p"] - archive[r["state"]]["p"]) for r in check)
        assert err < 1e-4, err
        same = [
            sum(
                x["actions"][:step] == y["actions"][:step]
                for r in check
                for x, y in zip(r["paths"], archive[r["state"]]["paths"])
            )
            for step in [1, 4, 8, T]
        ]
        print("SFT validation", err, same)
        assert same[0] >= B * K - 1
        dump(
            f,
            {
                "plan": sha(PANEL),
                "observations": obs,
                "validation": {"prob_error": err, "paths_same": same},
            },
        )
        print("saved", f.name, len(obs), "in", round(time.monotonic() - t, 1))
        gc.collect()
    print("complete")


if __name__ == "__main__":
    main()
