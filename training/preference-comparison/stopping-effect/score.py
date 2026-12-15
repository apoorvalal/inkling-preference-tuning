"""Re-evaluate each fork with both original Bradley–Terry score functions."""

import gc
import time

import numpy as np
import torch
from design import ORIG, OUT, dump, read, sha
from modern_data import tokenizer
from modern_model import ModernReward
from safetensors.torch import load_model
from settings import OUT as archive
from transformers.initialization import no_init_weights

from draw import EOS, ROOT, decode, split

models = {
    "4k": OUT / "reward-matched.safetensors",
    "104k": ORIG / "modernbert/large.safetensors",
}
horizons = [4, 8, 16]


def collect():
    p = read(ROOT / "panel.json")
    assert p["manifest"] == sha(archive / "frozen.json")
    states = p["states"]
    found = {}
    for f in sorted((ROOT / "draws").glob("*.json")):
        data = read(f)
        assert data["plan"] == sha(ROOT / "panel.json")
        for row in data["observations"]:
            key = row["arm"], row["state"]
            assert key not in found
            assert 0 <= row["p"] <= 1 and len(row["paths"]) == p["draws"]
            found[key] = row
    transcripts = {}

    def intern(s):
        return transcripts.setdefault(s, len(transcripts))

    for r in states:
        assert decode(r["tokens"]) == r["prefix"]
        r["now"] = intern(r["prompt"] + r["prefix"])
    observations = []
    for name in p["policies"]:
        for r in states:
            row = found.pop((name, r["state"]))
            for d in row["paths"]:
                a = d["actions"]
                assert a[0] != EOS and len(a) == len(d["p"]) <= p["horizon"]
                assert abs(d["p"][0] - row["p"]) < 1e-4
                assert d["stop"] != "limit" or len(a) == p["horizon"]
                assert split(r["tokens"], a) == (d["reply"], d["stop"], len(a))
                d["scores"] = {}
                for h in horizons:
                    text, end, n = split(r["tokens"], a[:h])
                    assert text.startswith(r["prefix"])
                    d["scores"][h] = {
                        "idx": intern(r["prompt"] + text),
                        "end": end,
                        "n": n,
                    }
            observations.append(row)
    assert not found
    return p, observations, list(transcripts)


@torch.inference_mode()
def evaluate(path, tok, texts):
    ids = [t.ids for t in tok.encode_batch(texts)]
    assert max(map(len, ids)) <= 8192
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    with no_init_weights():
        model = ModernReward("large", trained=True)
    if path != models["104k"]:
        load_model(model, str(path), strict=True)
    model = model.eval().requires_grad_(False)
    # Avoid an extra full precision copy of the model on a shared card.
    torch.set_autocast_cache_enabled(False)
    free = torch.cuda.mem_get_info()[0]
    print("free GiB", free / 2**30, flush=True)
    if free > 2.06 * 2**30:
        model.cuda()
    else:
        # Run the same FP32/BF16 computation one layer at a time.
        enc = model.encoder
        for block in enc.layers:
            block.register_forward_pre_hook(lambda m, a: move(m, "cuda"))
            block.register_forward_hook(lambda m, a, o: move(m, "cpu"))
        for child in enc.children():
            if child is not enc.layers:
                child.cuda()
        model.head.cuda()
    v = np.empty(len(texts))
    for j in range(0, len(ids), 32):
        group = order[j : j + 32]
        v[group] = model([ids[i] for i in group]).cpu().tolist()
        if j % 2048 == 0:
            print("graded", j, "/", len(ids))
    assert np.isfinite(v).all()
    return v


def move(m, dev):
    if dev == "cuda":
        m.holder = [(t, t.detach()) for t in list(m.parameters()) + list(m.buffers())]
        for t, src in m.holder:
            t.data = src.cuda()
    else:
        for t, src in m.holder:
            t.data = src
        del m.holder


def main():
    torch.set_num_threads(3)
    p, obs, texts = collect()
    print(
        len(p["states"]),
        "prefixes",
        len(obs),
        "policy-state pairs",
        len(texts),
        "distinct transcripts",
    )
    assert (
        sha(archive / "sources.json") == read(archive / "frozen.json")["source_sha256"]
    )
    expected = read(archive / "sources.json")
    tok = tokenizer()
    ref = read(ROOT.parent / "shift-check" / "fresh_scores.json")
    out = {}
    for k, path in models.items():
        start = time.monotonic()
        assert sha(path) == next(
            v
            for key, v in expected.items()
            if (archive.parent / key).resolve() == path.resolve()
        )
        file = ROOT / f"scores-{k}.json"
        if not file.exists():
            v = evaluate(path, tok, texts)
            gc.collect()
            torch.cuda.empty_cache()
            dump(file, {"texts": texts, "scores": v.tolist(), "sha256": sha(path)})
        cache = read(file)
        assert cache["texts"] == texts and cache["sha256"] == sha(path)
        out[k] = v = np.array(cache["scores"])
        idx = ref["columns"].index("sft")
        diff = np.asarray(
            [
                v[r["now"]] - ref["scores"][k][ref["ids"].index(r["id"])][idx]
                for r in p["states"]
                if r["origin"] != "interior"
            ]
        )
        print(
            k,
            "seconds",
            round(time.monotonic() - start, 2),
            "prior SFT score RMS",
            np.sqrt((diff**2).mean()),
            "max abs",
            np.abs(diff).max(),
        )
        assert np.sqrt((diff**2).mean()) < 0.04
    for r in p["states"]:
        r["stop_scores"] = {k: v[r["now"]] for k, v in out.items()}
    for row in obs:
        r = p["states"][row["state"]]
        row["tau"] = {}
        for h in horizons:
            row["tau"][h] = {}
            for k, v in out.items():
                vals = []
                for d in row["paths"]:
                    item = d["scores"][h]
                    item[k] = v[item["idx"]]
                    vals.append(item[k])
                row["tau"][h][k] = r["stop_scores"][k] - np.mean(vals)
    dump(ROOT / "results.json", {"panel": p, "horizons": horizons, "observations": obs})
    print("finished")


if __name__ == "__main__":
    main()
