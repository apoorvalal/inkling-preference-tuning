"""Score each sampled continuation under both original reward functions."""

import gc
from pathlib import Path

import numpy as np
import torch
from design import dump, read, sha
from draw import EOS, split
from modern_data import tokenizer
from score import evaluate, horizons, models

HERE = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(3)
    p = read(HERE / "panel.json")
    assert sha(HERE.parent / "panel.json") == p["original_panel"]
    old = read(HERE.parent / "results.json")
    assert all(
        r["x"] == z["x"]
        for r, z in zip(p["states"], old["panel"]["states"], strict=True)
    )
    assert old["horizons"] == horizons
    found = {}
    audit = []
    for f in sorted((HERE / "draws").glob("*.json")):
        data = read(f)
        assert data["plan"] == sha(HERE / "panel.json")
        audit.append(data["validation"])
        for q in data["observations"]:
            key = q["arm"], q["state"]
            assert (
                key not in found and len(q["paths"]) == p["draws"] and 0 < q["p"] <= 1
            )
            found[key] = q
    requests = {}
    rows = []
    for key in p["policies"]:
        for s in p["states"]:
            r = found.pop((key, s["state"]))
            paths = []
            for y in r["paths"]:
                a = y["actions"]
                assert 0 < len(a) <= p["horizon"] and a[0] != EOS
                assert split(s["tokens"], a) == (y["reply"], y["stop"], len(a))
                assert len(a) == p["horizon"] or y["stop"] != "limit"
                ids = {}
                for t in horizons:
                    text, _kind, _n = split(s["tokens"], a[:t])
                    assert text.startswith(s["prefix"])
                    full = s["prompt"] + text
                    ids[t] = requests.setdefault(full, len(requests))
                paths.append(ids)
            rows.append(
                {"state": s["state"], "policy": key, "p": r["p"], "branches": paths}
            )
    assert not found
    print(
        "states",
        len(rows),
        "distinct transcripts",
        len(requests),
        "old control comparisons",
        np.sum([z["paths_same"] for z in audit], axis=0),
    )
    tok = tokenizer()
    scores = {}
    for rm, path in models.items():
        prev = read(HERE.parent / f"scores-{rm}.json")
        assert prev["sha256"] == sha(path)
        scored = dict(zip(prev["texts"], prev["scores"], strict=True))
        new = [v for v in requests if v not in scored]
        validation = [v for v in requests if v in scored][:128]
        print(rm, len(new), "new", len(validation), "overlap checks")
        out = HERE / f"scores-{rm}.json"
        if not out.exists():
            v = evaluate(path, tok, validation + new)
            gc.collect()
            torch.cuda.empty_cache()
            residual = v[: len(validation)] - np.array([scored[s] for s in validation])
            print("repeat score RMS", np.sqrt(np.mean(residual**2)))
            assert np.abs(residual).max() < 0.04
            scored.update(zip(new, v[len(validation) :], strict=True))
            dump(
                out,
                {
                    "sha256": sha(path),
                    "texts": list(requests),
                    "scores": [scored[s] for s in requests],
                },
            )
        table = read(out)
        assert table["sha256"] == sha(path) and table["texts"] == list(requests)
        scores[rm] = np.array(table["scores"])
    for r in rows:
        s = old["panel"]["states"][r["state"]]
        r["tau"] = {
            h: {
                rm: s["stop_scores"][rm] - np.mean([vals[q[h]] for q in r["branches"]])
                for rm, vals in scores.items()
            }
            for h in horizons
        }
    archive = [
        {"policy": r["arm"], "state": r["state"], "p": r["p"], "tau": r["tau"]}
        for r in old["observations"]
    ]
    dump(
        HERE / "measurements.json",
        {"rows": archive + rows, "horizons": horizons, "validation": audit},
    )
    print("completed")


if __name__ == "__main__":
    main()
