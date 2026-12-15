"""Lock all hard endpoints plus independent, equal-distance copies before drawing."""

import torch
from calibrate import distance, shrink
from design import CACHE as OLD_CACHE
from design import NCAL, NTRAIN, dump, read, sha
from direct import States, get_head, margin, score_pairs

from settings import BETA, DPO, EPOCHS, LAST, OUT, PPO, freeze, load_policy, path

TARGET_CAP = 0.25
END = {k: LAST if k in PPO else EPOCHS for k in (*PPO, *DPO)}
NAMES = {
    "base": "Inkling Base",
    "sft": "Supervised",
    "human": "DPO · human",
    "ppo4k": "PPO · 4k",
    "ppo104k": "PPO · 104k",
    "dpo4k": "DPO · 4k",
    "dpo104k": "DPO · 104k",
}


@torch.inference_mode()
def run():
    assert (OUT / "optimized.json").exists() and (OUT / "sources.json").exists()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ref = load_policy("sft", 0, "cuda")
    data, head = States(), get_head()
    cal = data.take(list(range(NTRAIN, NTRAIN + NCAL)))[0]
    test = list(range(NTRAIN + NCAL, data.n))
    htest = data.take(test)[0]
    cached = torch.load(
        OLD_CACHE / "reference.pt", map_location="cpu", weights_only=True
    )[test]
    # Avoid artificial signs around zero when SFT is compared with itself.
    baseline = score_pairs(ref, head, data, test)
    assert (baseline - cached).abs().max().item() < 0.001
    trained = {k: load_policy(k, n, "cuda") for k, n in END.items()}
    raw = {k: read(OUT / f"{k}-{n}.json") for k, n in END.items()}
    kl = {k: v["calibration_kl"] for k, v in raw.items()}
    target = min(TARGET_CAP, *kl.values())
    assert target > 0
    print("Final KL", kl, "common target", target)
    meta = {}

    def record(key, kind, n, model, observed, factor):
        tag = key if kind != "equal" else key + "-equal"
        chk = path(tag, n)
        if key != "base":
            assert chk.is_file() and chk.stat().st_mode & 0o222 == 0
        probs = score_pairs(model, head, data, test)
        d = margin(probs - baseline)
        assert torch.isfinite(d).all()
        digest = sha(chk) if key != "base" else None
        meta[tag] = {
            "name": NAMES[key],
            "arm": key,
            "kind": kind,
            "step": n,
            "file": chk.name if key != "base" else None,
            "sha256": digest,
            "alpha": factor,
            "calibration_kl": observed,
            "test_kl": distance(model, ref, head, htest),
            "direction": float((0.5 + 0.5 * d.sign()).mean()),
            "mean_shift": float(d.mean()),
            "hh_loss": float(torch.nn.functional.softplus(-BETA * d).mean()),
        }
        print("locked", tag, observed, factor, flush=True)
        if kind == "hard":
            assert digest == raw[key]["sha256"] and abs(observed / kl[key] - 1) < 0.001
            assert (
                abs(meta[tag]["direction"] - raw[key]["hh_direction"])
                <= 1 / len(test) + 1e-6
            )

    for key, n in END.items():
        net = trained[key]
        record(key, "hard", n, net, distance(net, ref, head, cal), 1.0)
    for key, n in END.items():
        net, factor, observed = shrink(ref, trained[key], head, cal, target, kl[key])
        assert 0 < factor <= 1 and abs(observed / target - 1) < 0.001
        freeze(net, key + "-equal", n)
        record(key, "equal", n, net, observed, factor)
    record("sft", "control", 0, ref, 0.0, 0.0)
    base = load_policy("base", 0, "cuda")
    record("base", "control", 0, base, distance(base, ref, head, cal), None)
    final = OUT / "frozen.json"
    result = {
        "policies": meta,
        "prefixes": sha(OUT / "prefixes.json"),
        "source_sha256": sha(OUT / "sources.json"),
        "kl_cap": TARGET_CAP,
        "target": target,
        "calibration_tokens": len(cal),
        "beta": BETA,
    }
    if final.exists():
        # The original run logged some diagnostics against the global training
        # cache. Keep that manifest immutable. heldout.py supplies paired metrics.
        old = read(final)
        for k, current in meta.items():
            for field in ("file", "sha256", "alpha", "calibration_kl", "test_kl"):
                assert old["policies"][k][field] == current[field]
        for field in ("source_sha256", "prefixes", "target"):
            assert old[field] == result[field]
    else:
        dump(final, result)
        final.chmod(0o444)


if __name__ == "__main__":
    run()
