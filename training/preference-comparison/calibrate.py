"""Match adapter distances on calibration prefixes only, then evaluate held-out choices."""

import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_model

from design import ARMS, BETA, CACHE, KL_TARGET, NCAL, NTRAIN, OUT, dump, rows
from direct import States, adapter, get_head, logits, margin, score_pairs


@torch.no_grad()
def interpolate(out, ref, raw, f):
    for dst, a, b in zip(
        out.parameters(), ref.parameters(), raw.parameters(), strict=True
    ):
        dst.copy_(torch.lerp(a, b, f))


@torch.no_grad()
def distance(pi, ref, head, h):
    costs = []
    for block in h.split(224):
        p = logits(pi, head, block).log_softmax(-1)
        q = logits(ref, head, block).log_softmax(-1)
        costs.append((p.exp() * (p - q)).sum(-1))
    return torch.cat(costs).mean().item()


def shrink(ref, raw, head, h, target, original):
    out = adapter()
    f = (target / original) ** 0.5
    lo, hi = 0.0, 1.0
    for _ in range(15):
        interpolate(out, ref, raw, f)
        observed = distance(out, ref, head, h)
        if abs(observed / target - 1) < 0.001:
            return out, f, observed
        if observed > target:
            hi = f
        else:
            lo = f
        attempt = f * (target / max(observed, 1e-8)) ** 0.5
        f = attempt if lo < attempt < hi else (lo + hi) / 2
    raise RuntimeError("Could not match KL budget")


@torch.no_grad()
def match(data, head, ref, start):
    cal = list(range(NTRAIN, NTRAIN + NCAL))
    h = data.take(cal)[0]
    raw = {k: adapter(k, trained=True) for k in ARMS[1:]}
    distances = {k: distance(m, ref, head, h) for k, m in raw.items()}
    target = min(KL_TARGET, *distances.values())
    assert target > 0
    stats = {
        "target": target,
        "cap": KL_TARGET,
        "cal_tokens": len(h),
        "raw": distances,
        "matched": {},
        "factors": {},
    }
    print("raw distances", distances)
    for i, (key, model) in enumerate(raw.items(), 1):
        pi, f, kl = shrink(ref, model, head, h, target, distances[key])
        stats["matched"][key] = kl
        stats["factors"][key] = f
        save_model(pi, str(OUT / f"{key}.safetensors"))
        print(
            f"match {i}/3 elapsed={time.monotonic() - start:.1f}s {key} alpha={f:.4f} KL={kl:.6f}"
        )
    dump(OUT / "distances.json", stats)


@torch.no_grad()
def evaluate(data, head, ref):
    start = time.monotonic()
    meta = rows()
    test = [r["id"] for r in meta if r["part"] == "test"]
    assert len(test) == 438 and min(test) == NTRAIN + NCAL
    init = torch.load(CACHE / "reference.pt", map_location="cpu", weights_only=True)
    baseline = init[test]
    h = data.take(test)[0]
    old = States("original")
    checks = {}
    priors = score_pairs(ref, head, old, list(range(old.n)))
    testpos = [test.index(i) for i in old.ids]
    table = [
        {
            "id": i,
            "group": meta[i]["group"],
            "row": meta[i]["row"],
            "nw": len(meta[i]["w"]),
            "nl": len(meta[i]["l"]),
            "sft": z,
        }
        for i, z in zip(test, baseline.tolist())
    ]
    numeric = [{"id": i, "sft": z} for i, z in zip(old.ids, priors.tolist())]
    checks["sft_mae"] = (priors - baseline[testpos]).abs().mean().item()
    metrics = {}
    for i, key in enumerate(ARMS[1:], 1):
        for before in (False, True):
            pi = adapter(key, trained=before)
            desc = key + ("_raw" if before else "")
            scores = score_pairs(pi, head, data, test)
            assert torch.isfinite(scores).all()
            diff = margin(scores - baseline)
            for r, z in zip(table, scores.tolist()):
                r[desc] = z
            metrics[desc] = {
                "kl": distance(pi, ref, head, h),
                "logloss": F.softplus(-BETA * diff).mean().item(),
                "accuracy": (0.5 + 0.5 * diff.sign().mean()).item(),
            }
            if not before:
                alternate = score_pairs(pi, head, old, list(range(old.n)))
                for r, z in zip(numeric, alternate.tolist()):
                    r[key] = z
                other = margin(alternate - priors)
                checks[key] = {
                    "agree": int((other.sign() == diff[testpos].sign()).sum()),
                    "tilt_mae": (diff[testpos] - other).abs().mean().item(),
                }
        print(
            f"judge {i}/3 elapsed={time.monotonic() - start:.1f}s {key} {metrics[key]}"
        )
    dump(
        OUT / "test.json",
        {
            "metrics": metrics,
            "rows": table,
            "crosscheck": checks,
            "original_path": numeric,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    data = States()
    head = get_head()
    ref = adapter()
    match(data, head, ref, time.monotonic())
    evaluate(data, head, ref)
