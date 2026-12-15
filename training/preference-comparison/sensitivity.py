"""Sensitivity of the human-preference endpoint to smaller KL budgets.
Use only calibration prefixes to find the two lower distances. Never select a fit on test.
"""

import torch

from analyze import estimate, half
from calibrate import shrink
from design import ARMS, CACHE, NCAL, NTRAIN, OUT, dump, read
from direct import States, adapter, get_head, margin, score_pairs


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    head = get_head()
    ref = adapter()
    data = States()
    cal = list(range(NTRAIN, NTRAIN + NCAL))
    test = list(range(NTRAIN + NCAL, data.n))
    original = torch.load(
        CACHE / "reference.pt", map_location="cpu", weights_only=True
    )[test]
    h = data.take(cal)[0]
    meta = read(OUT / "distances.json")
    runs = []
    for frac in (0.25, 0.5):
        budget = frac * meta["target"]
        stats = {"fraction": frac, "target": budget}
        success = {}
        for arm in ARMS[1:]:
            raw = adapter(arm, trained=True)
            net, a, k = shrink(ref, raw, head, h, budget, meta["raw"][arm])
            d = margin(score_pairs(net, head, data, test) - original).double().numpy()
            success[arm] = half(d)
            stats[arm] = {
                "accuracy": float(success[arm].mean()),
                "kl": k,
                "alpha": a,
                "mean_tilt": float(d.mean()),
            }
            print(
                f"fraction={frac} {arm} KL={k:.6f} accuracy={stats[arm]['accuracy']:.3f}"
            )
        stats["difference"] = estimate(success["dpo"] - success["ppo"])
        runs.append(stats)
    dump(OUT / "sensitivity.json", runs)


if __name__ == "__main__":
    main()
