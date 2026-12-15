"""Compare held-out likelihoods using an identical split into batches for every policy."""

import torch
from design import CACHE as OLD_CACHE
from design import NCAL, NTRAIN, dump, read, sha
from direct import States, get_head, margin, score_pairs
from torch.nn.functional import softplus

from settings import BETA, OUT, load_policy


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    frozen = read(OUT / "frozen.json")
    states, head = States(), get_head()
    ids = list(range(NTRAIN + NCAL, states.n))
    ref = score_pairs(load_policy("sft", 0, "cuda"), head, states, ids)
    original = torch.load(
        OLD_CACHE / "reference.pt", map_location="cpu", weights_only=True
    )[ids]
    error = float((ref - original).abs().max())
    assert error < 0.001
    print("Maximum absolute reference log probability difference", error)
    records = {}
    for k, prev in frozen["policies"].items():
        net = load_policy(k, prev["step"], "cuda")
        lp = score_pairs(net, head, states, ids)
        shift = margin(lp - ref)
        if k == "sft":
            assert (shift == 0).all()
        records[k] = {
            "direction": float((0.5 + 0.5 * shift.double().sign()).mean()),
            "hh_loss": float(softplus(-BETA * shift.double()).mean()),
            "mean_shift": float(shift.double().mean()),
            "changed_signs": int((shift.sign() != margin(lp - original).sign()).sum()),
            "shift": shift.tolist(),
        }
        print(k, records[k]["direction"], records[k]["changed_signs"])
    dump(
        OUT / "heldout.json",
        {
            "manifest": sha(OUT / "frozen.json"),
            "ids": ids,
            "max_difference": error,
            "policies": records,
        },
    )


if __name__ == "__main__":
    run()
