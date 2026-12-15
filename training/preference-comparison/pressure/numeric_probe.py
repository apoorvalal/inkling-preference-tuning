"""Inspect first-token probability mass on 438 held-out HH prompts before sampling."""

import re

import torch
from design import NCAL, NTRAIN, dump, read, sha
from direct import States, get_head, logits, score_pairs
from features import EOS, TOKENIZER

from settings import DPO, EPOCHS, OUT, load_policy


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    frozen = read(OUT / "frozen.json")
    states = States()
    ids = list(range(NTRAIN + NCAL, states.n))
    a = states.h[[states.offsets[i * 2] for i in ids]]
    b = states.h[[states.offsets[i * 2 + 1] for i in ids]]
    head = get_head()
    decoded = TOKENIZER.decode_batch(
        [[i] for i in range(len(head))], skip_special_tokens=False
    )
    numeric = torch.tensor(
        [i for i, s in enumerate(decoded) if re.fullmatch(r"[0-9]+", s.strip())],
        device="cuda",
    )
    assert len(numeric) > 100
    prior = score_pairs(load_policy("sft", 0, "cuda"), head, states, ids)
    cache = read(OUT / "heldout.json")
    result = {}
    for tag, arm, step in [(k, k, p["step"]) for k, p in frozen["policies"].items()] + [
        (f"{k}-epoch-{n}", k, n) for k in DPO for n in range(1, EPOCHS)
    ]:
        net = load_policy(arm, step, "cuda")
        v = torch.cat([logits(net, head, x) for x in a.split(96)])
        stats = {}
        for temp in (1.0, 0.85):
            p = (v / temp).softmax(-1)
            z = p[:, numeric].sum(1)
            stats[str(temp)] = {
                "mean_numeric": z.mean().item(),
                "median_numeric": z.median().item(),
                "numeric_over_half": int((z > 0.5).sum()),
                "mean_stop": p[:, EOS].mean().item(),
            }
        if tag in frozen["policies"]:
            gap = score_pairs(net, head, states, ids) - prior
            torch.testing.assert_close(
                gap[:, 0] - gap[:, 1],
                torch.tensor(cache["policies"][tag]["shift"]),
                rtol=1e-5,
                atol=1e-4,
            )
            stats["mean_logp_change"] = gap.mean(0).tolist()
        result[tag] = stats
        print(
            tag,
            "digit probability",
            round(stats["0.85"]["mean_numeric"], 5),
            "changes",
            stats.get("mean_logp_change"),
        )
    dump(
        OUT / "numeric-probe.json",
        {
            "policies": result,
            "n": len(ids),
            "numeric_tokens": len(numeric),
            "first_state_mean_abs_diff": float((a.float() - b.float()).abs().mean()),
            "manifest": sha(OUT / "frozen.json"),
        },
    )


if __name__ == "__main__":
    run()
