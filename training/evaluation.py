"""Add four paired draws per question to the initial held-out draw, retaining all five."""

import json
import time
from statistics import mean

import torch
from safetensors.torch import load_model

from features import OUT
from packed import DEVICE, load_base
from rollouts import prompts, record, reward, rollout
from supervised import Adapter

SEED = 5271


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    start = time.monotonic()
    test = prompts()[1]
    base = load_base()
    head = base.lm_head.weight.float()
    rows = []
    for key, path in [
        ("base", None),
        ("sft", "sft.safetensors"),
        ("ppo", "ppo-2.safetensors"),
    ]:
        actor = Adapter().to(DEVICE)
        if path:
            load_model(actor, str(OUT / path), strict=True)
        seq = rollout(base, actor, head, test, seed=SEED, repeats=4)
        for i, r in enumerate(seq):
            r.update(policy=key, draw=1 + i % 4)
        rows.extend(seq)
        print(key, len(seq), round(time.monotonic() - start), flush=True)
    reward(rows, "additional-evaluation")
    first = json.loads((OUT / "ppo.json").read_text())["heldout"]
    for r in first:
        r["draw"] = 0
    together = first + record(rows)
    table = []
    for prompt in test:
        group = {}
        for policy in ("base", "sft", "ppo"):
            samples = [
                r for r in together if r["prompt"] == prompt and r["policy"] == policy
            ]
            assert sorted(x["draw"] for x in samples) == list(range(5))
            group[policy] = mean(x["reward"] for x in samples)
        table.append(dict(prompt=prompt, **group))
    out = dict(
        seed=SEED,
        seconds=time.monotonic() - start,
        peak_gib=torch.xpu.max_memory_allocated() / 2**30,
        means_by_prompt=table,
        samples=together,
    )
    (OUT / "evaluation-5.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for k in ("base", "sft", "ppo"):
        a = [x for x in together if x["policy"] == k]
        print(
            k,
            mean(x["reward"] for x in a),
            sum(not x["reply"].strip() for x in a),
            "empty",
            sum(x["stop"] == "limit" for x in a),
            "hit limit",
        )
    print("higher PPO means", sum(r["ppo"] > r["sft"] for r in table))


if __name__ == "__main__":
    main()
