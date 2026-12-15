"""Exact first-token mass outside each prompt's SFT 99% probability set."""

import torch
from probe import here, sample, policy
from direct import get_head, logits
from design import dump
from settings import CACHE, load_policy
from features import EOS


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("highest")
    data = sample()
    assert len(data) == 438
    x = torch.load(CACHE / "prompt-only.pt", map_location="cuda", weights_only=True)
    assert len(x) == 502
    head = get_head()
    arms = [
        "sft",
        "human",
        "ppo4k",
        "ppo104k",
        "dpo4k",
        "dpo104k",
        "human-equal",
        "ppo4k-equal",
        "ppo104k-equal",
        "dpo4k-equal",
        "dpo104k-equal",
    ]
    nets = {k: policy(k, "cuda") for k in arms}
    for epoch in (1, 2, 3):
        k = f"human-epoch{epoch}"
        nets[k] = load_policy("human", epoch, "cuda")
        arms.append(k)
    tokens = torch.tensor([[r["w"][0], r["l"][0]] for r in data], device="cuda")
    results = {}
    for t in [0.85, 1.0]:
        done = {k: [] for k in arms}
        actual = []
        for h, y in zip(x[:438].split(40), tokens.split(40)):
            p = (logits(nets["sft"], head, h) / t).softmax(-1)
            vals, ind = p.sort(dim=1, descending=True)
            mask = vals.cumsum(1, dtype=torch.float64) - vals >= 0.99
            tail = torch.zeros_like(mask).scatter_(1, ind, mask)
            actual.append(tail.gather(1, y).float().cpu())
            assert h.shape[0] == y.shape[0]
            unseen = tail.scatter(1, y, False)
            for k in arms:
                q = (logits(nets[k], head, h) / t).softmax(-1)
                done[k].append(
                    torch.stack(
                        [
                            (q * tail).sum(1),
                            (p - q).abs().sum(1) * 0.5,
                            q[:, EOS],
                            (q * unseen).sum(1),
                        ],
                        dim=1,
                    ).cpu()
                )
        results[str(t)] = {}
        print(
            "Observed HH first tokens in SFT tail", torch.cat(actual).mean(0).tolist()
        )
        results[str(t)]["observed"] = torch.cat(actual).tolist()
        for k in arms:
            y = torch.cat(done[k])
            print(
                t,
                k,
                [round(float(a), 5) for a in y.mean(0)],
                "over half",
                int((y[:, 0] > 0.5).sum()),
            )
            results[str(t)][k] = y.tolist()
    dump(
        here / "first_token.json",
        dict(
            ids=[r["id"] for r in data],
            columns=["tail", "tv", "eos", "tail_excluding_both_starts"],
            values=results,
        ),
    )


if __name__ == "__main__":
    main()
