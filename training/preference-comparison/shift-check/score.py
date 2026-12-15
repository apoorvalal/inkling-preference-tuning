"""Rescore intact and word-permuted replies. No estimates are updated."""

import sys
import numpy as np
import torch
from safetensors.torch import load_file
from design import dump, read
from probe import here, policy, sample

test = {x["id"]: x for x in sample()}


def rms(texts):
    from modern_score import score
    from modern_data import tokenizer
    from ppo_worker import judges, rewards

    unique = list(dict.fromkeys(texts))
    tok = tokenizer()
    pred = {"base": score("base", unique)}
    for k, m in judges().items():
        pred[{"ppo": "4k", "ppo_full": "104k"}[k]] = rewards(m, tok, unique)
    index = {x: i for i, x in enumerate(unique)}
    return {k: np.asarray([v[index[x]] for x in texts]) for k, v in pred.items()}


@torch.inference_mode()
def controls():
    from direct import get_head, logits

    pairs = read(here / "controls.json")
    texts = [
        test[p["id"]]["prompt"] + s
        for p in pairs
        for s in [test[p["id"]]["win"], p["other"]]
    ]
    data = load_file(str(here / "controls.safetensors"), device="cuda")
    assert data["ids"].tolist() == list(range(len(pairs)))
    lengths = data["offsets"].diff().tolist()
    assert lengths[::2] == lengths[1::2]
    assert data["y"].tolist() == [t for p in pairs for y in [p["w"], p["l"]] for t in y]
    W = get_head()

    def logp(k, head):
        pi = policy(k, "cuda")
        ll = torch.cat(
            [
                logits(pi, head, u).log_softmax(-1).gather(1, y[:, None]).squeeze(-1)
                for u, y in zip(data["h"].split(128), data["y"].split(128))
            ]
        )
        pieces = ll.split(lengths)
        vals = torch.stack([q.sum() for q in pieces]).cpu().numpy().reshape(-1, 2)
        stops = torch.stack([q[-1] for q in pieces]).cpu().numpy().reshape(-1, 2)
        return vals, stops

    ref, rs = logp("sft", W)
    output = dict(ids=[p["id"] for p in pairs], sft=ref.tolist())
    for k in [
        "human",
        "dpo4k",
        "dpo104k",
        "ppo4k",
        "ppo104k",
        "human-equal",
        "dpo4k-equal",
        "dpo104k-equal",
    ]:
        l, s = logp(k, W)
        d = l - ref
        sd = s - rs
        print(
            k,
            "direct",
            np.mean(l[:, 0] > l[:, 1]),
            "implicit",
            np.mean(d[:, 0] > d[:, 1]),
            "excl stop",
            np.mean((d - sd)[:, 0] > (d - sd)[:, 1]),
            "changes",
            d.mean(0),
        )
        output[k] = l.tolist()
        output[k + "-end-delta"] = sd.tolist()
    del W
    for k, y in rms(texts).items():
        m = y.reshape(-1, 2)
        print(k, (m[:, 0] > m[:, 1]).mean())
        output["rm-" + k] = m.tolist()
    dump(here / "control_scores.json", output)


@torch.inference_mode()
def fresh():
    arms = ["sft", "human", "ppo4k", "dpo4k"]
    rows = {k: read(here / (k + ".json")) for k in arms}
    ids = [v["id"] for v in rows["sft"]]
    assert all([v["id"] for v in rows[k]] == ids for k in arms)
    assert all(test[v["id"]]["prompt"] == v["prompt"] for k in arms for v in rows[k])
    items = ["win", "lose"] + arms
    texts = [
        test[i]["prompt"] + val
        for j, i in enumerate(ids)
        for val in [
            test[i]["win"],
            test[i]["lose"],
            *[rows[k][j]["reply"] for k in arms],
        ]
    ]
    values = {k: np.reshape(v, (len(ids), -1)) for k, v in rms(texts).items()}
    dump(
        here / "fresh_scores.json",
        {
            "ids": ids,
            "columns": items,
            "scores": {k: v.tolist() for k, v in values.items()},
        },
    )
    for a, b in [
        (0, 1),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
        (3, 2),
        (4, 2),
        (5, 2),
        (3, 4),
    ]:
        m = np.array([np.sign(v[:, a] - v[:, b]) for v in values.values()])
        print(
            items[a],
            items[b],
            list(values),
            "wins",
            (m > 0).sum(1),
            "ties",
            (m == 0).sum(1),
            "agree Base 4k, Base 104k, Large",
            [(m[j] == m[k]).sum().item() for j, k in [(0, 1), (0, 2), (1, 2)]],
        )


if __name__ == "__main__":
    {"control": controls, "fresh": fresh}[sys.argv[1]]()
