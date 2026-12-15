"""CUDA service for both PPO runs. Only frozen states and sampled actions cross devices."""

import json
import sys
from copy import deepcopy
from statistics import mean

import policy
import torch
from modern_data import tokenizer
from modern_model import ModernReward
from safetensors.torch import load_model, save_model
from supervised import D
from torch import nn
from transformers.initialization import no_init_weights

from design import BETA, CACHE, OUT, ROUNDS, SEED, dump, read, sha
from direct import adapter, get_head

# Reuse the pilot's GAE, clipped policy surrogate and clipped value loss.
policy.DEVICE = torch.device("cuda")
policy.BETA = BETA
policy.CHUNK = 128


def judges():
    with no_init_weights():
        full = ModernReward("large", trained=True)
        other = deepcopy(full)
        load_model(other, str(OUT / "reward-matched.safetensors"), strict=True)
    return {
        "ppo": other.eval().cuda().requires_grad_(False),
        "ppo_full": full.eval().cuda().requires_grad_(False),
    }


@torch.no_grad()
def rewards(net, tok, strings):
    ids = [e.ids for e in tok.encode_batch(strings)]
    assert max(map(len, ids)) <= 8192
    result = torch.cat([net(ids[i : i + 32]) for i in range(0, len(ids), 32)])
    assert torch.isfinite(result).all()
    return result.tolist()


def update(key, step, net, tok, head, ref):
    samples = torch.load(
        CACHE / f"{key}-rollout.pt", map_location="cpu", weights_only=True
    )
    assert [s["id"] for s in samples] == read(OUT / "design.json")["ppo_blocks"][
        step - 1
    ]
    actor = deepcopy(ref).requires_grad_(True).train()
    critic = nn.Linear(D, 1, device="cuda")
    nn.init.zeros_(critic.weight)
    nn.init.zeros_(critic.bias)
    opt = torch.optim.AdamW(
        [
            {"params": actor.parameters(), "lr": 3e-4},
            {"params": critic.parameters(), "lr": 2e-4},
        ],
        weight_decay=0,
        foreach=False,
    )
    if step > 1:
        last = torch.load(
            CACHE / f"{key}-{step - 1}.pt", map_location="cpu", weights_only=True
        )
        actor.load_state_dict(last["actor"])
        critic.load_state_dict(last["critic"])
        opt.load_state_dict(last["opt"])
        center = last["center"]
    scores = rewards(net, tok, [s["prompt"] + s["reply"] for s in samples])
    if step == 1:
        center = mean(scores)
    for s, score in zip(samples, scores):
        s["reward"] = score
        for field in ("old", "h", "y"):
            s[field] = s[field].cuda()
    # Subtract a constant baseline only. Unit scale keeps the common raw BTL beta.
    info = policy.update(actor, critic, ref, head, opt, samples, center, 1.0)
    info.update(
        center=center,
        beta=BETA,
        step=step,
        arm=key,
        samples=[
            {k: v for k, v in s.items() if not torch.is_tensor(v)} for s in samples
        ],
    )
    path = CACHE / f"{key}-{step}.pt"
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "opt": opt.state_dict(),
            "center": center,
        },
        path,
    )
    if step == ROUNDS:
        save_model(actor, str(OUT / f"{key}-raw.safetensors"))
    dump(OUT / f"{key}-{step}.json", info)
    return {
        "arm": key,
        "step": step,
        "kl": info["kl_after"],
        "replay": info["max_logprob_replay_error"],
        "reward": info["mean_reward"],
    }


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    assert read(OUT / "reward-train.json")["sample_sha256"] == sha(OUT / "sample.jsonl")
    ref = adapter()
    head = get_head()
    nets = judges()
    tok = tokenizer()
    for cmd in sys.stdin:
        step = int(cmd.strip())
        result = [update(key, step, net, tok, head, ref) for key, net in nets.items()]
        print(json.dumps(result), flush=True)
