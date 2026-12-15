"""Experiment paths and fixed training budgets. Parent comparison is read-only."""

import random
from pathlib import Path

import torch
from design import CACHE as OLD_CACHE
from design import NTRAIN, dump, read, rows, sha
from design import OUT as OLD
from safetensors.torch import load_model, save_model
from supervised import Adapter

ROOT = Path(__file__).resolve().parent
OUT, CACHE, WEIGHTS, LOGS = [
    ROOT / p for p in ("results", "cache", "checkpoints", "logs")
]
for where in (OUT, CACHE, WEIGHTS, LOGS):
    where.mkdir(exist_ok=True)
SEED = 623001
PPO = ("ppo4k", "ppo104k")
DPO = ("dpo4k", "dpo104k", "human")
KEYS = ("ppo", "ppo_full")
BETA = 0.025
ACTOR_LR = 5e-4
DPO_LR = 2.5e-4
EPOCHS = 4
STEPS = 6
LAST = 32
INITIAL = 8


def path(arm, step):
    return WEIGHTS / f"{arm}-{step:02d}.safetensors"


def resume_path(arm, step):
    return (
        OLD_CACHE / f"{KEYS[PPO.index(arm)]}-8.pt"
        if step == 8
        else CACHE / f"{arm}-{step}.pt"
    )


def freeze(net, arm, step):
    dest = path(arm, step)
    if dest.exists():
        from safetensors.torch import load_file

        other = load_file(str(dest))
        for k, v in net.state_dict().items():
            torch.testing.assert_close(v.detach().cpu(), other[k], rtol=0, atol=0)
        return
    tmp = dest.with_suffix(".tmp")
    save_model(net, str(tmp))
    tmp.chmod(0o444)
    tmp.replace(dest)


def load_policy(arm, step, device):
    net = Adapter()
    if arm != "base":
        load_model(net, str(path(arm, step)), strict=True)
    return net.eval().requires_grad_(False).to(device)


def plan():
    data = rows()
    info = read(OLD / "design.json")
    assert info["sample_sha256"] == sha(OLD / "sample.jsonl")
    used = {i for block in info["ppo_blocks"] for i in block}
    rest = sorted(set(range(NTRAIN)) - used)
    rng = random.Random(SEED)
    rng.shuffle(rest)
    rest.sort(key=lambda i: len(data[i]["x"]))
    blocks = [rest[i : i + 128] for i in range(0, len(rest), 128)]
    rng.shuffle(blocks)
    assert len(blocks) == LAST - INITIAL and len(rest) == 3072 and len(used) == 1024
    spec = {
        "seed": SEED,
        "beta": BETA,
        "actor_lr": ACTOR_LR,
        "dpo_lr": DPO_LR,
        "dpo_epochs": EPOCHS,
        "ppo_updates_per_round": STEPS,
        "ppo_start": INITIAL,
        "ppo_end": LAST,
        "sample_sha256": info["sample_sha256"],
        "sft_sha256": info["sft_sha256"],
        "ppo_blocks": info["ppo_blocks"] + blocks,
    }
    if (OUT / "plan.json").exists():
        assert read(OUT / "plan.json") == spec
    else:
        dump(OUT / "plan.json", spec)
    for arm, orig in zip(PPO, KEYS):
        net = Adapter()
        load_model(net, str(OLD / (orig + "-raw.safetensors")), strict=True)
        loaded = torch.load(resume_path(arm, 8), weights_only=True, map_location="cpu")
        for k, w in net.state_dict().items():
            assert torch.equal(w, loaded["actor"][k])
        freeze(net, arm, 8)
    sft = Adapter()
    source = OLD.parent.parent / "results" / "sft.safetensors"
    assert sha(source) == spec["sft_sha256"]
    load_model(sft, str(source), strict=True)
    freeze(sft, "sft", 0)
    print(
        "Verified SFT and both unscaled round-8 PPO states. Plan covers",
        NTRAIN,
        "training prompts.",
    )


if __name__ == "__main__":
    plan()
