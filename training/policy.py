"""Two short rounds of on-policy PPO with a frozen supervised reference."""

import json
import math
import time
from copy import deepcopy

import torch
from safetensors.torch import load_model, save_model
from torch import nn
from torch.nn import functional as F

from features import OUT
from packed import DEVICE, load_base
from rollouts import prompts, record, reward, rollout
from supervised import Adapter, D, load_split, logits, metrics

BETA, EPS, LAMBDA = 0.05, 0.2, 0.95
EPOCHS = 4
SEED = 602
CHUNK = 32


@torch.no_grad()
def compare(actor, ref, head, h, y):
    # Exact KL across the vocabulary at the visited states, in nats per token.
    logps, kl, logqs = [], [], []
    for x, t in zip(h.split(CHUNK), y.split(CHUNK)):
        p = logits(actor, head, x).log_softmax(-1)
        q = logits(ref, head, x).log_softmax(-1)
        logps.append(p.gather(1, t[:, None]).squeeze(1))
        logqs.append(q.gather(1, t[:, None]).squeeze(1))
        kl.append((p.exp() * (p - q)).sum(-1))
    return torch.cat(logps), torch.cat(logqs), torch.cat(kl).mean().item()


@torch.no_grad()
def credit(replies, critic, h, old, reference, center, scale):
    # Undiscounted finite-horizon episodes. Reset GAE at every response boundary.
    value = critic(h.float()).flatten()
    rewards = -BETA * (old - reference)
    offsets = [0]
    for r in replies:
        end = offsets[-1] + len(r["actions"])
        offsets.append(end)
        rewards[end - 1] += (r["reward"] - center) / scale
    assert offsets[-1] == len(h)
    adv = []
    v, rs = value.tolist(), rewards.tolist()
    for a, b in zip(offsets, offsets[1:]):
        carry = following = 0.0
        episode = []
        for j in reversed(range(a, b)):
            delta = rs[j] + following - v[j]
            carry = delta + LAMBDA * carry
            following = v[j]
            episode.append(carry)
        adv.extend(reversed(episode))
    advantages = torch.tensor(adv, device=h.device)
    targets = value + advantages
    normalized = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    return normalized, targets, value


def update(actor, critic, ref, head, opt, replies, center, scale):
    h, y, old = [torch.cat([r[field] for r in replies]) for field in ("h", "y", "old")]
    replay, q, before = compare(actor, ref, head, h, y)
    error = float((replay - old).abs().max())
    # The rollout and update must see the exact same action distribution and states.
    assert error < 0.001, error
    adv, returns, old_v = credit(replies, critic, h, old, q, center, scale)
    previous = actor.up.weight.detach().clone()
    history = []
    for _ in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros(3, device=DEVICE)
        for idx in torch.arange(len(y), device=DEVICE).split(CHUNK):
            current = -F.cross_entropy(
                logits(actor, head, h[idx]), y[idx], reduction="none"
            )
            ratio = (current - old[idx]).exp()
            objective = torch.minimum(
                ratio * adv[idx], ratio.clamp(1 - EPS, 1 + EPS) * adv[idx]
            )
            v = critic(h[idx].float()).flatten()
            clipped_v = old_v[idx] + (v - old_v[idx]).clamp(-EPS, EPS)
            vloss = torch.maximum(
                (v - returns[idx]).square(), (clipped_v - returns[idx]).square()
            )
            loss = (-objective.sum() + 0.5 * vloss.sum()) / len(y)
            loss.backward()
            total += torch.stack(
                [
                    -objective.detach().sum(),
                    vloss.detach().sum(),
                    ((ratio - 1).abs() > EPS).float().sum(),
                ]
            )
        for module in (actor, critic):
            nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        stats = (total / len(y)).tolist()
        history.append(
            dict(policy_loss=stats[0], value_mse=stats[1], clip_fraction=stats[2])
        )
    new, _, after = compare(actor, ref, head, h, y)
    change = float((actor.up.weight.detach() - previous).norm())
    assert change > 0 and math.isfinite(after)
    return dict(
        n_actions=len(y),
        max_logprob_replay_error=error,
        kl_before=before,
        kl_after=after,
        adapter_update_norm=change,
        mean_reward=sum(r["reward"] for r in replies) / len(replies),
        mean_logprob_delta=float((new - old).mean()),
        steps=history,
    )


def main():
    t0 = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    train, test = prompts()
    base = load_base()
    head = base.lm_head.weight.detach().float()
    ref = Adapter().to(DEVICE)
    load_model(ref, str(OUT / "sft.safetensors"), strict=True)
    ref.eval().requires_grad_(False)
    actor = deepcopy(ref).requires_grad_(True)
    critic = nn.Linear(D, 1).to(DEVICE)
    nn.init.zeros_(critic.weight)
    nn.init.zeros_(critic.bias)
    opt = torch.optim.AdamW(
        [
            dict(params=actor.parameters(), lr=0.0003),
            dict(params=critic.parameters(), lr=0.0002),
        ],
        weight_decay=0,
        foreach=False,
    )
    print("Policy and frozen reference on", torch.xpu.get_device_name(), flush=True)
    info = dict(seed=SEED, kl_beta=BETA, eps=EPS, gae_lambda=LAMBDA, rounds=[])
    for step in (1, 2):
        start = time.monotonic()
        trajectories = rollout(base, actor, head, train, SEED + step, repeats=2)
        took = time.monotonic() - start
        print("sampled", step, len(trajectories), "in", round(took, 1), "s", flush=True)
        scores = reward(trajectories, f"rollout-{step}")
        if step == 1:
            center, scale = float(scores.mean()), max(float(scores.std()), 0.1)
            info.update(reward_center=center, reward_scale=scale)
        result = update(actor, critic, ref, head, opt, trajectories, center, scale)
        print("PPO", step, result, flush=True)
        info["rounds"].append(
            dict(**result, sampling_seconds=took, samples=record(trajectories))
        )
        save_model(actor, str(OUT / f"ppo-{step}.safetensors"))
        save_model(critic, str(OUT / f"critic-{step}.safetensors"))
        (OUT / "ppo.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
    check = Adapter().to(DEVICE)
    load_model(check, str(OUT / "ppo-2.safetensors"), strict=True)
    for p, q in zip(check.parameters(), actor.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    info["dolly"] = metrics(check, head, load_split())
    # Compare the three policies on disjoint questions, never used for optimization.
    heldout = []
    for key, net in [("base", Adapter().to(DEVICE)), ("sft", ref), ("ppo", check)]:
        print("held out", key, flush=True)
        sampled = rollout(base, net, head, test, seed=SEED + 10)
        for row in sampled:
            row["policy"] = key
        heldout.extend(sampled)
    reward(heldout, "evaluation")
    info["heldout"] = record(heldout)
    info["elapsed_seconds"] = time.monotonic() - t0
    info["peak_gib"] = torch.xpu.max_memory_allocated() / 2**30
    (OUT / "ppo.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(
        "completed",
        info["elapsed_seconds"],
        "seconds, peak",
        info["peak_gib"],
        "GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
