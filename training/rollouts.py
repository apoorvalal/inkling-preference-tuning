"""Short on-policy completions. Only the prompt/response strings go to the CUDA worker."""

import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

from features import EOS, OUT, TOKENIZER, encode
from packed import DEVICE
from locations import HH
from supervised import logits

# Human-selected ordinary single-turn questions with equal token lengths per batch.
# These are zero-based rows in helpful-base/train, never preference labels.
TRAIN = [14466, 17034, 18441, 23677, 27495, 28403, 31193, 39004]
EVAL = [13104, 13387, 16281, 25569, 26144, 35280, 39057, 40273]
CUDA_PYTHON = os.environ.get("CUDA_PYTHON", "python3")
LIMIT = 32


def prompts():
    used = {
        json.loads(s)["prompt_sha256"]
        for s in (OUT / "reward-split.jsonl").read_text().splitlines()
    }
    wanted = set(TRAIN + EVAL)
    prompts = {}
    with gzip.open(HH / "helpful-base/train.jsonl.gz", "rb") as f:
        for i, line in enumerate(f):
            if i not in wanted:
                continue
            r = json.loads(line)
            human, sep, _ = r["chosen"].rpartition("\n\nAssistant:")
            assert human and sep and human == r["rejected"].rpartition(sep)[0]
            key = hashlib.sha256(" ".join(human.lower().split()).encode()).hexdigest()
            assert key not in used
            used.add(key)
            prompts[i] = human + sep
    return [[prompts[j] for j in idx] for idx in (TRAIN, EVAL)]


@torch.no_grad()
def rollout(base, actor, head, questions, seed, repeats=1, limit=LIMIT, greedy=False):
    # Every step samples from the full untempered policy used in the PPO ratio.
    texts = [q for q in questions for _ in range(repeats)]
    prefix = [encode(q) for q in texts]
    assert len(set(map(len, prefix))) == 1
    x = torch.tensor(prefix, device=DEVICE)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    cache = None
    states, actions, old = [], [], []
    for _ in range(limit):
        out = base.model(input_ids=x, cache=cache, use_cache=True)
        cache = out.cache
        h = out.last_hidden_state[:, -1, :].contiguous()
        dist = logits(actor, head, h)
        x = (
            dist.argmax(-1, keepdim=True)
            if greedy
            else torch.multinomial(dist.softmax(-1), 1, generator=rng)
        )
        states.append(h)
        actions.append(x[:, 0])
        old.append(dist.log_softmax(-1).gather(1, x)[:, 0])

    # Keep the sampled end action. Later batched steps contribute neither reward nor loss.
    states, actions, old = [torch.stack(s, dim=1) for s in (states, actions, old)]
    trajectories = []
    for i, seq in enumerate(actions.tolist()):
        for n, token in enumerate(seq, 1):
            if token == EOS:
                text = TOKENIZER.decode(seq[: n - 1], skip_special_tokens=False)
                stop = "eos"
                break
            text = TOKENIZER.decode(seq[:n], skip_special_tokens=False)
            if "\n\nHuman:" in text or "\n\nAssistant:" in text:
                text = text.split("\n\nHuman:")[0].split("\n\nAssistant:")[0]
                stop = "turn"
                break
        else:
            stop = "limit"
        trajectories.append(
            dict(
                prompt=texts[i],
                reply=text,
                stop=stop,
                actions=seq[:n],
                h=states[i, :n],
                y=actions[i, :n],
                old=old[i, :n],
            )
        )
    return trajectories


def reward(trajectories, tag):
    # Run CUDA PyTorch independently from Intel PyTorch. No gradients or KV transfer.
    assert (OUT / "reward.safetensors").exists()
    file = OUT / (tag + ".json")
    file.write_text(
        json.dumps([r["prompt"] + r["reply"] for r in trajectories], indent=2)
    )
    env = os.environ.copy()
    for name in (
        "ZE_ENABLE_ALT_DRIVERS",
        "LD_LIBRARY_PATH",
        "TRITON_DEFAULT_BACKEND",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    ):
        env.pop(name, None)
    subprocess.run(
        [CUDA_PYTHON, str(Path(__file__).with_name("reward.py")), "--score", str(file)],
        check=True,
        env=env,
    )
    scores = json.loads(file.with_suffix(".scores.json").read_text())
    assert len(scores) == len(trajectories)
    for row, value in zip(trajectories, scores):
        row["reward"] = value
    return torch.tensor(scores)


def record(trajectories):
    return [
        {k: v for k, v in r.items() if not torch.is_tensor(v)} for r in trajectories
    ]
