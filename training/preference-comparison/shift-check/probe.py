"""Paired checks on HH test questions, using only frozen policies and reward models."""

from pathlib import Path
import random, re
import torch
from design import rows, read, dump, sha, OUT as old
from features import TOKENIZER, EOS
from settings import OUT, path, load_policy

here = Path(__file__).resolve().parent
seed = 480203
torch.set_num_threads(3)
spec = read(OUT / "frozen.json")["policies"]


def policy(arm, dev):
    step = spec[arm]["step"]
    assert sha(path(arm, step)) == spec[arm]["sha256"]
    return load_policy(arm, step, dev)


def sample():
    assert sha(old / "sample.jsonl") == read(old / "design.json")["sample_sha256"]
    test = [x for x in rows() if x["part"] == "test"]
    assert len(test) == 438
    return test


def permute(test):
    # Condition on word inventory, Inkling token inventory, first and last words, and prompt.
    rng = random.Random(seed + 1)
    pairs = []
    for r in test:
        a = r["win"]
        words = a.split()
        if len(words) < 7:
            continue
        body = words[1:-1]
        for _ in range(200):
            order = rng.sample(body, len(body))
            if sum(a != b for a, b in zip(order, body)) < len(body) * 0.6:
                continue
            it = iter([words[0], *order, words[-1]])
            b = re.sub(r"\S+", lambda m: next(it), a)
            enc = lambda t: TOKENIZER.encode(t, add_special_tokens=False).ids
            ids = enc(b) + [EOS]
            if sorted(ids) != sorted(r["w"]) or r["x"] + ids[:-1] != enc(
                r["prompt"] + b
            ):
                continue
            pairs.append(dict(id=r["id"], x=r["x"], w=r["w"], l=ids, other=b))
            break
    return pairs


@torch.inference_mode()
def run():
    import generate, cache_states
    from supervised import logits
    from packed import load_base
    from grouped import batch_experts

    test = sample()
    pairs = permute(test)
    dump(here / "controls.json", pairs)
    print("Test prompts", len(test), "permutations", len(pairs))
    print("Loading", torch.xpu.get_device_name())
    model = batch_experts(load_base())
    if not (here / "controls.safetensors").exists():
        cache_states.CACHE = here
        cache_states.collect(model, pairs, list(range(len(pairs))), "controls", 3000)
    torch.xpu.empty_cache()
    head = model.lm_head.weight.detach().float()
    generate.logits = lambda pi, w, h: logits(pi, w, h) / 0.85
    prompts = random.Random(seed).sample(test, 128)
    for arm in ["sft", "human", "ppo4k", "dpo4k"]:
        file = here / (arm + ".json")
        if file.exists():
            continue
        replies = generate.generate(
            model, head, policy(arm, "xpu"), prompts, seed + 2, False
        )
        assert [x["id"] for x in replies] == [x["id"] for x in prompts]
        dump(file, replies)
        print(arm, len(replies), "at 32", sum(x["stop"] == "limit" for x in replies))


if __name__ == "__main__":
    run()
