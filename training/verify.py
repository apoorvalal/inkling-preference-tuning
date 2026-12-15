"""Check the saved experiment without allocating either GPU."""

import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from locations import HH, INKLING, DOLLY

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def check_splits():
    rows = [
        json.loads(x) for x in (OUT / "reward-split.jsonl").read_text().splitlines()
    ]
    rm = read("reward")
    used = {r["prompt_sha256"] for r in rows}
    assert len(rows) == len(used) == rm["n_train"] + rm["test"]["all"]["pairs"]
    assert not any("red-team" in x["group"] for x in rows)
    train = {r["prompt_sha256"] for r in rows if r["split"] == "train"}
    test = {r["prompt_sha256"] for r in rows if r["split"] == "test"}
    eligible = set()
    excluded_overlap = []
    for file in HH.glob("*/test.jsonl.gz"):
        with gzip.open(file, "rb") as data:
            for i, line in enumerate(data):
                item = json.loads(line)
                a, sep, y = item["chosen"].rpartition("\n\nAssistant:")
                b, _, z = item["rejected"].rpartition("\n\nAssistant:")
                if (
                    a == b
                    and sep
                    and a.strip()
                    and y.strip()
                    and z.strip()
                    and y.strip() != z.strip()
                ):
                    eligible.add(digest(a))
                elif digest(a) in train:
                    excluded_overlap.append((file.parent.name, i))
    assert test <= eligible and train.isdisjoint(eligible)
    print("Unscored raw test records sharing a prompt with training:", excluded_overlap)
    source = read("dolly")
    path = DOLLY
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source["source_sha256"]
    dolly = [
        json.loads(l)["instruction"].strip().lower()
        for l in path.read_bytes().splitlines()
    ]
    questions = [dolly[r["source_row"]] for r in source["rows"]]
    assert len(set(questions)) == len(questions) == 240
    assert Counter(r["split"] for r in source["rows"]) == {"train": 192, "test": 48}
    ppo = read("ppo")
    prompts = [{r["prompt"] for r in b["samples"]} for b in ppo["rounds"]]
    held = {r["prompt"] for r in ppo["heldout"]}
    assert len(held) == len(prompts[0]) == 8 and prompts[0] == prompts[1]
    assert held.isdisjoint(prompts[0])
    for p in held | prompts[0]:
        human = p.removesuffix("\n\nAssistant:")
        assert digest(human) not in used
        assert human.strip().removeprefix("Human:").strip().lower() not in questions


def digest(q):
    return hashlib.sha256(" ".join(q.lower().split()).encode()).hexdigest()


def check_saved(name, samples):
    texts = read(name)
    scores = read(name + ".scores")
    assert texts == [r["prompt"] + r["reply"] for r in samples]
    assert scores == [r["reward"] for r in samples] and all(map(math.isfinite, scores))


def check_policy():
    ppo = read("ppo")
    rows = []
    for i, b in enumerate(ppo["rounds"], 1):
        assert sum(len(r["actions"]) for r in b["samples"]) == b["n_actions"]
        assert (
            b["kl_after"] > 0
            and b["max_logprob_replay_error"] < 0.001
            and len(b["steps"]) == 4
        )
        check_saved(f"rollout-{i}", b["samples"])
        rows.extend(b["samples"])
    assert len(rows) == 32
    previous = None
    for key in ("sft", "ppo-1", "ppo-2"):
        current = load_file(OUT / (key + ".safetensors"))
        assert sum(v.numel() for v in current.values()) == 147456
        assert all(v.isfinite().all() for v in current.values())
        if previous is not None:
            assert all(not torch.equal(v, previous[n]) for n, v in current.items())
        previous = current
    result = read("evaluation-5")
    held = result["samples"]
    assert len(held) == 120
    check_saved("evaluation", held[:24])
    check_saved("additional-evaluation", held[24:])
    assert [dict(x, draw=0) for x in ppo["heldout"]] == held[:24]
    for item in result["means_by_prompt"]:
        for name in ("base", "sft", "ppo"):
            group = [
                r for r in held if r["prompt"] == item["prompt"] and r["policy"] == name
            ]
            assert sorted(x["draw"] for x in group) == list(range(5))
            assert math.isclose(mean(x["reward"] for x in group), item[name])
    tokenizer = Tokenizer.from_file(str(INKLING / "tokenizer.json"))
    for row in rows + held:
        seq = row["actions"]
        if row["stop"] == "eos":
            assert seq[-1] == 199999
            seq = seq[:-1]
        if row["stop"] == "limit":
            assert len(seq) == 32
        decoded = tokenizer.decode(seq, skip_special_tokens=False)
        assert decoded.split("\n\nHuman:")[0].split("\n\nAssistant:")[0] == row["reply"]


if __name__ == "__main__":
    check_splits()
    check_policy()
    print("Verified splits, saved weights, token sequences, scores and paired draws.")
