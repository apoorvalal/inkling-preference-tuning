"""Reconcile saved pairs, adapters, policy updates and numerical endpoints."""

import csv
import json
import math

import numpy as np
import torch
from features import EOS, TOKENIZER, encode
from safetensors.torch import load_file

from design import (
    ARMS,
    BETA,
    CACHE,
    LIMIT,
    NCAL,
    NTRAIN,
    ORIG,
    OUT,
    ROUNDS,
    read,
    rows,
    sha,
)


def verify_data(data, plan):
    assert len(data) == len({r["key"] for r in data}) == NTRAIN + NCAL + 438
    assert sha(OUT / "sample.jsonl") == plan["sample_sha256"]
    assert sha(ORIG / "sft.safetensors") == plan["sft_sha256"]
    assert sha(ORIG / "reward-split.jsonl") == plan["source_split"]
    required = ["fit"] * NTRAIN + ["cal"] * NCAL + ["test"] * 438
    assert [r["part"] for r in data] == required
    selected = {
        r["prompt_sha256"]
        for r in map(json.loads, (ORIG / "reward-split.jsonl").read_text().splitlines())
        if r["split"] == "train"
    }
    for i, r in enumerate(data):
        assert i == r["id"] and (r["key"] in selected) == (r["part"] != "test")
        assert encode(r["prompt"]) == r["x"]
        for field, k in (("win", "w"), ("lose", "l")):
            assert r["x"] + r[k] == encode(r["prompt"] + r[field]) + [EOS]
            assert len(r[k]) <= LIMIT
    if (CACHE / "features.safetensors").exists():
        raw = load_file(str(CACHE / "features.safetensors"))
        y = [j for r in data for k in ("w", "l") for j in r[k]]
        assert raw["y"].tolist() == y
        assert raw["h"].shape == (len(y), 2304)
        assert (
            torch.diff(raw["offsets"])
            == torch.tensor([len(r[k]) for r in data for k in ("w", "l")])
        ).all()
    assert read(OUT / "features.json")["sample_sha256"] == plan["sample_sha256"]
    assert read(OUT / "reward-train.json")["model_sha256"] == sha(
        OUT / "reward-matched.safetensors"
    )
    assert read(OUT / "reward-train.json")["sample_sha256"] == plan["sample_sha256"]


def verify_response(s, data):
    assert s["prompt"] == data[s["id"]]["prompt"]
    y = s["actions"]
    assert 0 < len(y) <= LIMIT
    if s["stop"] == "eos":
        assert y[-1] == EOS
        y = y[:-1]
    if s["stop"] == "limit":
        assert len(y) == LIMIT
    text = TOKENIZER.decode(y, skip_special_tokens=False)
    assert text.split("\n\nHuman:")[0].split("\n\nAssistant:")[0] == s["reply"]


def verify_fits(data, plan):
    base = load_file(str(ORIG / "sft.safetensors"))
    distances = read(OUT / "distances.json")
    for arm in ARMS[1:]:
        final = load_file(str(OUT / f"{arm}.safetensors"))
        raw = load_file(str(OUT / f"{arm}-raw.safetensors"))
        assert final.keys() == raw.keys() == base.keys()
        assert all(v.isfinite().all() for v in final.values())
        assert sum(t.numel() for t in final.values()) == 147456
        assert abs(distances["matched"][arm] / distances["target"] - 1) < 0.001
        for k in final:
            assert not torch.equal(raw[k], base[k])
            torch.testing.assert_close(
                final[k], torch.lerp(base[k], raw[k], distances["factors"][arm])
            )
    direct = read(OUT / "dpo-train.json")
    assert direct["n"] == NTRAIN and direct["beta"] == BETA
    assert abs(direct["loss"][0] - math.log(2)) < 0.0001
    assert np.isfinite(direct["loss"]).all()
    assert len({i for block in plan["ppo_blocks"] for i in block}) == 128 * ROUNDS
    for step, ids in enumerate(plan["ppo_blocks"], 1):
        assert max(ids) < NTRAIN
        records = [read(OUT / f"{name}-{step}.json") for name in ("ppo", "ppo_full")]
        for r in records:
            assert r["beta"] == BETA and r["max_logprob_replay_error"] < 0.001
            assert [s["id"] for s in r["samples"]] == ids and len(r["steps"]) == 4
            assert sum(len(s["actions"]) for s in r["samples"]) == r["n_actions"]
            for sample in r["samples"]:
                verify_response(sample, data)
        if step == 1:
            assert [s["actions"] for s in records[0]["samples"]] == [
                s["actions"] for s in records[1]["samples"]
            ]


def verify_outcomes(data, plan):
    stats = read(OUT / "summary.json")
    table = read(OUT / "test.json")["rows"]
    assert [r["id"] for r in table] == [r["id"] for r in data if r["part"] == "test"]
    with (OUT / "pairs.csv").open() as f:
        assert len(list(csv.DictReader(f))) == len(table)
    for name in ARMS[1:]:
        d = np.array(
            [a[name][0] - a["sft"][0] - a[name][1] + a["sft"][1] for a in table]
        )
        goal = stats["arms"][name]
        assert np.isclose(goal["accuracy"], np.mean((d > 0) + 0.5 * (d == 0)))
        assert np.isclose(goal["pair_logloss"], np.logaddexp(0, -BETA * d).mean())
    draws = read(OUT / "draws.json")["policies"]
    assert len(set(plan["draw_ids"])) == 128
    for arm in ARMS:
        assert [s["id"] for s in draws[arm]] == plan["draw_ids"]
        for r in draws[arm]:
            assert data[r["id"]]["part"] == "test"
            verify_response(r, data)
    scores = read(OUT / "scores.json")
    stages = stats["stages"]
    for arm in ("ppo", "ppo_full"):
        assert np.isclose(
            stages["reward_correct"][arm]["mean"], stats["judges"][arm]["test_accuracy"]
        )
        assert np.isclose(
            stages["policy_correct"][arm]["mean"], stats["arms"][arm]["accuracy"]
        )
        assert np.isclose(
            stages["implicit_logloss"][arm]["mean"], stats["arms"][arm]["pair_logloss"]
        )
    assert np.isclose(
        stages["policy_minus_reward"]["full_minus_matched"]["mean"],
        stats["paired"]["ppo_full_vs_ppo"]["accuracy_diff"]["mean"]
        - stages["reward_correct"]["full_minus_matched"]["mean"],
    )
    for obj in scores.values():
        assert len(obj["human_margins"]) == len(table)
        seen = {}
        for name in ARMS:
            for sample, score in zip(draws[name], obj["draws"][name], strict=True):
                key = (sample["id"], sample["reply"])
                assert math.isfinite(score) and seen.setdefault(key, score) == score
    mapping = read(OUT / "blind-key.json")
    blind = read(OUT / "blind.json")
    assert len(mapping) == sum(
        a["reply"] != b["reply"] for a, b in zip(draws["dpo"], draws["ppo"])
    )
    for item, pair in zip(mapping, blind, strict=True):
        k = plan["draw_ids"].index(item["id"])
        assert item["number"] == pair["number"]
        assert pair[item["dpo"]] == draws["dpo"][k]["reply"]
        assert pair["B" if item["dpo"] == "A" else "A"] == draws["ppo"][k]["reply"]


if __name__ == "__main__":
    torch.set_num_threads(3)
    data = rows()
    design = read(OUT / "design.json")
    verify_data(data, design)
    verify_fits(data, design)
    verify_outcomes(data, design)
    print(
        "Verified membership, target masks, optimizer traces, KL budgets, responses, rankings and blind assignments."
    )
