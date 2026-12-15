"""Check checkpoint identities, sample membership, paired noise, reply text and reader data."""

import json
import math
import sys

import numpy as np
import torch
from design import NTRAIN, ORIG, dump, read, rows, sha
from design import OUT as OLD
from features import EOS, TOKENIZER
from safetensors.torch import load_file

from probes import truncate
from settings import (
    ACTOR_LR,
    BETA,
    DPO,
    DPO_LR,
    EPOCHS,
    INITIAL,
    KEYS,
    OUT,
    PPO,
    ROOT,
    STEPS,
    path,
    resume_path,
)


def compare_weights(arm, n, cache):
    w = load_file(str(path(arm, n)))
    state = torch.load(cache, map_location="cpu", weights_only=True)["actor"]
    assert sum(a.numel() for a in w.values()) == 147456
    assert all(
        torch.isfinite(v).all() and torch.equal(state[k], v) for k, v in w.items()
    )
    assert path(arm, n).stat().st_mode & 0o222 == 0


def verify_training():
    plan = read(OUT / "plan.json")
    trial = read(OUT / "frozen.json")
    assert sha(OUT / "sources.json") == trial["source_sha256"]
    for key, digest in read(OUT / "sources.json").items():
        src = ROOT / key
        if src.stat().st_size < 3_000_000_000:
            assert sha(src) == digest
    assert plan["sample_sha256"] == sha(OLD / "sample.jsonl")
    assert plan["sft_sha256"] == sha(ORIG / "sft.safetensors")
    labels = read(OUT / "labels.json")
    assert labels["sample"] == plan["sample_sha256"]
    assert labels["sources"] == {
        "dpo4k": sha(OLD / "reward-matched.safetensors"),
        "dpo104k": sha(ORIG / "modernbert/large.safetensors"),
    }
    for k, s in labels["scores"].items():
        assert np.shape(s) == (NTRAIN, 2) and np.isfinite(s).all()
    first, second = [
        np.sign(np.subtract(*np.transpose(labels["scores"][k]))) for k in DPO[:2]
    ]
    # Refitted reward models can change individual labels. The recorded fit
    # is checked separately in the CPU replication.
    assert (first * second != 0).all() and (first != second).any()
    print("Disagreements between fitted reward models", int(sum(first != second)))
    assert sorted(i for batch in plan["ppo_blocks"] for i in batch) == list(
        range(NTRAIN)
    )
    data = rows()
    maximum = 0
    for arm, old in zip(PPO, KEYS, strict=True):
        compare_weights(arm, INITIAL, resume_path(arm, INITIAL))
        for n, batch in enumerate(plan["ppo_blocks"], 1):
            f = (OLD / f"{old}-{n}.json") if n <= INITIAL else OUT / f"{arm}-{n}.json"
            r = read(f)
            assert [s["id"] for s in r["samples"]] == batch
            for s in r["samples"]:
                assert (
                    s["prompt"] == data[s["id"]]["prompt"] and len(s["actions"]) <= 32
                )
                used, text, stop = truncate(s["actions"], "chat")
                assert (
                    used == len(s["actions"])
                    and text == s["reply"]
                    and stop == s["stop"]
                )
                assert stop != "limit" or used == 32
            maximum = max(maximum, r["max_logprob_replay_error"])
            if n > INITIAL:
                assert r["sha256"] == sha(path(arm, n)) and r["arm"] == arm
                assert (
                    len(r["steps"]) == STEPS
                    and r["lr"] == ACTOR_LR
                    and r["beta"] == BETA
                )
                assert (
                    r["seed"] == plan["seed"] + 500 * n and r["adapter_update_norm"] > 0
                )
                compare_weights(arm, n, resume_path(arm, n))
    assert maximum < 0.001
    for arm in DPO:
        for e in range(1, EPOCHS + 1):
            d = read(OUT / f"{arm}-{e}.json")
            assert d["lr"] == DPO_LR and d["beta"] == BETA
            assert d["sha256"] == sha(path(arm, e))
            assert len(d["losses"]) == 128 and np.isfinite(d["losses"]).all()
            if e == 1:
                assert abs(d["losses"][0] - math.log(2)) < 0.0001
            compare_weights(arm, e, ROOT / "cache" / f"{arm}-{e}.pt")
    sft = load_file(str(ORIG / "sft.safetensors"))
    assert len(trial["policies"]) == 12
    for tag, spec in trial["policies"].items():
        if tag == "base":
            assert spec["file"] is None
            continue
        file = path(tag, spec["step"])
        assert spec["file"] == file.name and sha(file) == spec["sha256"]
        if spec["kind"] == "equal":
            assert abs(spec["calibration_kl"] / trial["target"] - 1) < 0.001
            original = load_file(str(path(spec["arm"], spec["step"])))
            for k, v in load_file(str(file)).items():
                torch.testing.assert_close(
                    v, torch.lerp(sft[k], original[k], spec["alpha"])
                )
    print(
        "Verified 8,192 PPO training replies, three DPO traces and both sets of frozen policies."
    )
    return maximum


def verify_samples():
    meta = read(OUT / "checkpoint-index.json")
    frozen = read(OUT / "frozen.json")
    metrics = read(OUT / "heldout.json")
    assert (
        metrics["manifest"]
        == meta["generation_manifest_sha256"]
        == sha(OUT / "frozen.json")
    )
    assert meta["policies"]["sft"]["direction"] == 0.5
    for key, v in meta["policies"].items():
        assert v["sha256"] == frozen["policies"][key]["sha256"]
        assert v["direction"] == metrics["policies"][key]["direction"]
    cfg = read(OUT / "prefixes.json")
    digest = sha(OUT / "frozen.json")
    assert meta["prefixes"] == sha(OUT / "prefixes.json")
    prompts = cfg["prefixes"]
    assert len({p["prompt"] for p in prompts}) == 64 and not any(
        p["hh_exact"] for p in prompts
    )
    for p in prompts:
        assert p["x"] == TOKENIZER.encode(p["prompt"], add_special_tokens=False).ids
    paired = list(map(json.loads, (OUT / "paired.jsonl").read_text().splitlines()))
    assert len(paired) == 128
    html = (ROOT / "reader.html").read_text()
    view = json.loads(html.split('id="payload">')[1].split("</script>")[0])
    assert not view["preview"] and view["policies"] == meta["policies"]
    noise = read(OUT / "generated.json")["noise"]
    assert len(noise) == 64
    for k, spec in meta["policies"].items():
        batch = read(OUT / f"samples-{k}.json")
        assert (
            batch["arm"] == k
            and batch["manifest"] == digest
            and batch["noise"] == noise
        )
        assert batch["checkpoint"] == spec["sha256"]
        for s, r, p, card in zip(
            batch["replies"],
            paired,
            prompts * cfg["draws"],
            view["samples"][k],
            strict=True,
        ):
            assert r["id"] == s["id"] == p["id"] and r["draw"] == s["draw"]
            assert p["prompt"] == r["prompt"] == view["prefixes"][p["id"] - 1]["prompt"]
            n, text, stop = truncate(s["actions"], p["mode"])
            assert len(s["actions"]) == n and 0 < n <= cfg["limit"]
            assert n == cfg["limit"] or stop != "limit"
            assert (stop == "eos") == (s["actions"][-1] == EOS)
            a = r["responses"][k]
            assert text == s["reply"] == a["reply"] == card["reply"]
            assert stop == s["stop"] == a["stop"] == card["stop"]
            assert card["tokens"] == len(
                TOKENIZER.encode(text, add_special_tokens=False).ids
            )
            assert card["repeat"] == a["style"]["repeat"]
            assert card["digits"] == a["style"]["digits"]
            for field in ("entropy", "logp", "top1"):
                assert len(s[field]) == n and np.isfinite(s[field]).all()
            assert (
                min(s["top1"]) >= 0 and max(s["top1"]) <= 1 and max(s["logp"]) <= 1e-5
            )
    numbers = read(OUT / "numeric-probe.json")
    assert numbers["manifest"] == digest and numbers["n"] == 438
    assert numbers["numeric_tokens"] == 1110
    estimates = read(OUT / "style-test.json")["results"]
    for rules in estimates.values():
        for tests in rules.values():
            for sample in tests.values():
                scores = np.array(sample["margin"])
                assert scores.shape == (128,) and np.isfinite(scores).all()
                assert np.isclose(
                    sample["accuracy"],
                    np.mean(np.where(abs(scores) < 1e-8, 0.5, scores > 0)),
                )
    judgments = read(OUT / "judgments.json")["results"]
    assert len(judgments) == 12 * 64 * 2
    seen = {}
    for row in judgments:
        assert 1 <= row["id"] <= 32
        if row["horizon"] == "full":
            idx = (row["draw"] - 1) * 64 + row["id"] - 1
            answer = paired[idx]["responses"][row["arm"]]["reply"]
            assert row["scores"] == seen.setdefault((row["id"], answer), row["scores"])
        assert np.isfinite(list(row["scores"].values())).all()
    print(
        "Verified 1,536 paired replies with common noise, all stop reasons, both judgment horizons and exact text in HTML and JSONL."
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    error = verify_training()
    if "--training" not in sys.argv:
        verify_samples()
        dump(
            OUT / "verified.json",
            {
                "max_replay_error": error,
                "manifest": sha(OUT / "frozen.json"),
                "paired": sha(OUT / "paired.jsonl"),
                "reader": sha(ROOT / "reader.html"),
                "replies": 1536,
            },
        )
