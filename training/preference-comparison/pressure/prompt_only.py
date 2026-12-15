"""Recheck the digit effect from prompts alone, without the sampler or answer tokens."""

import sys

import torch
from design import dump, read, rows, sha
from features import EOS, TOKENIZER

from settings import CACHE, OUT, load_policy


@torch.inference_mode()
def prefill():
    from grouped import batch_experts
    from packed import DEVICE, load_base

    model = batch_experts(load_base())
    prompts = [r["x"] for r in rows() if r["part"] == "test"]
    given = [r["x"] for r in read(OUT / "prefixes.json")["prefixes"]]
    prompts += given
    vectors = []
    for i in range(0, len(prompts), 80):
        group = prompts[i : i + 80]
        width = max(map(len, group))
        x = torch.tensor([s + [EOS] * (width - len(s)) for s in group], device=DEVICE)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state.cpu()
        vectors.extend(h[j, len(s) - 1].clone() for j, s in enumerate(group))
    h = torch.stack(vectors)
    assert h.shape == (502, 2304) and torch.isfinite(h).all()
    torch.save(h, CACHE / "prompt-only.pt")
    print(
        "Re-encoded 438 HH prompts and 64 authored prefixes without any response text."
    )


@torch.inference_mode()
def test():
    import re

    from direct import get_head, logits

    torch.set_float32_matmul_precision("highest")
    x = torch.load(CACHE / "prompt-only.pt", map_location="cuda", weights_only=True)
    head = get_head()
    tokens = TOKENIZER.decode_batch(
        [[i] for i in range(len(head))], skip_special_tokens=False
    )
    digit = torch.tensor(
        [i for i, s in enumerate(tokens) if re.fullmatch(r"[0-9]+", s.strip())],
        device="cuda",
    )
    old = read(OUT / "numeric-probe.json")["policies"]
    result = {}
    for tag, spec in read(OUT / "frozen.json")["policies"].items():
        net = load_policy(tag, spec["step"], "cuda")
        dist = torch.cat(
            [(logits(net, head, u) / 0.85).softmax(-1) for u in x.split(96)]
        )
        mass = dist[:, digit].sum(1)
        greedy = dist.argmax(1)
        numeric = mass[:438].mean().item()
        raw = read(OUT / f"samples-{tag}.json")["replies"]
        top = dist[438:].max(1).values.repeat(2).cpu()
        orig = torch.tensor([s["top1"][0] for s in raw])
        row = {
            "hh_digit_probability": numeric,
            "hh_above_half": int((mass[:438] > 0.5).sum()),
            "difference_vs_cached": numeric - old[tag]["0.85"]["mean_numeric"],
            "panel_digit_probability": mass[438:].mean().item(),
            "panel_numeric_argmax": int(torch.isin(greedy[438:], digit).sum()),
            "panel_median_abs_top_probability_change": (top - orig)
            .abs()
            .median()
            .item(),
            "panel_max_abs_top_probability_change": (top - orig).abs().max().item(),
        }
        result[tag] = row
        print(
            tag,
            round(numeric, 6),
            row["hh_above_half"],
            round(row["difference_vs_cached"], 6),
        )
    dump(
        OUT / "prompt-only.json",
        {"manifest": sha(OUT / "frozen.json"), "policies": result},
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    if sys.argv[1] == "prefill":
        prefill()
    elif sys.argv[1] == "check":
        test()
    else:
        raise ValueError("Use prefill or check.")
