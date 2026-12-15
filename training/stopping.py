"""Measure premature stopping directly instead of estimating it from eight samples."""

import json

import torch
from safetensors.torch import load_file, load_model

from features import EOS, OUT, encode
from packed import DEVICE, load_base
from rollouts import prompts
from supervised import Adapter, logits


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    train, evaluation = prompts()
    base = load_base()
    head = base.lm_head.weight.float()
    source = json.loads((OUT / "dolly.json").read_text())
    features = load_file(str(OUT / "features.safetensors"))["hidden"]
    starts = [r["offset"] for r in source["rows"] if r["split"] == "test"]
    states = {"dolly": features[starts].to(DEVICE)}
    for label, rows in [("hh_train", train), ("hh_eval", evaluation)]:
        prefix = torch.tensor([encode(s) for s in rows], device=DEVICE)
        hidden = base.model(input_ids=prefix, use_cache=True).last_hidden_state
        states[label] = hidden[:, -1].clone()
    report = {}
    for label, path in [
        ("base", None),
        ("sft", "sft.safetensors"),
        ("ppo", "ppo-2.safetensors"),
    ]:
        actor = Adapter().to(DEVICE)
        if path:
            load_model(actor, str(OUT / path), strict=True)
        report[label] = {}
        for name, h in states.items():
            prob = logits(actor, head, h).softmax(-1)[:, EOS]
            report[label][name] = dict(
                mean=prob.mean().item(), per_prompt=prob.tolist()
            )
            print(
                label,
                name,
                float(prob.mean()),
                "min",
                float(prob.min()),
                "max",
                float(prob.max()),
            )
    (OUT / "stopping.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
