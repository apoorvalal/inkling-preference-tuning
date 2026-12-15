"""Try the frozen Inkling policy, the supervised adapter, or the PPO adapter on the B60."""

import argparse

import torch
from safetensors.torch import load_model

from features import OUT, encode, format_prompt
from packed import DEVICE, load_base
from rollouts import rollout
from supervised import Adapter


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument(
        "--policy", choices=["base", "sft", "ppo", "all"], default="ppo"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    question = format_prompt(args.prompt)
    if not 1 <= args.tokens <= 256 or len(encode(question)) > 256:
        parser.error(
            "Use a short question and a limit between 1 and 256 tokens for this pilot."
        )
    torch.set_num_threads(4)
    model = load_base()
    head = model.lm_head.weight.float()
    files = {"base": None, "sft": "sft.safetensors", "ppo": "ppo-2.safetensors"}
    for key, path in files.items():
        if args.policy not in ("all", key):
            continue
        actor = Adapter().to(DEVICE)
        if path:
            load_model(actor, str(OUT / path), strict=True)
        reply = rollout(
            model,
            actor,
            head,
            [question],
            args.seed,
            limit=args.tokens,
            greedy=args.greedy,
        )[0]
        print(f"{key} ({reply['stop']}, {len(reply['actions'])} tokens)", flush=True)
        print(reply["reply"], flush=True)


if __name__ == "__main__":
    main()
