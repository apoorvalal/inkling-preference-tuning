"""Apply a fitted ModernBERT reward model to complete HH-style transcripts on CUDA."""

import argparse
import json
from pathlib import Path

import torch
from transformers.initialization import no_init_weights

from modern_data import tokenizer
from modern_model import ModernReward


@torch.inference_mode()
def score(size, texts):
    """Score distinct strings once, preserving the original order and exact ties."""
    if not isinstance(texts, list) or not all(isinstance(x, str) for x in texts):
        raise ValueError("Supply a JSON list of complete conversation strings.")
    if not texts:
        return []
    if size == "mean":
        a, b = (score(name, texts) for name in ("base", "large"))
        return [(x + y) / 2 for x, y in zip(a, b)]
    unique = list(dict.fromkeys(texts))
    seqs = [enc.ids for enc in tokenizer().encode_batch(unique)]
    if max(map(len, seqs)) > 8192:
        raise ValueError(
            "The longest transcript exceeds the ModernBERT limit of 8192 tokens."
        )
    with no_init_weights():
        model = ModernReward(size, trained=True).cuda().eval()
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    scores = {}
    start = 0
    while start < len(order):
        longest = len(seqs[order[start]])
        take = max(1, min(64, 8192 // longest))
        idx = order[start : start + take]
        # The training data fit comfortably in padded batches. Use packed attention for long inputs.
        pred = model([seqs[i] for i in idx], packed=longest > 512)
        if not pred.isfinite().all():
            raise ValueError("Nonfinite reward")
        scores.update((unique[i], v) for i, v in zip(idx, pred.tolist()))
        start += take
    return [scores[s] for s in texts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["base", "large", "mean"])
    parser.add_argument(
        "--score", type=Path, required=True, help="JSON list of prompt + reply strings"
    )
    parser.add_argument(
        "--output", type=Path, help="Write a JSON array to this file instead of stdout"
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    values = score(args.model, json.loads(args.score.read_text()))
    rendered = json.dumps(values, indent=2, allow_nan=False)
    if args.output:
        if args.output.resolve() == args.score.resolve():
            parser.error("Choose a different output file to preserve the input.")
        args.output.write_text(rendered + "\n")
    else:
        print(rendered)
