"""Save Inkling states that predict answer tokens and end of text on short Dolly Q&A."""

import hashlib
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from packed import DEVICE, ROOT, load_base

OUT = Path(__file__).resolve().parent / "results"
TOKENIZER = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
EOS = json.loads((ROOT / "generation_config.json").read_text())["eos_token_id"]
from locations import DOLLY

SEED = 1203


def encode(s):
    return TOKENIZER.encode(s, add_special_tokens=False).ids


def format_prompt(question):
    return "\n\nHuman: " + question.strip() + "\n\nAssistant:"


def build():
    candidates = []
    seen = set()
    for i, line in enumerate(DOLLY.read_bytes().splitlines()):
        r = json.loads(line)
        if r["context"] or r["category"] not in {"general_qa", "open_qa"}:
            continue
        q, a = r["instruction"].strip(), r["response"].strip()
        key = " ".join(q.lower().split())
        if not a or not q.endswith("?") or key in seen:
            continue
        prompt = format_prompt(q)
        ids, answer = encode(prompt), encode(" " + a)
        if (
            len(ids) + len(answer) > 48
            or len(answer) > 24
            or ids + answer != encode(prompt + " " + a)
        ):
            continue
        seen.add(key)
        candidates.append((i, ids, answer))
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    assert len(candidates) >= 240
    return [
        (i, x, y, "train" if n < 192 else "test")
        for n, (i, x, y) in enumerate(candidates[:240])
    ]


@torch.no_grad()
def collect():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    rows = build()
    rows.sort(key=lambda ex: len(ex[1]) + len(ex[2]))
    base = load_base()
    print(
        "loaded",
        torch.xpu.get_device_name(),
        torch.xpu.memory_allocated() / 2**30,
        flush=True,
    )
    h, labels, manifest = [], [], []
    t0 = time.monotonic()
    for j in range(0, len(rows), 6):
        batch = rows[j : j + 6]
        width = max(len(x) + len(y) for _, x, y, _ in batch)
        # Causal decoder, right padding only, never score padding or the human turn.
        inp = torch.tensor(
            [x + y + [EOS] * (width - len(x) - len(y)) for _, x, y, _ in batch],
            device=DEVICE,
        )
        hidden = base.model(input_ids=inp, use_cache=False).last_hidden_state.cpu()
        assert hidden.isfinite().all()
        for k, (i, x, y, split) in enumerate(batch):
            start_at = len(x) - 1
            h.append(hidden[k, start_at : start_at + len(y) + 1])
            manifest.append(
                dict(
                    source_row=i,
                    split=split,
                    offset=len(labels),
                    tokens=len(y) + 1,
                    prompt_tokens=len(x),
                )
            )
            labels.extend(y + [EOS])
        if j == 0 or (j + len(batch)) % 30 == 0:
            print(
                j + len(batch),
                len(labels),
                "targets",
                round(time.monotonic() - t0, 1),
                "s",
                flush=True,
            )
    data = dict(hidden=torch.cat(h), target=torch.tensor(labels))
    assert data["hidden"].size(0) == len(labels)
    save_file(data, str(OUT / "features.safetensors"))
    info = dict(
        seed=SEED,
        source_sha256=hashlib.sha256(DOLLY.read_bytes()).hexdigest(),
        device=torch.xpu.get_device_name(),
        torch=torch.__version__,
        seconds=time.monotonic() - start,
        extraction_seconds=time.monotonic() - t0,
        peak_gib=torch.xpu.max_memory_allocated() / 2**30,
        rows=manifest,
    )
    (OUT / "dolly.json").write_text(json.dumps(info, indent=2) + "\n")
    print("peak GiB", info["peak_gib"])


if __name__ == "__main__":
    collect()
