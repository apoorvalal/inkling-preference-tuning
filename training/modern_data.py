"""Re-encode the exact HH preference pairs from the DistilBERT run without truncation."""

import hashlib
import itertools
import json
from collections import defaultdict

import numpy as np
from tokenizers import Tokenizer

import reward as rm

from locations import MODERN

OUT = rm.OUT / "modernbert"
SOURCE = {
    "base": (
        MODERN / "base/model.safetensors",
        "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9",
    ),
    "large": (
        MODERN / "large/model.safetensors",
        "44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f",
    ),
}
PAD = 50283
SPLIT = rm.OUT / "reward-split.jsonl"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokenizer():
    raw = (MODERN / "large/tokenizer.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1"
    )
    tok = Tokenizer.from_buffer(raw)
    tok.no_padding()
    tok.no_truncation()
    return tok


def manifest(part):
    return [
        row
        for row in map(json.loads, SPLIT.read_text().splitlines())
        if row["split"] == part
    ]


def texts(part):
    entries = manifest(part)
    out = [None] * len(entries)
    lookup = defaultdict(dict)
    for i, row in enumerate(entries):
        lookup[row["group"]][row["row"]] = (i, row["prompt_sha256"])
    for group, target in lookup.items():
        for row, key, chosen, rejected in rm.pairs(
            rm.DATA / group / (part + ".jsonl.gz")
        ):
            if row in target:
                i, expected = target.pop(row)
                assert key == expected
                out[i] = (chosen, rejected)
        assert not target
    assert all(out)
    return out


def prepare():
    OUT.mkdir(exist_ok=True)
    tok = tokenizer()
    prompts = set()
    info = {"split_sha256": sha(SPLIT)}
    for part, expected in (("test", 1886), ("train", 104551)):
        entries = manifest(part)
        prompts.update(r["prompt_sha256"] for r in entries)
        rows = texts(part)
        assert len(rows) == expected
        lengths = []
        chunks = []
        for start in range(0, len(rows), 512):
            ids = [
                r.ids
                for r in tok.encode_batch(
                    [s for pair in rows[start : start + 512] for s in pair]
                )
            ]
            assert all(s[0] == 50281 and s[-1] == 50282 and PAD not in s for s in ids)
            assert all(a != b for a, b in zip(ids[::2], ids[1::2]))
            lengths.extend(map(len, ids))
            chunks.append(np.fromiter((k for s in ids for k in s), np.uint16))
        offsets = np.cumsum([0, *lengths], dtype=np.int64)
        tokens = np.concatenate(chunks)
        assert offsets[-1] == len(tokens) and max(lengths) <= 8192
        np.savez(OUT / f"{part}.npz", tokens=tokens, offsets=offsets)
        info[part] = {
            "pairs": len(rows),
            "tokens": len(tokens),
            "max_length": max(lengths),
            "percentiles": np.percentile(lengths, [10, 50, 90, 99]).tolist(),
        }
        print(part, info[part])
    assert len(prompts) == 104551 + 1886
    (OUT / "data.json").write_text(json.dumps(info, indent=2) + "\n")


def load(part):
    meta = json.loads((OUT / "data.json").read_text())
    assert meta["split_sha256"] == sha(SPLIT)
    with np.load(OUT / f"{part}.npz") as data:
        ids = data["tokens"]
        offsets = data["offsets"]
    seqs = [ids[a:b] for a, b in itertools.pairwise(offsets)]
    return list(zip(seqs[::2], seqs[1::2]))


if __name__ == "__main__":
    prepare()
