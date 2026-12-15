"""Hash the exact model files used across the runs."""

import os
from pathlib import Path

from design import ORIG, ROOT, dump, read, sha
from design import OUT as OLD

here = Path(__file__).resolve().parent
out = here / "results"
model = ROOT / "model-00001-of-00001.safetensors"
files = [
    model,
    ROOT / "tokenizer.json",
    ROOT / "config.json",
    ROOT / "generation_config.json",
    OLD / "reward-matched.safetensors",
    ORIG / "modernbert" / "large.safetensors",
    ORIG / "sft.safetensors",
    OLD / "sample.jsonl",
    out / "prefixes.json",
    out / "plan.json",
]
if __name__ == "__main__":
    hashes = {os.path.relpath(f, here): sha(f) for f in files}
    meta = ROOT / ".cache/huggingface/download" / (model.name + ".metadata")
    if meta.exists():
        assert meta.read_text().splitlines()[1] == hashes[os.path.relpath(model, here)]
    target = out / "sources.json"
    if target.exists():
        assert hashes == read(target)
    else:
        dump(target, hashes)
        target.chmod(0o444)
    print("Verified sources", hashes[os.path.relpath(model, here)])
