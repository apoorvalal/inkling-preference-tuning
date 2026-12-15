"""Export the frozen endpoints and minimal loader, omitting training states."""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
NOTES = """# Inkling policy adapters

These eleven small files contain all the policy weights that changed in this experiment. They require the text backbone of thinkingmachines/Inkling-2-Mini-Base with its original vocabulary projection. The original model and the two ModernBERT reward models remain separate. The backbone and tokenizer fingerprints are in sources.json.

The two PPO files use round 32. The two reward-ranked DPO files and the human-ranked DPO file use epoch 4. The versions with equal in their names are separate copies interpolated toward the supervised starting point. The checkpoint index lists the measured KL and file hashes. The base policy uses the identity transform.

Use torch and safetensors to load a policy by key. The input h is the final hidden state before the frozen vocabulary projection, with width 2304. The weight argument is the original unembedding matrix. Use the returned logits directly. The function already applies the model’s soft cap.

    from load_adapter import load, logits
    adapter = load("dpo104k", device=h.device)
    z = logits(adapter, h, model.lm_head.weight)

Changing the key to ppo104k, ppo4k, dpo4k, human, sft or base selects that policy. Append -equal to a trained policy key to select its equal-KL copy. The training and generation scripts live in the pressure experiment folder.
"""


def build():
    index = json.loads((OUT / "checkpoint-index.json").read_text())
    target = ROOT / "inkling-adapters.zip"
    candidates = [
        OUT / "checkpoint-index.json",
        OUT / "sources.json",
        OUT / "prefixes.json",
        ROOT / "load_adapter.py",
    ]
    for p in index["policies"].values():
        if p["file"]:
            candidates.append(ROOT / "checkpoints" / p["file"])
    tmp = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as bundle:
        for f in candidates:
            bundle.write(f, f.name)
        bundle.writestr("README.md", NOTES)
    with zipfile.ZipFile(tmp) as bundle:
        assert bundle.testzip() is None
        for p in index["policies"].values():
            if p["file"]:
                assert hashlib.sha256(bundle.read(p["file"])).hexdigest() == p["sha256"]
    tmp.replace(target)
    print("Verified", target.name, target.stat().st_size)


if __name__ == "__main__":
    build()
