"""Load a frozen adapter in the experiment folder or from the extracted bundle."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PACK = (HERE / "checkpoint-index.json").exists()


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(2304, 32, bias=False)
        self.up = nn.Linear(32, 2304, bias=False)

    def forward(self, h):
        h = h.float()
        return h + self.up(self.down(h))


def load(key, device="cpu"):
    index = (HERE if PACK else HERE / "results") / "checkpoint-index.json"
    spec = json.loads(index.read_text())["policies"][key]
    if spec["file"] is None:
        return nn.Identity().eval()
    path = (HERE if PACK else HERE / "checkpoints") / spec["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Checkpoint differs from the frozen weights")
    adapter = Residual()
    adapter.load_state_dict(load_file(str(path)), strict=True)
    return adapter.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def logits(adapter, h, weight):
    cap = 30.0
    return cap * torch.tanh(F.linear(adapter(h.float()), weight[:200058].float()) / cap)
