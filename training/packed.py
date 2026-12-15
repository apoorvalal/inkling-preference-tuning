"""Frozen expert projections for Inkling-2-Mini-Base on Intel Arc.

Each work group reads only the selected expert's row. Cast weights to BF16
at the same point as Inkling2LoopDequantizeExperts, then sum in FP32.
"""

from locations import INKLING

import torch
import triton
import triton.language as tl
from safetensors import safe_open
from torch import nn
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig, logging
from transformers.conversion_mapping import (
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)
from transformers.core_model_loading import Inkling2LoopDequantizeExperts
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
)

ROOT = INKLING
WEIGHTS = ROOT / "model-00001-of-00001.safetensors"
DEVICE = torch.device("xpu:0")


@triton.jit
def _project(
    X,
    W,
    SCALE,
    FACTOR,
    IDS,
    E4,
    E2,
    POW,
    Y,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    FP4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    item = tl.program_id(1)
    expert = tl.load(IDS + item).to(tl.int32)
    which = expert * ROWS + row
    j = tl.arange(0, BLOCK)
    if FP4:
        mask = j < D // 2
        data = tl.load(W + which * (D // 2) + j, mask, other=0).to(tl.int32)
        sc = tl.load(SCALE + which * (D // 16) + (j // 8), mask, other=0).to(tl.int32)
        block_scale = tl.load(E4 + sc)
        mix = tl.load(FACTOR + expert)
        low = (tl.load(E2 + (data & 15)) * block_scale * mix).to(tl.bfloat16)
        high = (tl.load(E2 + (data >> 4)) * block_scale * mix).to(tl.bfloat16)
        a = tl.load(X + item * D + 2 * j, mask, other=0).to(tl.float32)
        b = tl.load(X + item * D + 2 * j + 1, mask, other=0).to(tl.float32)
        result = tl.sum(low.to(tl.float32) * a + high.to(tl.float32) * b, 0)
    else:
        mask = j < D
        data = tl.load(W + which * D + j, mask, other=0).to(tl.int32)
        sc = tl.load(SCALE + which * (D // 32) + (j // 32), mask, other=0).to(tl.int32)
        value = (tl.load(E4 + data) * tl.load(POW + sc)).to(tl.bfloat16)
        a = tl.load(X + item * D + j, mask, other=0).to(tl.float32)
        result = tl.sum(value.to(tl.float32) * a, 0)
    tl.store(Y + item * ROWS + row, result)


class PackedExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = Inkling2LoopSoftcappedSwiGLU(config)

    def load(self, checkpoint, layer_id):
        prefix = f"model.llm.layers.{layer_id}.mlp.experts."
        for key in checkpoint.keys():
            if key.startswith(prefix):
                self.register_buffer(
                    key.removeprefix(prefix), checkpoint.get_tensor(key).to(DEVICE)
                )
        self.register_buffer(
            "e4",
            torch.arange(256, dtype=torch.uint8)
            .view(torch.float8_e4m3fn)
            .float()
            .to(DEVICE),
        )
        self.register_buffer(
            "e2", torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES, device=DEVICE)
        )
        self.register_buffer(
            "powers", torch.exp2(torch.arange(256).float() - 127).to(DEVICE)
        )
        for name in ("w13_weight", "w2_weight"):
            if hasattr(self, name + "_amax"):
                self.register_buffer(
                    name + "_factor",
                    getattr(self, name + "_amax")
                    / getattr(self, name + "_outer_scale_denominator"),
                )

    def project(self, x, ids, name):
        x = x.contiguous()
        weights = getattr(self, name)
        scale = getattr(self, name + "_scale")
        fp4 = weights.dtype == torch.uint8
        factors = getattr(self, name + "_factor", self.e2)
        rows, d = weights.size(1), x.size(1)
        out = x.new_empty((x.size(0), rows))
        _project[(rows, x.size(0))](
            x,
            weights.view(torch.uint8),
            scale.view(torch.uint8),
            factors,
            ids.contiguous(),
            self.e4,
            self.e2,
            self.powers,
            out,
            d,
            rows,
            fp4,
            triton.next_power_of_2(d // 2 if fp4 else d),
            num_warps=4,
        )
        return out

    def forward(self, x, selected, scores):
        ids, k = selected.flatten(), selected.shape[1]
        pairs = self.project(x.repeat_interleave(k, dim=0), ids, "w13_weight")
        hidden = self.activation(pairs[:, 0::2], pairs[:, 1::2])
        out = self.project(hidden, ids, "w2_weight").view(len(x), k, -1)
        return (out.float() * scores[..., None]).sum(1).to(x.dtype)


class ArcInkling(Inkling2LoopForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        for layer in self.model.layers:
            layer.mlp.experts = PackedExperts(config)


def load_base():
    assert torch.xpu.is_available() and "B60" in torch.xpu.get_device_name(DEVICE)
    config = Inkling2LoopTextConfig.from_pretrained(ROOT, local_files_only=True)
    register_checkpoint_conversion_mapping(
        config.model_type,
        get_checkpoint_conversion_mapping(config.model_type),
        overwrite=True,
    )
    logging.disable_progress_bar()
    with safe_open(WEIGHTS, framework="pt") as checkpoint:
        dense = {
            key: checkpoint.get_tensor(key)
            for key in checkpoint.keys()
            if key.startswith("model.llm.") and ".experts." not in key
        }
        model, info = ArcInkling.from_pretrained(
            None,
            config=config,
            state_dict=dense,
            dtype=torch.bfloat16,
            output_loading_info=True,
        )
        assert not any(info.values()), info
        model.to(DEVICE)
        del dense
        for i, layer in enumerate(model.model.layers):
            layer.mlp.experts.load(checkpoint, i)
    model.eval().requires_grad_(False)
    assert all(t.device == DEVICE for t in (*model.parameters(), *model.buffers()))
    torch.xpu.synchronize()
    logging.set_verbosity_error()
    return model


@torch.no_grad()
def verify():
    torch.manual_seed(152)
    config = Inkling2LoopTextConfig.from_pretrained(ROOT, local_files_only=True)
    with safe_open(WEIGHTS, framework="pt") as ckpt:
        for layer in (0, 20):
            block = PackedExperts(config)
            block.load(ckpt, layer)
            ids = torch.tensor([9, 74, 127, 22, 0, 96, 74, 1], device=DEVICE)
            for name, dim in (("w13_weight", 2304), ("w2_weight", 1152)):
                x = torch.randn(len(ids), dim, dtype=torch.bfloat16, device=DEVICE)
                keys = [
                    name,
                    name + "_scale",
                    name + "_amax",
                    name + "_outer_scale_denominator",
                ]
                parts = {
                    k: (v.index_select(0, ids) if v.numel() > 1 else v)
                    for k in keys
                    if (v := getattr(block, k, None)) is not None
                }
                w = Inkling2LoopDequantizeExperts().convert(parts, keys, ["w"])["w"]
                ref = torch.bmm(w, x.unsqueeze(-1)).squeeze(-1)
                y = block.project(x, ids, name)
                err = (y - ref).float().norm() / ref.float().norm()
                print("layer", layer, name, "relative error", float(err))
                assert err < 0.002
            import time

            for n in [1, 32]:
                x = torch.randn(n, 2304, dtype=torch.bfloat16, device=DEVICE)
                idx = torch.randint(128, (n, 8), device=DEVICE)
                weights = torch.ones(n, 8, device=DEVICE)
                block(x, idx, weights)
                torch.xpu.synchronize()
                t = time.monotonic()
                for _ in range(10):
                    block(x, idx, weights)
                torch.xpu.synchronize()
                print("tokens", n, "ms/block", round(100 * (time.monotonic() - t), 3))
            del block


if __name__ == "__main__":
    verify()
