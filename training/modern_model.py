"""Pretrained ModernBERT backbones with new scalar preference heads."""

import numpy as np
import torch
from safetensors.torch import load_file, load_model
from torch import nn
from transformers import AttentionInterface, AutoConfig, AutoModel

from modern_data import OUT, PAD, SOURCE, MODERN, sha


def packed_attention(
    module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs
):
    # Pass document boundaries to every layer.
    from torch.nn.attention.varlen import varlen_attn

    assert not dropout and query.shape[0] == 1
    cu, longest = attention_mask
    window = module.config.sliding_window if module.sliding_window else -1
    q, k, v = (x.transpose(1, 2)[0] for x in (query, key, value))
    z = varlen_attn(
        q, k, v, cu, cu, longest, longest, scale=scaling, window_size=(window, window)
    )
    return z[None], None


AttentionInterface.register("hh_packed", packed_attention)


class ModernReward(nn.Module):
    def __init__(self, size, *, trained=False):
        super().__init__()
        cfg = AutoConfig.from_pretrained(MODERN / size, local_files_only=True)
        self.encoder = AutoModel.from_config(cfg, attn_implementation="sdpa")
        self.head = nn.Linear(cfg.hidden_size, 1, bias=False)
        if trained:
            load_model(self, str(OUT / f"{size}.safetensors"), strict=True)
        else:
            src, digest = SOURCE[size]
            if sha(src) != digest:
                raise ValueError(f"Unexpected ModernBERT checkpoint at {src}")
            state = load_file(src)
            self.encoder.load_state_dict(
                {k[6:]: v for k, v in state.items() if k.startswith("model.")},
                strict=True,
            )

    def padded(self, seqs):
        width = (max(map(len, seqs)) + 31) // 32 * 32
        arr = np.full((len(seqs), width), PAD, dtype=np.int64)
        for i, s in enumerate(seqs):
            arr[i, : len(s)] = s
        ids = torch.from_numpy(arr).to(self.head.weight.device)
        mask = ids.ne(PAD)
        self.encoder.config._attn_implementation = "sdpa"
        h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return (h.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

    def packed(self, seqs):
        lengths = list(map(len, seqs))
        cu = np.cumsum([0, *lengths], dtype=np.int32)
        pos = np.arange(cu[-1]) - np.repeat(cu[:-1], lengths)
        ids = torch.as_tensor(np.concatenate(seqs).astype(np.int64), device="cuda")[
            None
        ]
        bounds = (torch.as_tensor(cu, device="cuda"), max(lengths))
        masks = dict.fromkeys(("full_attention", "sliding_attention"), bounds)
        self.encoder.config._attn_implementation = "hh_packed"
        h = self.encoder(
            input_ids=ids,
            attention_mask=masks,
            position_ids=torch.as_tensor(pos, device="cuda")[None],
        ).last_hidden_state
        # Reduce only inside each transcript, after the encoder, in full precision.
        return torch.stack([s.mean(0) for s in h[0].float().split(lengths)])

    def forward(self, seqs, *, packed=False):
        with torch.autocast(self.head.weight.device.type, dtype=torch.bfloat16):
            pooled = self.packed(seqs) if packed else self.padded(seqs)
        return self.head(pooled.float()).flatten()

    @torch.no_grad()
    def check(self, seqs, packed):
        self.eval()
        with torch.autocast(self.head.weight.device.type, dtype=torch.bfloat16):
            z = self.packed(seqs) if packed else self.padded(seqs)
            ref = self.padded(seqs)
            # Vary one answer and make sure it cannot affect a different transcript.
            changed = [seqs[0], seqs[1][::-1], *seqs[2:]]
            other = self.packed(changed) if packed else self.padded(changed)
        cos = float(nn.functional.cosine_similarity(z, ref).min())
        delta = float((z[0] - other[0]).abs().max())
        print("minimum cosine to padded SDPA", cos, "cross-transcript change", delta)
        assert cos > 0.999 and delta < 1e-5
        self.train()
