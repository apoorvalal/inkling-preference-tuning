"""Batched expert projections for frozen Inkling prefill on Intel Arc.
Order tokens by expert once, reuse its dequantized weight tiles across the rows,
then write the result in the original token / top-k order.
"""

import torch
import triton
import triton.language as tl
from packed import PackedExperts


@triton.jit
def _group_dot(
    X,
    W,
    S,
    F,
    IDX,
    OFF,
    END,
    TILE,
    E4,
    E2,
    POW,
    Y,
    D: tl.constexpr,
    N: tl.constexpr,
    FP4: tl.constexpr,
    M: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
):
    b = tl.program_id(1)
    expert = tl.load(TILE + b)
    if expert >= 128:
        return
    begin = tl.load(OFF + expert)
    stop = tl.load(OFF + expert + 1)
    first = tl.load(END + expert)
    group = begin + (b - first) * M + tl.arange(0, M)
    active = group < stop
    row = tl.load(IDX + group, mask=active, other=0).to(tl.int32)
    col = tl.program_id(0) * C + tl.arange(0, C)
    wrow = expert * N + col
    acc = tl.full([M, C], 0.0, tl.float32)
    if FP4:
        factor = tl.load(F + expert)
    for start in range(0, D, K):
        k = start + tl.arange(0, K)
        x = tl.load(X + row[:, None] * D + k[None, :])
        if FP4:
            pos = start // 2 + tl.arange(0, K // 2)
            w = tl.load(W + wrow[:, None] * (D // 2) + pos[None, :]).to(tl.int32)
            scale = tl.load(S + wrow[:, None] * (D // 16) + pos[None, :] // 8).to(
                tl.int32
            )
            sc = tl.load(E4 + scale)
            lo = (tl.load(E2 + (w & 15)) * sc * factor).to(tl.bfloat16)
            hi = (tl.load(E2 + (w >> 4)) * sc * factor).to(tl.bfloat16)
            weights = tl.reshape(tl.join(lo, hi), (C, K))
        else:
            w = tl.load(W + wrow[:, None] * D + k[None, :]).to(tl.int32)
            scale = tl.load(S + wrow[:, None] * (D // 32) + k[None, :] // 32).to(
                tl.int32
            )
            weights = (tl.load(E4 + w) * tl.load(POW + scale)).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(weights), acc)
    tl.store(Y + row[:, None] * N + col[None, :], acc, mask=active[:, None])


def route(ids, m):
    values, ix = torch.sort(ids.int())
    offsets = torch.searchsorted(
        values, torch.arange(129, dtype=torch.int32, device=ids.device), out_int32=True
    )
    blocks = (offsets[1:] - offsets[:-1] + m - 1) // m
    ends = torch.cat([offsets[:1], blocks.cumsum(0, dtype=torch.int32)])
    tiles = torch.searchsorted(
        ends[1:],
        torch.arange(len(ix) // m + 128, dtype=torch.int32, device=ids.device),
        right=True,
        out_int32=True,
    )
    return ix.int(), offsets, ends, tiles


def project(self, x, routing, name, m, c=32, k=64):
    x = x.contiguous()
    w = getattr(self, name)
    scale = getattr(self, name + "_scale")
    fac = getattr(self, name + "_factor", self.e2)
    n, d = w.size(1), x.size(1)
    assert d % k == n % c == 0 and x.dtype == torch.bfloat16
    out = x.new_empty((len(x), n))
    _group_dot[(n // c, len(routing[-1]))](
        x,
        w.view(torch.uint8),
        scale.view(torch.uint8),
        fac,
        *routing,
        self.e4,
        self.e2,
        self.powers,
        out,
        d,
        n,
        w.dtype == torch.uint8,
        m,
        c,
        k,
        num_warps=4,
    )
    return out


class BatchedExperts(PackedExperts):
    def forward(self, x, selected, scores):
        if len(x) < 128:
            return super().forward(x, selected, scores)
        m = 32 if len(x) < 1024 else 64
        r = route(selected.flatten(), m)
        k = selected.shape[1]
        pairs = project(self, x.repeat_interleave(k, dim=0), r, "w13_weight", m)
        h = self.activation(pairs[:, 0::2], pairs[:, 1::2])
        z = project(self, h, r, "w2_weight", m).view(len(x), k, -1)
        return (z.float() * scores[..., None]).sum(1).to(x.dtype)


def batch_experts(base):
    for layer in base.model.layers:
        layer.mlp.experts.__class__ = BatchedExperts
    return base
