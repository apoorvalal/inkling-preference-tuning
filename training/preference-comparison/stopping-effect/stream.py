"""Layer-streamed CUDA inference for the original packed Inkling weights."""

import time
from pathlib import Path
from types import SimpleNamespace

import grouped
import packed as P
import torch
from features import EOS
from safetensors import safe_open


# Preserve the decoder's BF16 math and its FP32 weighted sum across experts.
# Stage only one packed projection on device at a time.
class Experts(P.PackedExperts):
    def forward(self, x, selected, scores):
        m = 32 if len(x) < 1024 else 64
        r = grouped.route(selected.flatten(), m)

        def mul(a, name):
            attrs = [name, name + "_scale"]
            ex = SimpleNamespace(e4=self.e4, e2=self.e2, powers=self.powers)
            if hasattr(self, name + "_factor"):
                setattr(ex, name + "_factor", getattr(self, name + "_factor"))
            for key in attrs:
                src = getattr(self, key)
                dst = (
                    BUF[: src.nbytes].view(src.dtype).reshape_as(src)
                    if key == name
                    else torch.empty_like(src, device="cuda")
                )
                setattr(ex, key, dst.copy_(src, non_blocking=True))
            return grouped.project(ex, a, r, name, m, c=64, k=64)

        k = selected.shape[1]
        y = mul(x.repeat_interleave(k, dim=0), "w13_weight")
        h = self.activation(y[:, 0::2], y[:, 1::2])
        del y
        z = mul(h, "w2_weight").view(len(x), k, -1)
        return (z.float() * scores[..., None]).sum(1).to(x.dtype)


def cache_layer(mod, kw):
    return kw["cache"].layers[mod.i + kw.get("cache_offset", 0)]


def pre(mod, args, kw):
    for p, src in mod.host:
        p.data = src.to("cuda", non_blocking=True)
    if kw.get("cache") is None:
        return
    layer = cache_layer(mod, kw)
    if layer.keys is None:
        return

    def expand(seq):
        initial = seq[0].to("cuda", non_blocking=True)
        if len(seq) == 1:
            return initial
        return torch.cat(
            [
                initial.index_select(0, layer.first),
                *[s.to("cuda", non_blocking=True) for s in seq[1:]],
            ],
            dim=-2,
        )

    layer.keys, layer.values = map(expand, layer.seqs)
    for i, v in layer.conv_states.items():
        if v is not None:
            layer.conv_states[i] = v.to("cuda", non_blocking=True)
    if getattr(layer, "fan", None) is not None:
        layer.first = layer.fan
        layer.reorder_cache(layer.fan)
        layer.fan = None


def post(mod, args, kw, out):
    for p, src in mod.host:
        p.data = src
    if kw.get("cache") is None:
        return
    layer = cache_layer(mod, kw)
    if not hasattr(layer, "seqs"):
        layer.seqs = [[], []]

    for k, key in enumerate(("keys", "values")):
        data = getattr(layer, key)
        src = data if not layer.seqs[k] else data[:, :, -1:, :]
        # Host tensors preserve the cache between successive decode steps.
        layer.seqs[k].append(src.contiguous().cpu())
        setattr(layer, key, torch.empty(data.shape, device="meta", dtype=data.dtype))
    for i, v in layer.conv_states.items():
        if v is not None:
            layer.conv_states[i] = v.cpu()


def load(pin=True):
    global BUF
    P.DEVICE = torch.device("cpu")
    config = P.Inkling2LoopTextConfig.from_pretrained(P.ROOT, local_files_only=True)
    P.register_checkpoint_conversion_mapping(
        config.model_type,
        P.get_checkpoint_conversion_mapping(config.model_type),
        overwrite=True,
    )
    P.logging.disable_progress_bar()
    if pin:
        free_kb = int(
            Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
        )
        assert free_kb > 26000000, free_kb
        slab = torch.empty(16 * 2**30, dtype=torch.uint8, pin_memory=True)
        pos = 0

        def stage(v):
            nonlocal pos
            n = v.nbytes
            if pos + n > slab.numel():
                return v
            data = slab[pos : pos + n].view(v.dtype).view(v.shape)
            pos += (n + 255) // 256 * 256
            return data.copy_(v)

    with safe_open(P.WEIGHTS, framework="pt") as f:
        dense = {
            k: f.get_tensor(k)
            for k in f.keys()  # noqa: SIM118 - safetensors exposes keys()
            if k.startswith("model.llm.") and ".experts." not in k
        }
        model, info = P.ArcInkling.from_pretrained(
            None,
            config=config,
            state_dict=dense,
            dtype=torch.bfloat16,
            output_loading_info=True,
        )
        assert not any(info.values()), info
        model.eval().requires_grad_(False)
        net = model.model
        for mod in [net.norm, net.final_input, net.message_input]:
            mod.cuda()
        for i, l in enumerate(net.layers):
            e = l.mlp.experts
            e.load(f, i)
            e.__class__ = Experts
            for name in list(e._buffers):
                v = getattr(e, name)
                if v.numel() <= 1024:
                    setattr(e, name, v.cuda())
                elif pin:
                    setattr(e, name, stage(v))
            for mod in l.modules():
                if mod is e:
                    continue
                for name, v in mod._buffers.items():
                    if v is not None:
                        mod._buffers[name] = v.cuda()
            l.i = i

        for l in net.layers:
            l.host = [
                (p, stage(p.detach()) if pin else p.detach()) for p in l.parameters()
            ]
            for p, src in l.host:
                p.data = src
            l.register_forward_pre_hook(pre, with_kwargs=True)
            l.register_forward_hook(post, with_kwargs=True)
        if pin:
            print("pinned GiB", pos / 2**30)
        BUF = torch.empty(648 * 2**20, dtype=torch.uint8, device="cuda")
        P.logging.set_verbosity_error()
    return net, model.lm_head.weight.detach()


def fwd(net, ids, mask=None, cache=None, fan=None, save=True):
    if fan is not None:
        # The loop layers are revisited. Expand each virtual cache once.
        for layer in cache.layers:
            layer.fan = fan
    emb = net.embed_tokens(ids.cpu()).cuda()
    return net(inputs_embeds=emb, attention_mask=mask, cache=cache, use_cache=save)


def mem():
    return [
        round(x / 2**30, 2)
        for x in (
            torch.cuda.max_memory_allocated(),
            torch.cuda.memory_reserved(),
            torch.cuda.mem_get_info()[0],
        )
    ]


if __name__ == "__main__":
    from design import rows

    with torch.inference_mode():
        start = time.monotonic()
        print("loading", mem())
        net, w = load(pin=True)
        print("ready", time.monotonic() - start, mem())
        seq = [r["x"] + r["w"][:-1] for r in rows()[-20:]]
        width = max(map(len, seq))
        ids = torch.tensor([[EOS] * (width - len(s)) + s for s in seq])
        mask = ids.ne(EOS).cuda()
        t = time.monotonic()
        out = fwd(net, ids[:, :-1], mask[:, :-1])
        print("prefill", time.monotonic() - t, mem())
        t = time.monotonic()
        ix = torch.arange(len(ids), device="cuda").repeat_interleave(32)
        new = fwd(net, ids[:, -1:].repeat_interleave(32, 0), mask[ix], out.cache, ix)
        print("step", time.monotonic() - t, mem(), new.last_hidden_state.shape)
        t = time.monotonic()
        again = fwd(
            net,
            ids[:, -1:].repeat_interleave(32, 0),
            torch.nn.functional.pad(mask[ix], (0, 1), value=True),
            new.cache,
        )
        print("step2", time.monotonic() - t, mem(), again.last_hidden_state.shape)
        del again
        final = fwd(net, ids, mask, save=False)
        print(
            "cos",
            torch.nn.functional.cosine_similarity(
                new.last_hidden_state[::32, -1].float(),
                final.last_hidden_state[:, -1].float(),
            ).cpu(),
            time.monotonic() - t,
            mem(),
        )
