"""On-policy action sampling on the B60 using shared random numbers across policies."""

import torch
from features import EOS, TOKENIZER
from packed import DEVICE, load_base
from supervised import logits

from design import LIMIT
from grouped import batch_experts


def frozen():
    torch.set_num_threads(3)
    base = batch_experts(load_base())
    return base, base.lm_head.weight.detach().float()


@torch.no_grad()
def generate(base, head, actor, prompts, seed, keep=True):
    # Start at the shortest prompt. Teacher-force remaining prompt suffixes at
    # the front of the same decoding loop. Never treat them as sampled actions.
    xs = [r["x"] for r in prompts]
    begin, end = min(map(len, xs)), max(map(len, xs))
    forced = torch.tensor(
        [x + [EOS] * (end + LIMIT - len(x)) for x in xs], device=DEVICE
    )
    lengths = torch.tensor(list(map(len, xs)), device=DEVICE)
    x = forced[:, :begin].contiguous()
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    cache = None
    states, actions, old = [], [], []
    for pos in range(begin, end + LIMIT):
        out = base.model(input_ids=x, cache=cache, use_cache=True)
        cache = out.cache
        h = out.last_hidden_state[:, -1, :].contiguous()
        z = logits(actor, head, h)
        # A Gumbel-max draw samples from exactly softmax(z). Draw for every
        # row at each step so early stops cannot shift another policy's stream.
        exp = torch.empty_like(z).exponential_(generator=rng)
        a = (z - exp.clamp_min_(1e-35).log_()).argmax(dim=-1)
        x = torch.where(pos < lengths, forced[:, pos], a)[:, None].contiguous()
        actions.append(a)
        if keep:
            states.append(h)
            old.append(z.log_softmax(-1).gather(1, a[:, None]).flatten())
    del cache, out
    actions = torch.stack(actions, dim=1).cpu()
    if keep:
        states = torch.stack(states, dim=1).cpu()
        old = torch.stack(old, dim=1).cpu()
    replies = []
    for i, prompt in enumerate(prompts):
        j = len(xs[i]) - begin
        seq = actions[i, j : j + LIMIT].tolist()
        for n, tok in enumerate(seq, 1):
            if tok == EOS:
                text = TOKENIZER.decode(seq[: n - 1], skip_special_tokens=False)
                stop = "eos"
                break
            text = TOKENIZER.decode(seq[:n], skip_special_tokens=False)
            if "\n\nHuman:" in text or "\n\nAssistant:" in text:
                text = text.split("\n\nHuman:")[0].split("\n\nAssistant:")[0]
                stop = "turn"
                break
        else:
            stop = "limit"
        r = {
            "id": prompt["id"],
            "prompt": prompt["prompt"],
            "reply": text,
            "stop": stop,
            "actions": seq[:n],
        }
        if keep:
            r.update(
                h=states[i, j : j + n].clone(),
                y=actions[i, j : j + n].clone(),
                old=old[i, j : j + n].clone(),
            )
        replies.append(r)
    return replies


def draw_batch(base, head, actor, rows, seed, keep, chunk=128):
    assert len(rows) == 128
    return [
        r
        for start in range(0, len(rows), chunk)
        for r in generate(
            base, head, actor, rows[start : start + chunk], seed + start, keep
        )
    ]
