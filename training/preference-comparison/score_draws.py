"""Score samples. Keep optimization rewards separate from the two independent judges."""

import time

import reward as rm
import torch
from modern_data import tokenizer
from modern_score import score
from safetensors.torch import load_model

from design import ARMS, ORIG, OUT, dump, read, rows
from ppo_worker import judges, rewards


@torch.inference_mode()
def distilbert(texts):
    # Short generated replies are re-encoded without truncation.
    unique = list(dict.fromkeys(texts))
    tok = rm.AutoTokenizer.from_pretrained(rm.BASE, local_files_only=True)
    net = rm.Reward().eval().cuda()
    load_model(net, str(ORIG / "reward.safetensors"), strict=True)
    ids = tok(unique, padding=False, truncation=False, verbose=False)["input_ids"]
    assert max(map(len, ids)) <= 512
    scores = torch.cat([net(ids[i : i + 32]) for i in range(0, len(ids), 32)]).tolist()
    lookup = dict(zip(unique, scores, strict=True))
    return [lookup[s] for s in texts]


def main():
    torch.set_num_threads(3)
    start = time.monotonic()
    d = read(OUT / "draws.json")["policies"]
    assert list(d) == list(ARMS)
    prompts = read(OUT / "design.json")["draw_ids"]
    assert all([r["id"] for r in d[k]] == prompts for k in ARMS)
    answers = [s["prompt"] + s["reply"] for k in ARMS for s in d[k]]
    hh = [r for r in rows() if r["part"] == "test"]
    texts = answers + [r["prompt"] + r[k] for r in hh for k in ("win", "lose")]
    # Pool duplicate strings before scoring. Identical replies always tie.
    unique = list(dict.fromkeys(texts))
    prediction = {}

    def record(key, z):
        m = dict(zip(unique, z, strict=True))
        values = [m[s] for s in texts]
        a = values[len(answers) :]
        prediction[key] = {
            "draws": {
                k: values[i * len(prompts) : (i + 1) * len(prompts)]
                for i, k in enumerate(ARMS)
            },
            "human_margins": [x - y for x, y in zip(a[::2], a[1::2])],
        }
        print(
            f"judges {len(prediction)}/4 elapsed={time.monotonic() - start:.1f}s {key}"
        )

    record("base", score("base", unique))
    record("distilbert", distilbert(unique))
    tok = tokenizer()
    for key, net in judges().items():
        record(key, rewards(net, tok, unique))
    dump(OUT / "scores.json", prediction)


if __name__ == "__main__":
    main()
