"""Compare both incentives on the same generated chat replies, plus a held-out judge."""

import torch
from design import dump, read, sha
from features import TOKENIZER
from modern_data import tokenizer
from modern_score import score
from ppo_worker import judges, rewards

from settings import OUT


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    prompts = read(OUT / "prefixes.json")["prefixes"]
    spec = read(OUT / "frozen.json")
    texts = []
    keys = []
    for k in spec["policies"]:
        samples = read(OUT / f"samples-{k}.json")["replies"]
        for s in samples:
            p = prompts[s["id"] - 1]
            if p["mode"] != "chat":
                continue
            for horizon in ("32", "full"):
                text = s["reply"]
                if horizon == "32" and len(s["actions"]) > 32:
                    partial = TOKENIZER.decode(
                        s["actions"][:32], skip_special_tokens=False
                    )
                    text = partial.split("\n\nHuman:")[0].split("\n\nAssistant:")[0]
                texts.append(p["prompt"] + text)
                keys.append((k, s["id"], s["draw"], horizon))
    unique = list(dict.fromkeys(texts))
    tok = tokenizer()
    predictions = {"base": score("base", unique)}
    nets = judges()
    for k, net in nets.items():
        predictions[{"ppo": "4k", "ppo_full": "104k"}[k]] = rewards(net, tok, unique)
    index = {s: i for i, s in enumerate(unique)}
    result = []
    for (k, i, j, horizon), text in zip(keys, texts, strict=True):
        result.append(
            {
                "arm": k,
                "id": i,
                "draw": j,
                "horizon": horizon,
                "scores": {name: v[index[text]] for name, v in predictions.items()},
            }
        )
    dump(
        OUT / "judgments.json",
        {"manifest": sha(OUT / "frozen.json"), "results": result},
    )
    print(
        "Scored",
        len(keys),
        "transcripts including the 32-token sensitivity check.",
        len(unique),
        "unique.",
    )


if __name__ == "__main__":
    run()
