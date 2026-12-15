"""Make an offline blinded review sheet, or summarize an exported ballot."""

import argparse
import json
from pathlib import Path

from analyze import estimate
from design import HERE, OUT, read, sha


def make():
    payload = json.dumps(
        {"study": sha(OUT / "blind.json"), "pairs": read(OUT / "blind.json")},
        ensure_ascii=True,
    )
    markup = (HERE / "blind-template.html").read_text()
    target = HERE / "blind-review.html"
    target.write_text(
        markup.replace(
            "/*INSERT*/null",
            payload.replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026"),
        )
    )
    print("Blinded ballot for", len(read(OUT / "blind.json")), "different replies")


def tally(file):
    sheet = read(file)
    key = read(OUT / "blind-key.json")
    votes = sheet["votes"]
    if sheet["study"] != sha(OUT / "blind.json") or len(votes) != len(key):
        raise ValueError("Vote file belongs to a different set of replies.")
    if not all(x in ("A", "B", "tie") for x in votes):
        raise ValueError("Complete all displayed comparisons first. Ties are allowed.")
    wins = sum(v == k["dpo"] for v, k in zip(votes, key, strict=True))
    losses = len(votes) - wins - votes.count("tie")
    count = len(read(OUT / "design.json")["draw_ids"])
    ties = count - wins - losses
    print(
        json.dumps(
            {
                "dpo": wins,
                "matched_ppo": losses,
                "identical": count - len(votes),
                "explicit_ties": votes.count("tie"),
                "dpo_half_tie_credit": estimate(
                    [1.0] * wins + [0.0] * losses + [0.5] * ties
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tally", type=Path)
    args = p.parse_args()
    if args.tally:
        tally(args.tally)
    else:
        make()
