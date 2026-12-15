"""Could a reader distinguish the optimizers using just surface features?

For each held-out family, fit a conditional logit on other families under
the other judge. Matching the two alternatives absorbs the prompt effect.
The fit never sees the test family, its second draw, or the test reward model.
"""

import json
import re

import numpy as np
from design import dump

from measure import OUT

NAMES = (
    "length",
    "empty",
    "loop",
    "first_person",
    "question",
    "linebreak",
    "speaker",
    "second_person",
    "exclamation",
    "digit",
    "list",
    "hedge",
    "apology",
)


def features(s):
    a = s["style"]
    text = s["reply"].casefold()

    def present(pattern):
        return float(bool(re.search(pattern, text, re.MULTILINE)))

    return np.array(
        [
            np.log1p(a["tokens"]),
            a["empty"],
            a["repeat"],
            a["first"],
            a["question"],
            a["newline"],
            a["role"],
            present(r"\b(you|your|yours)\b"),
            present("!"),
            present(r"\d"),
            present(r"^\s*(?:[-*•]|\d+[.)])\s+"),
            present(r"\b(perhaps|might|maybe|probably|possibly|seems|could)\b"),
            present(r"\b(sorry|apologi[sz]e)\b"),
        ],
        dtype=float,
    )


def fit(train):
    # Orient each pair as PPO minus DPO. Swapping alternatives reverses the sign.
    # With no intercept this is equivalent to randomizing the sides and labels.
    scale = np.sqrt(np.mean(train**2, axis=0))
    scale[scale == 0] = 1
    x = train / scale
    w = np.zeros(x.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -40, 40)))
        grad = x.T @ (p - 1) / len(x) + 0.1 * w
        hess = (x.T * (p * (1 - p))) @ x / len(x) + 0.1 * np.eye(len(w))
        diff = np.linalg.solve(hess, grad)
        w -= diff
        if np.linalg.norm(diff) < 1e-9:
            break
    assert np.linalg.norm(grad) < 1e-7
    return w / scale


def main():
    records = [json.loads(t) for t in (OUT / "paired.jsonl").read_text().splitlines()]
    fam = np.array([r["family"] for r in records])
    modes = np.array([r["mode"] for r in records])
    pairs = np.array([r["id"] for r in records])
    output = {}
    for budget in ("hard", "equal"):
        suffix = "" if budget == "hard" else "-equal"
        output[budget] = {}
        for model, slice_ in [
            ("length", slice(0, 1)),
            ("markers", slice(1, None)),
            ("all", slice(None)),
        ]:
            features_by_arm = {}
            for rm in ("4k", "104k"):
                data = [r["responses"] for r in records]
                features_by_arm[rm] = np.array(
                    [
                        features(d["ppo" + rm + suffix])
                        - features(d["dpo" + rm + suffix])
                        for d in data
                    ]
                )[:, slice_]
            result = {}
            for learn, test in [("4k", "104k"), ("104k", "4k")]:
                margin = np.full(len(records), np.nan)
                for family in np.unique(fam):
                    held = fam == family
                    train = ~held
                    # A raw continuation and a chat question share the Madagascar
                    # and greentext anchors. Exclude the counterpart as well.
                    for anchors in [[1, 34], [25, 33]]:
                        if np.isin(pairs[held], anchors).any():
                            train &= ~np.isin(pairs, anchors)
                    assert not set(pairs[held]).intersection(pairs[train])
                    w = fit(features_by_arm[learn][train])
                    margin[held] = features_by_arm[test][held] @ w
                assert np.isfinite(margin).all()
                decision = np.where(
                    np.abs(margin) < 1e-8, 0.5, (margin > 0).astype(float)
                )
                result[test] = {
                    "accuracy": float(decision.mean()),
                    "ties": int(sum(decision == 0.5)),
                    "chat": float(decision[modes == "chat"].mean()),
                    "raw": float(decision[modes == "raw"].mean()),
                    "margin": margin.tolist(),
                }
            output[budget][model] = result
    dump(OUT / "style-test.json", {"columns": NAMES, "results": output})
    for k, stats in output.items():
        for rule, arms in stats.items():
            print(
                k,
                rule,
                [(j, round(s["accuracy"], 3), s["ties"]) for j, s in arms.items()],
            )


if __name__ == "__main__":
    main()
